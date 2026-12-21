"""Check WYS episode drift independently of the simulator."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/x2_visual_locomotion"))
from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.wys.wys_events import (
    get_wys_drift, reset_wys_drift,
)


from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.wys.wys_observations import wys_observation_drift


class DriftTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.env = SimpleNamespace(num_envs=4, device="cpu")

    def test_actor_critic_reads(self):
        reset_wys_drift(self.env, None)
        buf = get_wys_drift(self.env)
        for ids in (None, torch.tensor([1, 3], dtype=torch.int32)):
            reset_wys_drift(self.env, ids)
            before = buf.clone()
            rng = torch.get_rng_state()
            for order in ((False, True), (True, False)):
                for z in order:
                    value = wys_observation_drift(self.env, include_z=z)
                    expected = before.clone()
                    if not z:
                        expected[:, 2] = 0
                    self.assertTrue(torch.equal(value, expected))
                    if not z:
                        value.fill_(42)
                    self.assertTrue(torch.equal(buf, before))
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_initialization_and_reads(self):
        rng = torch.get_rng_state()
        buf = get_wys_drift(self.env)
        torch.testing.assert_close(buf, torch.zeros(4, 3, dtype=torch.float32))
        self.assertIs(buf, get_wys_drift(self.env))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        reset_wys_drift(self.env, None)
        snapshot = buf.clone()
        for _ in range(20):
            self.assertIs(buf, get_wys_drift(self.env))
        self.assertTrue(torch.equal(buf, snapshot))

    def test_instance_isolation(self):
        other = SimpleNamespace(num_envs=4, device="cpu")
        first = get_wys_drift(self.env)
        reset_wys_drift(other, None)
        second = get_wys_drift(other)
        self.assertNotEqual(first.data_ptr(), second.data_ptr())
        self.assertFalse(first.any())
        self.assertTrue(second.any())

    def test_full_reset(self):
        self.env.num_envs = 4096
        buf = get_wys_drift(self.env)
        for ids in (None, slice(None)):
            before = buf.clone()
            reset_wys_drift(self.env, ids)
            self.assertTrue((buf.abs() <= .05).all())
            self.assertTrue((buf != before).any(dim=1).all())
            self.assertEqual(buf.unique(dim=0).size(0), 4096)

    def test_selected_rows(self):
        for ids in (torch.tensor([1, 3], dtype=torch.int32), torch.tensor([1, 3], dtype=torch.int64),
                    slice(1, 4, 2)):
            with self.subTest(ids=ids):
                buf = get_wys_drift(self.env)
                buf.fill_(.04)
                reset_wys_drift(self.env, ids, limit=.01)
                self.assertTrue((buf[::2] == .04).all())
                self.assertTrue((buf[1::2].abs() <= .01).all())
                self.assertIs(buf, get_wys_drift(self.env))

    def test_empty_indices(self):
        reset_wys_drift(self.env, None)
        before = get_wys_drift(self.env).clone()
        rng = torch.get_rng_state()
        for ids in (torch.empty(0, dtype=torch.int32), slice(1, 1)):
            reset_wys_drift(self.env, ids)
            self.assertTrue(torch.equal(before, get_wys_drift(self.env)))
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_limits(self):
        reset_wys_drift(self.env, None)
        reset_wys_drift(self.env, None, limit=0.)
        self.assertFalse(get_wys_drift(self.env).any())
        with self.assertRaises(ValueError):
            reset_wys_drift(self.env, None, limit=-.1)

    def test_inference_to_normal(self):
        with torch.inference_mode():
            reset_wys_drift(self.env, torch.arange(4, dtype=torch.int32))
            buf = get_wys_drift(self.env)
        self.assertFalse(torch.is_inference(buf))
        before = buf.clone()
        reset_wys_drift(self.env, torch.tensor([1, 3]))
        self.assertTrue(torch.equal(before[::2], buf[::2]))
        self.assertTrue((before[1::2] != buf[1::2]).any(dim=1).all())
        with torch.inference_mode():
            reset_wys_drift(self.env, None, limit=0.)
        self.assertFalse(buf.any())


if __name__ == "__main__":
    unittest.main(verbosity=2)
