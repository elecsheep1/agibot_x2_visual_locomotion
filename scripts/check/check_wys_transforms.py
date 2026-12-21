"""WYS foothold coordinate checks without a simulator."""
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source/x2_visual_locomotion"))
from x2_visual_locomotion.utils.frame_transforms import (
    get_map_quat_w, points_base_to_world, points_world_to_sensor,
)
from x2_visual_locomotion.utils.grid_sampling import xy_to_grid
from x2_visual_locomotion.tasks.manager_based.locomotion.mdp.wys.wys_sampling import (
    wys_footholds_to_base_xyz, wys_footholds_to_map_xy,
)


class BaseXYZTests(unittest.TestCase):
    def check_batch(self, xy):
        before = xy.clone()
        xyz = wys_footholds_to_base_xyz(xy)
        self.assertEqual(xyz.shape, (len(xy), 2, 3))
        self.assertEqual(xyz.device, xy.device)
        self.assertEqual(xyz.dtype, xy.dtype)
        torch.testing.assert_close(xy, before, atol=0, rtol=0)
        torch.testing.assert_close(xyz[:, 0, :2], before[:, :2], atol=0, rtol=0)
        torch.testing.assert_close(xyz[:, 1, :2], before[:, 2:], atol=0, rtol=0)
        self.assertEqual(torch.count_nonzero(xyz[..., 2]).item(), 0)

    def test_asymmetric_feet(self):
        self.check_batch(torch.tensor([[0.30, 0.10, 0.25, -0.10], [-0.20, 0.15, 0.35, -0.12]]))

    def test_batches_and_dtypes(self):
        for dtype in (torch.float16, torch.float32, torch.float64):
            for n in (0, 1, 4, 4096):
                with self.subTest(dtype=dtype, n=n):
                    self.check_batch(torch.arange(n * 4, dtype=dtype).reshape(n, 4))

    def test_noncontiguous(self):
        self.check_batch(torch.arange(32, dtype=torch.float32).reshape(4, 8)[:, ::2])

    def test_invalid_shapes(self):
        for shape in ((), (4,), (2, 3), (2, 5), (2, 2, 2)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                wys_footholds_to_base_xyz(torch.zeros(shape))

    def test_invalid_dtypes(self):
        for dtype in (torch.long, torch.bool, torch.complex64):
            with self.subTest(dtype=dtype), self.assertRaises(TypeError):
                wys_footholds_to_base_xyz(torch.zeros(2, 4, dtype=dtype))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda(self):
        self.check_batch(torch.randn(4096, 4, device="cuda"))


class BaseToWorldTests(unittest.TestCase):
    def test_identity_and_translation(self):
        feet = wys_footholds_to_base_xyz(torch.tensor([[.3, .1, .25, -.1]]).repeat(2, 1))
        pos = torch.tensor([[0., 0., 0.], [1., 2., .8]])
        quat = torch.tensor([[0., 0., 0., 1.]]).repeat(2, 1)
        result = points_base_to_world(feet, pos, quat)
        self.assertIsInstance(result, torch.Tensor, "Expected return points_w")
        torch.testing.assert_close(result, feet + pos[:, None, :])

    def test_axis_rotations(self):
        h = 0.5 ** 0.5
        quat = torch.tensor([[0, 0, h, h], [0, 0, -h, h], [h, 0, 0, h], [0, h, 0, h]])
        points = torch.tensor([[[1., 2., 3.]]]).repeat(4, 1, 1)
        expected = torch.tensor([[-2., 1., 3.], [2., -1., 3.], [1., -3., 2.], [3., 2., -1.]])
        torch.testing.assert_close(points_base_to_world(points, torch.zeros(4, 3), quat), expected[:, None])

    def test_composite_rotations(self):
        from scipy.spatial.transform import Rotation
        rng = torch.Generator().manual_seed(42)
        for n, k, dtype in [(4, 49, torch.float64), (4096, 2, torch.float32)]:
            pose = torch.randn(n, 7, dtype=dtype, generator=rng)
            pose[:, 3:] = torch.nn.functional.normalize(pose[:, 3:])
            points = torch.randn(n, 3, k, dtype=dtype, generator=rng).transpose(1, 2)
            before = (pose.clone(), points.clone())
            matrix = torch.from_numpy(Rotation.from_quat(pose[:, 3:].numpy()).as_matrix()).to(dtype)
            expected = points @ matrix.transpose(1, 2) + pose[:, None, :3]
            actual = points_base_to_world(points, pose[:, :3], pose[:, 3:])
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close((pose, points), before, atol=0, rtol=0)

    def test_invalid_inputs(self):
        points, pos, quat = torch.zeros(2, 3, 3), torch.zeros(2, 3), torch.zeros(2, 4)
        for args in [(points[:, 0], pos, quat), (points, pos[:1], quat), (points, pos, quat[:, :3])]:
            with self.assertRaises(ValueError):
                points_base_to_world(*args)
        with self.assertRaises(TypeError):
            points_base_to_world(points, pos, quat.double())


class WorldToSensorTests(unittest.TestCase):
    def test_translation_and_yaw(self):
        p = torch.tensor([[[.9, 2.3, .8], [1.1, 2.25, .8]]])
        pos = torch.tensor([[1., 2., .8]])
        h = 0.5 ** 0.5
        q = torch.tensor([[0., 0., h, h]])
        expected = torch.tensor([[[.3, .1, 0.], [.25, -.1, 0.]]])
        torch.testing.assert_close(points_world_to_sensor(p, pos, q), expected)

    def test_round_trip_and_distinct_poses(self):
        from scipy.spatial.transform import Rotation
        from isaaclab.utils.math import quat_apply, quat_inv
        rng = torch.Generator().manual_seed(4103)
        for n, k, dtype in [(4, 49, torch.float64), (4096, 2, torch.float32)]:
            poses = torch.randn(2, n, 7, dtype=dtype, generator=rng)
            poses[..., 3:] = torch.nn.functional.normalize(poses[..., 3:], dim=-1)
            b, s = poses
            points = torch.randn(n, 3, k, dtype=dtype, generator=rng).transpose(1, 2)
            world = points_base_to_world(points, b[:, :3], b[:, 3:])
            before = (poses.clone(), world.clone())
            back = points_world_to_sensor(world, b[:, :3], b[:, 3:])
            torch.testing.assert_close(back, points)
            actual = points_world_to_sensor(world, s[:, :3], s[:, 3:])
            rb, rs = [torch.from_numpy(Rotation.from_quat(v[:, 3:].numpy()).as_matrix()).to(dtype)
                      for v in (b, s)]
            expected = (points @ rb.transpose(1, 2) + b[:, None, :3] - s[:, None, :3]) @ rs
            torch.testing.assert_close(actual, expected)
            official = quat_apply(quat_inv(s[:, None, 3:].repeat(1, k, 1)), world - s[:, None, :3])
            torch.testing.assert_close(actual, official)
            torch.testing.assert_close((poses, world), before, atol=0, rtol=0)
            print(f"N={n} K={k} max abs (m): round trip {(back-points).abs().max():.3g}, "
                  f"matrix {(actual-expected).abs().max():.3g}, official {(actual-official).abs().max():.3g}")

    def test_invalid_inputs(self):
        p, t, q = torch.zeros(2, 2, 3), torch.zeros(2, 3), torch.zeros(2, 4)
        for args in [(p[..., :2], t, q), (p, t[:1], q), (p, t, q[:, :3]), (p, t.to("meta"), q)]:
            with self.assertRaises(ValueError):
                points_world_to_sensor(*args)
        for args in [(p, t.double(), q), (p.long(), t.long(), q.long())]:
            with self.assertRaises(TypeError):
                points_world_to_sensor(*args)


class MapOrientationTests(unittest.TestCase):
    def test_controlled_angles(self):
        from scipy.spatial.transform import Rotation
        angles = [[0, 0, 0], [0, 0, 90], [0, 0, -90], [30, 0, 0],
                  [0, 15, 0], [25, -30, 125], [-42, 21, -179]]
        rot = Rotation.from_euler("xyz", angles, degrees=True)
        yaw = Rotation.from_euler("z", [[a[2]] for a in angles], degrees=True)
        for dtype in (torch.float32, torch.float64):
            q = torch.tensor(rot.as_quat(), dtype=dtype)
            original = q.clone()
            torch.testing.assert_close(get_map_quat_w(q), original)
            points = torch.eye(3, dtype=dtype).expand(len(q), 3, 3)
            for mode, ref in (("full", rot), ("yaw", yaw)):
                mq = get_map_quat_w(q, mode)
                torch.testing.assert_close(mq.norm(dim=-1), q.new_ones(len(q)))
                actual = points_world_to_sensor(points, q.new_zeros(len(q), 3), mq)
                torch.testing.assert_close(actual, torch.tensor(ref.as_matrix(), dtype=dtype))
            torch.testing.assert_close(q, original, atol=0, rtol=0)

    def test_pitch_changes_cell(self):
        from scipy.spatial.transform import Rotation
        q = torch.tensor(Rotation.from_euler("y", 15, degrees=True).as_quat()).reshape(1, 4)
        point = q.new_tensor([[[.3, .1, -.16]]])
        for mode, col in (("full", 23), ("yaw", 22)):
            local = points_world_to_sensor(point, q.new_zeros(1, 3), get_map_quat_w(q, mode))
            self.assertEqual(xy_to_grid(local[..., :2], (21, 33), .05).tolist(), [[[col, 12]]])

    def test_bad_map_inputs(self):
        for shape in [(4,), (2, 3), (1, 1, 4)]:
            with self.assertRaises(ValueError):
                get_map_quat_w(torch.zeros(shape))
        with self.assertRaises(TypeError):
            get_map_quat_w(torch.zeros(2, 4, dtype=torch.long))
        with self.assertRaises(ValueError):
            get_map_quat_w(torch.tensor([[0., 0., 0., 1.]]), "invalid")


class FootholdMapTests(unittest.TestCase):
    def test_identity_preserves_order_and_unbounded_coordinates(self):
        pred = torch.tensor([[1.25, .16, -.33, -.08]])
        pos = torch.zeros(1, 3)
        q = torch.tensor([[0., 0., 0., 1.]])
        out = wys_footholds_to_map_xy(pred, pos, q, pos, q)
        torch.testing.assert_close(out, pred.reshape(1, 2, 2))
        with self.assertRaises(ValueError):
            wys_footholds_to_map_xy(pred, pos, q, pos, q, alignment="bad")

    def test_independent_matrices(self):
        from scipy.spatial.transform import Rotation
        rng = torch.Generator().manual_seed(41061)
        for n, dtype in [(4, torch.float64), (4096, torch.float32)]:
            poses = torch.randn(2, n, 7, dtype=dtype, generator=rng)
            poses[..., 3:] = torch.nn.functional.normalize(poses[..., 3:], dim=-1)
            b, s = poses
            pred = torch.randn(n, 8, dtype=dtype, generator=rng)[:, ::2]
            original = pred.clone(), poses.clone()
            args = pred, b[:, :3], b[:, 3:], s[:, :3], s[:, 3:]
            rb, rs = [Rotation.from_quat(v[:, 3:].double().numpy()) for v in (b, s)]
            yaw = Rotation.from_euler("z", rs.as_euler("xyz")[:, 2:3])
            feet = torch.nn.functional.pad(pred.double().reshape(n, 2, 2), (0, 1))
            delta = feet @ torch.from_numpy(rb.as_matrix()).transpose(1, 2)
            delta = delta + b[:, None, :3].double() - s[:, None, :3].double()
            for mode, rotation in (("full", rs), ("yaw", yaw)):
                expected = (delta @ torch.from_numpy(rotation.as_matrix()))[..., :2].to(dtype)
                actual = wys_footholds_to_map_xy(*args, alignment=mode)
                if mode == "full":
                    torch.testing.assert_close(wys_footholds_to_map_xy(*args), actual)
                error = (actual - expected).abs().max().item()
                print(f"map {mode} N={n} max component error={error:.3g} m")
                torch.testing.assert_close(actual, expected, atol=1e-4 if dtype == torch.float32 else 1e-11, rtol=0)
            torch.testing.assert_close((pred, poses), original, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
