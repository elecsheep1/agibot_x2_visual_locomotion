"""Verify X2 contact mapping, history threshold and actual PhysX contacts."""
from types import SimpleNamespace as NS
from unittest.mock import patch

import gymnasium as gym
import torch
from check_wys_rewards import EXPECTED, WYS_TASK, WYSRewardsCfg, launch_simulation, mdp, run

ANKLES = {f"{side}_ankle_{axis}_link" for side in ("left", "right") for axis in ("pitch", "roll")}


def mapping(env):
    from pxr import Usd, UsdPhysics
    from x2_visual_locomotion.assets.x2_ultra_v140_cfg import X2_ULTRA_V140_USD

    stage = Usd.Stage.Open(str(X2_ULTRA_V140_USD))
    parents = {}
    for prim in stage.Traverse():
        if prim.GetName().startswith("ContactProxy_") and prim.HasAPI(UsdPhysics.CollisionAPI):
            if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
                parents.setdefault(prim.GetParent().GetName(), []).append(prim.GetName())
    assert set(parents) == {f"{side}_{joint}_roll_link" for side in ("left", "right") for joint in ("ankle", "wrist")}
    assert all(len(v) == 3 for v in parents.values())
    print("USD collision proxies OK", {k: len(v) for k, v in parents.items()})
    sensor = env.scene["contact_forces"]
    names = list(sensor.body_names)
    term = env.reward_manager.get_term_cfg("undesired_contacts")
    ref = term.params["sensor_cfg"]
    ids = list(ref.body_ids)
    print("Contact index", list(enumerate(names)), flush=True)
    print("Excluded", [n for i, n in enumerate(names) if i not in ids], flush=True)
    assert ref.name == "contact_forces" and len(names) == len(set(names)) == 32
    assert set(names) == set(env.scene["robot"].body_names)
    assert len(ids) == 28 and {names[i] for i in ids} == set(names) - ANKLES
    # Every sensor channel is exercised independently, plus a threshold and repeated hits.
    h = torch.zeros(35, 3, 32, 3, device=env.device)
    for i in range(32):
        h[i, 2, i, 0] = 1.01
    h[32, 0, ids[0], 2] = 1.
    h[33, :, ids[0], 2] = 20.
    h[34, 0, ids[0], :2] = .8
    h[34, 1, ids[1], 2] = 2.
    fake = NS(scene=NS(sensors={"contact_forces": NS(data=NS(net_forces_w_history=NS(torch=h)))}))
    values = term.func(fake, **term.params)
    assert values.tolist() == [int(n not in ANKLES) for n in names] + [0, 1, 2]
    print("Contact mapping, strict 1 N, history and distinct body counts OK", flush=True)
    return names, ids


def check(cfg, agent, args):
    """Test the nine-term candidate in a temporary environment configuration."""
    assert args.task == WYS_TASK
    # Let the horizontal drop reach the ground before a tilt reset.
    if hasattr(cfg.terminations, "bad_orientation"):
        cfg.terminations.bad_orientation = None
    cfg.rewards = WYSRewardsCfg()
    if hasattr(cfg.rewards, "termination_penalty"):
        cfg.rewards.termination_penalty = None
    if hasattr(cfg.rewards, "upright_posture"):
        cfg.rewards.upright_posture = None
    for group in ("legs", "waist", "arms"):
        name = f"joint_deviation_{group}"
        if hasattr(cfg.rewards, name):
            setattr(cfg.rewards, name, None)
    term = cfg.rewards.undesired_contacts
    assert term.func is mdp.undesired_contacts and term.weight == -1. and term.params["threshold"] == 1.
    cfg.scene.num_envs = 20
    with launch_simulation(cfg, args), torch.inference_mode():
        raw = gym.make(args.task, cfg=cfg)
        try:
            env = raw.unwrapped
            env.reset()
            rm = env.reward_manager
            assert set(rm.active_terms) == set(EXPECTED) | {"stand_still", "action_rate_l2", "undesired_contacts"}
            names, ids = mapping(env)
            sensor = env.scene["contact_forces"]
            feet = [i for i, n in enumerate(names) if n.endswith("_ankle_roll_link")]
            trunk = [names.index(n) for n in ("pelvis", "torso_link")]
            idx = rm.active_terms.index("undesired_contacts")
            robot = env.scene["robot"]
            # Drop the second half horizontally over the tile origins; leave other robots upright.
            pose = robot.data.root_link_pose_w.torch.clone()
            pose[10:, :3] = env.scene.env_origins[10:]
            pose[10:, 2] += .35
            pose[10:, 3:] = pose.new_tensor([0., .70710678, 0., .70710678])
            robot.write_root_link_pose_to_sim_index(root_pose=pose)
            robot.write_root_velocity_to_sim_index(root_velocity=pose.new_zeros(20, 6))
            compute = rm.compute
            seen = set()

            def observe(dt):
                reward = compute(dt)
                # Sample before auto-reset clears the contact history.
                hist = sensor.data.net_forces_w_history.torch
                assert hist.shape == (20, 3, 32, 3) and torch.isfinite(hist).all()
                active = (hist.square().sum(-1) > 1.).any(1)
                count = active[:, ids].sum(1)
                torch.testing.assert_close(rm._step_reward[:, idx], -count.float())
                torch.testing.assert_close(reward, rm._step_reward.sum(1)*dt, atol=1e-6, rtol=1e-5)
                for label, mask in (
                    ("foot only", active[:, feet].any(1) & (count == 0) & (torch.arange(20, device=env.device) < 10)),
                    ("trunk", active[:, trunk].any(1) & (torch.arange(20, device=env.device) >= 10)),
                ):
                    if label not in seen and mask.any():
                        i = int(mask.nonzero()[0, 0])
                        print(label, i, [n for j,n in enumerate(names) if active[i,j]], "count", count[i].item(),
                              "contribution", rm._step_reward[i,idx].item()*dt, flush=True)
                        seen.add(label)
                return reward

            with patch.object(rm, "compute", observe):
                for _ in range(30):
                    env.step(torch.zeros(20, 31, device=env.device))
                    if len(seen) == 2:
                        break
            assert len(seen) == 2, seen
            print("WYS nine terms, physical ankle and trunk contacts OK")
        finally:
            raw.close()


if __name__ == "__main__":
    run(check, training=True)
