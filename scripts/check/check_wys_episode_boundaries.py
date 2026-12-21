"""Exercise stationary, adjacent and asynchronous episode boundaries in WYS training."""
from pathlib import Path
import sys
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/x2_visual_locomotion"))
from x2_visual_locomotion.tasks.manager_based.locomotion.wys_foot_pred import labels, trainer


def check():
    n, t = 3, 10
    pose = torch.zeros(n, t, 27)
    pose[..., [3, 10, 17]] = 1
    pose[..., 7] = torch.arange(t) * .05
    pose[..., 14] = -pose[..., 7]
    contact = torch.zeros(n, t, 2)
    contact[:, [4, 8]] = 1.
    starts = torch.zeros(n, t, dtype=torch.bool)
    starts[0, [1, 4, 5, 9]] = True
    starts[1, [3, 7]] = True
    # Large root displacement inside one episode must not trigger a false boundary.
    pose[2, 3:, 0] = 1.
    expected = []
    state = torch.arange(n*t).float().view(n, t, 1).expand(n, t, 74).clone()
    for row in range(n):
        edges = [0, *starts[row].nonzero().flatten().tolist(), t]
        for lo, hi in zip(edges, edges[1:]):
            if hi - lo < 2:
                continue
            target = labels.foothold_labels(contact[row:row+1, lo:hi], pose[row:row+1, lo:hi],
                                            xy_jump_thresh=float("inf"))
            expected.append((state[row, lo:hi-1], target[0]))
    expected_x = torch.cat([v[0] for v in expected])
    expected_y = torch.cat([v[1] for v in expected])
    original = trainer.TensorDataset

    def verify(x, y):
        torch.testing.assert_close(x, expected_x)
        torch.testing.assert_close(y, expected_y)
        return original(x, y)

    with patch.object(trainer, "TensorDataset", verify), torch.inference_mode():
        trainer.fit_foot_predictor(state, contact, pose, device="cpu", num_epochs=1, episode_starts=starts)
    assert len(expected_x) == n*(t-1)-int(starts.sum())
    print("WYS exact episode slices OK: stationary reset, adjacent resets, first/last edges, large valid motion")


if __name__ == "__main__":
    check()
