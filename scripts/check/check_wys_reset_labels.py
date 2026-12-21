"""Compare official XY jump reset detection with recorded episode boundaries."""
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/x2_visual_locomotion"))
from x2_visual_locomotion.tasks.manager_based.locomotion.wys_foot_pred.labels import (
    compute_strictly_future_contact_positions, detect_resets, foothold_labels,
)


def check(path):
    data = torch.load(path, weights_only=True, map_location="cpu")
    pose = data["pose"][:, 1:]
    contact = data["contact"][:, 1:]
    # The terminal flag accompanies the post-reset state. Cut the backward
    # recursion at the preceding frame, matching detect_resets indexing.
    actual = torch.zeros_like(contact[..., 0], dtype=torch.bool)
    actual[:, :-1] = data["done"][:, 2:].bool()
    jump = detect_resets(pose[..., :7]).bool()
    labels = foothold_labels(data["contact"], data["pose"])
    def target(mask):
        return compute_strictly_future_contact_positions(
            contact, pose[..., :7], pose[..., 7:21], mask
        )[..., [0, 1, 3, 4]]
    torch.testing.assert_close(target(jump), labels)
    updated = foothold_labels(data["contact"], data["pose"], episode_starts=data["done"].bool())
    torch.testing.assert_close(updated, target(actual))
    diff = (updated - labels).reshape(*actual.shape, 2, 2).norm(dim=-1)
    assert torch.isfinite(diff).all()
    print(path.name, dict(resets=int(actual.sum()), detected=int((actual & jump).sum()),
                          false_positive=int((~actual & jump).sum()), missed=int((actual & ~jump).sum()),
                          foot_frames=diff.numel(), changed_over_1cm=int((diff>.01).sum()),
                          max_difference_m=float(diff.max())))


if __name__ == "__main__":
    for name in sys.argv[1:]:
        check(Path(name))
