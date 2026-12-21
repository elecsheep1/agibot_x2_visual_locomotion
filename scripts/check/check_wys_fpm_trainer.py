"""Exercise the WYS trainer on synthetic periodic walking. CPU only, no simulator."""
import argparse
import contextlib
import importlib.util
import io
import math
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

ROOT = Path(__file__).resolve().parents[2]
FPM = ROOT / "source/x2_visual_locomotion/x2_visual_locomotion/tasks/manager_based/locomotion/wys_foot_pred"
sys.path.insert(0, str(FPM.parent))
from wys_foot_pred.labels import foothold_labels


def load_trainer(path):
    # Resolve the trainer's relative imports against the project's own model and labels.
    spec = importlib.util.spec_from_file_location("wys_foot_pred.trainer", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def walk(n, seed):
    """12-frame stride with alternating footfalls, synthetic phase cues and varying speed."""
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(241)
    speed = .4 + 1.2 * torch.rand(n, 1, generator=g)
    phase = (t + torch.randint(12, (n, 1), generator=g)) % 12
    s = torch.zeros(n, len(t), 74)
    s[..., 0] = s[..., 9] = speed
    s[..., 8] = -1.
    angle = phase * (2 * math.pi / 12)
    s[..., 12], s[..., 43] = angle.sin(), angle.cos()
    c = torch.zeros(n, len(t), 2)
    p = torch.zeros(n, len(t), 27)
    p[..., [3, 10, 17]] = 1.
    p[..., 0] = speed * .02 * t
    p[..., 2] = .7
    truth, valid = [], []
    for foot, offset in enumerate((7, 14)):
        f = (phase + foot * 6) % 12
        c[..., foot] = (f <= 6).float()
        u = ((f - 6) / 6).clamp_min(0)
        # Foot stays fixed in world during stance, then travels to the next landing.
        p[..., offset] = speed * .02 * (t - f + 3 + 12 * u)
        p[..., offset + 1] = .1 if foot == 0 else -.1
        p[..., offset + 2] = .2 * u * (1 - u)
        p[..., 21+3*foot:24+3*foot] = p[..., offset:offset+3] - p[..., :3]
        # State t is paired with the next strictly future landing from frame t+1.
        remaining = 12 - f[:, 1:]
        truth.extend([speed * .02 * (remaining + 3), p[:, 1:, offset + 1]])
        valid.append(t[1:] + remaining <= t[-1])
    target = torch.stack(truth, -1)
    mask = valid[0] & valid[1]
    torch.testing.assert_close(foothold_labels(c, p)[mask], target[mask], atol=2e-6, rtol=0)
    return (s, c, p), target, mask


def main(path):
    torch.set_num_threads(1)
    trainer = load_trainer(path)
    print("Trainer:", path)
    histories, _, _ = walk(80, 42)
    test, truth, mask = walk(16, 43)
    x = histories[0][:, :-1].reshape(-1, 74)
    seed = 42
    order = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed))
    split = int(.8 * len(x))
    train = x[order[:split]]
    print(f"Train {split}, validation {len(x)-split}, independent complete targets {mask.sum().item()}")
    torch.manual_seed(seed)
    log = io.StringIO()
    with TemporaryDirectory() as tmp:
        file = str(Path(tmp) / "foot_model_test.pt")
        with torch.inference_mode(), contextlib.redirect_stdout(log):
            model, val = trainer.fit_foot_predictor(*histories, device="cpu", save_path=file)
        rows = re.findall(r"epoch (\d+)/25\s+train (\S+)\s+val (\S+)", log.getvalue())
        assert [int(row[0]) for row in rows] == list(range(1, 26))
        assert all(math.isfinite(float(v)) for row in rows for v in row[1:])
        for i in (0, 4, 9, 14, 19, 24):
            print("Epoch %s train %s val %s" % rows[i])
        assert float(rows[-1][1]) < float(rows[0][1]) and val < float(rows[0][2])
        assert not model.training and math.isfinite(val)
        torch.testing.assert_close(model.in_mean, train.mean(0))
        torch.testing.assert_close(model.in_std, train.std(0).clamp_min(1e-6))
        loaded = torch.jit.load(file, map_location="cpu").eval()
        with torch.no_grad():
            y = foothold_labels(*histories[1:]).reshape(-1, 4)
            pred = model(x[order[split:]])
            actual = torch.nn.functional.huber_loss(pred, y[order[split:]], delta=.01)
            # 3840 validation examples give an uneven final batch. Official loss averages batch means.
            losses = [torch.nn.functional.huber_loss(a, b, delta=.01).item()
                      for a, b in zip(pred.split(1024), y[order[split:]].split(1024))]
            assert math.isclose(val, sum(losses)/len(losses), abs_tol=1e-7)
            print(f"Final validation loss {val:.8f}, sample mean {actual.item():.8f}")
            features = test[0][:, :-1][mask]
            prediction = loaded(features)
            torch.testing.assert_close(prediction, model(features))
            target = truth[mask]
            def error_cm(values):
                return (values - target).reshape(-1, 2, 2).norm(dim=-1).mean(0) * 100
            err = error_cm(prediction)
            fixed = error_cm(torch.tensor([0., .1, 0., -.1]))
            print("Mean XY distance (cm), left/right: FPM %.3f %.3f, fixed %.3f %.3f" % (*err, *fixed))
            assert torch.isfinite(err).all() and torch.all(err < fixed)
    print("WYS FPM trainer OK: 25 epochs, train-only statistics, validation and TorchScript")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trainer", type=Path, default=FPM / "trainer.py")
    args = parser.parse_args()
    if not args.trainer.is_file():
        parser.error(f"Missing trainer file: {args.trainer}")
    main(args.trainer)
