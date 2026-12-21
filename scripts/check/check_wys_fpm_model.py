"""CPU-only WYS FPM checks. Use --model to test a reference model.py before copying."""
import argparse
import importlib.util
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
FPM = ROOT / "source/x2_visual_locomotion/x2_visual_locomotion/tasks/manager_based/locomotion/wys_foot_pred"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def check_core(core):
    layers = list(core.net)
    assert [type(layer) for layer in layers] == [
        nn.Linear, nn.LayerNorm, nn.LeakyReLU, nn.Linear, nn.LayerNorm, nn.LeakyReLU, nn.Linear
    ]
    assert sum(p.numel() for p in core.parameters() if p.requires_grad) == 27140
    for i, dims in zip((0, 3, 6), ((74, 128), (128, 128), (128, 4))):
        layer = layers[i]
        assert (layer.in_features, layer.out_features) == dims
        w = layer.weight.detach()
        gram = w.T @ w if w.size(0) >= w.size(1) else w @ w.T
        torch.testing.assert_close(gram, torch.eye(min(dims)), atol=2e-6, rtol=0)
        assert torch.count_nonzero(layer.bias) == 0
    for i in (1, 4):
        assert layers[i].normalized_shape == (128,)
        assert torch.all(layers[i].weight == 1) and torch.all(layers[i].bias == 0)
        assert layers[i + 1].negative_slope == 0.1
    print("74 -> 128 -> 128 -> 4, 27140 parameters, layers and orthogonal initialization OK")


def main(path):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    print("Model:", path)
    module = load("wys_model_under_test", path)
    labels = load("wys_labels_under_test", FPM / "labels.py")
    core = module.FootPredictor(input_size=74, output_size=4)
    check_core(core)

    # Synthetic trajectories, with a constant feature to exercise the trainer's std floor.
    state = torch.randn(4, 17, 74)
    state[..., 3] = 2.
    x = state[:, :-1].reshape(-1, 74)
    mean = x.mean(0)
    std = x.std(0).clamp_min(1e-6)
    model = module.NormalizedFootPredictor(core, mean, std)
    assert set(dict(model.named_buffers())) == {"in_mean", "in_std"}
    assert not ({"in_mean", "in_std"} & set(dict(model.named_parameters())))
    with torch.no_grad():
        for n in (1, 64, 1024):
            batch = torch.randn(n, 74)
            batch[:, 3] = 2.
            pred = model(batch)
            assert pred.shape == (n, 4) and torch.isfinite(pred).all()
            torch.testing.assert_close(pred, core((batch - mean) / std))
    print("Normalization and forward pass OK: batches 1, 64, 1024")

    contact = torch.randint(0, 2, (4, 17, 2)).float()
    pose = torch.zeros(4, 17, 27)
    pose[..., [3, 10, 17]] = 1.
    pose[..., [7, 8, 14, 15]] = torch.randn(4, 17, 4) * .1
    y = labels.foothold_labels(contact, pose).reshape(-1, 4)
    assert y.shape == (len(x), 4)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)
    before = [core.net[i].weight.detach().clone() for i in (0, 3, 6)]
    loss = nn.HuberLoss(delta=.01)(model(x), y)
    assert torch.isfinite(loss)
    optimizer.zero_grad()
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max() > 0, name
    optimizer.step()
    assert all(torch.isfinite(p).all() for p in model.parameters())
    for w, i in zip(before, (0, 3, 6)):
        assert not torch.equal(w, core.net[i].weight)
    print(f"X2 labels {tuple(y.shape)}, Huber loss {loss.item():.7f}, gradients and Adam step OK")

    model.eval()
    with TemporaryDirectory() as tmp, torch.no_grad():
        file = str(Path(tmp) / "foot_model_test.pt")
        torch.jit.save(torch.jit.script(model), file)
        loaded = torch.jit.load(file, map_location="cpu").eval()
        torch.testing.assert_close(loaded.in_mean, mean)
        torch.testing.assert_close(loaded.in_std, std)
        for batch in (x[:1], x):
            torch.testing.assert_close(loaded(batch), model(batch))
    print("TorchScript save/load, buffers and prediction parity OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=FPM / "model.py")
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error(f"Missing model file: {args.model}")
    main(args.model)
