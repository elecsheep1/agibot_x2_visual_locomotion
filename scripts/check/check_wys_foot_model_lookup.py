"""Check WYS filename matching in temporary run directories, no Isaac Sim required."""
import argparse
import importlib.util
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[2]
FPM = ROOT / "source/x2_visual_locomotion/x2_visual_locomotion/tasks/manager_based/locomotion/wys_foot_pred"
sys.path.insert(0, str(FPM.parent))


def load_module(path):
    spec = importlib.util.spec_from_file_location("wys_foot_pred.supervisor", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def check(m, root, upstream):
    old, new = root / "old", root / "new"
    old.mkdir()
    new.mkdir()
    latest = m.latest_foot_model
    assert latest(None) is None and latest(str(root / "missing")) is None
    assert latest(str(old)) is None
    for name in ("foot_model_4505.pt", "foot_model_5005.pt", "foot_model_9505.pt",
                 "foot_model_10005.pt", "model_5000.pt", "model_300.pt", "model_9505.pt",
                 "foot_model_latest.pt", "foot_model_99999.pt.bak", "foot_model_-1.pt"):
        (old / name).touch()
    (new / "foot_model_33.pt").touch()
    assert latest(str(old)) == str(old / "foot_model_10005.pt")
    if upstream:
        cfg = NS(log_dir=str(new), load_run_dir=str(old))
        env = NS(cfg=cfg, num_envs=64, device="cpu")
        assert m.FootPredictionSupervisor(env).model_path == str(new / "foot_model_33.pt")
        (new / "foot_model_33.pt").unlink()
        selected = m.FootPredictionSupervisor(env).model_path
        assert selected == str(old / "foot_model_10005.pt")
        print("Upstream: new run wins, otherwise old directory max =", Path(selected).name)
        return
    (old / "foot_model_99999.pt").mkdir()
    assert latest(str(old)) == str(old / "foot_model_10005.pt")
    assert latest(str(old), max_iteration=5000) == str(old / "foot_model_4505.pt")
    assert latest(str(old), max_iteration=300) is None
    match = m.foot_model_for_checkpoint
    cases = {0: None, 300: None, 4505: 4505, 5000: 4505, 5005: 5005,
             9505: 9505, 10000: 9505, 11000: 10005}
    for it, expected in cases.items():
        path = old / f"model_{it}.pt"
        path.touch()
        value = match(str(path))
        assert value == (str(old / f"foot_model_{expected}.pt") if expected is not None else None)
        print(path.name, "->", Path(value).name if value else None)
    (old / "foot_model_0.pt").touch()
    assert match(old / "model_0.pt") == str(old / "foot_model_0.pt")
    for name in ("model_final.pt", "model_2.pt.bak", "foot_model_5005.pt"):
        path = old / name
        path.touch()
        try:
            match(path)
        except ValueError:
            continue
        raise AssertionError(f"Unexpectedly accepted {name}")
    try:
        match(old / "model_999.pt")
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("Missing checkpoint accepted")
    cfg = NS(log_dir=str(new), load_run_dir=str(old))
    env = NS(cfg=cfg, num_envs=64, device="cpu")
    assert m.FootPredictionSupervisor(env).model_path == str(new / "foot_model_33.pt")
    cfg.wys_ppo_checkpoint = str(old / "model_5000.pt")
    sup = m.FootPredictionSupervisor(env)
    assert sup.model_path == str(old / "foot_model_4505.pt") and sup.warm_started
    (old / "foot_model_0.pt").unlink()
    cfg.wys_ppo_checkpoint = str(old / "model_300.pt")
    sup = m.FootPredictionSupervisor(env)
    assert sup.model_path is None and not sup.warm_started and sup.use_bootstrap_footholds()
    print("WYS filename matching OK: numeric ordering, bounds, isolation, invalid names and missing files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--supervisor", type=Path, default=FPM / "supervisor.py")
    parser.add_argument("--upstream", action="store_true", help="Demonstrate original unbounded lookup")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        check(load_module(args.supervisor), Path(tmp), args.upstream)
