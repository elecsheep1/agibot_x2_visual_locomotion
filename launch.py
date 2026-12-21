"""Compatibility entry point for the original launch.py commands."""
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "source/x2_visual_locomotion"))
from x2_visual_locomotion import TASK

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("train", "play"):
        raise SystemExit("Usage: python launch.py {train,play} [options]")
    scripts = ROOT / "scripts/rsl_rl"
    sys.path.insert(0, str(scripts))
    runpy.run_path(str(scripts / (sys.argv.pop(1) + ".py")), run_name="__main__")
