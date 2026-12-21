"""Isaac Lab 3.0 release adapters, scoped to this launcher's Python process."""
from importlib.abc import MetaPathFinder
from importlib.machinery import PathFinder, SourceFileLoader
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "source/x2_visual_locomotion"
RUNNERS = ROOT / "scripts/rsl_rl"
CHECKS = ROOT / "scripts/check"


def task_config(task, entry):
    """Bridge the beta decorator to the release's explicit configuration resolver."""
    from isaaclab_tasks.utils import resolve_task_config

    def decorate(callback):
        def configured():
            env, agent = resolve_task_config(task, entry, overrides=sys.argv[1:])
            return callback(env, agent)
        return configured
    return decorate


def adapt(path: Path) -> str:
    """Translate only project code. Keep original paths for assets and log directories."""
    text = path.read_text(encoding="utf-8")
    text = text.replace("isaaclab_tasks.manager_based.locomotion.velocity", "isaaclab_tasks.core.velocity")
    text = text.replace("from isaaclab_tasks.utils import launch_simulation, load_cfg_from_registry",
                        "from isaaclab.app import launch_simulation\nfrom isaaclab_tasks.utils import load_cfg_from_registry")
    text = text.replace("from isaaclab_tasks.utils import launch_simulation",
                        "from isaaclab.app import launch_simulation")
    if path.name == "hf_terrains.py":
        text = text.replace("convert_height_field_to_mesh, height_field_to_mesh",
                            "convert_height_field_to_mesh\nfrom compat import legacy_height_field as height_field_to_mesh")
    if path.name == "runtime.py":
        text = text.replace("from isaaclab_tasks.utils import add_launcher_args, setup_preset_cli",
                            "from isaaclab.app import add_launcher_args\nfrom isaaclab_tasks.utils import setup_preset_cli")
        text = text.replace("from isaaclab_tasks.utils.hydra import hydra_task_config",
                            "from compat import task_config as hydra_task_config")
    if path.name == "commands.py":
        text = text.replace("len(env_ids),", "len(range(self.num_envs)[env_ids]) if isinstance(env_ids, slice) else len(env_ids),")
    if path.name in {"events.py", "wys_events.py"}:
        # Startup and interval events can now receive slice(None) or a partial slice.
        text = text.replace("    if env_ids is None:\n        env_ids = torch.arange(",
                            "    if isinstance(env_ids, slice):\n"
                            "        env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]\n"
                            "    if env_ids is None:\n        env_ids = torch.arange(")
    return text


class ProjectLoader(SourceFileLoader):
    def get_code(self, fullname):
        # Do not reuse or create bytecode for the other Isaac Lab version.
        path = Path(self.path)
        return compile(adapt(path), str(path), "exec")


class ProjectFinder(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if not (fullname.startswith(("x2_visual_locomotion.", "check_wys_")) or fullname in {"runtime", "play", "train"}):
            return None
        spec = PathFinder.find_spec(fullname, path)
        if spec and spec.origin and isinstance(spec.loader, SourceFileLoader):
            origin = Path(spec.origin).resolve()
            if origin.is_relative_to(SOURCE) or origin.parent in (RUNNERS, CHECKS):
                spec.loader = ProjectLoader(fullname, str(origin))
                return spec
        return None


def install():
    sys.path[:0] = [str(SOURCE), str(RUNNERS), str(CHECKS)]
    sys.meta_path.insert(0, ProjectFinder())


def legacy_height_field(func):
    """Preserve the beta center and central 2 m maximum, including grid padding."""
    from functools import wraps
    import numpy as np
    from isaaclab.terrains.height_field.utils import height_field_to_mesh

    @wraps(func)
    def generate(difficulty, cfg):
        scale = cfg.horizontal_scale
        pad = int(cfg.border_width / scale) + 1
        x, y = (side * 0.5 for side in cfg.size)
        bounds = [slice(int((c - 1) / scale) - pad, int((c + 1) / scale) - pad) for c in (x, y)]

        def with_origin(difficulty, cfg):
            heights = func(difficulty, cfg)
            z = np.max(heights[tuple(bounds)]) * cfg.vertical_scale
            return heights, np.array([x - pad * scale, y - pad * scale, z])

        return height_field_to_mesh(with_origin)(difficulty, cfg)

    return generate
