"""Run X2 project entry points against the Isaac Lab 3.0 release."""
import sys

from compat import CHECKS, RUNNERS, SOURCE, adapt, install

TARGETS = {
    "resolve": RUNNERS / "runtime.py",
    "train": RUNNERS / "train.py",
    "play": RUNNERS / "play.py",
    "configs": CHECKS / "check_configs.py",
    "pd": CHECKS / "check_wys_pd.py",
    "joint": CHECKS / "check_wys_joint_training.py",
    "preflight": CHECKS / "check_wys_bootstrap_preflight.py",
}


def main():
    if sys.argv[1:2] == ["compile"]:
        paths = [*SOURCE.rglob("*.py"), *RUNNERS.glob("*.py"), *TARGETS.values()]
        for path in set(paths):
            text = adapt(path)
            compile(text, str(path), "exec")
            assert "isaaclab_tasks.manager_based." not in text
        print(f"{len(set(paths))} project modules compiled")
        return
    if len(sys.argv) < 2 or sys.argv[1] not in TARGETS:
        raise SystemExit("Usage: python scripts/isaaclab3_migration/run.py {train,play,configs,pd,joint,preflight,resolve,compile} ...")
    mode = sys.argv.pop(1)
    path = TARGETS[mode]
    sys.argv[0] = str(path)
    if mode != "configs":
        if not any(arg == "--task" or arg.startswith("--task=") for arg in sys.argv):
            sys.argv += ["--task", "X2-WatchYourStep-v0"]
        if not any(arg.startswith(("physics=", "env.sim.physics=")) for arg in sys.argv):
            sys.argv.append("physics=isaacsim_physx")
    install()
    if mode == "resolve":
        from runtime import run

        def show(cfg, agent, args):
            print("Resolved", args.task, type(cfg.sim.physics).__name__, cfg.sim.device,
                  cfg.scene.num_envs, agent.experiment_name, agent.save_interval, agent.logger)

        run(show, training=True)
        return
    scope = {"__name__": "__main__", "__file__": str(path), "__package__": None}
    exec(compile(adapt(path), str(path), "exec"), scope)


if __name__ == "__main__":
    main()
