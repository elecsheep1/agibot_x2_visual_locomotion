"""Strict 6.8.2 CPU checks for the X2 FPM schedule, without simulation or model training."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS

from check_wys_supervisor_lifecycle import FPM, load_source


def check(module, directory):
    def create(n, **kwargs):
        env = NS(cfg=NS(log_dir=directory), device="cpu", num_envs=n)
        return env, module.FootPredictionSupervisor(env, **kwargs)

    def reject(n, **kwargs):
        try:
            create(n, **kwargs)
        except ValueError as exc:
            assert str(exc).strip(), "Expected a diagnostic message"
            return
        raise AssertionError(f"Invalid schedule accepted: {n=}, {kwargs=}")

    def exercise(n, expected, **kwargs):
        env, sup = create(n, **kwargs)
        b, r, k = sup.bootstrap_steps, sup.refit_steps, sup.record_steps
        assert (b, r, k) == expected, (b, r, k)
        frames, windows = [], []

        def refit():
            windows.append((frames.copy(), sup.step_count))
            frames.clear()
            sup.buffers = None
            sup.model_ready = True

        # Run the real pre_step, substituting frame numbers for the large tensors.
        sup._record = lambda env: frames.append(sup.step_count)
        sup._refit = refit
        for count in range(1, b + r + k + 1):
            env._sim_step_counter = 4 * (count - 1)
            sup.pre_step(env)
            sup.pre_step(env)
            assert sup.step_count == count
            assert sup.use_bootstrap_footholds() == (count < b + k)
        assert windows == [(list(range(b + 1, b + k)), b + k),
                           (list(range(b + r, b + r + k)), b + r + k)]
        assert not frames and sup.buffers is None
        print(f"N={n}, K={k}: frames {k-1}/{k}, fit counts {b+k}/{b+r+k}")

    for n in (4, 32, 41):
        reject(n)
    for n, k in [(42, 11905), (64, 7813), (128, 3907), (4096, 123), (8192, 62)]:
        exercise(n, (12000, 12000, k))
    for n in (4, 32):
        exercise(n, (2, 8, 4), num_steps_per_iter=2, bootstrap_iters=1, refit_iters=4, num_samples=4*n)
    # Very short windows, exact upper bound, and the last valid window.
    for samples in (0, 4, 8, 32, 33):
        reject(4, num_samples=samples, num_steps_per_iter=1, refit_iters=8)
    exercise(4, (0, 8, 3), num_samples=9, num_steps_per_iter=1, bootstrap_iters=0, refit_iters=8)
    exercise(4, (1, 8, 7), num_samples=28, num_steps_per_iter=1, bootstrap_iters=1, refit_iters=8)
    reject(4, num_steps_per_iter=0)
    reject(4, refit_iters=0)
    reject(4, bootstrap_iters=-1)
    reject(1, num_samples=4)  # two pairs -> one training sample -> undefined sample std
    reject(4, num_samples=12, train_kwargs={"train_fraction": .25})
    reject(4, train_kwargs={"train_fraction": 1.0})
    exercise(1, (0, 8, 5), num_samples=5, num_steps_per_iter=1, bootstrap_iters=0, refit_iters=8)
    env, frozen = create(1, train=False)
    env._sim_step_counter = 4
    frozen.pre_step(env)
    assert frozen.step_count == 0 and frozen.buffers is None
    print("WYS schedule OK: bounds, train/val sizes, duplicate calls, two cycles, inference")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--supervisor", type=Path, default=FPM / "supervisor.py")
    args = parser.parse_args()
    if not args.supervisor.is_file():
        parser.error(f"Missing file: {args.supervisor}")
    with TemporaryDirectory() as directory:
        check(load_source(args.supervisor), directory)
