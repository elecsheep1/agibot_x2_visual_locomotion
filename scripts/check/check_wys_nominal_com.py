"""Measure reference torso and whole-body centers before torso randomization."""
from check_wys_com import measure, run


def check(cfg, agent, args):
    measure(cfg, args, baseline=True)


if __name__ == "__main__":
    run(check, training=True)
