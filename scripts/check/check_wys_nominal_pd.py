"""Measure X2 gains with only the PD randomization disabled."""
from check_wys_pd import measure, run


def check(cfg, agent, args):
    measure(cfg, args, baseline=True)


if __name__ == "__main__":
    run(check, training=True)
