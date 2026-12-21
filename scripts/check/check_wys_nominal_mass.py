"""Measure nominal PhysX masses with startup mass scaling disabled."""
from check_wys_mass import measure, run


def check(cfg, agent, args):
    measure(cfg, args, baseline=True)


if __name__ == "__main__":
    run(check, training=True)
