"""Read the nominal X2 joint friction properties from PhysX."""
from check_wys_friction import measure, run


def check(cfg, agent, args):
    measure(cfg, args, baseline=True)


if __name__ == "__main__":
    run(check, training=True)
