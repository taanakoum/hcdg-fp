"""Small networks that stand on a finished one: which there are, how they are fitted, and what forecasts with them"""

from .. import common
from .. import train as plain
from . import comparators, imputation

NAMES = ("subset-loss", "impute-diffusion", "impute-matching", "life-matching")


def fit(name, net, study, table, job):
    """(network, log), or (None, None) if the job goes on later"""
    schedule, more = job.config.schedule("top"), dict(folder=job.step_folder(), device=job.device, stop_after=job.stop_after)
    if name == "subset-loss":
        return comparators.fit_subset(net, study, table, schedule, job.row.seed, job.config.replays, **more)
    if name.startswith("impute-"):
        return imputation.fit_imputer(net, study, name.split("-")[1], schedule, job.row.seed, **more)
    if name == "life-matching":
        return imputation.fit_life(net, study, schedule, job.row.seed, **more)
    raise ValueError(f"unknown network {name!r}")


MADE = {"subset-loss": (comparators.SubsetLoss, comparators.Chosen), "impute-diffusion": (imputation.Imputer, imputation.Filled),
        "impute-matching": (imputation.Imputer, imputation.Filled), "life-matching": (imputation.LifeMatching, imputation.LifeMatched)}


def load(name, job, net, study):
    """(object that forecasts, digest). The small network has to stand on this very network."""
    blobs, about, digest = common.artifacts.load_checkpoint(job.folder / "checkpoint", dict(scope=job.scope.digest))
    under = job.load()[3]
    if about["under"] != under:
        raise common.contracts.ContractError([f"{name} was fitted on network {about['under'][:12]}, not on {under[:12]}"])
    made = MADE[name][0](**about["options"])
    made.load_state_dict(plain.undump(blobs["weights.pt"]))
    return MADE[name][1](net, made.to(job.device)), common.contracts.digest([digest, under])


assert set(MADE) == set(NAMES)
