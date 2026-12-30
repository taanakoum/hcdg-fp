"""Tasks, label contracts, sensors and source groups. What is not listed here is unsupported and is answered with a reason code.

A task is one endpoint on one family of data. Two endpoints that measure different things (the wear of two data sets, two damage
taxonomies) are different tasks with different heads, whatever their names.
"""

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import yaml

MODALITIES = ("force", "vibration", "sound", "current", "tool_photo", "chip_photo", "work_photo", "text")  # view embeddings; order is part of a checkpoint
KINDS = ("signal", "image", "text")
KIND = dict(force="signal", vibration="signal", sound="signal", current="signal", tool_photo="image", chip_photo="image", work_photo="image", text="text")
SLOTS = dict(signal=8, image=16, text=8)  # source tokens per event
CHANNELS = ("force_x", "force_y", "force_z", "vibration", "vibration_level", "sound", "sound_level", "current", "vibration_h", "vibration_v", "vibration_de",
            "vibration_fe", "synthetic_a", "synthetic_b")
CONTEXT = ("cutting_speed", "rotation", "feed_per_tooth", "feed_rate", "radial_depth", "axial_depth", "teeth", "load", "steel", "stainless", "cast_iron",
           "stroke_seconds")  # published, or measured from the recording itself (conditions.py); the last is the length of one recorded cut
SETTING = dict(matwi=("cutting_speed",), nasa=("axial_depth", "feed_rate", "steel"), xjtu=("load",))  # published condition that a split by setting holds out; MATWI's full
# table has another row for every set, so holding out one row would be the usual split by tool
UNITS = ("cutting_s", "sensor_megasamples", "operating_s")  # clocks; the first and the last count seconds
SECONDS = dict(cutting_s=1.0, cutting_min=60.0, cutting_ks=1000.0, operating_s=1.0)

# source groups of the eight masks, per data set (B-004)
SOURCES = dict(
    nonastreda=(("force",), ("tool_photo",), ("chip_photo", "work_photo")),
    matwi=(("force", "vibration"), ("sound",), ("tool_photo",)),
    nasa=(("current",), ("vibration",), ("sound",)),
    xjtu=(("vibration",),),
    cwru=(("vibration",),),
    synthetic=(("force",), ("vibration",), ("tool_photo",)))

QUERY_TYPES = ("status", "onset", "wear", "grade", "damage", "fault", "crossed", "life", "risk", "bin")
FAMILY = dict(status="detection", onset="detection", wear="condition", grade="condition", damage="fault", fault="fault", crossed="prognosis", life="prognosis", risk="prognosis")


@dataclass(frozen=True)
class Task:
    """One supervised endpoint."""
    name: str  # unique, `<type>.<endpoint>`
    dataset: str | None  # None: compatible with every data set listed in `datasets`
    head: str  # status, onset, student, ordinal, categorical, multilabel or survival
    kind: str  # outcome kind of the foundation
    definition: str
    classes: tuple = ()
    width: float | None = None  # survival bins, seconds
    horizons: tuple = ()  # reported risks, seconds
    datasets: tuple = ()
    evidence: str = ""  # where the label comes from
    primary: bool = False
    limits: tuple = ()  # um: published limits of a grade, or the wear at which a crossing is declared; only for checks against the wear forecast

    @property
    def type(self):
        return self.name.split(".")[0]

    @property
    def family(self):
        return FAMILY[self.type]

    @property
    def verified_free(self):
        """The endpoint admits only queries before the event. A first crossing seen by an inspection may already have happened at the query."""
        return self.kind == "retrospective_rul"

    def covers(self, dataset):
        return dataset == self.dataset or dataset in self.datasets


TASKS = (
    Task("wear.nonastreda", "nonastreda", "student", "raw_wear", "", evidence="published flank wear reading of the inspection after the query", primary=True),
    Task("grade.nonastreda", "nonastreda", "ordinal", "severity", "image_label", ("sharp", "used", "dulled"), evidence="published wear class of the inspection after the query: a binned reading (71 and 110 um), never a second outcome beside wear",
         limits=(71.0, 110.0)),
    Task("life.nonastreda", "nonastreda", "survival", "retrospective_rul", "power-110", width=60.0, horizons=(300.0, 600.0),
         evidence="declared retrospective crossing of 110 um, not an observed event", primary=True),
    Task("life.nonastreda-reading", "nonastreda", "survival", "latent_crossing", "first-reading-110", width=60.0, horizons=(300.0, 600.0),
         evidence="interval between the last reading below and the first at or above 110 um", limits=(110.0,)),
    Task("wear.matwi", "matwi", "student", "raw_wear", "", evidence="expert flank wear of the photo after the query, rounded", primary=True),
    Task("damage.matwi", "matwi", "multilabel", "event_type", "wear-type", ("flank_wear", "adhesion"), evidence="expert description of the photo after the query", primary=True),
    Task("wear.nasa", "nasa", "student", "raw_wear", "", evidence="published flank wear VB, missing for some runs"),
    Task("life.nasa", "nasa", "survival", "latent_crossing", "first-reading-300", width=60.0, horizons=(300.0, 600.0),
         evidence="interval between the last reading below and the first at or above 300 um", limits=(300.0,)),
    Task("fault.bearing", None, "multilabel", "event_type", "bearing-fault", ("inner_race", "outer_race", "ball", "cage"), datasets=("cwru", "xjtu"),
         evidence="seeded fault (CWRU) or inspection after run to failure (XJTU-SY)", primary=True),
    Task("life.xjtu", "xjtu", "survival", "retrospective_rul", "end-of-test", width=1800.0, horizons=(1800.0, 3600.0), evidence="observed end of the run to failure"),
    # synthetic worlds: every head has a fixture
    Task("status.synthetic", "synthetic", "status", "event_type", "status", evidence="simulated"),
    Task("onset.synthetic", "synthetic", "onset", "independent_onset", "onset", evidence="simulated"),
    Task("wear.synthetic", "synthetic", "student", "raw_wear", "", evidence="simulated"),
    Task("grade.synthetic", "synthetic", "ordinal", "severity", "grade", ("low", "middle", "high"), evidence="simulated", limits=(35.0, 65.0)),
    Task("damage.synthetic", "synthetic", "categorical", "event_type", "mechanism", ("none", "edge", "surface"), evidence="simulated"),
    Task("fault.synthetic", "synthetic", "multilabel", "event_type", "faults", ("a", "b"), evidence="simulated"),
    Task("life.synthetic", "synthetic", "survival", "latent_crossing", "limit", width=60.0, horizons=(300.0, 600.0), evidence="simulated", limits=(100.0,)),
)

# cells that somebody could ask for and that no data here can answer
UNSUPPORTED = {
    ("nonastreda", "onset"): "no_independent_onset_annotation", ("nonastreda", "status"): "no_verified_healthy_state", ("nonastreda", "damage"): "no_mechanism_annotation",
    ("nonastreda", "fault"): "no_mechanism_annotation", ("nonastreda", "crossed"): "queries_are_verified_before_crossing",
    ("matwi", "onset"): "no_independent_onset_annotation", ("matwi", "status"): "no_verified_healthy_state", ("matwi", "grade"): "no_ordered_grade",
    ("matwi", "life"): "no_cutting_seconds_published", ("matwi", "fault"): "other_taxonomy",
    ("nasa", "onset"): "no_independent_onset_annotation", ("nasa", "status"): "no_verified_healthy_state", ("nasa", "grade"): "no_ordered_grade",
    ("nasa", "damage"): "no_mechanism_annotation", ("nasa", "fault"): "other_taxonomy",
    ("cwru", "status"): "one_healthy_bearing", ("cwru", "onset"): "seeded_faults_have_no_onset", ("cwru", "life"): "not_run_to_failure", ("cwru", "wear"): "no_wear_reading",
    ("cwru", "grade"): "fault_width_is_a_test_condition", ("cwru", "damage"): "other_taxonomy",
    ("xjtu", "status"): "early_recordings_not_verified_healthy", ("xjtu", "onset"): "no_independent_onset_annotation", ("xjtu", "wear"): "no_wear_reading",
    ("xjtu", "grade"): "no_ordered_grade", ("xjtu", "damage"): "other_taxonomy",
}


def task(name):
    for t in TASKS:
        if t.name == name:
            return t
    raise KeyError(f"unknown task {name}")


def tasks_of(dataset, wanted=None):
    return tuple(t for t in TASKS if t.covers(dataset) and (wanted is None or t.name in wanted))


def reason(dataset, type_):
    """Why a type of task has no answer on this data set."""
    return UNSUPPORTED.get((dataset, type_), "no_label_on_this_data_set")


def unsupported(dataset, have):
    """{type of task: why this data set cannot answer it}, for every type that is not in `have`. A risk and a bin are parts of a lifetime, not questions of their own."""
    return {t: reason(dataset, t) for t in QUERY_TYPES if t not in have and t not in ("risk", "bin")}


def source_of(dataset, modality):
    """Index of the source group of a modality, or None. Text belongs to the group of its recording, not to one of its own."""
    for i, g in enumerate(SOURCES[dataset]):
        if modality in g:
            return i
    return None


# encoders

@dataclass(frozen=True)
class EncoderSpec:
    """A row of encoder_registry.yaml. `dim` and `tokens` are checked against the loaded model and a real batch."""
    name: str
    kind: str
    source: str  # repository, or `trained here`
    revision: str
    licence: str
    dim: int
    tokens: int | None
    frozen: bool
    files: dict = field(default_factory=dict)
    notes: str = ""

    @property
    def digest(self):
        return hashlib.sha256(f"{self.name}|{self.revision}|{self.dim}|{self.tokens}|{sorted(self.files.items())}".encode()).hexdigest()


def encoder_registry(path):
    rows = yaml.safe_load(Path(path).read_text(encoding="utf-8"))["encoders"]
    out = {k: EncoderSpec(name=k, **v) for k, v in rows.items()}
    for s in out.values():
        if s.kind not in KINDS:
            raise ValueError(f"encoder {s.name} has unknown kind {s.kind!r}")
    return out
