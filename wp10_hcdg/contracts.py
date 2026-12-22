"""Typed records for the evidence a forecast may use, and the checks every table must pass.

`events` has one row per pass end, sensor acquisition or derived text clause. `parents` says what each derived row
was made from. Exposure is cumulative cutting time at the tool; availability is a separate order (`release_order`)
or, where a dataset has one, a wall clock. Outcomes are never part of these tables: the schema has no place for them.
"""

import math
from collections import defaultdict
from graphlib import CycleError, TopologicalSorter

import pyarrow as pa
import pyarrow.parquet as pq

EXPOSURE_UNITS = {"cutting_s"}
TIME_UNITS = {"s"}
KINDS = {
    "pass_end": {"clock"},
    "acquisition": {"force", "vibration", "tool_photo", "chip_photo", "work_photo"},
    "derived": {"text_force", "text_clock", "text_chip", "text_work", "text_tool"},
}
# content: the row describes this parent. reference: used as a baseline for comparison.
# condition: the row was only written because this parent existed; no information flows from it.
ROLES = {"content", "reference", "condition"}
CLOCK_QUALITY = {"recorded", "copied"}
QUALITY = {"usable", "unusable"}


def schema(**fields):
    """Arrow schema from name=(type, may be null)."""
    return pa.schema([pa.field(k, t, nullable=null) for k, (t, null) in fields.items()])


_text, _real, _list = pa.string(), pa.float64(), pa.list_(pa.string())
EVENTS = schema(
    event_id=(_text, False), dataset=(_text, False), tool_id=(_text, False), run_id=(pa.int64(), False),
    pass_id=(_text, False),
    unit_id=(_text, True),                 # persistent location on the tool; null if unknown or ambiguous
    covered_pass_ids=(_list, False),       # passes the payload may belong to; more than one for a shared recording
    kind=(_text, False), modality=(_text, False),
    origin_start=(_real, False), origin_end=(_real, False), exposure_unit=(_text, False),
    imputed_gap=(_real, True),             # pass_end: exposure estimated for missing passes just before this one
    clock_quality=(_text, True),           # pass_end: own recording, or duration copied from a later release
    acquired_start=(_real, True), acquired_end=(_real, True), available_at=(_real, True), time_unit=(_text, True),
    release_order=(pa.int64(), False), release_event_id=(_text, False), availability_basis=(_text, False),
    context_status=(_text, False), acquisition_quality=(_text, False), root_ids=(_list, False),
    payload_ref=(_text, True), payload_digest=(_text, True), payload_unit=(_text, True), version=(_text, False))
PARENTS = schema(child_id=(_text, False), parent_id=(_text, False), role=(_text, False))


class ContractError(ValueError):
    def __init__(self, problems):
        self.problems = problems
        more = f"\n... and {len(problems) - 20} more" if len(problems) > 20 else ""
        super().__init__("\n".join(problems[:20]) + more)


def table(rows, columns):
    """Arrow table with exactly the given columns; anything extra or missing is refused."""
    names = set(columns.names)
    for r in rows:
        if set(r) != names:
            raise ContractError([f"columns differ from the contract: extra {sorted(set(r) - names)}, "
                                 f"missing {sorted(names - set(r))}"])
        empty = [f.name for f in columns if not f.nullable and r[f.name] is None]
        if empty:
            raise ContractError([f"missing value in {empty} of {r}"])
    return pa.Table.from_pylist(rows, schema=columns)


def write(path, rows, columns):
    pq.write_table(table(rows, columns), path)


def read(path, columns):
    t = pq.read_table(path)
    if t.schema.names != columns.names or t.schema.types != columns.types:
        raise ContractError([f"{path} does not have the contract's columns"])
    return t.to_pylist()


def root_closure(event_ids, parents):
    """{event: sorted root events it depends on}, following content and reference links. Raises on a cycle."""
    up = {e: set() for e in event_ids}
    for p in parents:
        if p["role"] != "condition":
            up[p["child_id"]].add(p["parent_id"])
    roots = {}
    for e in TopologicalSorter(up).static_order():
        roots[e] = {e} if not up.get(e) else set().union(*(roots[q] for q in up[e]))
    return {e: sorted(r) for e, r in roots.items()}


def _repeated(values):
    seen, twice = set(), set()
    for v in values:
        (twice if v in seen else seen).add(v)
    return sorted(twice, key=str)


def problems(events, parents):
    """Every violated rule, as readable sentences. Empty when the tables are sound."""
    out = [f"duplicate event ID {e}" for e in _repeated(r["event_id"] for r in events)]
    out += [f"duplicate parent link {p}" for p in
            _repeated((p["child_id"], p["parent_id"], p["role"]) for p in parents)]
    if out:
        return out  # later checks look events up by ID
    by_id = {r["event_id"]: r for r in events}
    out += _row_problems(events)
    out += [f"payload stored as two acquisitions: {d}" for d in
            _repeated(r["payload_digest"] for r in events if r["kind"] == "acquisition")]
    out += _clock_problems(events)
    return out + _parent_problems(by_id, parents)


def _row_problems(events):
    out = []
    for r in events:
        e = r["event_id"]
        for field, allowed in (("exposure_unit", EXPOSURE_UNITS), ("kind", set(KINDS)),
                               ("acquisition_quality", QUALITY)):
            if r[field] not in allowed:
                out.append(f"{e}: unknown {field} {r[field]!r}")
        if r["modality"] not in KINDS.get(r["kind"], set()):
            out.append(f"{e}: modality {r['modality']!r} does not fit kind {r['kind']!r}")
        if not (math.isfinite(r["origin_start"]) and math.isfinite(r["origin_end"])
                and 0 <= r["origin_start"] <= r["origin_end"]):
            out.append(f"{e}: impossible origin {r['origin_start']} to {r['origin_end']}")
        times = [r[k] for k in ("acquired_start", "acquired_end", "available_at")]
        if any(t is not None for t in times) or r["time_unit"] is not None:
            if r["time_unit"] not in TIME_UNITS:
                out.append(f"{e}: unknown time_unit {r['time_unit']!r}")
            if None in times or not all(map(math.isfinite, times)) or times != sorted(times):
                out.append(f"{e}: impossible times: acquired {times[0]} to {times[1]}, available {times[2]}")
        if r["kind"] == "pass_end":
            if r["clock_quality"] not in CLOCK_QUALITY:
                out.append(f"{e}: unknown clock_quality {r['clock_quality']!r}")
            if r["imputed_gap"] is None or not 0 <= r["imputed_gap"] < math.inf:
                out.append(f"{e}: impossible imputed_gap {r['imputed_gap']}")
        elif not r["payload_digest"]:
            out.append(f"{e}: no payload digest")
        if not r["covered_pass_ids"] or r["pass_id"] not in r["covered_pass_ids"] and r["kind"] != "derived":
            out.append(f"{e}: covered passes do not include {r['pass_id']}")
    return out


def _clock_problems(events):
    out, tools = [], defaultdict(list)
    for r in events:
        tools[r["dataset"], r["tool_id"]].append(r)
    for rows in tools.values():
        rows.sort(key=lambda r: (r["release_order"], r["kind"] != "pass_end"))
        now, last, wall = 0.0, None, -math.inf
        for r in rows:
            e = r["event_id"]
            if r["kind"] == "pass_end":
                if r["release_order"] == last:
                    out.append(f"{e}: two passes end at release {last}")
                if not r["origin_end"] > r["origin_start"]:
                    out.append(f"{e}: a pass must have a positive duration")
                if r["origin_start"] - (r["imputed_gap"] or 0) < now - 1e-6:
                    out.append(f"{e}: starts at {r['origin_start']}, before the previous pass ended at {now}")
                now, last = r["origin_end"], r["release_order"]
            elif r["origin_end"] > now + 1e-6:
                out.append(f"{e}: describes exposure {r['origin_end']} but is released at exposure {now}")
            if r["available_at"] is not None:
                if r["available_at"] < wall:
                    out.append(f"{e}: release order contradicts the wall clock")
                wall = max(wall, r["available_at"])
    return out


def _parent_problems(by_id, parents):
    out, content = [], defaultdict(list)
    for p in parents:
        c, q = by_id.get(p["child_id"]), by_id.get(p["parent_id"])
        link = f"{p['child_id']} <- {p['parent_id']}"
        if p["role"] not in ROLES:
            out.append(f"{link}: unknown role {p['role']!r}")
        if c is None or q is None:
            out.append(f"{link}: orphan link, {'child' if c is None else 'parent'} does not exist")
            continue
        if (c["dataset"], c["tool_id"]) != (q["dataset"], q["tool_id"]):
            out.append(f"{link}: parent belongs to another tool")
        if c["kind"] != "derived":
            out.append(f"{link}: only derived rows have parents")
        if None in (q["acquired_end"], c["available_at"]):
            if q["release_order"] > c["release_order"]:
                out.append(f"{link}: parent is released after the child")
        elif q["acquired_end"] > c["available_at"]:
            # with a wall clock, a report may arrive before the photo it was made from, but not before that was taken
            out.append(f"{link}: parent is acquired after the child is available")
        if p["role"] == "content":
            content[p["child_id"]].append(q)
    if out:
        return out
    try:
        roots = root_closure(by_id, parents)
    except CycleError as err:
        return [f"cycle: {' <- '.join(err.args[1])}"]
    for e, r in by_id.items():
        if r["root_ids"] != roots[e]:
            out.append(f"{e}: root_ids {r['root_ids']} should be {roots[e]}")
        if r["kind"] == "derived":
            if not content[e]:
                out.append(f"{e}: derived row without a content parent")
            elif (r["origin_start"], r["origin_end"]) != (min(q["origin_start"] for q in content[e]),
                                                          max(q["origin_end"] for q in content[e])):
                out.append(f"{e}: not dated at the evidence it describes")
    return out


def check(events, parents):
    """Raise ContractError unless both tables follow every rule."""
    table(events, EVENTS), table(parents, PARENTS)
    found = problems(events, parents)
    if found:
        raise ContractError(found)
