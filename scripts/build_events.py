"""Build data/events/{events,parents}.parquet for Nonastreda. Reads no labels.

    .venv/Scripts/python.exe -B -m scripts.build_events

Each pass end releases that pass's force recording and its log clauses; the inspection that follows releases the
tool, chip and workpiece photos. This is WP01's assumed order; no capture times exist. Clause text is generated in
step 7; here each clause gets a digest of its generator version and the digests of everything it was made from.
"""

import hashlib
import json
from collections import defaultdict

from wp10_hcdg import contracts
from wp10_hcdg.adapters import source

OUT = source.ROOT / "data/events"
DATASET = "nonastreda"
PHOTOS = {"tool": "jpg", "chip": "jpg", "work": "png"}
REFERENCE_PASSES = 4  # wp09.maintenance_log.Q: logs compare against the tool's first four operations
LOG_VERSION = "maintenance-log-v1/numbers"


def load():
    """(input events, clock slots by pass, force index by pass, photo checksums), all checksum-verified."""
    inputs = source.read_verified(*source.overlay_spec("inputs.json"))["content"]
    slots = {s["slot"]: s for s in source.release_file("non-gap-v1/source-audit.json")}
    index = {r["rid"]: r for r in source.release_file("native-source-index.json")}
    recorded = json.loads((source.ROOT / "manifest.json").read_text(encoding="utf-8"))["raw_data"]
    files = source.read_verified(source.raw_root() / "MANIFEST.json", recorded["local_manifest_sha256"])["files"]
    return inputs, slots, index, {k: v["sha256"] for k, v in files.items() if k.split("/")[0] in PHOTOS}


def build(inputs, slots, index, photo_sha):
    tools = defaultdict(list)
    for r in inputs:
        tools[r["tool"]].append(r)
    events, parents = [], []
    for tool in sorted(tools, key=source.tool_order):
        e, p = build_tool(tools[tool], slots, index, photo_sha)
        events += e
        parents += p
    return events, parents


def build_tool(inputs, slots, index, photo_sha):
    events, parents, passes, released = [], [], [], []
    for order, r in enumerate(inputs):
        tool, run, block = source.parse_pass(r["event_id"])
        rid = r["event_id"].split("/")[0]

        def add(name, kind, modality, **fields):
            row = dict.fromkeys(contracts.EVENTS.names) | dict(
                event_id=f"{DATASET}/{rid}/{name}", dataset=DATASET, tool_id=f"{DATASET}/{tool}", run_id=run,
                pass_id=rid, unit_id=f"B{block}", covered_pass_ids=[rid], kind=kind, modality=modality,
                exposure_unit="cutting_s", release_order=order, release_event_id=r["event_id"],
                availability_basis=r["availability_basis"], context_status="unknown", acquisition_quality="usable",
                version="wp01/" + r["clock_version"]) | fields
            row["root_ids"] = [row["event_id"]]
            events.append(row)
            return row

        def derive(name, modality, content, reference=(), condition=()):
            """A log clause, dated at the evidence it describes."""
            links = [(q, "content") for q in content] + [(q, "reference") for q in reference] \
                + [(q, "condition") for q in condition]
            recipe = [LOG_VERSION, name] + [f"{role} {q['event_id']} {q['payload_digest'] or q['origin_end']}"
                                            for q, role in links]
            row = add(name, "derived", modality, unit_id=content[0]["unit_id"], version=LOG_VERSION,
                      covered_pass_ids=content[0]["covered_pass_ids"], payload_unit="text",
                      origin_start=content[0]["origin_start"], origin_end=content[0]["origin_end"],
                      payload_digest=hashlib.sha256("\n".join(recipe).encode()).hexdigest())
            row["root_ids"] = sorted({q["event_id"] for q, role in links if role != "condition"})
            parents.extend(dict(child_id=row["event_id"], parent_id=q["event_id"], role=role) for q, role in links)

        if r["kind"] == "pass_end":
            duration = slots[rid]["duration_s"]
            end = add("end", "pass_end", "clock", origin_start=r["tau_s"] - duration, origin_end=r["tau_s"],
                      imputed_gap=max(0.0, round(r["dt_s"] - duration, 6)),
                      clock_quality="recorded" if r["source_hash"] else "copied")
            passes.append(end)
            if r["source_hash"] is None:
                continue  # no recording is available at this pass, so WP09 writes no log either
            f = index[rid]
            shared = [q for q in passes if index[q["pass_id"]]["hash"] == r["source_hash"]]
            force = add("force", "acquisition", "force", origin_start=shared[0]["origin_start"],
                        origin_end=r["tau_s"], covered_pass_ids=[q["pass_id"] for q in shared],
                        unit_id=end["unit_id"] if len(shared) == 1 else None,
                        payload_ref=f"forces_xyz_raw.mat#{rid}[{f['start_sample']}:{f['stop_sample']}]",
                        payload_digest=r["source_hash"], payload_unit="N at 1000 Hz")
            derive("log_force", "text_force", [force])
            derive("log_clock", "text_clock", [end], condition=[force])
            if released:
                for part in ("chip", "work"):
                    derive(f"log_{part}", f"text_{part}", [released[-1][1][part]],
                           reference=[photos[part] for op, photos in released if op <= REFERENCE_PASSES],
                           condition=[force])
        else:
            photos = {}
            for part, ext in PHOTOS.items():
                ref = f"{part}/{rid}.{ext}"
                photos[part] = add(f"{part}_photo", "acquisition", f"{part}_photo", origin_start=r["tau_s"],
                                   origin_end=r["tau_s"], payload_ref=ref, payload_digest=photo_sha[ref],
                                   payload_unit="image")
            released.append((r["operation"], photos))
    return events, parents


def main():
    events, parents = build(*load())
    contracts.check(events, parents)
    OUT.mkdir(parents=True, exist_ok=True)
    contracts.write(OUT / "events.parquet", events, contracts.EVENTS)
    contracts.write(OUT / "parents.parquet", parents, contracts.PARENTS)
    counts = defaultdict(int)
    for r in events:
        counts[r["modality"]] += 1
    print(f"{len(events)} events, {len(parents)} parent links;", dict(counts))


if __name__ == "__main__":
    main()
