# Data dictionary: Nonastreda

What the identifiers, clock and labels mean, and how sure we are. Numbers come from `docs/hcdg/audits/`
(`scripts/audit_wear_lags.py`, `scripts/audit_units.py`) unless another source is named.

![Wear readings by tool and B](audits/wear_by_unit.png)

## Identifiers: T#R#B#

| Part | Meaning | Status |
|---|---|---|
| T1-T10 | Physical tool. The independent unit for splits and statistics | Publisher: test data come from "the 10th tool" |
| R1-R15 | Run. Each recorded run has all four B's | Column name `run_id` in the Hugging Face copy; not defined |
| B1-B4 | A persistent physical location on the tool, most likely one of four cutting edges | **Inferred from data**; no source found |

### Why B is a location on the tool

| Reading from handbook I.1 | Test | Result |
|---|---|---|
| Same surface returns at the same B | Is a tool photo more like the same B one run later than other B's? | Yes in 10/10 tools (permutation p = 0.0005) |
| It is only the camera position | Same contrast between different tools | No effect (p = 0.39), so the match is tool-specific |
| It is something about the cut, not the tool | Same contrast for chip and workpiece photos | No effect (p = 0.28 and 0.91) |
| Four views after one cut | Are force recordings distinct? | 123 of 128 runs have three distinct recordings, median 97 s. Not one cut |
| One wear value, with random reading noise | Do offsets between B's persist? | Yes: odd/even-run correlation 0.89 on average (p = 0.0005) |
| One fleet-wide offset per B | Are offsets shared across tools? | Weakly: fleet means are -6 to +7 µm, but tools differ by 5 to 12 µm (SD) |

Predicting a held-out run of the same tool, the average wear error is 14.1 µm with no B term, 12.7 µm with a B
offset (lower in 10/10 tools), and 12.8 µm when each B also has its own slope. This favours offsets over separate
rates. It is descriptive: it uses each tool's full life.

**Still open**
- Edge, or four positions along one edge. Both fit these tests.
- Whether every location cuts in every pass. Wear from B1 to B4 within a run is 1.16 times one run's growth
  (95% interval 0.68-1.59). Shared cutting predicts about 0.75 and separate cutting about 0, but persistent
  offsets blur this test. B order is fixed, so the choice moves a location's exposure by at most three passes.

**Consequence:** observations carry a `unit_id` (B here). The model offers `single`, `unit_offset` and `unit_rate`,
chosen on inner data. Claims stay limited to forecasting the registered label. The four B histories of a tool are
never counted as separate tools.

## Clock

| Item | Definition |
|---|---|
| Unit | Cutting seconds in files; thousand seconds inside the model |
| Pass duration | Length of the active part of the force recording at 1 kHz (rule in `manifest.json`) |
| `tau_s` | Sum of pass durations up to and including this pass |
| Missing runs | Four passes per run are added, each lasting the median of earlier passes |
| Capture times | None exist. Order comes from R and B |

**Limits**
- **T1 has no run 1.** Its clock starts at zero in run 2, so any earlier cutting is not counted.
- **T4 has no runs 6-9.** 16 of its 37 passes up to the last reading before the endpoint are estimated, not
  recorded.
- **T2 has no run 10**, and its 110 µm endpoint (3,813 s) falls inside that gap.
- A pass that shares its recording with a later pass takes its duration from that recording.

## Force recordings

- 512 passes, 378 distinct recordings. No recording is shared between runs.
- B3 and B4 share one recording in 127 of 128 runs. In 4 of these runs B1 and B2 also share one. In the
  remaining run all four share one.
- WP01 releases a shared recording only at the latest pass that uses it, so 134 passes have no force.
- The publisher gives no reason for the sharing. The force unit (newtons) is WP06's statement, not the publisher's.

## Release order

For each pass: the pass ends and its force becomes available; the forecast is made; then the inspection releases that
pass's photos. A forecast therefore uses photos of earlier passes only. The order is WP01's assumption (`ordinal_after_pass`),
because no capture times exist.

## Wear readings and endpoints

- One flank-wear reading per pass in micrometres, taken from `labels_reg.csv` unchanged. The publisher does not say
  who graded it, how, or whether earlier grades were visible. No pass was graded twice.
- The registered endpoint is where one power curve through all four B's reaches 110 µm. It is a tool-average limit,
  not the first location to reach 110 µm.
- Single readings can pass 110 µm much earlier: at 1,538 s against an endpoint of 2,339 s for T5, and 1,916 s against
  2,831 s for T3.
- Power and isotonic endpoints differ by 18 to 351 s. Results are reported on both.
- After 110 µm, wear accelerates sharply in T4, T5 and T8 (up to 347 µm).

## Not available

Cutting speed, feed, depth, material, capture times, independent operator notes and repeated grades. See
`missing_inputs` in `manifest.json`.
