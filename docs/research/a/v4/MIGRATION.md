# From V3.1 to V4

What was kept, what is new, and what may not be mixed. Specification: V4, part I.

## In one table

| | V3.1 (control) | V4 |
|---|---|---|
| Package | `wp12_research` | `wp12_research/v4` |
| Settings | `configs/research/a/full.yaml` | `configs/research/a/v4/full.yaml` |
| Command | `py -m wp12_research.run --config <settings>`; the `schema` field of the settings chooses the version | the same |
| Arms | `candidates.yaml` | `v4/arms.yaml` (43 arms) |
| Physical process | Gamma wear with a neural rate, fitted on its own | the same three laws of wear (A4.1 to A4.3), whose rate, drift, noise, regimes and memory are neural and learned together |
| State of a tool | wear, rate deviation, lasting effects | 193 numbers: wear, 64 of the tool's present state, 32 of memory, 16 individual, 16 regime, 64 context |
| Readings | Student-t with a shared error | five-component mixture given state and history; Student-t and splines are arms |
| Starting point of the filter | declared prior | learned flow with exact correction, 10% prior |
| Event target in training | passage imputed by the fitted process | bracket given by the wear readings alone; the imputed one is an arm |
| Checkpoints | `state-a/checkpoints/<stage>` | the same store; names start with `v4-` |

## What V4 takes from V3.1

| Taken | How | Check |
|---|---|---|
| frozen encoder outputs | the same feature store, named by digest | the digest is part of every row |
| fitted readers and their out-of-fold readings | upstream rows (`physics`, `reader`), fitted again without the tools that choose the epochs | `test_tools_that_choose_the_epochs_leave_no_trace_in_what_is_watched` |
| scales and references of the training tools | `FitRegistry` with units and scope; labels never reach it | `test_the_factory_refuses_what_is_incomplete_or_foreign` |
| the evidence graph | the same class with new weights | `test_the_graph_controls_read_the_same_readings_in_another_way` |

No V4 arm starts from V3.1 weights. `warm_start` exists for that case: it copies only tensors that are named in a list, reports all others and refuses weights that have seen a
tool outside the training scope.

## What changed in the shared V3.1 files

The V3.1 model is unchanged where V4 does not need more. Every change is behind a setting that is off, or concerns files and jobs only.

| File | Change | Effect on V3.1 |
|---|---|---|
| `memory.py`, `graph.py` | bridge memory (V3.2), 16 metadata numbers for V4 | none without the setting; a test compares to the last bit |
| `survival.py` | an exact passage time is a step of the life curve | a correction; forecasts made before it are not used |
| `train.py`, `claims.py`, `sources.py` | stages are stored under the digest of the code that made them; training can go on after a time limit | old checkpoints are not found any more, on purpose |
| `run.py`, `pool.py` | rows for the two first stages; a pool of workers; V4 behind the same command | same numbers |
| `prepare.py`, `joint.py` | the feature folder can be a local disk (`P14_CACHE`) | none |

## What is refused

A checkpoint of another version, arm, stage, unit or scope; a checkpoint with a missing or an extra tensor; a row made from other settings or another commit; forecasts of
different code in one comparison. Nothing is repaired in silence.
