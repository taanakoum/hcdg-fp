# Model cards of track B

**State on 26 December 2026: no model of this track is released.** Checkpoints exist from tiny synthetic worlds and from a short pilot. They prove that the code runs and must not be used on a machine. Each card says what a
trained model would be good for once the registered campaign has run.

Sizes are for the registered network: width 256, eight heads, six layers, heads for all real tasks, native tokens of the pretrained encoders not counted.

## 1. Shared backbone

| | |
|---|---|
| Purpose | One representation of the history of a tool or bearing, used unchanged for detection, diagnosis and remaining life |
| Input | Recordings that had arrived at the time of the question: 16 windows of 512 samples at 1 kHz per signal, photos of 224 x 224, sentences whose own recording was lost. Published or measured working conditions, three clocks, quality numbers. Never the name of the asset, the pass number or the length of its life |
| Output | 32 source tokens and four mixed tokens per recording, width 256 |
| Size | 8.5 million parameters; plus 6.4 million if the signals use our own patches instead of Mantis |
| Training | Hidden parts, next recording, matching recordings of one pass. No label |
| Pretrained parts | Mantis-8M (MIT), DINOv2-small (Apache-2.0), Qwen3-Embedding-0.6B (Apache-2.0), frozen, revisions and digests in `encoder_registry.yaml` |

## 2. Plain task model (control)

Learned questions, two decoder layers and one small head per task on the frozen backbone: 10.8 million parameters with the backbone. It uses every source without any opinion about its value.

## 3. V3: gain network and pair network (registered control)

The plain model plus 0.25 million parameters. The gain network foretells how much a source will lower the loss of a task; the router raises or lowers the weight of that source by at most `beta`. The pair network adds what
two sources do together. Its predicted gains can depend on the order in which sources are added; `interactions.csv` reports how much.

## 4. Evidence field (candidate)

The plain model plus 0.42 million parameters. One function gives the value of any set of sources, for a task, a horizon and an age. Gains and interactions follow from it, so they cannot contradict each other. It also foretells how
far a source will move the forecast, and how much its usefulness varies between teachers. A small local correction can be fitted on a few target assets.

## For all four

**Answers.** Wear and remaining life with an interval, probabilities of known damage patterns and faults, risks at 300 and 600 s, the change of each when a source is taken away. A task without labels on a data set gets a reason instead of a
number. Without any recording there is only a forecast from the clock, and faults are not named.

**Data.** Nonastreda (10 tools), MATWI (17 sets), NASA milling (15 tools), CWRU (10 bearings), XJTU-SY (15 bearings). All are development data. The ten Nonastreda tools were inspected many times before.

**Do not use it for:**

- stopping a machine or releasing a part;
- the cause of a fault. A record says what this model does without a recording, not why a tool fails;
- onset of a fault: no data set here has an independent annotation;
- other machines, sensors or materials without the transfer protocol and a few labelled assets;
- the Nonastreda grade as a second opinion beside the wear: it repeats the wear reading.

**Known weaknesses.** Few physical assets, so every interval over assets is wide. Remaining life on Nonastreda means the crossing of 110 um, read afterwards, not an observed failure. Pretrained image and signal encoders were made for
other pictures and signals. A mean gain says nothing certain about one recording.

**Evidence records.** The JSON schema is written by `--stage explain` (`schema.json`). Regions are compared with random deletions of the same size; most regions may turn out to be uncertain, and are then shown as such.
