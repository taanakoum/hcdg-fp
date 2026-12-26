# Model card: V3.1 progression model (`full`)

**State on 26 December 2026:** implemented and tested on synthetic fixtures; fitted on one real split. No real forecast has been scored.
Results will be in [RESULTS.md](RESULTS.md), the settings are in [full.yaml](../../../configs/research/a/full.yaml).

## What it does

After every pass of a milling tool it states how worn the tool is, how fast it wears, and the distribution of the cutting time left before the
wear limit of 110 um. It reads the force recording, three kinds of photos and generated sentences. It needs no wear measurement; one can be
given.

| Part | What it is | Trained on |
|---|---|---|
| Encoders | Mantis-8M (force), DINOv2-small (photos), Qwen3-Embedding-0.6B (sentences) | frozen; in one comparison the last two blocks are trained |
| Reader | small attention network; turns each recording into a wear reading and three readings of the change to come, relative to what is usual at that wear | training tools; readings of a training tool always come from a copy that never saw it |
| Wear process | wear only grows; a tool has a lasting rate of its own and a passing deviation that depends on its wear | raw wear readings of the training tools |
| Observation law | how the readings of one recording scatter around the state, given the earlier readings of the tool (graph) and a lasting error of each source, which is integrated out | training tools |
| Filter | 256 particles in each of 30 cells of the lasting rate, eight candidate steps per particle; restarts from checkpoints when a late reading arrives | nothing |
| Bridge | three numbers from the first passage of the latent wear to the registered smoothed endpoint | training tools |

One forecast as JSON: [inference.schema.json](inference.schema.json).

## Data

Nonastreda: ten milling tools, 512 passes. Cutting conditions and material are not recorded in the release. Eight tools train, one stays sealed and one is forecast.
MATWI and NASA milling enter only the transfer study, without sensors. Synthetic tools are labelled as such everywhere.

## Use it for

Research on whether a tool's history says more about its future than its present wear. Results on the ten tools are exploratory: they have been
scored several times.

## Do not use it for

- **Alarms or replacement decisions.** No alarm rule has been validated and no new tools have been seen.
- **Other machines, materials or tools.** Nothing supports that yet.
- **The onset of wear.** There is no independent annotation; the output is null with a reason.
- **Causes.** Force and photos are symptoms of wear. The graph is a memory, not a causal model.

## Known limits

1. The registered endpoint is the crossing of a curve smoothed through all readings of a tool, not an observed failure.
2. The sentences are generated from force and photos. They are not an independent source and count only when their recording is missing.
3. The error of a wear reading is estimated together with the process, because no state was read twice.
4. Process, graph and law have seen the wear of the training tools; only the readings behind the bridge are out of tool.
5. The wear estimate can be too sure of itself. On training tools left out of the law, its 90% intervals covered 83% of the readings below the limit, and 52%
   on the worst tool. Sensors that err together on one tool are treated as if they erred separately ([protocol](PROTOCOL.md), 15).
6. Uncertainty of the fitted parameters is not integrated. Three seeds show a part of it.
7. The meaning of the four blocks B1 to B4 is an inference.
8. Licences of Mantis and DINOv2 are not stored with the weights and must be confirmed before anything is redistributed
   ([registry](../../../configs/research/a/encoder_registry.yaml)).
