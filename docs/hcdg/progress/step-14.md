# Step 14: causes learned where the settings vary, used where they do not

The owner's question: MATWI has operating conditions. Can causal discovery use them, and can what is learned there help Nonastreda, whose tools
were all used at one setting? Design and gate H4 were committed before any outcome was computed (D-109 to D-112). No outer forecast was touched.

**Answer:** partly.
- **Causes can be learned, but from NASA rather than MATWI.** NASA is a planned experiment. Deeper cuts and steel speed up wear there.
- **NASA's effects help on MATWI's tools** (13% to 14% less error in log life; the intervals still include no gain).
- **They cannot help Nonastreda through the settings**, because its settings never change, and **not through load** either: borrowing the effect
  of load made its forecasts worse.

## 1. Effect of the settings on the wear rate (H4a, H4b)

Change of log wear rate per doubling of depth and feed, and for steel against the other material.

| Setting | NASA (13 tools) | Exact p | MATWI (14 tools) |
|---|---|---:|---|
| Depth of cut | 0.81 [0.57, 1.05] | 0.005 | -0.25 [-1.70, 1.20] |
| Feed | 0.13 [-0.10, 0.37] | 0.28 | -1.11 [-3.33, 1.11] |
| Steel | 1.43 [1.18, 1.67] | 0.006 | -0.26 [-2.42, 1.91] |
| Speed | constant | - | -2.30 [-6.28, 1.68] |

- In NASA, twice the depth means 2.2 times the wear rate. The other material there is cast iron, in MATWI it is C45 steel, so "steel" is not
  the same contrast in both.
- **MATWI alone cannot answer the question.** Each tool has one setting, and stainless steel goes with low speed and low feed (correlations -0.65
  and -0.47). Its intervals include both zero and NASA's effects. By the rule of H4b nothing is replicated; it is not refuted either.

## 2. Effect of the settings on the cutting load

| Per doubling | NASA, spindle current | MATWI, force | Kienzle's law |
|---|---|---|---:|
| Depth | 0.48 [0.39, 0.57] | 0.75 [0.33, 1.17] | 0.69 |
| Feed | 0.28 [0.19, 0.37] | 0.18 [-0.46, 0.83] | 0.52 |

This part of the chain agrees across datasets and, for depth, with cutting mechanics. How load then acts on wear is another matter: see the next
section.

## 3. Borrowed effects in forecasts (H4c)

Life of a tool from the mean life of 2 or 4 reference tools, corrected by an effect learned **without** the target dataset.
Ratio below 1: the borrowed effect helps.

| Target | Borrowed effect | From | 2 tools | 4 tools | Passed |
|---|---|---|---|---|---|
| MATWI | settings | NASA | 0.86 [0.53, 1.21], 6 of 8 tools | 0.87 [0.49, 1.28], 5 of 8 | yes |
| NASA | settings | MATWI | 1.26 [1.08, 1.44] | 1.47 [1.15, 1.73] | no |
| Nonastreda | load, 0.96 | NASA, MATWI | 1.84 [1.13, 2.88], 2 of 10 | 1.43 [0.82, 2.35], 3 of 10 | no |
| NASA | load, 0.25 | Nonastreda, MATWI | 0.94 [0.91, 0.98], 9 of 11 | 0.97 [0.93, 1.04], 6 of 11 | no |
| MATWI | load, 0.75 | Nonastreda, NASA | 1.30 [1.17, 1.47], 0 of 7 | 1.27 [1.10, 1.49], 0 of 7 | no |

- **Why load fails in Nonastreda.** In NASA load differs because someone set a deeper cut. In Nonastreda, load at the start differs by a factor of
  up to six between tools at the same setting, for reasons nobody recorded (mounting, sensor drift, material). The effect inside Nonastreda is
  0.25 [-0.10, 0.60], far below NASA's 1.29 [0.79, 1.79]. The same reading with another cause does not have the same consequence.
- The pass for MATWI rests on eight tools and an interval that includes no gain. It is a lead, not a proof.

## 4. Discovery on readings (H4d)

Load, its share at 50 to 100 Hz, vibration, sound and wear, 238 readings of 18 MATWI and NASA tools (Nonastreda had about 125 rows).

- **One method now passes the simulation screen**: DYNOTEARS on levels (precision 1.00 and 0.83, recall 1.00 and 0.83). None passed in step 9 with
  Nonastreda alone. The other four methods fail in at least one of the two simulated worlds.
- **On the real readings it finds only that each signal follows from its own past.** The edge from load to later wear appears in 1 of 18
  leave-one-tool-out runs.
- This is weak evidence against the edge: where the edge exists, the method finds it in only 58% and 30% of simulated datasets. It also misses the
  link from wear to load within a reading, which is certain on physical grounds.

## What can be carried over to Nonastreda

| Quantity | Learned from | Does it help? |
|---|---|---|
| Shape and scatter of the wear process | NASA, MATWI (step 11) | yes: error 0.126 against 0.145 with two reference tools |
| Effect of the settings on wear | NASA | cannot: the settings never change |
| Effect of load on wear | NASA, MATWI | no, it harms |
| How sensors and photos show wear | MATWI, NASA (step 13) | no: borrowed reading weights make it worse with 1 to 4 labelled tools |
| How far a reading can be trusted | MATWI, NASA (step 13) | no: it assumes four times the error that Nonastreda's readings have |

To learn effects of the settings for Nonastreda, its own machine has to run a few tools at other settings: at least two depths and two speeds,
planned so that they do not go together, with two tools at each combination (eight tools).
