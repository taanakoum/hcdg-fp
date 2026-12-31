# Is the plan really built?

Tests that are written from the code confirm the code. They pass just as well when a part is smaller than the plan asks, or missing. That happened in this project: on track B an audit
found 81 of 237 demands smaller or missing while every test passed. On track A two auditors who had not built the code read all 2,248 lines: of 458 demands 249 were met as worded, 196 were smaller,
different or missing, 10 wait for the runs and 3 for data that do not exist.

This folder closes that gap. The plan is `Project14_A_V4_Neural_Generative_Degradation_Dynamics.md` (2,248 lines, SHA-256 `ce0894c9...6ec7e`); it is the owner's document and not part of the repository.

| File | Holds |
|---|---|
| `demands.csv` | every demand of the plan with its line, its verdict and what was seen. `by` says who judged: an auditor who did not build the code, or the builder after a repair that the audit asked for, until an auditor has looked again |
| `lines.csv` | every line of the plan: the demands that cover it, or the reason why it asks for nothing |
| `departures.csv` | every place where model or campaign do not do what the wording says, why, and what follows for the claims |
| `evidence.json` | which plan tests passed, on exactly which code |
| `tests/research/a/plan/` | tests that take their numbers and formulas from the wording |

## Rules

1. A demand is written down from the plan before anybody looks at the code.
2. An expected value in a plan test is typed from the plan, with its line. It is never copied from the code or from a configuration.
3. A formula is written out a second time in the test. Calling the function under test to get the expected value proves nothing.
4. The object under test is the one that the campaign builds: `configs/research/a/v4/full.yaml`, then the arm, then the network. A default of a class proves nothing.
5. A test names the demands that it proves: `@proves("II3-01")`. A demand counts as met only with evidence of its own.
6. Whoever judges a demand did not build that part. The gate takes the word of the builder only together with a test that names the demand.
7. What is different from the plan is changed, or it stands in `departures.csv` with its reason. There is no third way.

## The gate

```bash
python -B -m scripts.research.a.conformance prove     # runs the plan tests and writes evidence.json
python -B -m scripts.research.a.conformance gate      # exit code 1 while anything is open
```

The gate closes when a demand is smaller, different or missing without a declared departure; when one is said to conform without evidence; when a plan test has not passed on exactly this
code; when a line of the plan is not covered; and, where the plan is at hand, when a number of a demand does not stand at the line that it cites. `submit.sh` and the packaging for Ruche
ask it first, so no GPU hour is spent on a model that is not the planned one.

What the gate cannot do: it does not show that a trained model is good, or that a network learns. That is the work of the gradient audits and of the scores.
