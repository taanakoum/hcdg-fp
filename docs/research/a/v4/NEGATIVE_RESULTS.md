# What did not work

Kept so that nobody tries it again without a new reason. Entries are added and never removed. Numbers come from the files named beside them.

**V4 has no results on real tools yet**, neither good nor bad. What stands here was found on the way.

## Before V4, on real data

| Tried | Outcome | Source |
|---|---|---|
| Estimate the cutting settings of the ten tools from the force of three passes | not used: it beats the hidden setting on NASA tools only within the noise (+0.17 nats, -0.16 to +0.46) and not on MATWI tools (-0.10) | [R1](../RESULTS.md) |
| Assume an average setting | harmful: -2.51 nats on NASA tools | [R1](../RESULTS.md) |
| Steady the median life to 5 s by more particles | not reached: 24 s on average with 15,360 states, 11 s with 30,720. About 7 s is chance that no filter removes | [R2](../RESULTS.md) |

## Found in the V4 code by an external audit and by its own tests

All corrected before any row of a real tool was fitted.

| Fault | Would have done | Now |
|---|---|---|
| Equal present wear was made by replacing ranks | arms could have been compared at unequal wear | strata with common draws; lost support is counted |
| The training target for the passage of the limit came from the V3.1 fit | the control would have taught the new model | the bracket of the wear readings; the old way is the arm `imputed_event` |
| Tools that choose the number of epochs were still inside the readers | too good a choice | left out of all four steps before |
| The self-supervised term had one part of three | a smaller model than specified | all three, and the arm `no_ssl` |
| Checkpoints were found again after the code had changed | results of two versions mixed | the digest of the code is part of the name |
| The audit used a wrong width of the state | some checks did not check | corrected; a gradient broken on purpose is found |
| A stopped row kept training inside a block without gradients | the convergence study would have failed on the cluster | gradients are switched on where fitting starts |
| A queue counted a row as done by two workers, and waited for rows whose predecessor had failed | wrong use of the card in the pilot; idle cards | counted once; such rows are `LOST` and named |

## Known limits that no training removes

| | |
|---|---|
| Ten tools, scored many times before | everything on them is exploratory |
| No second machine, no second data set with all three sources | no claim of transfer between machines |
| Wear is read once per pass | number and size of jumps cannot be identified on real tools |
| Sentences are made from the force and the photos | they are no independent source |
