# Football training-recipe and output-head arms (written 2026-12-21, before any result)

Same inputs, network body and player store as the live v10 variant (`full_context_v5a_fcs`); only how
it is trained and how it outputs a margin change. `cfbpred.accuracy_arms`, branch `accuracy-arms`.

| arm | output head | schedule |
|---|---|---|
| base | 115 / 103 free softmax bins (live) | constant 2e-3, batch 2048, 14 epochs (live) |
| anneal | same | one-cycle, peak 3e-3, batch 2048, 14 epochs, gradient clipping |
| anneal512 | same | one-cycle, peak 2e-3, batch 512, 10 epochs, gradient clipping |
| gauss | centre + spread per member, one learned per-bin shape shared by all games | live schedule |
| gauss512 | centre + spread | as anneal512 |

Why: the live fit takes only a few hundred optimiser steps at a constant rate, and about 73% of its
parameters sit in the per-bin output layers.

Selection: seasons 2021-2025, each predicted by models trained on earlier seasons, seeds 0 1 2 averaged,
PMF-median readout. FBS-vs-FBS games with a closing line. Pick the arm with the lowest margin error
whose win-probability log loss is no more than 0.0005 worse than base and whose total error is no more
than 0.02 worse.

Confirmation, once: completed 2026 games, trained through 2025, seeds 0 1 2, that arm against base.
Accept if 2026 margin error is lower on FBS-vs-FBS and log loss is not worse.

The grading job also measures whether our own point-in-time ratings (a ridge on final scores) explain
anything the network missed. That is a diagnostic: they are not a model input here.
Closing lines are read only to grade.
