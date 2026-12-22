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

## A second kind of model (added 2026-12-22 01:17 UTC, before any football result beyond the one-epoch smoke test)

On basketball's 2023-24 fold a 50/50 average of the network and gradient-boosted trees beat either alone.
The same is tested here on the forecasts of the 2021-2025 run: `gbm`, `gbm_recent` (half-life 6 seasons)
and `ridge` on the network's own scalar inputs, each averaged 50/50 (never a fitted weight) with the
network arm. The selected blend must beat its network arm alone over the five seasons and in at least
four of them, then goes to the same one-time 2026 confirmation.

`gbm_ratings` and `ridge_ratings` add our own point-in-time ratings (an offence/defence ridge on final
scores). They are measurements only: using our own ratings as football inputs needs the owner's approval.

## Selection result (run 50932973745, recorded 2026-12-22 02:34 UTC)

3,944 FBS-vs-FBS lined games, 2021-2025, three seeds averaged; closing line 12.128 margin, 12.542 total.

| arm | margin MAE | against base | total MAE | log loss | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|---|---|---|
| base | 12.711 | | 12.806 | .5436 | 13.899 | 12.360 | 12.261 | 12.654 | 12.414 |
| anneal | 12.756 | +0.045 ± 0.016 | 12.816 | .5445 | 14.124 | 12.337 | 12.287 | 12.666 | 12.404 |
| anneal512 | 12.676 | -0.035 ± 0.014 | 12.794 | .5420 | 13.855 | 12.350 | 12.282 | 12.567 | 12.359 |
| gauss | 12.500 | -0.211 ± 0.070 | 12.742 | .5432 | 13.040 | 12.258 | 12.268 | 12.533 | 12.412 |
| **gauss512** | **12.464** | **-0.247 ± 0.068** | 12.761 | .5410 | 12.997 | 12.116 | 12.283 | 12.569 | 12.366 |

Selected by the rule: `gauss512`. Most of the pooled gain is 2021, the fold with the least training data
(-0.90); over 2022-2025 the four seasons move -0.24, +0.02, -0.09 and -0.05. Expect the 2026 gain to look
like those, not like the pooled number.

Diagnostic: our own ratings alone miss by 13.199. From week 5 on, the gap between the ratings and the base
network carries weight +0.44 ± 0.05 in explaining what the network missed; in weeks 1-4 it carries none.

## Tree blend result (run 50955261880) and what goes to 2026 (written 2026-12-22 02:51 UTC, before any 2026 forecast)

Same games. Margin MAE by season; the blends are 50/50 with `gauss512`.

| | pooled | log loss | 2021 | 2022 | 2023 | 2024 | 2025 | seasons better than gauss512 |
|---|---|---|---|---|---|---|---|---|
| gauss512 | 12.464 | .5410 | 12.997 | 12.116 | 12.283 | 12.569 | 12.366 | |
| + gbm | 12.438 | .5390 | 12.928 | 12.171 | 12.314 | 12.522 | 12.267 | 3 of 5 |
| + ridge | 12.589 | .5473 | 13.098 | 12.357 | 12.406 | 12.705 | 12.389 | 0 of 5 |
| + gbm_ratings (measurement only) | 12.390 | .5378 | 12.898 | 12.104 | 12.317 | 12.522 | 12.121 | 4 of 5 |

`+ gbm` is the best allowed blend and fails its rule (needed four seasons), so no tree half: `gauss512` alone
goes to the 2026 confirmation against base, under the rule above.

`gbm_ratings` uses our own point-in-time ratings, which the owner has not approved as football inputs. If the
owner approves them, the one candidate is the 50/50 blend `gauss512` + `gbm_ratings`, unchanged. It would be
scored once on the same completed 2026 games and accepted if its margin error is lower than `gauss512` alone
and its log loss is not worse. It is not computed on 2026 before that approval.

## 2026 confirmation (run 50957805523, recorded 2026-12-22 03:47 UTC): ACCEPTED

Completed 2026 games, trained through 2025, three seeds averaged.

| | games | base margin | gauss512 margin | paired | base total | gauss512 total | log loss | line margin |
|---|---|---|---|---|---|---|---|---|
| FBS vs FBS | 784 | 11.911 | 11.784 | -0.127 ± 0.056 | 12.448 | 12.422 | .5304 / .5278 | 11.590 |
| FBS vs FCS | 127 | 13.183 | 12.442 | -0.741 ± 0.295 | 11.616 | 11.490 | .1181 / .1134 | 12.327 |

Both conditions hold. The FBS gap to the line falls from +0.321 to +0.194. Live only after the owner's OK.

The ratings diagnostic that this workflow always prints is much weaker in 2026: from week 5 on, the gap
between our ratings and the base network carries weight +0.115 ± 0.082 (2021-2025: +0.441 ± 0.049).
