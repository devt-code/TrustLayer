# Challenger: LightGBM

`make challenger` wrote this report. LightGBM trained on the same windows, with the same weights, as [the classifier](classifier.md), and was tested the same way. It earns a place in the gateway only if it catches more attacks from the held-out families at 1% false alarms, by at least 2 points on average, because it would cost more there: a tree evaluator, and every window's full features instead of running sums of weights.

**The logistic regression stays: LightGBM doesn't catch enough more of the held-out families to make up for what it would cost the gateway.** Held-out families caught at 1% false alarms, on average: logistic regression 67.2%, LightGBM 68.5% (+1.2 points).

## Held-out families

| Family | Logistic regression | LightGBM | LightGBM rounds | LightGBM AUC |
|---|---:|---:|---:|---:|
| deepset | 34.6% | 46.9% | 181 | 0.8936 |
| gandalf | 70.6% | 74.0% | 134 | 0.9703 |
| jailbreak | 91.8% | 84.5% | 107 | 0.9826 |
| spml | 72.0% | 68.6% | 52 | 0.9675 |

## The test fold

| Measure | Logistic regression | LightGBM |
|---|---:|---:|
| AUC | 0.9954 | 0.9972 |
| Average precision | 0.9956 | 0.9973 |
| Caught at 1% false alarms | 96.8% | 98.2% |
| Caught at 0.1% false alarms | 90.6% | 95.9% |

## Settings

141 boosting rounds on the full training folds, stopped early on the calibration fold's weighted log loss. Parameters: `objective` binary, `learning_rate` 0.1, `num_leaves` 63, `min_data_in_leaf` 50, `feature_fraction` 0.3, `lambda_l2` 1.0, `max_bin` 63, `deterministic` True, `force_row_wise` True, `seed` 0, `verbosity` -1.
