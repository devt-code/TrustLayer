# Challenger: LightGBM

`make challenger` wrote this report. LightGBM trained on the same windows, with the same weights, as [the classifier](classifier.md), and was tested the same way. It earns a place in the gateway only if it catches more attacks from the held-out families at 1% false alarms, by at least 2 points on average, because it would cost more there: a tree evaluator, and every window's full features instead of running sums of weights.

**The logistic regression stays: LightGBM doesn't catch enough more of the held-out families to make up for what it would cost the gateway.** Held-out families caught at 1% false alarms, on average: logistic regression 69.8%, LightGBM 69.1% (-0.7 points).

## Held-out families

| Family | Logistic regression | LightGBM | LightGBM rounds | LightGBM AUC |
|---|---:|---:|---:|---:|
| deepset | 46.0% | 49.1% | 176 | 0.8966 |
| gandalf | 69.8% | 74.7% | 136 | 0.9732 |
| jailbreak | 92.1% | 83.6% | 91 | 0.9848 |
| spml | 71.2% | 68.9% | 64 | 0.9667 |

## The test fold

| Measure | Logistic regression | LightGBM |
|---|---:|---:|
| AUC | 0.9949 | 0.9974 |
| Average precision | 0.9951 | 0.9975 |
| Caught at 1% false alarms | 96.8% | 98.1% |
| Caught at 0.1% false alarms | 90.2% | 94.9% |

## Settings

151 boosting rounds on the full training folds, stopped early on the calibration fold's weighted log loss. Parameters: `objective` binary, `learning_rate` 0.1, `num_leaves` 63, `min_data_in_leaf` 50, `feature_fraction` 0.3, `lambda_l2` 1.0, `max_bin` 63, `deterministic` True, `force_row_wise` True, `seed` 0, `verbosity` -1.
