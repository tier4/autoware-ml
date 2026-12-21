---
icon: lucide/trending-up
---

# Prediction Metrics

## MotionMetricSuite

`MotionMetricSuite` scores the trajectories a motion model predicts for its detections. The
suite, the eval output and how a suite is attached are on the [design page](design.md).

It keeps the predictions from `score_threshold` on and the ground truth boxes the stream has
observed with `min_observed_points` as in the tracking suite, both within the `max_distance` of
their class in `class_table`, and matches the predictions to the boxes of their class by BEV
center distance in score order up to `match_distance`.

`AgentMotionSummary` reports `minADE`, the smallest mean displacement of the modes over the known
future steps of a matched agent, and for the agents known at the last step of the horizon
`minFDE`, the smallest endpoint displacement, `MR`, the share of them whose best endpoint lies
farther than `miss_distance`, and `EPA`, the hits minus half the false positives over the boxes
known at the last step. It reports every value per class and as the mean over the classes.

`AgentForecastSummary` scores the matched agents known at the last step as the Argoverse 2 motion
forecasting benchmark does: `minADE<K>`, `minFDE<K>` and `MR<K>` of the mode whose endpoint is
closest, `minADE1`, `minFDE1` and `MR1` of the most likely mode, `cvADE`, `cvFDE` and `cvMR` of
the detection moved at its own velocity over the `step_seconds` of its frame, `advantage`, the
ratio of `cvADE` to `minADE<K>`, and the number of `agents`, over all agents and per class.
