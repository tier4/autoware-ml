---
icon: lucide/map
---

# Online Map Metrics

## OnlineMapMetricSuite

`OnlineMapMetricSuite` scores the map polylines a model predicts. The suite, the eval output and
how a suite is attached are on the [design page](design.md).

It resamples every polyline to `num_dense_points` points at equal steps along its length and
measures the chamfer distance, the mean of both directional mean nearest point distances, as
MapTR does. The predictions of a class are matched per frame in score order to the closest free
ground truth polyline of the class within a threshold. MapTR instead counts a prediction whose
closest ground truth polyline is already taken as a false positive, so its AP can come out
slightly lower.

`MapVectorAP` reports the average precision `AP_<class>_<threshold>` (for example
`AP_divider_0p5m`) for every class and every chamfer threshold of `thresholds` (0.5, 1.0 and
1.5 m by default), `AP_<class>`, its mean over the thresholds, and `mAP`, the mean over the
classes. A class without ground truth polylines is left out.
