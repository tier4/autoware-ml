---
icon: lucide/trending-up
---

# Prediction Metrics

No prediction metric suite ships yet: `EvalOutput` carries the `detection3d` and the
`segmentation3d` parts alone, and no bundled model predicts trajectories.

A prediction metric family needs a state of its own, so it is a new suite: a part of `EvalOutput`
for the predicted and the ground truth trajectories, a `MetricSuite` that implements `update` and
`state_for`, and its `Metric` components. See
[Writing a custom metric](design.md#writing-a-custom-metric).
