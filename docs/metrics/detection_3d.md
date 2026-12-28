---
icon: lucide/box
---

# Detection Metrics

`Detection3DMetricSuite` scores the boxes of a 3D detector. The suite, the eval output and the
evaluation axes it shares with the other tasks are on the [design page](design.md).

The detection state matches predictions to ground truth greedily in score order, center distance
by default with a corner-distance cost selectable per suite. Matching is memoized per class and
threshold, so every component that reads a match curve reads the same one.

## How the detection metrics match

Every detection metric matches with the same greedy claim pass: in score order a prediction claims
the nearest unclaimed ground truth box of its frame within the threshold. A frame is matched on
its own, no pair carries over to the next frame. The metrics differ in the boxes that compete for
a claim, in the cost and in the thresholds they read:

```mermaid
%%{init: {"htmlLabels": false, "flowchart": {"htmlLabels": false, "wrappingWidth": 400}}}%%
flowchart TD
    samples["Boxes of every frame"]
    per_class["One class<br/>center or corner cost"]
    weighted["One class<br/>center distance"]
    agnostic["Every class together<br/>center distance"]
    curve["Match curve<br/>per class and threshold"]
    sweep["Every threshold<br/>AP metrics"]
    point["tp_threshold alone<br/>error metrics"]
    risk["Every threshold<br/>CollisionWeightedMeanAP"]
    floor["From min_score on<br/>match_threshold alone<br/>ConfusionMatrix"]
    operating["From every confidence on<br/>match_threshold alone<br/>CriticalFPFN"]

    samples --> per_class --> curve
    curve --> sweep
    curve --> point
    samples --> weighted --> risk
    samples --> agnostic
    agnostic --> floor
    agnostic --> operating
```

- **Per class, AP metrics** - `MeanAP`, `HeadingAP` and the AP of `Nds` read the curve of every
  threshold and take the mean, the detail keys of `TpErrors` report every threshold.
- **Per class, error metrics** - The errors of `Nds` and `TpErrors`, `CornerError`,
  `NearestSurfaceError`, `HeadingFlipRate`, `CalibrationError` and `ConfidentErrorRate` read the
  curve of `tp_threshold` alone, one operating point.
- **Per class** - A prediction claims a box of its own class alone, so a car on a truck is a
  false positive and the truck a miss. Every prediction takes part, whatever its score, and the
  curve keeps the score order, so one match serves every score of the precision and recall curve.
- **Class agnostic** - A prediction claims a box of any class. `ConfusionMatrix` reads the two
  labels of every pair, `CriticalFPFN` counts the boxes left without a pair. Both count at a
  score, so they match the predictions from that score on.
- **Ignored boxes** - In every path a prediction left without a counted box claims an ignored
  box the same way and leaves the evaluation, see
  [Boxes outside the point filter](#boxes-outside-the-point-filter).

### Two predictions on one ground truth box

Where two predictions lie within the threshold of one ground truth box, the score decides and
not the distance. The prediction with the higher score claims first and takes the box, the other
finds it claimed:

```mermaid
%%{init: {"htmlLabels": false, "flowchart": {"htmlLabels": false, "wrappingWidth": 400}}}%%
flowchart LR
    high(["1. Score 0.90, 1.5 m away<br/>claims first<br/>true positive"])
    low(["2. Score 0.60, 0.8 m away<br/>finds the box claimed<br/>false positive"])
    gt["Ground truth box<br/>threshold 2 m"]
    high ==> gt
    low -.-> gt
```

A thick arrow is a match, a dotted arrow a prediction within the threshold that gets no match.
The prediction claims the nearest unclaimed box, so the distance decides between boxes and not
between predictions.

- **Second prediction** - It claims the next nearest unclaimed box within the threshold, if there
  is one. Without one it is a false positive, or leaves the evaluation when it claims an ignored
  box.
- **Other thresholds** - Every threshold is matched on its own. At a threshold of 1 m the
  prediction at 1.5 m is out of reach, so it is the false positive and the prediction at 0.8 m
  takes the box.

The tracking metrics pair the boxes otherwise, see
[How the tracking metrics match](tracking_3d.md#how-the-tracking-metrics-match).

## Mean AP

`MeanAP` is the center-distance average precision over its match thresholds, reported
per class and as the class mean. It is the headline metric that also runs at validation. At test
it adds per-class ground-truth counts, match counts, the maximum F1, and the optimal-confidence
operating point of each curve.

![Bird's-eye matching scene. A prediction whose center lies inside the ground-truth distance threshold is a true positive, a lone prediction is a false positive, and an unmatched ground-truth box is a false negative.](figures/detection_3d/mean-ap.svg)

## Heading AP

`HeadingAP` weights every true positive by its heading score, so a detector that finds objects
but points them the wrong way scores lower than plain AP.

![Two matched pairs with the same footprint overlap. The left prediction points with the ground truth and keeps full credit, the right prediction is rotated ninety degrees and keeps half credit.](figures/detection_3d/heading-ap.svg)

## NDS

`Nds` folds the mean AP and the true-positive errors, taken at a single configured operating
threshold, into one composite detection score.

![Block diagram of the composite score. The mean AP contributes half of the score and the complement of the mean true-positive errors contributes the other half.](figures/detection_3d/nds.svg)

## TP errors

`TpErrors` reports the translation, orientation, scale, and velocity errors of true positives at
configured recall operating points, plus the optimal-confidence operating point.

![One matched pair annotated with the four true-positive errors: the center offset, the yaw gap, the size mismatch, and the velocity gap between the two heading arrows.](figures/detection_3d/tp-errors.svg)

## Corner displacement error

`CornerError` couples position, size, and yaw into one distance in meters, measured where
planning collides with things: the box outline. It also exposes footprint inflation that center
distance is blind to.

![A ground-truth truck box and a predicted box rotated by a few degrees share a center, but the corners are displaced by half a meter.](figures/detection_3d/corner-displacement-error.svg)

## Heading-flip rate

`HeadingFlipRate` counts true positives whose heading is reversed by about 180 degrees. Corner
displacement forgives a flip because the outline barely moves, yet a flipped heading inverts the
object's velocity direction and breaks tracking, so it is penalized on its own.

![A ground-truth box and a predicted box that share the same outline but point in opposite directions: corner displacement is near zero, yet the heading is reversed, so it counts as one flip.](figures/detection_3d/heading-flip-rate.svg)

## Signed nearest-surface error

`NearestSurfaceError` measures the error of the object face nearest to ego, which is what
stopping distance is computed against. The sign is the safety signal: positive means the
predicted near face sits farther than the truth and ego brakes late, negative means over-caution.

![Ego on the left; the predicted box places the near face farther than ground truth, producing a positive error that means braking later.](figures/detection_3d/signed-nearest-surface-error.svg)

## Critical FP / FN

`CriticalFPFN` reports two numbers that are never averaged: false positives in ego's path cause
phantom braking (usability), false negatives in ego's path mean driving toward something unseen
(safety). An object is critical when its collision TTC is within the horizon. Requires the
suite's collision provider.

![Two bird's-eye scenes. Left: a predicted box sits in the ego path with no real object there, so ego brakes for a ghost - a false positive, a usability failure. Right: a real object sits in the ego path but the model missed it, so ego drives into it - a false negative, a safety failure.](figures/detection_3d/critical-fp-fn.svg)

Both are reported as curves over the confidence threshold, so the operating point trade-off is
visible.

![Two curves over the confidence threshold: false positives in the collision set fall as the threshold rises while false negatives rise; both are read at the release operating point.](figures/detection_3d/critical-fp-fn-2.svg)

## Collision-risk-weighted mAP

`CollisionWeightedMeanAP` weights every object's contribution to precision and recall by an
exponentially decaying function of its TTC, so mistakes on objects about to matter dominate the
score. Requires the suite's collision provider.

![Exponential decay of the collision-risk weight over time-to-collision across the four-second horizon, with labeled points at 1, 2 and 4 seconds.](figures/detection_3d/collision-risk-weighted-map.svg)

![Bird's-eye view: ego on a two-lane road. An oncoming vehicle closes fast (low time-to-collision, high weight); a parked car beyond the horizon reach can never be met (infinite time-to-collision, weight zero).](figures/detection_3d/collision-risk-weighted-map-2.svg)

## Calibration error

`CalibrationError` bins predictions by score and measures the gap between the mean score and the
empirical precision in each bin. Reported pooled and macro-averaged per class, so a dominant
class cannot hide a badly calibrated rare one.

![Reliability diagram: the diagonal is perfect calibration; bars below it show an overconfident model, and the gap between bar and diagonal is the calibration error.](figures/detection_3d/calibration-error.svg)

## Confident-error rate

`ConfidentErrorRate` reports, over the false positives, the fraction the model was confident
about. A high-score phantom is what triggers a hard brake, so this is the usability release
blocker. The missed-object axis has no score to read and belongs to the critical FN curve.

![A two-by-two of correctness versus confidence; the confident-and-wrong quadrant is the dangerous one this metric measures.](figures/detection_3d/confident-error-rate.svg)

## Confusion matrix

`ConfusionMatrix` pairs predictions and ground truth with class-agnostic matching and counts the
label of each matched pair, so a car predicted where a truck stands lands off the diagonal. It is
the label-confusion view among detections that did match, not a recall metric.

![A predicted car box matched onto a ground-truth truck votes one count into the off-diagonal truck-as-car cell of the class confusion matrix.](figures/detection_3d/confusion-matrix.svg)

## Frame and box counts

`FrameCount` reports how many frames the other metrics scored, as `num_frames`. A region-filtered
component counts only the frames its filter covered, so a slice reported over fewer scenes than the
whole-scene metrics shows it next to its scores. Range clipping removes boxes, never frames, so the
component declares itself `range_invariant` and the suite reports it once per slice instead of once
per range window. The segmentation suites ship the same component under
`autoware_ml.metrics.segmentation3d.frame_count`, reading the frame count every suite keeps in its
base class: one whole-scene counter, and the coverage counter for each filter slice.

`BoxCounts` reports how many ground-truth and predicted boxes the other metrics scored, in total
and per class. The ground truth is already filtered by the point count bounds, the observation
filter (`min_observed_points`) and the class range of the suite, and both sides are clipped to the
evaluated range, so a change of the eval filters shows up in the counts next to the scores.

## Occlusion-aware recall split

Not a component but a suite pattern: with per-box point counts (`gt_num_points`) in the eval
output, a box with zero points is occluded. Two extra suites under distinct prefixes, one keeping visible boxes
and one keeping everything, differ exactly by the occlusion effect on recall.

![Bird's-eye scene: a ground-truth box behind an occluder receives no sensor returns and is occluded, a box outside the shadow collects hits and is visible.](figures/detection_3d/occlusion-aware-recall-split.svg)

## Boxes outside the point filter

A suite with `min_num_points` ignores the ground truth boxes in range with fewer lidar points. An ignored box counts neither as a true positive nor as a missed box, and a prediction that claims it counts neither as a true nor as a false positive, so a temporal model that keeps an occluded object it saw before is not penalised. Every matching runs in score order at its own threshold and in the match cost of the suite: a prediction first claims its nearest unclaimed counted box of its class, or of its group in a grouped suite. Only a prediction left without one claims its nearest unclaimed ignored box within the same threshold, one prediction per box, so a duplicate on an occluded box stays a false positive and a prediction a counted box can match is never left out. `num_preds` counts every prediction, the ignored ones included. A suite without `min_num_points`, `max_num_points` and `min_observed_points` ignores no box.

A suite with `max_num_points` also ignores the boxes in range with more lidar points than that, the same way. With both bounds a suite scores one band of point counts, which shows how a model does on sparse objects, where a camera branch or a temporal memory should help most. Both bounds are inclusive, so adjacent bands split every box between them.

A counted box is claimed before a nearer ignored one, so where objects stand close together, the prediction on a box outside the band can be credited to a box inside it that the model missed. A band can therefore overstate the recall and the translation error, least at the small match thresholds.

The bands 0 to 1, 2 to 9 and 10 or more points in a T4 config, whose metric parameters define these components:

```yaml
- _target_: autoware_ml.metrics.detection3d.suite.Detection3DMetricSuite
  prefix: det3d_points_0_1
  components: ${metric_params.detection3d.components.occlusion_split_components}
  class_names: ${taxonomy.detection3d.class_names}
  min_num_points: 0
  max_num_points: 1
  class_table: ${metric_params.detection3d.class_table}
  ranges: ${metric_ranges}
# det3d_points_2_9 with min_num_points 2 and max_num_points 9,
# det3d_points_10_plus with min_num_points 10 and no max_num_points.
```

## Boxes a stream has not observed

A temporal model only knows the objects it has seen in its stream, so a detection suite with `min_observed_points` and the [tracking metrics](tracking_3d.md) count an object only from the first frame of its stream in which its box holds that many lidar points, and ignore it before, the same way as the boxes outside the point filter. A batch position of the streaming datamodule serves the frames of one scene after the other in time order, and the sampler can split a scene between two positions, where the model starts a new stream with a fresh memory. A stream is therefore the run of frames one position serves of one scene: the suite follows every batch position and starts over when its scene changes. It reads the instance id and the point count of every ground truth box and the scene of every frame. The setting matches the `min_observed_points` of a Sparse4D head, which supervises its queries from the same frame on.
