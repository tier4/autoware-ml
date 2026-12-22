---
icon: lucide/layers
---

# Segmentation Metrics

`Segmentation3DConfusionMatrixMetricSuite` accumulates one confusion matrix, and
`Segmentation3DPointCloudMetricSuite` keeps the points of every frame for the metrics that read
them. The suites, the eval output and the evaluation axes they share with the other tasks are on
the [design page](design.md).

## IoU, accuracy, precision / recall / F1

`IoU`, `Accuracy`, and `PrecisionRecallF1` read the accumulated confusion matrix and report per
class and macro-averaged values. IoU is the headline metric that also runs at validation.

![The point sets of one class as two overlapping regions: points in both are true positives, predicted-only points are false positives, ground-truth-only points are false negatives.](figures/segmentation_3d/iou-accuracy-precision-recall-f1.svg)

## Confusion matrix

`ConfusionMatrix` emits the accumulated point confusion counts, rows true class, columns
predicted class. In a grouped suite the matrix is already folded onto the behaviour groups.

![Walkway points predicted as road vote into the off-diagonal walkway-as-road cell of the point confusion matrix.](figures/segmentation_3d/confusion-matrix.svg)

## Error clusters

`ErrorClusters` reports the misclassification rate together with the connected error clusters:
how many contiguous wrong regions exist and how large they are. A hundred scattered wrong points
are noise, the same hundred points in one blob are a phantom obstacle.

![Wrongly-classified points on the drivable surface: every connected group is ringed as one cluster - a lone point and a dense blob each count as a single phantom obstacle, regardless of size.](figures/segmentation_3d/error-clusters.svg)

## Neighbourhood-tolerant error rate

`NeighbourhoodTolerantErrorRate` counts a misclassified point as an error only when the model
predicted its true class on no point within a small radius. Point-wise labels are not perfect,
and for driving a handful of flipped points do not matter as long as the right class is present
right there.

![Two misclassified points: one sits beside a point where the model predicted its true class and is forgiven; the other has no correct-class neighbour within the radius and counts as an error.](figures/segmentation_3d/neighbourhood-tolerant-error-rate.svg)

## Small-object partial-detection score

`PartialDetection3DScore` groups segmentation points inside each small-object ground-truth box and
rewards partial hits with a saturating credit: for a pedestrian or a cone, classifying even a few
points correctly is far better than none, which point-averaged mIoU cannot see. A diagnostic
metric of the joint detection plus segmentation suite (`datasets/<dataset>/det3d_seg3d`), whose
`seg3d_frames` carry the detection ground-truth boxes. The detection class catalog marks the
classes it reports with `partial_detection`.

![Left: the saturating credit curve - zero correct points score zero, the first point earns about half, and credit saturates toward one at all points correct. Right: two instances, one with no correct point scoring zero and one with a single correct point scoring about half.](figures/segmentation_3d/small-object-partial-detection-score.svg)

## Calibration error

`CalibrationError` is the expected calibration error over the per-point confidence: a model that
says 90 percent road should be right about 90 percent of the time. Reported overall and
macro-averaged per predicted class.

![Reliability diagram: the diagonal is perfect calibration; bars below it show an overconfident model, and the gap between bar and diagonal is the calibration error.](figures/segmentation_3d/calibration-error.svg)

## Uncertainty usefulness

`UncertaintyUsefulness` measures how well the per-point predictive entropy separates correct from
misclassified points, as the AUROC of the binary "is this point wrong" task. 0.5 means the
uncertainty is meaningless, higher means it can flag the model's own mistakes.

![Two entropy distributions: correct points cluster at low entropy and misclassified points at high entropy; the more they separate, the higher the AUROC of entropy as an error detector.](figures/segmentation_3d/uncertainty-usefulness.svg)

## Confident-error rate

`ConfidentErrorRate` reports the fraction of misclassified points predicted with high confidence,
measured as low predictive entropy. An error the model is unsure about is recoverable, a
confident error is what hides an obstacle.

![A two-by-two of correctness versus confidence; the confident-and-wrong quadrant is the dangerous one this metric measures.](figures/segmentation_3d/confident-error-rate.svg)
