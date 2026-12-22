---
icon: lucide/box
---

# Detection Metrics

`Detection3DMetricSuite` scores the boxes of a 3D detector. The suite, the eval output and the
evaluation axes it shares with the other tasks are on the [design page](design.md).

The detection state matches predictions to ground truth greedily in score order, center distance
by default with a corner-distance cost selectable per suite. Matching is memoized per class and
threshold, so every component reads the same match curves.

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
  [Boxes below the point filter](#boxes-below-the-point-filter).

### Two predictions on one ground truth box

Where two predictions lie within the threshold of one ground truth box, the score decides and
not the distance. The prediction with the higher score claims first and takes the box, the other
finds it claimed:

<div class="metrics-fig">
<svg viewBox="0 0 660 268" width="660" height="268" role="img" aria-labelledby="fig-claim-title">
  <title id="fig-claim-title">Bird's-eye view of one ground truth box with two predictions inside its distance threshold of 2 m. The prediction with a score of 0.90 lies 1.5 m away, claims the box first and is a true positive. The prediction with a score of 0.60 lies 0.8 m away, finds the box claimed and is a false positive.</title>
  <rect x="8" y="8" width="644" height="252" rx="10" fill="var(--surface)" stroke="var(--line)"/>
  <text x="330" y="30" class="svg-label strong" text-anchor="middle">The higher score claims the box, the nearer box does not</text>
  <text x="180" y="54" class="svg-label small" text-anchor="middle">distance threshold 2 m</text>
  <circle cx="180" cy="140" r="80" fill="none" stroke="var(--accent)" stroke-dasharray="4 4"/>
  <rect x="150" y="125" width="60" height="30" rx="3" fill="none" stroke="var(--ink2)" stroke-width="2" stroke-dasharray="7 5"/>
  <rect x="202" y="95" width="60" height="30" rx="3" fill="var(--obj)" opacity="0.13"/>
  <rect x="202" y="95" width="60" height="30" rx="3" fill="none" stroke="var(--obj)" stroke-width="2"/>
  <rect x="124" y="144" width="60" height="30" rx="3" fill="var(--obj)" opacity="0.13"/>
  <rect x="124" y="144" width="60" height="30" rx="3" fill="none" stroke="var(--obj)" stroke-width="2"/>
  <line x1="180" y1="140" x2="232" y2="110" stroke="var(--accent)" stroke-width="2.5"/>
  <line x1="180" y1="140" x2="154" y2="159" stroke="var(--danger)" stroke-width="2" stroke-dasharray="2 3"/>
  <circle cx="180" cy="140" r="3" fill="var(--ink2)"/>
  <circle cx="232" cy="110" r="3" fill="var(--obj)"/>
  <circle cx="154" cy="159" r="3" fill="var(--obj)"/>
  <text x="272" y="106" class="svg-label small" fill="var(--obj)">score 0.90, 1.5 m</text>
  <text x="154" y="190" class="svg-label small" fill="var(--obj)" text-anchor="middle">score 0.60, 0.8 m</text>
  <text x="110" y="120" class="svg-label small" text-anchor="middle">ground truth</text>
  <text x="410" y="104" class="svg-label strong">1. Score 0.90 claims first</text>
  <text x="426" y="122" class="svg-label small" fill="var(--accent-text)">box unclaimed, within 2 m -&gt; TP</text>
  <text x="410" y="158" class="svg-label strong">2. Score 0.60 claims next</text>
  <text x="426" y="176" class="svg-label small" fill="var(--danger)">box claimed, no other near -&gt; FP</text>
  <text x="330" y="244" class="svg-label small" text-anchor="middle">A prediction claims the nearest unclaimed box, so the distance decides between boxes, not between predictions.</text>
</svg>
</div>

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

<div class="metrics-fig">
<svg viewBox="0 0 660 230" width="660" height="230" role="img" aria-labelledby="fig-map-title">
  <title id="fig-map-title">Bird's-eye matching scene. A prediction whose center lies inside the ground-truth distance threshold is a true positive, a lone prediction is a false positive, and an unmatched ground-truth box is a false negative.</title>
  <rect x="8" y="8" width="644" height="214" rx="10" fill="var(--surface)" stroke="var(--line)"/>
  <text x="330" y="32" class="svg-label strong" text-anchor="middle">Greedy center-distance matching in score order</text>
  <text x="150" y="60" class="svg-label small" text-anchor="middle">distance threshold</text>
  <circle cx="150" cy="122" r="52" fill="none" stroke="var(--accent)" stroke-dasharray="4 4"/>
  <rect x="116" y="102" width="68" height="40" rx="3" fill="none" stroke="var(--ink2)" stroke-width="2" stroke-dasharray="7 5"/>
  <rect x="132" y="114" width="68" height="40" rx="3" fill="var(--obj)" opacity="0.13"/>
  <rect x="132" y="114" width="68" height="40" rx="3" fill="none" stroke="var(--obj)" stroke-width="2"/>
  <circle cx="150" cy="122" r="3" fill="var(--ink2)"/>
  <circle cx="166" cy="134" r="3" fill="var(--obj)"/>
  <line x1="150" y1="122" x2="166" y2="134" stroke="var(--accent)" stroke-width="2.5"/>
  <text x="208" y="130" class="svg-label small" fill="var(--obj)">score 0.92</text>
  <text x="150" y="190" class="svg-label small" fill="var(--accent-text)" text-anchor="middle">inside threshold -&gt; TP</text>
  <rect x="326" y="102" width="68" height="40" rx="3" fill="var(--obj)" opacity="0.13"/>
  <rect x="326" y="102" width="68" height="40" rx="3" fill="none" stroke="var(--obj)" stroke-width="2"/>
  <text x="360" y="94" class="svg-label small" fill="var(--obj)" text-anchor="middle">score 0.71</text>
  <text x="360" y="190" class="svg-label small" fill="var(--danger)" text-anchor="middle">no ground truth near -&gt; FP</text>
  <rect x="516" y="102" width="68" height="40" rx="3" fill="none" stroke="var(--ink2)" stroke-width="2" stroke-dasharray="7 5"/>
  <text x="550" y="190" class="svg-label small" text-anchor="middle">no prediction -&gt; FN</text>
  <text x="330" y="208" class="svg-label small" text-anchor="middle">Predictions claim the nearest unclaimed ground truth, AP integrates the resulting precision-recall curve.</text>
</svg>
</div>

## Heading AP

`HeadingAP` weights every true positive by its heading score, so a detector that finds objects
but points them the wrong way scores lower than plain AP.

<div class="metrics-fig">
<svg viewBox="0 0 660 220" width="660" height="220" role="img" aria-labelledby="fig-aph-title">
  <title id="fig-aph-title">Two matched pairs with the same footprint overlap. The left prediction points with the ground truth and keeps full credit, the right prediction is rotated ninety degrees and keeps half credit.</title>
  <rect x="8" y="8" width="305" height="204" rx="10" fill="var(--surface)" stroke="var(--line)"/>
  <rect x="347" y="8" width="305" height="204" rx="10" fill="var(--surface)" stroke="var(--line)"/>
  <text x="160" y="32" class="svg-label strong" text-anchor="middle">yaw error 0 -&gt; weight 1.0</text>
  <text x="499" y="32" class="svg-label strong" text-anchor="middle">yaw error 90 deg -&gt; weight 0.5</text>
  <rect x="100" y="90" width="120" height="52" rx="3" fill="none" stroke="var(--ink2)" stroke-width="2" stroke-dasharray="7 5"/>
  <rect x="104" y="94" width="112" height="44" rx="3" fill="var(--obj)" opacity="0.13"/>
  <rect x="104" y="94" width="112" height="44" rx="3" fill="none" stroke="var(--obj)" stroke-width="2"/>
  <line x1="160" y1="104" x2="228" y2="104" stroke="var(--ink2)" stroke-width="2"/>
  <polygon points="228,99 240,104 228,109" fill="var(--ink2)"/>
  <line x1="160" y1="122" x2="235" y2="122" stroke="var(--obj)" stroke-width="2.5"/>
  <polygon points="235,116 249,122 235,128" fill="var(--obj)"/>
  <text x="160" y="204" class="svg-label small" text-anchor="middle">prediction heading matches ground truth</text>
  <rect x="439" y="90" width="120" height="52" rx="3" fill="none" stroke="var(--ink2)" stroke-width="2" stroke-dasharray="7 5"/>
  <g transform="translate(499 116) rotate(90)">
    <rect x="-56" y="-22" width="112" height="44" rx="3" fill="var(--obj)" opacity="0.13"/>
    <rect x="-56" y="-22" width="112" height="44" rx="3" fill="none" stroke="var(--obj)" stroke-width="2"/>
  </g>
  <line x1="499" y1="116" x2="567" y2="116" stroke="var(--ink2)" stroke-width="2"/>
  <polygon points="567,111 579,116 567,121" fill="var(--ink2)"/>
  <line x1="499" y1="116" x2="499" y2="176" stroke="var(--obj)" stroke-width="2.5"/>
  <polygon points="493,176 499,190 505,176" fill="var(--obj)"/>
  <text x="499" y="204" class="svg-label small" text-anchor="middle">prediction heading off by 90 deg</text>
</svg>
</div>

## NDS

`Nds` folds the mean AP and the true-positive errors, taken at a single configured operating
threshold, into one composite detection score.

<div class="metrics-fig">
<svg viewBox="0 0 660 180" width="660" height="180" role="img" aria-labelledby="fig-nds-title">
  <title id="fig-nds-title">Block diagram of the composite score. The mean AP contributes half of the score and the complement of the mean true-positive errors contributes the other half.</title>
  <rect x="8" y="8" width="644" height="164" rx="10" fill="var(--surface)" stroke="var(--line)"/>
  <text x="330" y="34" class="svg-label strong" text-anchor="middle">Half detection quality, half true-positive quality</text>
  <rect x="40" y="62" width="170" height="60" rx="8" fill="var(--accent)" opacity="0.14"/>
  <rect x="40" y="62" width="170" height="60" rx="8" fill="none" stroke="var(--accent)"/>
  <text x="125" y="88" class="svg-label strong" text-anchor="middle">mean AP</text>
  <text x="125" y="108" class="svg-label small" text-anchor="middle">weight 5</text>
  <text x="235" y="98" class="svg-label strong" text-anchor="middle">+</text>
  <rect x="260" y="62" width="256" height="60" rx="8" fill="var(--chip-bg)" stroke="var(--line)"/>
  <text x="388" y="80" class="svg-label small" text-anchor="middle">1 - mean TP error, weight 5</text>
  <rect x="272" y="90" width="52" height="22" rx="5" fill="var(--surface)" stroke="var(--line)"/>
  <text x="298" y="105" class="svg-label small" text-anchor="middle">ATE</text>
  <rect x="332" y="90" width="52" height="22" rx="5" fill="var(--surface)" stroke="var(--line)"/>
  <text x="358" y="105" class="svg-label small" text-anchor="middle">AOE</text>
  <rect x="392" y="90" width="52" height="22" rx="5" fill="var(--surface)" stroke="var(--line)"/>
  <text x="418" y="105" class="svg-label small" text-anchor="middle">ASE</text>
  <rect x="452" y="90" width="52" height="22" rx="5" fill="var(--surface)" stroke="var(--line)"/>
  <text x="478" y="105" class="svg-label small" text-anchor="middle">AVE</text>
  <line x1="526" y1="92" x2="560" y2="92" stroke="var(--ink2)" stroke-width="2"/>
  <polygon points="560,87 572,92 560,97" fill="var(--ink2)"/>
  <rect x="578" y="62" width="64" height="60" rx="8" fill="var(--ego)" opacity="0.14"/>
  <rect x="578" y="62" width="64" height="60" rx="8" fill="none" stroke="var(--ego)"/>
  <text x="610" y="97" class="svg-label strong" text-anchor="middle">NDS</text>
  <text x="330" y="152" class="svg-label small" text-anchor="middle">The errors are read at one configured operating threshold, then the sum is scaled to the 0 to 1 range.</text>
</svg>
</div>

## TP errors

`TpErrors` reports the translation, orientation, scale, and velocity errors of true positives at
configured recall operating points, plus the optimal-confidence operating point.

<div class="metrics-fig">
<svg viewBox="0 0 660 240" width="660" height="240" role="img" aria-labelledby="fig-tperr-title">
  <title id="fig-tperr-title">One matched pair annotated with the four true-positive errors: the center offset, the yaw gap, the size mismatch, and the velocity gap between the two heading arrows.</title>
  <rect x="8" y="8" width="644" height="224" rx="10" fill="var(--surface)" stroke="var(--line)"/>
  <g transform="translate(200 130)">
    <rect x="-130" y="-46" width="260" height="92" rx="4" fill="none" stroke="var(--ink2)" stroke-width="2" stroke-dasharray="7 5"/>
    <g transform="translate(18 12) rotate(9)">
      <rect x="-112" y="-36" width="224" height="72" rx="4" fill="var(--obj)" opacity="0.13"/>
      <rect x="-112" y="-36" width="224" height="72" rx="4" fill="none" stroke="var(--obj)" stroke-width="2"/>
    </g>
    <circle cx="0" cy="0" r="3.5" fill="var(--ink2)"/>
    <circle cx="18" cy="12" r="3.5" fill="var(--obj)"/>
    <line x1="0" y1="0" x2="18" y2="12" stroke="var(--danger)" stroke-width="2.5"/>
    <text x="-10" y="28" class="svg-label strong" text-anchor="end">ATE</text>
    <line x1="0" y1="0" x2="176" y2="0" stroke="var(--ink2)" stroke-width="2"/>
    <polygon points="176,-5 188,0 176,5" fill="var(--ink2)"/>
    <line x1="18" y1="12" x2="170" y2="36" stroke="var(--obj)" stroke-width="2"/>
    <polygon points="168,42 183,39 172,29" fill="var(--obj)"/>
    <text x="196" y="26" class="svg-label strong">AVE</text>
    <path d="M 128 12 A 110 110 0 0 1 126.6 29.2" fill="none" stroke="var(--danger)" stroke-width="2"/>
    <text x="138" y="-8" class="svg-label strong">AOE</text>
    <text x="-140" y="-58" class="svg-label strong" text-anchor="end">ASE</text>
    <line x1="-138" y1="-54" x2="-116" y2="-40" stroke="var(--muted)" stroke-width="1.5"/>
  </g>
  <rect x="440" y="44" width="200" height="152" rx="8" fill="var(--chip-bg)" stroke="var(--line)"/>
  <text x="540" y="68" class="svg-label strong" text-anchor="middle">reported per class</text>
  <text x="456" y="94" class="svg-label small">ATE  center offset [m]</text>
  <text x="456" y="118" class="svg-label small">AOE  yaw gap [rad]</text>
  <text x="456" y="142" class="svg-label small">ASE  1 - size IoU</text>
  <text x="456" y="166" class="svg-label small">AVE  velocity gap [m/s]</text>
  <text x="330" y="222" class="svg-label small" text-anchor="middle">Averaged over true positives selected at configured recall operating points.</text>
</svg>
</div>

## Corner displacement error

`CornerError` couples position, size, and yaw into one distance in meters, measured where
planning collides with things: the box outline. It also exposes footprint inflation that center
distance is blind to.

<div class="metrics-fig">
<svg viewBox="0 0 560 180" width="560" height="180" role="img" aria-labelledby="fig3-title">
        <title id="fig3-title">A ground-truth truck box and a predicted box rotated by a few degrees share a center, but the corners are displaced by half a meter.</title>
        <g transform="translate(280 95)">
          <rect x="-150" y="-30" width="300" height="60" rx="3" fill="none" stroke="var(--ink2)" stroke-width="2" stroke-dasharray="7 5"/>
          <rect x="-150" y="-30" width="300" height="60" rx="3" fill="var(--obj)" opacity="0.13" transform="rotate(8)"/>
          <rect x="-150" y="-30" width="300" height="60" rx="3" fill="none" stroke="var(--obj)" stroke-width="2" transform="rotate(8)"/>
          <!-- corner displacement arrow: GT corner (150,-30) vs pred corner rotated 8deg -->
          <circle cx="150" cy="-30" r="3.5" fill="var(--ink2)"/>
          <circle cx="152.7" cy="-8.8" r="3.5" fill="var(--obj)"/>
          <path d="M 150 -30 L 152.7 -8.8" stroke="var(--danger)" stroke-width="2.5"/>
          <text x="176" y="-16" class="svg-label strong">δ ~ 0.5 m</text>
        </g>
        <text x="130" y="40" class="svg-label small">ground truth (dashed)</text>
        <text x="330" y="168" class="svg-label small">prediction, 3 deg yaw error - angle exaggerated for visibility</text>
      </svg>
</div>

## Heading-flip rate

`HeadingFlipRate` counts true positives whose heading is reversed by about 180 degrees. Corner
displacement forgives a flip because the outline barely moves, yet a flipped heading inverts the
object's velocity direction and breaks tracking, so it is penalized on its own.

<div class="metrics-fig">
<svg viewBox="0 0 560 170" width="560" height="170" role="img" aria-labelledby="fig-flip-title">
        <title id="fig-flip-title">A ground-truth box and a predicted box that share the same outline but point in opposite directions: corner displacement is near zero, yet the heading is reversed, so it counts as one flip.</title>
        <g transform="translate(210 80)">
          <rect x="-70" y="-24" width="140" height="48" rx="4" fill="none" stroke="var(--ink2)" stroke-width="2" stroke-dasharray="7 5"/>
          <rect x="-70" y="-24" width="140" height="48" rx="4" fill="var(--obj)" opacity="0.10"/>
          <rect x="-70" y="-24" width="140" height="48" rx="4" fill="none" stroke="var(--obj)" stroke-width="2"/>
          <line x1="0" y1="0" x2="60" y2="0" stroke="var(--ink2)" stroke-width="2"/>
          <path d="M 52 -6 L 60 0 L 52 6" fill="none" stroke="var(--ink2)" stroke-width="2"/>
          <text x="78" y="-30" class="svg-label small" fill="var(--ink2)">GT heading -></text>
          <line x1="0" y1="12" x2="-60" y2="12" stroke="var(--obj)" stroke-width="2"/>
          <path d="M -52 6 L -60 12 L -52 18" fill="none" stroke="var(--obj)" stroke-width="2"/>
          <text x="-78" y="34" class="svg-label small" fill="var(--obj)" text-anchor="end">prediction <- reversed</text>
        </g>
        <text x="210" y="150" class="svg-label small" text-anchor="middle">same outline -> corner error ~ 0</text>
        <text x="440" y="80" class="svg-label strong" fill="var(--danger)" text-anchor="middle">heading reversed</text>
        <text x="440" y="98" class="svg-label strong" fill="var(--danger)" text-anchor="middle">-> flip +1</text>
      </svg>
</div>

## Signed nearest-surface error

`NearestSurfaceError` measures the error of the object face nearest to ego, which is what
stopping distance is computed against. The sign is the safety signal: positive means the
predicted near face sits farther than the truth and ego brakes late, negative means over-caution.

<div class="metrics-fig">
<svg viewBox="0 0 620 150" width="620" height="150" role="img" aria-labelledby="fig4-title">
        <title id="fig4-title">Ego on the left; the predicted box places the near face farther than ground truth, producing a positive error that means braking later.</title>
        <rect x="20" y="58" width="44" height="24" rx="4" fill="var(--ego)"/>
        <text x="42" y="50" class="svg-label strong" text-anchor="middle">ego</text>
        <!-- GT box -->
        <rect x="380" y="52" width="120" height="36" rx="3" fill="none" stroke="var(--ink2)" stroke-width="2" stroke-dasharray="7 5"/>
        <!-- pred box -->
        <rect x="424" y="52" width="120" height="36" rx="3" fill="none" stroke="var(--obj)" stroke-width="2"/>
        <!-- dimension lines -->
        <path d="M 64 106 L 380 106" stroke="var(--ink2)" stroke-width="1.5"/>
        <path d="M 64 100 L 64 112 M 380 100 L 380 112" stroke="var(--ink2)" stroke-width="1.5"/>
        <text x="222" y="122" class="svg-label small" text-anchor="middle">d_gt (dashed = ground truth near face)</text>
        <path d="M 64 30 L 424 30" stroke="var(--obj)" stroke-width="1.5"/>
        <path d="M 64 24 L 64 36 M 424 24 L 424 36" stroke="var(--obj)" stroke-width="1.5"/>
        <text x="244" y="22" class="svg-label small" text-anchor="middle">d_pred (predicted near face)</text>
        <text x="560" y="74" class="svg-label strong" fill="var(--danger)">err &gt; 0</text>
        <text x="560" y="92" class="svg-label small">= brakes late</text>
      </svg>
</div>

## Critical FP / FN

`CriticalFPFN` reports two numbers that are never averaged: false positives in ego's path cause
phantom braking (usability), false negatives in ego's path mean driving toward something unseen
(safety). An object is critical when its collision TTC is within the horizon. Requires the
suite's collision provider.

<div class="metrics-fig">
<svg viewBox="0 0 660 232" width="660" height="232" role="img" aria-labelledby="fig-b1-scene-title">
        <title id="fig-b1-scene-title">Two bird's-eye scenes. Left: a predicted box sits in the ego path with no real object there, so ego brakes for a ghost - a false positive, a usability failure. Right: a real object sits in the ego path but the model missed it, so ego drives into it - a false negative, a safety failure.</title>
        <!-- ===== Panel A: phantom brake (FP) ===== -->
        <rect x="8" y="8" width="310" height="216" rx="10" fill="var(--surface)" stroke="var(--line)"/>
        <text x="163" y="32" class="svg-label strong" text-anchor="middle">Phantom brake - false positive</text>
        <rect x="22" y="112" width="288" height="44" rx="10" fill="var(--ego)" opacity="0.14"/>
        <text x="270" y="103" class="svg-label small" text-anchor="middle">ego path -></text>
        <!-- skid marks + ego stopped short -->
        <line x1="14" y1="126" x2="32" y2="126" stroke="var(--danger)" stroke-width="2.5"/>
        <line x1="14" y1="150" x2="32" y2="150" stroke="var(--danger)" stroke-width="2.5"/>
        <rect x="34" y="120" width="42" height="28" rx="4" fill="var(--ego)"/>
        <text x="55" y="176" class="svg-label small" text-anchor="middle">ego brakes</text>
        <!-- phantom prediction, no GT -->
        <rect x="198" y="118" width="46" height="32" rx="3" fill="var(--obj)" opacity="0.14"/>
        <rect x="198" y="118" width="46" height="32" rx="3" fill="none" stroke="var(--obj)" stroke-width="2"/>
        <text x="221" y="110" class="svg-label small" fill="var(--obj)" text-anchor="middle">predicted box</text>
        <text x="221" y="176" class="svg-label small" text-anchor="middle">no real object</text>
        <text x="163" y="210" class="svg-label small" fill="var(--obj)" text-anchor="middle">FP in path -> phantom brake (usability)</text>
        <!-- ===== Panel B: collision (FN) ===== -->
        <rect x="342" y="8" width="310" height="216" rx="10" fill="var(--surface)" stroke="var(--line)"/>
        <text x="497" y="32" class="svg-label strong" text-anchor="middle">Collision - false negative</text>
        <rect x="356" y="112" width="288" height="44" rx="10" fill="var(--ego)" opacity="0.14"/>
        <text x="604" y="103" class="svg-label small" text-anchor="middle">ego path -></text>
        <rect x="366" y="120" width="42" height="28" rx="4" fill="var(--ego)"/>
        <text x="387" y="176" class="svg-label small" text-anchor="middle">ego (no brake)</text>
        <!-- ego drives on into the unseen object -->
        <line x1="410" y1="134" x2="512" y2="134" stroke="var(--danger)" stroke-width="2" stroke-dasharray="6 4"/>
        <path d="M 505 129 L 513 134 L 505 139" fill="none" stroke="var(--danger)" stroke-width="2"/>
        <!-- real GT object, missed (dashed ink) -->
        <rect x="520" y="118" width="34" height="32" rx="3" fill="none" stroke="var(--ink2)" stroke-width="2" stroke-dasharray="7 5"/>
        <text x="537" y="110" class="svg-label small" text-anchor="middle">real object (GT)</text>
        <text x="537" y="176" class="svg-label small" fill="var(--danger)" text-anchor="middle">model saw nothing</text>
        <!-- collision spark at the near face -->
        <g stroke="var(--danger)" stroke-width="2">
          <line x1="520" y1="134" x2="506" y2="122"/>
          <line x1="520" y1="134" x2="502" y2="134"/>
          <line x1="520" y1="134" x2="506" y2="146"/>
          <line x1="520" y1="134" x2="512" y2="118"/>
          <line x1="520" y1="134" x2="512" y2="150"/>
        </g>
        <text x="497" y="210" class="svg-label small" fill="var(--danger)" text-anchor="middle">FN in path -> collision (safety)</text>
      </svg>
</div>

Both are reported as curves over the confidence threshold, so the operating point trade-off is
visible.

<div class="metrics-fig">
<svg viewBox="0 0 560 250" width="560" height="250" role="img" aria-labelledby="fig-b2-title">
        <title id="fig-b2-title">Two curves over the confidence threshold: false positives in the collision set fall as the threshold rises while false negatives rise; both are read at the release operating point.</title>
        <line x1="70" y1="30" x2="70" y2="200" stroke="var(--line)" stroke-width="1.5"/>
        <line x1="70" y1="200" x2="500" y2="200" stroke="var(--line)" stroke-width="1.5"/>
        <polyline fill="none" stroke="var(--obj)" stroke-width="2.5"
          points="70,50 140,78 210,108 280,132 350,152 420,166 500,176"/>
        <polyline fill="none" stroke="var(--ego)" stroke-width="2.5"
          points="70,182 140,176 210,164 280,146 350,120 420,88 500,56"/>
        <line x1="340" y1="36" x2="340" y2="200" stroke="var(--muted)" stroke-width="1.5" stroke-dasharray="5 4"/>
        <circle cx="340" cy="149" r="5" fill="var(--obj)" stroke="var(--surface)" stroke-width="2"/>
        <circle cx="340" cy="124" r="5" fill="var(--ego)" stroke="var(--surface)" stroke-width="2"/>
        <text x="348" y="26" class="svg-label small">release operating point</text>
        <text x="78" y="48" class="svg-label" fill="var(--obj)">FP in collision set - phantom brake</text>
        <text x="78" y="62" class="svg-label small" fill="var(--obj)">(usability)</text>
        <text x="492" y="48" class="svg-label" fill="var(--ego)" text-anchor="end">FN in collision set - missed object</text>
        <text x="492" y="62" class="svg-label small" fill="var(--ego)" text-anchor="end">(safety)</text>
        <text x="285" y="226" class="svg-label" text-anchor="middle">confidence threshold τ -></text>
        <text x="26" y="115" class="svg-label" text-anchor="middle" transform="rotate(-90 26 115)">errors / frame</text>
      </svg>
</div>

## Collision-risk-weighted mAP

`CollisionWeightedMeanAP` weights every object's contribution to precision and recall by an
exponentially decaying function of its TTC, so mistakes on objects about to matter dominate the
score. Requires the suite's collision provider.

<div class="metrics-fig">
<svg viewBox="0 0 560 250" width="560" height="250" role="img" aria-labelledby="fig5-title">
        <title id="fig5-title">Exponential decay of the collision-risk weight over time-to-collision across the four-second horizon, with labeled points at 1, 2 and 4 seconds.</title>
        <line x1="70" y1="20" x2="70" y2="200" stroke="var(--line)" stroke-width="1.5"/>
        <line x1="70" y1="200" x2="530" y2="200" stroke="var(--line)" stroke-width="1.5"/>
        <line x1="70" y1="30.8" x2="530" y2="30.8" stroke="var(--line)" stroke-width="1" opacity="0.5"/>
        <line x1="70" y1="115.4" x2="530" y2="115.4" stroke="var(--line)" stroke-width="1" opacity="0.5"/>
        <text x="62" y="35" class="svg-label small" text-anchor="end">1.0</text>
        <text x="62" y="120" class="svg-label small" text-anchor="end">0.5</text>
        <text x="62" y="205" class="svg-label small" text-anchor="end">0.0</text>
        <text x="70" y="220" class="svg-label small" text-anchor="middle">0</text>
        <text x="185" y="220" class="svg-label small" text-anchor="middle">1</text>
        <text x="300" y="220" class="svg-label small" text-anchor="middle">2</text>
        <text x="415" y="220" class="svg-label small" text-anchor="middle">3</text>
        <text x="530" y="220" class="svg-label small" text-anchor="middle">4</text>
        <text x="300" y="242" class="svg-label" text-anchor="middle">TTC (seconds) - horizon T = 4 s</text>
        <text x="24" y="110" class="svg-label" text-anchor="middle" transform="rotate(-90 24 110)">weight w</text>
        <polyline fill="none" stroke="var(--accent)" stroke-width="2.5"
          points="70,30.8 127.5,68.2 185,97.3 242.5,120.1 300,137.7 357.5,151.4 415,162.3 472.5,170.6 530,177.2"/>
        <circle cx="185" cy="97.3" r="5" fill="var(--accent)" stroke="var(--surface)" stroke-width="2"/>
        <circle cx="300" cy="137.7" r="5" fill="var(--accent)" stroke="var(--surface)" stroke-width="2"/>
        <circle cx="530" cy="177.2" r="5" fill="var(--accent)" stroke="var(--surface)" stroke-width="2"/>
        <text x="196" y="92" class="svg-label strong">0.61</text>
        <text x="310" y="133" class="svg-label strong">0.37</text>
        <text x="512" y="172" class="svg-label strong" text-anchor="end">0.14</text>
      </svg>
</div>

<div class="metrics-fig">
<svg viewBox="0 0 660 232" width="660" height="232" role="img" aria-labelledby="fig-b2-scene-title">
        <title id="fig-b2-scene-title">Bird's-eye view: ego on a two-lane road. An oncoming vehicle closes fast (low time-to-collision, high weight); a parked car beyond the horizon reach can never be met (infinite time-to-collision, weight zero).</title>
        <text x="330" y="24" class="svg-label strong" text-anchor="middle" fill="var(--accent-text)">weight follows collision TTC - not distance</text>
        <!-- road, two lanes -->
        <rect x="16" y="70" width="628" height="104" rx="6" fill="var(--chip-bg)"/>
        <line x1="16" y1="122" x2="644" y2="122" stroke="var(--muted)" stroke-width="1.5" stroke-dasharray="14 12" opacity="0.5"/>
        <!-- ego, lower lane, heading right -->
        <rect x="30" y="136" width="46" height="26" rx="4" fill="var(--ego)"/>
        <text x="53" y="184" class="svg-label small" text-anchor="middle">ego -></text>
        <!-- oncoming vehicle, upper lane, heading left toward ego -->
        <rect x="360" y="84" width="44" height="24" rx="4" fill="var(--obj)"/>
        <path d="M 356 96 L 300 96" stroke="var(--danger)" stroke-width="2"/>
        <path d="M 308 90 L 298 96 L 308 102" fill="none" stroke="var(--danger)" stroke-width="2"/>
        <text x="382" y="66" class="svg-label small" text-anchor="middle">oncoming</text>
        <rect x="430" y="82" width="16" height="30" rx="3" fill="var(--code-bg)"/>
        <rect x="430" y="82" width="16" height="18.3" rx="3" fill="var(--accent)"/>
        <text x="438" y="126" class="svg-label small" text-anchor="middle">TTC~1 s * w 0.61</text>
        <!-- parked car, same lane, beyond the horizon reach -->
        <line x1="470" y1="70" x2="470" y2="174" stroke="var(--muted)" stroke-width="1.5" stroke-dasharray="6 5" opacity="0.7"/>
        <text x="470" y="62" class="svg-label small" text-anchor="middle">horizon reach</text>
        <rect x="520" y="136" width="44" height="26" rx="4" fill="var(--obj)"/>
        <text x="542" y="184" class="svg-label small" text-anchor="middle">parked, 70 m ahead</text>
        <rect x="590" y="136" width="16" height="30" rx="3" fill="var(--code-bg)"/>
        <text x="598" y="182" class="svg-label small" text-anchor="middle">TTC inf * w 0</text>
      </svg>
</div>

## Calibration error

`CalibrationError` bins predictions by score and measures the gap between the mean score and the
empirical precision in each bin. Reported pooled and macro-averaged per class, so a dominant
class cannot hide a badly calibrated rare one.

<div class="metrics-fig">
<svg viewBox="0 0 480 300" width="480" height="300" role="img" aria-labelledby="fig-e1-det-title">
        <title id="fig-e1-det-title">Reliability diagram: the diagonal is perfect calibration; bars below it show an overconfident model, and the gap between bar and diagonal is the calibration error.</title>
        <line x1="60" y1="20" x2="60" y2="250" stroke="var(--line)" stroke-width="1.5"/>
        <line x1="60" y1="250" x2="440" y2="250" stroke="var(--line)" stroke-width="1.5"/>
        <line x1="60" y1="250" x2="440" y2="20" stroke="var(--muted)" stroke-width="1.5" stroke-dasharray="6 5"/>
        <text x="430" y="38" class="svg-label small" text-anchor="end">perfect calibration</text>
        <rect x="130" y="210" width="34" height="40" fill="var(--accent)" opacity="0.7"/>
        <rect x="206" y="176" width="34" height="74" fill="var(--accent)" opacity="0.7"/>
        <rect x="282" y="150" width="34" height="100" fill="var(--accent)" opacity="0.7"/>
        <rect x="358" y="120" width="34" height="130" fill="var(--accent)" opacity="0.7"/>
        <line x1="147" y1="210" x2="147" y2="197" stroke="var(--danger)" stroke-width="2"/>
        <line x1="299" y1="150" x2="299" y2="105" stroke="var(--danger)" stroke-width="2"/>
        <text x="250" y="278" class="svg-label" text-anchor="middle">confidence (detection score) -></text>
        <text x="26" y="140" class="svg-label" text-anchor="middle" transform="rotate(-90 26 140)">precision</text>
        <text x="315" y="74" class="svg-label strong" fill="var(--danger)" text-anchor="middle">gap = |acc - conf|</text>
      </svg>
</div>

## Confident-error rate

`ConfidentErrorRate` reports, over the false positives, the fraction the model was confident
about. A high-score phantom is what triggers a hard brake, so this is the usability release
blocker. The missed-object axis has no score to read and belongs to the critical FN curve.

<div class="metrics-fig">
<svg viewBox="0 0 420 280" width="420" height="280" role="img" aria-labelledby="fig-e3-det-title">
        <title id="fig-e3-det-title">A two-by-two of correctness versus confidence; the confident-and-wrong quadrant is the dangerous one this metric measures.</title>
        <line x1="60" y1="30" x2="60" y2="230" stroke="var(--line)" stroke-width="1.5"/>
        <line x1="60" y1="230" x2="380" y2="230" stroke="var(--line)" stroke-width="1.5"/>
        <rect x="60" y="130" width="160" height="100" fill="var(--accent)" opacity="0.12"/>
        <rect x="220" y="130" width="160" height="100" fill="var(--accent)" opacity="0.12"/>
        <rect x="60" y="30" width="160" height="100" fill="var(--accent)" opacity="0.12"/>
        <rect x="220" y="30" width="160" height="100" fill="var(--danger)" opacity="0.22"/>
        <text x="140" y="185" class="svg-label small" text-anchor="middle">uncertain &amp; correct</text>
        <text x="300" y="185" class="svg-label small" text-anchor="middle">confident &amp; correct</text>
        <text x="140" y="85" class="svg-label small" text-anchor="middle">uncertain &amp; wrong</text>
        <text x="300" y="80" class="svg-label strong" text-anchor="middle" fill="var(--danger)">confident</text>
        <text x="300" y="96" class="svg-label strong" text-anchor="middle" fill="var(--danger)">&amp; wrong</text>
        <text x="220" y="256" class="svg-label" text-anchor="middle">confidence -></text>
        <text x="26" y="130" class="svg-label" text-anchor="middle" transform="rotate(-90 26 130)">wrong <- -> correct</text>
      </svg>
</div>

## Confusion matrix

`ConfusionMatrix` pairs predictions and ground truth with class-agnostic matching and counts the
label of each matched pair, so a car predicted where a truck stands lands off the diagonal. It is
the label-confusion view among detections that did match, not a recall metric.

<div class="metrics-fig">
<svg viewBox="0 0 660 240" width="660" height="240" role="img" aria-labelledby="fig-dcm-title">
  <title id="fig-dcm-title">A predicted car box matched onto a ground-truth truck votes one count into the off-diagonal truck-as-car cell of the class confusion matrix.</title>
  <rect x="8" y="8" width="644" height="224" rx="10" fill="var(--surface)" stroke="var(--line)"/>
  <text x="330" y="32" class="svg-label strong" text-anchor="middle">Matched pairs vote a confusion cell</text>
  <rect x="50" y="104" width="200" height="60" rx="4" fill="none" stroke="var(--ink2)" stroke-width="2" stroke-dasharray="7 5"/>
  <text x="150" y="186" class="svg-label small" text-anchor="middle">ground truth: truck</text>
  <rect x="70" y="112" width="110" height="44" rx="4" fill="var(--obj)" opacity="0.13"/>
  <rect x="70" y="112" width="110" height="44" rx="4" fill="none" stroke="var(--obj)" stroke-width="2"/>
  <text x="125" y="96" class="svg-label small" fill="var(--obj)" text-anchor="middle">predicted: car</text>
  <line x1="270" y1="134" x2="392" y2="140" stroke="var(--muted)" stroke-width="1.5" stroke-dasharray="4 4"/>
  <polygon points="391,134 404,142 393,148" fill="var(--muted)"/>
  <text x="512" y="52" class="svg-label small" text-anchor="middle">predicted class</text>
  <text x="464" y="70" class="svg-label small" text-anchor="middle">car</text>
  <text x="512" y="70" class="svg-label small" text-anchor="middle">truck</text>
  <text x="560" y="70" class="svg-label small" text-anchor="middle">bus</text>
  <rect x="440" y="76" width="48" height="48" fill="var(--accent)" opacity="0.12" stroke="var(--line)"/>
  <rect x="488" y="76" width="48" height="48" fill="none" stroke="var(--line)"/>
  <rect x="536" y="76" width="48" height="48" fill="none" stroke="var(--line)"/>
  <rect x="440" y="124" width="48" height="48" fill="var(--danger)" opacity="0.22" stroke="var(--danger)"/>
  <rect x="488" y="124" width="48" height="48" fill="var(--accent)" opacity="0.12" stroke="var(--line)"/>
  <rect x="536" y="124" width="48" height="48" fill="none" stroke="var(--line)"/>
  <rect x="440" y="172" width="48" height="48" fill="none" stroke="var(--line)"/>
  <rect x="488" y="172" width="48" height="48" fill="none" stroke="var(--line)"/>
  <rect x="536" y="172" width="48" height="48" fill="var(--accent)" opacity="0.12" stroke="var(--line)"/>
  <text x="464" y="153" class="svg-label strong" text-anchor="middle">+1</text>
  <text x="432" y="104" class="svg-label small" text-anchor="end">car</text>
  <text x="432" y="152" class="svg-label small" text-anchor="end">truck</text>
  <text x="432" y="200" class="svg-label small" text-anchor="end">bus</text>
  <text x="150" y="216" class="svg-label small" text-anchor="middle">unmatched boxes are dropped</text>
</svg>
</div>

## Frame and box counts

`FrameCount` reports how many frames the other metrics scored, as `num_frames`. A region-filtered
component counts only the frames its filter covered, so a slice reported over fewer scenes than the
whole-scene metrics shows it next to its scores. Range clipping removes boxes, never frames, so the
component declares itself `range_invariant` and the suite reports it once per slice instead of once
per range window. The segmentation suites ship the same component under
`autoware_ml.metrics.segmentation3d.frame_count`, reading the frame count every suite keeps in its
base class: one whole-scene counter, and the coverage counter for each filter slice.

`BoxCounts` reports how many ground-truth and predicted boxes the other metrics scored, in total
and per class. The ground truth is already filtered by the minimum point count and the class range
of the suite, and both sides are clipped to the evaluated range, so a change of the eval filters
shows up in the counts next to the scores.

## Occlusion-aware recall split

Not a component but a suite pattern: with per-box point counts (`gt_num_points`) in the eval
output, a box with zero points is occluded. Two extra suites under distinct prefixes, one keeping visible boxes
and one keeping everything, differ exactly by the occlusion effect on recall.

<div class="metrics-fig">
<svg viewBox="0 0 660 240" width="660" height="240" role="img" aria-labelledby="fig-occl-title">
  <title id="fig-occl-title">Bird's-eye scene: a ground-truth box behind an occluder receives no sensor returns and is occluded, a box outside the shadow collects hits and is visible.</title>
  <rect x="8" y="8" width="644" height="224" rx="10" fill="var(--surface)" stroke="var(--line)"/>
  <text x="330" y="32" class="svg-label strong" text-anchor="middle">A box behind an occluder returns no points</text>
  <text x="30" y="64" class="svg-label small">visible suite keeps hit boxes, the overall suite keeps all,</text>
  <text x="30" y="80" class="svg-label small">the recall gap between them is the occlusion effect</text>
  <polygon points="180,118 640,48 640,230 180,150" fill="var(--muted)" opacity="0.12"/>
  <rect x="36" y="118" width="46" height="30" rx="4" fill="var(--ego)"/>
  <text x="59" y="166" class="svg-label small" text-anchor="middle">ego</text>
  <rect x="180" y="118" width="90" height="32" fill="var(--ink2)" opacity="0.25"/>
  <rect x="180" y="118" width="90" height="32" fill="none" stroke="var(--ink2)"/>
  <text x="225" y="110" class="svg-label small" text-anchor="middle">occluder</text>
  <rect x="480" y="116" width="60" height="36" rx="3" fill="none" stroke="var(--ink2)" stroke-width="2" stroke-dasharray="7 5"/>
  <text x="510" y="172" class="svg-label small" text-anchor="middle">0 points -&gt; occluded</text>
  <rect x="300" y="178" width="60" height="36" rx="3" fill="none" stroke="var(--ink2)" stroke-width="2" stroke-dasharray="7 5"/>
  <circle cx="300" cy="184" r="2.5" fill="var(--accent)"/>
  <circle cx="300" cy="192" r="2.5" fill="var(--accent)"/>
  <circle cx="300" cy="200" r="2.5" fill="var(--accent)"/>
  <circle cx="300" cy="208" r="2.5" fill="var(--accent)"/>
  <text x="330" y="228" class="svg-label small" text-anchor="middle">hits -&gt; visible</text>
</svg>
</div>

## Boxes below the point filter

A suite with `min_num_points` ignores the ground truth boxes in range with fewer lidar points. An ignored box counts neither as a true positive nor as a missed box, and a prediction that claims it counts neither as a true nor as a false positive, so a temporal model that keeps an occluded object it saw before is not penalised. Every matching runs in score order at its own threshold and in the match cost of the suite: a prediction first claims its nearest unclaimed counted box of its class, or of its group in a grouped suite. Only a prediction left without one claims its nearest unclaimed ignored box within the same threshold, one prediction per box, so a duplicate on an occluded box stays a false positive and a prediction a counted box can match is never left out. `num_preds` counts every prediction, the ignored ones included. A suite without `min_num_points` ignores no box.

## Boxes a stream has not observed

A temporal model only knows the objects it has seen in its stream, so a detection suite with `min_observed_points` and the [tracking metrics](tracking_3d.md) count an object only from the first frame of its stream in which its box holds that many lidar points, and ignore it before, the same way as the boxes below the point filter. A batch position of the streaming datamodule serves the frames of one scene after the other in time order, and the sampler can split a scene between two positions, where the model starts a new stream with a fresh memory. A stream is therefore the run of frames one position serves of one scene: the suite follows every batch position and starts over when its scene changes. It reads the instance id and the point count of every ground truth box and the scene of every frame. The setting matches the `min_observed_points` of a Sparse4D head, which supervises its queries from the same frame on.
