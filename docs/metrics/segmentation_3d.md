---
icon: lucide/layers
---

# Segmentation Metrics

`Segmentation3DConfusionMatrixMetricSuite` accumulates one confusion matrix, and
`Segmentation3DPointCloudMetricSuite` keeps the points of every frame for the metrics that read
them. The suites, the eval output and the evaluation axes they share with the other tasks are on
the [design page](design.md).

<style>
.metrics-fig {
  --ink: #1B2420; --ink2: #47524C; --muted: #68736D; --line: #DEE4DF;
  --surface: #FFFFFF; --chip-bg: #EDF1EE; --code-bg: #F0F3F0;
  --accent: #0F8A6C; --accent-text: #0A6B52; --danger: #B3261E;
  --ego: #2B5FD9; --obj: #C2410C;
  text-align: center; margin: 1rem 0; overflow-x: auto;
}
[data-md-color-scheme="slate"] .metrics-fig {
  --ink: #E4EAE5; --ink2: #A9B5AE; --muted: #7E8A83; --line: #28322C;
  --surface: #161D19; --chip-bg: #1D2621; --code-bg: #131A16;
  --accent: #2AA47B; --accent-text: #56C79C; --danger: #E5776C;
}
.metrics-fig svg { max-width: 100%; height: auto; }
.metrics-fig .svg-label { font-family: var(--md-text-font-family, system-ui), sans-serif; font-size: 12px; fill: var(--ink2); }
.metrics-fig .svg-label.small { font-size: 10.5px; fill: var(--muted); }
.metrics-fig .svg-label.strong { font-weight: 600; fill: var(--ink); }
</style>

## IoU, accuracy, precision / recall / F1

`IoU`, `Accuracy`, and `PrecisionRecallF1` read the accumulated confusion matrix and report per
class and macro-averaged values. IoU is the headline metric that also runs at validation.

<div class="metrics-fig">
<svg viewBox="0 0 660 230" width="660" height="230" role="img" aria-labelledby="fig-siou-title">
  <title id="fig-siou-title">The point sets of one class as two overlapping regions: points in both are true positives, predicted-only points are false positives, ground-truth-only points are false negatives.</title>
  <rect x="8" y="8" width="644" height="214" rx="10" fill="var(--surface)" stroke="var(--line)"/>
  <text x="330" y="32" class="svg-label strong" text-anchor="middle">Point sets of one class</text>
  <text x="200" y="56" class="svg-label small" text-anchor="middle">ground truth region</text>
  <rect x="120" y="64" width="230" height="110" rx="18" fill="none" stroke="var(--ink2)" stroke-width="2" stroke-dasharray="7 5"/>
  <rect x="215" y="88" width="230" height="104" rx="18" fill="var(--obj)" opacity="0.07"/>
  <rect x="215" y="88" width="230" height="104" rx="18" fill="none" stroke="var(--obj)" stroke-width="2"/>
  <text x="400" y="82" class="svg-label small" fill="var(--obj)" text-anchor="middle">prediction</text>
  <circle cx="140" cy="84" r="3" fill="none" stroke="var(--ink2)"/>
  <circle cx="164" cy="110" r="3" fill="none" stroke="var(--ink2)"/>
  <circle cx="188" cy="84" r="3" fill="none" stroke="var(--ink2)"/>
  <circle cx="140" cy="136" r="3" fill="none" stroke="var(--ink2)"/>
  <circle cx="188" cy="136" r="3" fill="none" stroke="var(--ink2)"/>
  <circle cx="164" cy="160" r="3" fill="none" stroke="var(--ink2)"/>
  <circle cx="240" cy="102" r="3" fill="var(--accent)"/>
  <circle cx="264" cy="126" r="3" fill="var(--accent)"/>
  <circle cx="288" cy="102" r="3" fill="var(--accent)"/>
  <circle cx="312" cy="126" r="3" fill="var(--accent)"/>
  <circle cx="336" cy="102" r="3" fill="var(--accent)"/>
  <circle cx="240" cy="150" r="3" fill="var(--accent)"/>
  <circle cx="288" cy="150" r="3" fill="var(--accent)"/>
  <circle cx="336" cy="150" r="3" fill="var(--accent)"/>
  <circle cx="376" cy="112" r="3" fill="var(--obj)"/>
  <circle cx="400" cy="140" r="3" fill="var(--obj)"/>
  <circle cx="424" cy="112" r="3" fill="var(--obj)"/>
  <circle cx="400" cy="168" r="3" fill="var(--obj)"/>
  <text x="164" y="196" class="svg-label small" text-anchor="middle">missed (FN)</text>
  <text x="288" y="212" class="svg-label small" fill="var(--accent-text)" text-anchor="middle">correct (TP)</text>
  <text x="400" y="212" class="svg-label small" fill="var(--obj)" text-anchor="middle">spurious (FP)</text>
  <text x="470" y="112" class="svg-label small">IoU = TP / (TP + FP + FN)</text>
  <text x="470" y="138" class="svg-label small">precision = TP / (TP + FP)</text>
  <text x="470" y="164" class="svg-label small">recall = TP / (TP + FN)</text>
</svg>
</div>

## Confusion matrix

`ConfusionMatrix` emits the accumulated point confusion counts, rows true class, columns
predicted class. In a grouped suite the matrix is already folded onto the behaviour groups.

<div class="metrics-fig">
<svg viewBox="0 0 660 240" width="660" height="240" role="img" aria-labelledby="fig-scm-title">
  <title id="fig-scm-title">Walkway points predicted as road vote into the off-diagonal walkway-as-road cell of the point confusion matrix.</title>
  <rect x="8" y="8" width="644" height="224" rx="10" fill="var(--surface)" stroke="var(--line)"/>
  <text x="330" y="32" class="svg-label strong" text-anchor="middle">Every point votes a confusion cell</text>
  <rect x="30" y="90" width="330" height="76" rx="8" fill="var(--chip-bg)" stroke="var(--line)"/>
  <text x="90" y="82" class="svg-label small" text-anchor="middle">road</text>
  <rect x="150" y="90" width="90" height="76" fill="var(--surface)" stroke="var(--line)"/>
  <text x="195" y="82" class="svg-label small" text-anchor="middle">walkway</text>
  <circle cx="60" cy="112" r="3" fill="var(--accent)"/>
  <circle cx="86" cy="142" r="3" fill="var(--accent)"/>
  <circle cx="112" cy="120" r="3" fill="var(--accent)"/>
  <circle cx="130" cy="150" r="3" fill="var(--accent)"/>
  <circle cx="264" cy="112" r="3" fill="var(--accent)"/>
  <circle cx="292" cy="146" r="3" fill="var(--accent)"/>
  <circle cx="322" cy="118" r="3" fill="var(--accent)"/>
  <circle cx="168" cy="114" r="3" fill="var(--obj)"/>
  <circle cx="192" cy="140" r="3" fill="var(--obj)"/>
  <circle cx="214" cy="112" r="3" fill="var(--obj)"/>
  <circle cx="180" cy="154" r="3" fill="var(--obj)"/>
  <circle cx="222" cy="146" r="3" fill="var(--obj)"/>
  <text x="195" y="186" class="svg-label small" fill="var(--obj)" text-anchor="middle">walkway points predicted as road</text>
  <line x1="368" y1="128" x2="392" y2="140" stroke="var(--muted)" stroke-width="1.5" stroke-dasharray="4 4"/>
  <polygon points="391,134 404,142 393,148" fill="var(--muted)"/>
  <text x="512" y="52" class="svg-label small" text-anchor="middle">predicted class</text>
  <text x="464" y="70" class="svg-label small" text-anchor="middle">road</text>
  <text x="512" y="70" class="svg-label small" text-anchor="middle">walkway</text>
  <text x="560" y="70" class="svg-label small" text-anchor="middle">terrain</text>
  <rect x="440" y="76" width="48" height="48" fill="var(--accent)" opacity="0.12" stroke="var(--line)"/>
  <rect x="488" y="76" width="48" height="48" fill="none" stroke="var(--line)"/>
  <rect x="536" y="76" width="48" height="48" fill="none" stroke="var(--line)"/>
  <rect x="440" y="124" width="48" height="48" fill="var(--danger)" opacity="0.22" stroke="var(--danger)"/>
  <rect x="488" y="124" width="48" height="48" fill="var(--accent)" opacity="0.12" stroke="var(--line)"/>
  <rect x="536" y="124" width="48" height="48" fill="none" stroke="var(--line)"/>
  <rect x="440" y="172" width="48" height="48" fill="none" stroke="var(--line)"/>
  <rect x="488" y="172" width="48" height="48" fill="none" stroke="var(--line)"/>
  <rect x="536" y="172" width="48" height="48" fill="var(--accent)" opacity="0.12" stroke="var(--line)"/>
  <text x="464" y="153" class="svg-label strong" text-anchor="middle">+5</text>
  <text x="432" y="104" class="svg-label small" text-anchor="end">road</text>
  <text x="432" y="152" class="svg-label small" text-anchor="end">walkway</text>
  <text x="432" y="200" class="svg-label small" text-anchor="end">terrain</text>
  <text x="195" y="214" class="svg-label small" text-anchor="middle">grouped suites fold both axes onto behaviour groups</text>
</svg>
</div>

## Error clusters

`ErrorClusters` reports the misclassification rate together with the connected error clusters:
how many contiguous wrong regions exist and how large they are. A hundred scattered wrong points
are noise, the same hundred points in one blob are a phantom obstacle.

<div class="metrics-fig">
<svg viewBox="0 0 660 210" width="660" height="210" role="img" aria-labelledby="fig-d2-title">
        <title id="fig-d2-title">Wrongly-classified points on the drivable surface: every connected group is ringed as one cluster - a lone point and a dense blob each count as a single phantom obstacle, regardless of size.</title>
        <rect x="10" y="50" width="640" height="120" rx="6" fill="var(--accent)" opacity="0.12"/>
        <text x="24" y="72" class="svg-label small">drivable surface</text>
        <rect x="36" y="96" width="44" height="24" rx="4" fill="var(--ego)"/>
        <text x="58" y="140" class="svg-label small" text-anchor="middle">ego</text>
        <!-- lone points: each its own size-1 cluster, ringed -->
        <circle cx="230" cy="100" r="13" fill="none" stroke="var(--danger)" stroke-width="1.5" stroke-dasharray="4 3"/>
        <circle cx="230" cy="100" r="4" fill="var(--obj)"/>
        <circle cx="330" cy="128" r="13" fill="none" stroke="var(--danger)" stroke-width="1.5" stroke-dasharray="4 3"/>
        <circle cx="330" cy="128" r="4" fill="var(--obj)"/>
        <circle cx="420" cy="94" r="13" fill="none" stroke="var(--danger)" stroke-width="1.5" stroke-dasharray="4 3"/>
        <circle cx="420" cy="94" r="4" fill="var(--obj)"/>
        <text x="325" y="196" class="svg-label small" text-anchor="middle">single-point clusters - 1 phantom each</text>
        <!-- dense blob: one cluster -->
        <circle cx="548" cy="106" r="4" fill="var(--obj)"/>
        <circle cx="560" cy="96" r="4" fill="var(--obj)"/>
        <circle cx="572" cy="110" r="4" fill="var(--obj)"/>
        <circle cx="556" cy="118" r="4" fill="var(--obj)"/>
        <circle cx="568" cy="122" r="4" fill="var(--obj)"/>
        <circle cx="578" cy="98" r="4" fill="var(--obj)"/>
        <circle cx="547" cy="94" r="4" fill="var(--obj)"/>
        <circle cx="562" cy="108" r="26" fill="none" stroke="var(--danger)" stroke-width="2" stroke-dasharray="6 4"/>
        <text x="562" y="42" class="svg-label strong" text-anchor="middle">dense cluster - still 1 phantom</text>
      </svg>
</div>

## Neighbourhood-tolerant error rate

`NeighbourhoodTolerantErrorRate` counts a misclassified point as an error only when the model
predicted its true class on no point within a small radius. Point-wise labels are not perfect,
and for driving a handful of flipped points do not matter as long as the right class is present
right there.

<div class="metrics-fig">
<svg viewBox="0 0 660 210" width="660" height="210" role="img" aria-labelledby="fig-d4-title">
        <title id="fig-d4-title">Two misclassified points: one sits beside a point where the model predicted its true class and is forgiven; the other has no correct-class neighbour within the radius and counts as an error.</title>
        <!-- tolerated case -->
        <rect x="16" y="20" width="300" height="170" rx="10" fill="var(--surface)" stroke="var(--line)"/>
        <text x="30" y="42" class="svg-label strong">forgiven</text>
        <circle cx="120" cy="110" r="34" fill="none" stroke="var(--muted)" stroke-width="1.5" stroke-dasharray="4 4"/>
        <text x="120" y="158" class="svg-label small" text-anchor="middle">radius r</text>
        <circle cx="120" cy="110" r="6" fill="var(--danger)"/>
        <text x="120" y="98" class="svg-label small" text-anchor="middle" fill="var(--danger)">pred A * GT B</text>
        <circle cx="150" cy="122" r="6" fill="var(--accent)"/>
        <circle cx="98" cy="128" r="6" fill="var(--accent)"/>
        <text x="150" y="180" class="svg-label small" text-anchor="middle">neighbour predicted B -> tolerated</text>
        <!-- error case -->
        <rect x="344" y="20" width="300" height="170" rx="10" fill="var(--surface)" stroke="var(--line)"/>
        <text x="358" y="42" class="svg-label strong">counts as error</text>
        <circle cx="470" cy="110" r="34" fill="none" stroke="var(--muted)" stroke-width="1.5" stroke-dasharray="4 4"/>
        <circle cx="470" cy="110" r="6" fill="var(--danger)"/>
        <text x="470" y="98" class="svg-label small" text-anchor="middle" fill="var(--danger)">pred A * GT B</text>
        <circle cx="508" cy="128" r="6" fill="var(--accent)"/>
        <circle cx="434" cy="132" r="6" fill="var(--accent)"/>
        <text x="490" y="184" class="svg-label small" text-anchor="middle">nearest B is beyond r -> error</text>
      </svg>
</div>

## Small-object partial-detection score

`PartialDetection3DScore` groups segmentation points inside each small-object ground-truth box and
rewards partial hits with a saturating credit: for a pedestrian or a cone, classifying even a few
points correctly is far better than none, which point-averaged mIoU cannot see. A diagnostic
metric of the joint detection plus segmentation suite (`datasets/<dataset>/det3d_seg3d`), whose
`seg3d_frames` carry the detection ground-truth boxes. The detection class catalog marks the
classes it reports with `partial_detection`.

<div class="metrics-fig">
<svg viewBox="0 0 660 210" width="660" height="210" role="img" aria-labelledby="fig-d3-title">
        <title id="fig-d3-title">Left: the saturating credit curve - zero correct points score zero, the first point earns about half, and credit saturates toward one at all points correct. Right: two instances, one with no correct point scoring zero and one with a single correct point scoring about half.</title>
        <!-- curve panel -->
        <rect x="8" y="8" width="310" height="160" rx="10" fill="var(--surface)" stroke="var(--line)"/>
        <text x="24" y="32" class="svg-label strong">saturating credit - h = 1</text>
        <line x1="40" y1="40" x2="300" y2="40" stroke="var(--line)" stroke-width="1" opacity="0.6"/>
        <line x1="40" y1="90" x2="300" y2="90" stroke="var(--line)" stroke-width="1" opacity="0.6"/>
        <text x="34" y="44" class="svg-label small" text-anchor="end">1.0</text>
        <text x="34" y="94" class="svg-label small" text-anchor="end">0.5</text>
        <line x1="40" y1="40" x2="40" y2="140" stroke="var(--line)" stroke-width="1.5"/>
        <line x1="40" y1="140" x2="300" y2="140" stroke="var(--line)" stroke-width="1.5"/>
        <polyline fill="none" stroke="var(--accent)" stroke-width="2.5"
          points="40,140 53,87.5 66,70 79,61.3 92,56 105,52.5 118,50 144,46.7 170,44.6 196,43.1 222,42 248,41.2 274,40.5 300,40"/>
        <circle cx="40" cy="140" r="4.5" fill="var(--ink2)"/>
        <circle cx="53" cy="87.5" r="5" fill="var(--accent)" stroke="var(--surface)" stroke-width="2"/>
        <circle cx="300" cy="40" r="5" fill="var(--accent)" stroke="var(--surface)" stroke-width="2"/>
        <text x="52" y="134" class="svg-label small">0 -> 0</text>
        <text x="66" y="82" class="svg-label strong">1 pt -> 0.5</text>
        <text x="300" y="28" class="svg-label small" text-anchor="end">20/20 -> 1.0</text>
        <text x="170" y="158" class="svg-label small" text-anchor="middle">correct points k inside the GT box (n = 20)</text>
        <!-- instance panel -->
        <rect x="342" y="8" width="310" height="160" rx="10" fill="var(--surface)" stroke="var(--line)"/>
        <text x="358" y="32" class="svg-label strong">existence is the big step</text>
        <rect x="370" y="52" width="60" height="60" rx="4" fill="none" stroke="var(--ink2)" stroke-width="1.5" stroke-dasharray="5 4"/>
        <g fill="var(--muted)" opacity="0.55">
          <circle cx="382" cy="62" r="4"/><circle cx="400" cy="58" r="4"/><circle cx="418" cy="64" r="4"/>
          <circle cx="378" cy="80" r="4"/><circle cx="398" cy="78" r="4"/><circle cx="420" cy="82" r="4"/>
          <circle cx="384" cy="100" r="4"/><circle cx="404" cy="96" r="4"/><circle cx="422" cy="102" r="4"/>
        </g>
        <text x="400" y="132" class="svg-label small" text-anchor="middle">0 / 9 -> credit 0.00</text>
        <rect x="500" y="52" width="60" height="60" rx="4" fill="none" stroke="var(--ink2)" stroke-width="1.5" stroke-dasharray="5 4"/>
        <circle cx="512" cy="64" r="4" fill="var(--accent)"/>
        <g fill="var(--muted)" opacity="0.55">
          <circle cx="530" cy="60" r="4"/><circle cx="548" cy="66" r="4"/>
          <circle cx="508" cy="82" r="4"/><circle cx="528" cy="78" r="4"/><circle cx="550" cy="84" r="4"/>
          <circle cx="514" cy="100" r="4"/><circle cx="534" cy="96" r="4"/><circle cx="552" cy="102" r="4"/>
        </g>
        <text x="530" y="132" class="svg-label small" text-anchor="middle">1 / 9 -> credit ~ 0.56</text>
        <!-- legend -->
        <circle cx="24" cy="192" r="5" fill="var(--accent)"/>
        <text x="36" y="196" class="svg-label small">point classified correctly</text>
        <circle cx="204" cy="192" r="5" fill="var(--muted)" opacity="0.55"/>
        <text x="216" y="196" class="svg-label small">point misclassified</text>
        <text x="644" y="196" class="svg-label small" text-anchor="end">dashed = small-object GT box</text>
      </svg>
</div>

## Calibration error

`CalibrationError` is the expected calibration error over the per-point confidence: a model that
says 90 percent road should be right about 90 percent of the time. Reported overall and
macro-averaged per predicted class.

<div class="metrics-fig">
<svg viewBox="0 0 480 300" width="480" height="300" role="img" aria-labelledby="fig-e1-title">
        <title id="fig-e1-title">Reliability diagram: the diagonal is perfect calibration; bars below it show an overconfident model, and the gap between bar and diagonal is the calibration error.</title>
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
        <text x="250" y="278" class="svg-label" text-anchor="middle">confidence (max softmax) -></text>
        <text x="26" y="140" class="svg-label" text-anchor="middle" transform="rotate(-90 26 140)">accuracy</text>
        <text x="315" y="74" class="svg-label strong" fill="var(--danger)" text-anchor="middle">gap = |acc - conf|</text>
      </svg>
</div>

## Uncertainty usefulness

`UncertaintyUsefulness` measures how well the per-point predictive entropy separates correct from
misclassified points, as the AUROC of the binary "is this point wrong" task. 0.5 means the
uncertainty is meaningless, higher means it can flag the model's own mistakes.

<div class="metrics-fig">
<svg viewBox="0 0 520 250" width="520" height="250" role="img" aria-labelledby="fig-e2-title">
        <title id="fig-e2-title">Two entropy distributions: correct points cluster at low entropy and misclassified points at high entropy; the more they separate, the higher the AUROC of entropy as an error detector.</title>
        <line x1="60" y1="190" x2="490" y2="190" stroke="var(--line)" stroke-width="1.5"/>
        <!-- correct points: low-entropy peak (green) -->
        <polygon points="60,190 60,150 81,95 102,62 123,72 144,105 186,150 228,175 270,184 312,187 396,190 480,190"
                 fill="var(--accent)" opacity="0.16"/>
        <polyline points="60,150 81,95 102,62 123,72 144,105 186,150 228,175 270,184 312,187 396,190 480,190"
                  fill="none" stroke="var(--accent)" stroke-width="2"/>
        <!-- misclassified points: high-entropy peak (orange) -->
        <polygon points="144,190 144,185 186,172 228,148 270,120 312,102 354,98 396,112 438,142 480,168 480,190"
                 fill="var(--obj)" opacity="0.16"/>
        <polyline points="144,185 186,172 228,148 270,120 312,102 354,98 396,112 438,142 480,168"
                  fill="none" stroke="var(--obj)" stroke-width="2"/>
        <text x="105" y="50" class="svg-label strong" fill="var(--accent-text)" text-anchor="middle">correct</text>
        <text x="362" y="86" class="svg-label strong" fill="var(--obj)" text-anchor="middle">misclassified</text>
        <text x="250" y="150" class="svg-label small" text-anchor="middle">overlap = confusable</text>
        <text x="275" y="216" class="svg-label" text-anchor="middle">normalized entropy H -></text>
        <text x="60" y="234" class="svg-label small" text-anchor="middle">0</text>
        <text x="480" y="234" class="svg-label small" text-anchor="middle">1</text>
        <text x="26" y="120" class="svg-label" text-anchor="middle" transform="rotate(-90 26 120)">point density</text>
      </svg>
</div>

## Confident-error rate

`ConfidentErrorRate` reports the fraction of misclassified points predicted with high confidence,
measured as low predictive entropy. An error the model is unsure about is recoverable, a
confident error is what hides an obstacle.

<div class="metrics-fig">
<svg viewBox="0 0 420 280" width="420" height="280" role="img" aria-labelledby="fig-e3-title">
        <title id="fig-e3-title">A two-by-two of correctness versus confidence; the confident-and-wrong quadrant is the dangerous one this metric measures.</title>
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
