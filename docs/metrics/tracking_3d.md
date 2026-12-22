---
icon: lucide/route
---

# Tracking Metrics

## TrackingMetricSuite

`TrackingMetricSuite` scores the tracks of a temporal detector. A tracked box is a prediction with
a track id in `instance_ids`, the ground truth boxes carry the object identity in
`gt_instance_ids`. The suite, the eval output and how a suite is attached are on the
[design page](design.md).

```mermaid
%%{init: {"htmlLabels": false, "flowchart": {"htmlLabels": false, "wrappingWidth": 400}}}%%
flowchart LR
    frames["Scored frames"]
    streams["Streams<br/>in time order"]
    boxes["Boxes kept<br/>per class"]
    match["Matching"]
    frames --> streams --> boxes --> match
```

- **Streams** - The frames are grouped by stream and ordered by timestamp. A stream is the run of
  frames one batch position serves of one scene, see
  [Boxes a stream has not observed](detection_3d.md#boxes-a-stream-has-not-observed).
- **Tracked boxes kept** - Those with a track id of 0 or more, a score from `score_threshold` on
  and a center within the distance of their class.
- **Ignored boxes** - A ground truth box the stream has not observed yet, or beyond the distance
  of its class, is no miss. A tracked box that claims it is no false positive.
- **Refused** - Two frames of one timestamp in a stream, two boxes of one track in a frame, a
  label outside the class list, range windows and a component with a filter. The suite matches
  every stream whole.
- **Values** - Overall values sum the counts of every class and stream, they are not the mean of
  the values per class. A value is NaN where the count it divides by is zero, and
  `mota_best_score_threshold` is NaN without ground truth.
- **Keys per class** - A key per class, such as `mota_<class>`, exists for a class with ground
  truth alone. A class without ground truth has no key, not a NaN one.

## How the tracking metrics match

Every metric starts from the same gate of a class in a frame: the BEV center distance of every
ground truth and tracked box pair, and the pairs within `match_distance`. They differ in what
they pair and over which frames:

```mermaid
%%{init: {"htmlLabels": false, "flowchart": {"htmlLabels": false, "wrappingWidth": 400}}}%%
flowchart TD
    gate["Gate, per class and frame<br/>within match_distance"]
    clear["CLEAR MOT match<br/>frame by frame"]
    ignored["Unpaired tracked boxes<br/>claim ignored boxes<br/>no false positive"]
    identity["One pairing per stream<br/>object to track"]
    alignment["One pairing per frame<br/>box to box"]
    mota["Mota"]
    idf1["Idf1"]
    hota["Hota"]

    gate --> clear --> mota
    gate --> identity --> idf1
    gate --> alignment --> hota
    clear --> ignored
    ignored -.-> mota
    ignored -.-> idf1
    ignored -.-> hota
```

| Metric | Pairs            | Looks at                     | Chooses by                          |
| ------ | ---------------- | ---------------------------- | ----------------------------------- |
| `Mota` | boxes, per frame | the frame and the one before | previous pair, then total distance  |
| `Idf1` | object and track | the whole stream             | most frames within reach            |
| `Hota` | boxes, per frame | the whole stream             | total of similarity times alignment |

- **CLEAR MOT match** - An object keeps the track of the previous frame while it stays within
  reach. The other boxes are paired one to one by the smallest total distance.
- **Left out** - A tracked box the CLEAR MOT match leaves without a pair claims an ignored box
  of its class, nearest first and in score order as in detection. Such a box is a false positive
  in none of the three metrics. It is no match in `Mota`, and it can still be an identity match
  in `Idf1` and a match in `Hota`.

## How the matching differs from 3D detection

| Matching      | [3D detection](detection_3d.md#how-the-detection-metrics-match) | Tracking                            |
| ------------- | --------------------------------------------------------------- | ----------------------------------- |
| Assignment    | greedy, the highest score claims first                          | one to one with the best total      |
| Score         | orders the claims of every prediction                           | keeps the boxes from a threshold on |
| Identity      | none                                                            | track ids and instance ids          |
| Frames        | each on its own                                                 | in time order, per stream           |
| Cost          | center or corner distance                                       | center distance                     |
| Thresholds    | several distances, a match for each                             | one match distance                  |
| Classes       | per class or class agnostic                                     | per class                           |
| Ignored boxes | claimed after the counted boxes                                 | claimed after the CLEAR MOT match   |

## Metrics

One object over eight frames, with the track id on it in every frame, one digit per frame, at no
distance and `-` for a miss:

| Track id per frame | `mota` | `idf1` | `hota` | What it shows                                       |
| ------------------ | ------ | ------ | ------ | --------------------------------------------------- |
| `55555555`         | 1.000  | 1.000  | 1.000  | a perfect track                                     |
| `5555----`         | 0.500  | 0.667  | 0.500  | misses cost all three                               |
| `56666666`         | 0.875  | 0.875  | 0.884  | one early ID switch                                 |
| `55556666`         | 0.875  | 0.500  | 0.707  | the same switch in the middle, `mota` does not move |
| `56565656`         | 0.125  | 0.500  | 0.707  | seven switches, `mota` alone counts each            |

The diagrams of the metrics below draw one stream of four frames with a `match_distance` of
2 m. Object A is a ground truth box. Track 5 lies 0.2 m from it, drifts to 1.5 m and ends, track 6
starts 0.4 m from it in frame 2 and stays. A thick line is a match, a dotted line a pair within
reach that is no match.

### Mota

CLEAR MOT accuracy: one minus the errors over the ground truth boxes. Misses and false positives
outnumber ID switches, so `mota` follows detection.

```text
mota      = 1 - (FN + FP + IDSW) / GT
motp      = sum of the match distances / TP
recall    = TP / GT
precision = TP / (TP + FP)
```

`GT` are the ground truth boxes, `TP` the matches, `FN` the misses, `FP` the false positives and
`IDSW` the ID switches.

Every frame pairs its boxes, and an object keeps the track of the frame before while it stays
within reach:

```mermaid
%%{init: {"htmlLabels": false, "flowchart": {"htmlLabels": false, "wrappingWidth": 400}}}%%
flowchart TB
    subgraph f1["Frame 1"]
        direction LR
        a1["Object A"] === t10(["Track 5<br/>0.2 m"])
    end
    subgraph f2["Frame 2"]
        direction LR
        a2["Object A"] === t20(["Track 5<br/>1.5 m, pair kept"])
        a2 -.- t21(["Track 6<br/>0.4 m, false positive"])
    end
    subgraph f3["Frame 3"]
        direction LR
        a3["Object A"] === t30(["Track 6<br/>0.2 m, ID switch"])
    end
    subgraph f4["Frame 4"]
        direction LR
        a4["Object A"] === t40(["Track 6<br/>0.2 m"])
    end
    f1 ~~~ f2 ~~~ f3 ~~~ f4
```

In frame 2 object A keeps track 5, though track 6 lies nearer. With 4 matches, 1 false positive
and 1 ID switch, `mota` is 1 - (0 + 1 + 1) / 4 = 0.5 and `motp` is 2.1 / 4 = 0.525 m.

| Key                                      | Meaning                                                            |
| ---------------------------------------- | ------------------------------------------------------------------ |
| `mota`, `mota_<class>`                   | one minus misses, false positives and ID switches over `num_gt`    |
| `motp`, `motp_<class>`                   | mean BEV center distance of the matches in meters, lower is better |
| `recall`, `precision`                    | matches over the ground truth boxes, and over the tracked boxes    |
| `id_switches`, `id_switches_<class>`     | matches whose track differs from the last track of their object    |
| `fragmentations`                         | matches of an object matched before, but not in its previous frame |
| `id_switches_per_gt_track`               | ID switches over the objects                                       |
| `num_gt`                                 | ground truth boxes                                                 |
| `mota_best`, `mota_best_score_threshold` | best `mota` over `score_threshold` and `sweep_score_thresholds`    |

- An ID switch counts once, however long the wrong track lasts.
- `motp` averages over every match, so a class with many matches weighs more.
- `mota_best` does not depend on the score calibration.

### Idf1

Identity F1: the objects and the tracks of a class are paired one to one for the whole stream,
with the largest total number of shared frames. `idf1` falls with the time an object spends on
another track.

```text
idf1 = 2 IDTP / (2 IDTP + IDFP + IDFN)
idp  = IDTP / (IDTP + IDFP)
idr  = IDTP / (IDTP + IDFN)
```

`IDTP` are the boxes of a paired object and track within reach of each other, `IDFN` the other
ground truth boxes and `IDFP` the other tracked boxes.

The stream pairs object A with track 6, within reach in three frames where track 5 is in two:

```mermaid
%%{init: {"htmlLabels": false, "flowchart": {"htmlLabels": false, "wrappingWidth": 400}}}%%
flowchart TB
    subgraph f1["Frame 1"]
        direction LR
        a1["Object A<br/>IDFN"] -.- t10(["Track 5<br/>0.2 m, IDFP"])
    end
    subgraph f2["Frame 2"]
        direction LR
        a2["Object A"] === t20(["Track 6<br/>0.4 m, IDTP"])
        a2 -.- t21(["Track 5<br/>1.5 m, IDFP"])
    end
    subgraph f3["Frame 3"]
        direction LR
        a3["Object A"] === t30(["Track 6<br/>0.2 m, IDTP"])
    end
    subgraph f4["Frame 4"]
        direction LR
        a4["Object A"] === t40(["Track 6<br/>0.2 m, IDTP"])
    end
    f1 ~~~ f2 ~~~ f3 ~~~ f4
```

With 3 identity matches, 2 boxes of track 5 and 1 box of object A without one, `idf1` is
2 x 3 / (2 x 3 + 2 + 1) = 0.667.

| Key                    | Meaning                                      |
| ---------------------- | -------------------------------------------- |
| `idf1`, `idf1_<class>` | harmonic mean of `idp` and `idr`             |
| `idp`                  | identity matches over the tracked boxes      |
| `idr`                  | identity matches over the ground truth boxes |

- A track that follows one object from its first frame to its last scores 1.
- A tracked box that is no identity match is a false positive, unless `Mota` leaves it out: the
  CLEAR MOT match gives it no ground truth box and it claims an ignored box.
- A box the CLEAR MOT match pairs with a counted object, under another track than the paired
  one, therefore stays a false positive, even next to an ignored box.

### Hota

<!-- cspell:ignore Luiten -->

Higher order tracking accuracy: the geometric mean of a detection and an association accuracy,
which weigh alike. A miss lowers both, a box on a wrong track lowers the association accuracy
alone. Paper: Luiten, Jonathon, et al.
["HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking."](https://arxiv.org/abs/2009.07736)
International Journal of Computer Vision, 2021.

```text
similarity = 1 - distance / match_distance
deta(a)    = TP / (TP + FN + FP)
A(c)       = TPA(c) / (TPA(c) + FNA(c) + FPA(c))
assa(a)    = sum of A(c) over the matches c / TP
hota(a)    = sqrt(deta(a) x assa(a))
hota       = mean of hota(a) over a = 0.05, 0.10, ..., 0.95
```

At a threshold `a` a pair matches from a similarity of `a` on. For a match `c`, `TPA(c)` are the
matches of its object and its track with each other, `FNA(c)` the other boxes of the object and
`FPA(c)` the other boxes of the track.

Every frame pairs its boxes by similarity times alignment, what an object and a track share over
the stream:

```mermaid
%%{init: {"htmlLabels": false, "flowchart": {"htmlLabels": false, "wrappingWidth": 400}}}%%
flowchart TB
    subgraph f1["Frame 1"]
        direction LR
        a1["Object A"] === t10(["Track 5<br/>similarity 0.90"])
    end
    subgraph f2["Frame 2"]
        direction LR
        a2["Object A"] === t20(["Track 6<br/>similarity 0.80"])
        a2 -.- t21(["Track 5<br/>similarity 0.25"])
    end
    subgraph f3["Frame 3"]
        direction LR
        a3["Object A"] === t30(["Track 6<br/>similarity 0.90"])
    end
    subgraph f4["Frame 4"]
        direction LR
        a4["Object A"] === t40(["Track 6<br/>similarity 0.90"])
    end
    f1 ~~~ f2 ~~~ f3 ~~~ f4
```

In frame 2 object A gets track 6, the nearer box of the track it shares more with. At the
threshold 0.5 every pair matches: `deta` is 4 / (4 + 0 + 1) = 0.8, `A` is 1 / 5 for the match of
track 5 and 3 / 4 for each match of track 6, `assa` is 0.6125 and `hota` is 0.7. Over the 19
thresholds `hota` is 0.632.

| Key                    | Meaning                                                                           |
| ---------------------- | --------------------------------------------------------------------------------- |
| `hota`, `hota_<class>` | geometric mean of `deta` and `assa`                                               |
| `deta`                 | matches over the ground truth boxes plus the tracked boxes less the matches       |
| `detre`, `detpr`       | matches over the ground truth boxes, and over the tracked boxes                   |
| `assa`                 | mean over the matches: matches of their object and track over the boxes of either |
| `assre`, `asspr`       | the same over the boxes of the object alone, and of the track alone               |
| `loca`                 | mean similarity of the matches, over the thresholds with a match                  |

- **Thresholds** - A pair matches at the thresholds its similarity reaches, 1e-4 of slack
  included. With a `match_distance` of 2 m they reach from 1.9 m down to 0.1 m. Every key but
  `loca` is the mean over the 19 thresholds.
- **Pairing** - A frame pairs its boxes by the largest total of similarity times alignment, what
  an object and a track share over the stream. A track keeps its object where another box lies
  nearer.
- **Localization** - `mota` matches at `match_distance` alone and leaves the distance to `motp`.
  A track 1 m off at a `match_distance` of 2 m keeps a `mota` of 1 and has a `hota` of 0.526.
- **Left out boxes** - A box `Mota` leaves out is paired as any other box, and counts as neither
  a false positive nor a box of its track at the thresholds where it has no match. Where it gets
  the object, the object is a miss at the thresholds above the similarity of the two, and the box
  CLEAR MOT paired with that object is a false positive there, where `Mota` counts a match.
- **Without a match** - `assa`, `assre` and `asspr` are 0 at a threshold without a match.
