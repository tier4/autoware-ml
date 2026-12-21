---
icon: lucide/route
---

# Tracking Metrics

## TrackingMetricSuite

`TrackingMetricSuite` scores the tracks of a temporal detector. A tracked box is a prediction with
a track id in `instance_ids`, the ground truth boxes carry the object identity in
`gt_instance_ids`.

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
  the values per class. A value is NaN where the count it divides by is zero.

## How the tracking metrics match

Every metric starts from the same gate of a class in a frame: the BEV center distance of every
ground truth and tracked box pair, and the pairs within `match_distance`. They differ in what
they pair and over which frames:

```mermaid
%%{init: {"htmlLabels": false, "flowchart": {"htmlLabels": false, "wrappingWidth": 400}}}%%
flowchart TD
    gate["Gate, per class and frame<br/>within match_distance"]
    clear["CLEAR MOT match<br/>frame by frame"]
    ignored["Unpaired tracked boxes<br/>claim ignored boxes"]
    identity["One pairing per stream<br/>object to track"]
    alignment["One pairing per frame<br/>box to box"]
    mota["Mota"]
    idf1["Idf1"]
    hota["Hota"]

    gate --> clear --> mota
    gate --> identity --> idf1
    gate --> alignment --> hota
    clear --> ignored
    ignored -. left out .-> mota
    ignored -. left out .-> idf1
    ignored -. left out .-> hota
```

| Metric | Pairs            | Looks at                     | Chooses by                          |
| ------ | ---------------- | ---------------------------- | ----------------------------------- |
| `Mota` | boxes, per frame | the frame and the one before | previous pair, then total distance  |
| `Idf1` | object and track | the whole stream             | most frames within reach            |
| `Hota` | boxes, per frame | the whole stream             | total of similarity times alignment |

- **CLEAR MOT match** - An object keeps the track of the previous frame while it stays within
  reach. The other boxes are paired one to one by the smallest total distance.
- **Left out** - A tracked box without a pair claims an ignored box of its class, nearest first
  and in score order as in detection. All three metrics leave these boxes out.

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

### Mota

CLEAR MOT accuracy: one minus the errors over the ground truth boxes. Misses and false positives
outnumber ID switches, so `mota` follows detection.

```mermaid
%%{init: {"htmlLabels": false, "flowchart": {"htmlLabels": false, "wrappingWidth": 400}}}%%
flowchart LR
    fn["Misses"]
    fp["False positives"]
    ids["ID switches"]
    mota["mota = 1 - errors /<br/>ground truth boxes"]
    fn --> mota
    fp --> mota
    ids --> mota
```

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

Identity F1: every object gets at most one track for the whole stream, the one it shares the most
frames with. `idf1` falls with the time an object spends on another track.

```mermaid
%%{init: {"htmlLabels": false, "flowchart": {"htmlLabels": false, "wrappingWidth": 400}}}%%
flowchart LR
    pair["Object and track<br/>paired over the stream"]
    idtp["IDTP<br/>boxes of the pair<br/>within reach"]
    idfn["IDFN<br/>other ground truth boxes"]
    idfp["IDFP<br/>other tracked boxes"]
    idf1["idf1 = 2 IDTP /<br/>(2 IDTP + IDFP + IDFN)"]
    pair --> idtp --> idf1
    pair --> idfn --> idf1
    pair --> idfp --> idf1
```

| Key                    | Meaning                                      |
| ---------------------- | -------------------------------------------- |
| `idf1`, `idf1_<class>` | harmonic mean of `idp` and `idr`             |
| `idp`                  | identity matches over the tracked boxes      |
| `idr`                  | identity matches over the ground truth boxes |

- A track that follows one object from its first frame to its last scores 1.
- A box on a counted object under another track than the paired one is a false positive, even
  next to an ignored box.

### Hota

Higher order tracking accuracy: the geometric mean of a detection and an association accuracy, so
a miss or a false positive and a box on a wrong track cost alike.

```mermaid
%%{init: {"htmlLabels": false, "flowchart": {"htmlLabels": false, "wrappingWidth": 400}}}%%
flowchart TD
    sim["Similarity<br/>1 - distance /<br/>match_distance"]
    match["Matches at a threshold<br/>0.05 to 0.95"]
    deta["deta<br/>matches over all boxes"]
    assa["assa<br/>shared boxes of<br/>object and track"]
    hota["hota = sqrt(deta x assa)<br/>mean over the thresholds"]
    sim --> match
    match --> deta --> hota
    match --> assa --> hota
```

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
  the object, the box CLEAR MOT paired with that object is a false positive at the thresholds
  above its similarity.
