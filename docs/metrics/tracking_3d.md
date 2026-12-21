---
icon: lucide/route
---

# Tracking Metrics

`TrackingMetricSuite` scores the tracks of a temporal detector. A tracked box is a prediction with a track id in `instance_ids`, and the ground truth boxes carry the object identity in `gt_instance_ids`. A box with a negative track id is one the model does not track, it leaves the evaluation. The suite groups the scored frames by stream, as in [Boxes a stream has not observed](detection_3d.md#boxes-a-stream-has-not-observed), so a scene split between two batch positions is two streams, orders every stream by the timestamp of its frames, refuses a stream that holds two frames of one timestamp, and matches the tracked boxes from `score_threshold` on to the observed ground truth boxes of their class by BEV center distance up to `match_distance`. The pair of an object in the previous frame of its stream carries over while it stays within that distance, the remaining boxes are matched one to one by the smallest total distance (CLEAR MOT). `TrackingMatcher` gates the boxes of a class in a frame, runs this pairing and decides the ignored box claims below. A tracked box left unmatched that claims an ignored ground truth box of its class, one the stream has not observed yet or one beyond the distance of its class, nearest first and in score order as the detection suites claim, counts as neither a match nor a false positive. A tracked box beyond the distance of its class leaves. A query decodes into one box of its best class, so a track has at most one box per frame, and the suite refuses a frame that gives a track two. A label outside the class list is refused, and so are a component with a filter and range windows, since the suite matches every stream whole and reports no filtered or range slices.

Its `Mota` component reports `mota`, one minus the misses, false positives and ID switches over the ground truth boxes, with `motp`, `recall`, `precision`, `id_switches`, `fragmentations`, `id_switches_per_gt_track` and `num_gt`, and `mota_<class>`, `motp_<class>` and `id_switches_<class>` for every class with ground truth. `motp` is the mean BEV center distance of the matches in meters, so lower is better, unlike `mota`. It averages over every match, so a class with many matches weighs more than one with few, and it is NaN without a match, which a class with ground truth can be. An ID switch is a match whose track differs from the last track of its object, a fragmentation is a match of an object that was matched before but not in its previous frame. `mota_best` is the best MOTA over `score_threshold` and the `sweep_score_thresholds`, with its threshold in `mota_best_score_threshold` (NaN without ground truth), so it does not depend on the score calibration.

Its `Idf1` component reports `idf1`, `idp` and `idr`, and `idf1_<class>` for every class with ground truth. Where CLEAR MOT pairs the boxes frame by frame, IDF1 pairs the objects and the tracks of a class one to one over a whole stream, with the largest number of frames in which a box of the object and a box of the track lie within `match_distance`. Those boxes are the identity matches. `idr` is their share of the ground truth boxes, `idp` their share of the tracked boxes and `idf1` the harmonic mean of both, twice the matches over the ground truth boxes plus the tracked boxes. A track that follows one object from its first frame to its last scores 1, and an object split between two tracks keeps the longer one, so IDF1 falls with the time an object spends on a wrong track, where an ID switch counts once however long the wrong track lasts. A tracked box that is no identity match is a false positive, unless `Mota` leaves it out: the CLEAR MOT match of its frame gives it no ground truth box and it claims an ignored box, as above. A box on a counted object under another track than the paired one therefore stays a false positive next to an ignored box. The metrics read the tracked boxes from `score_threshold` on and are NaN where the count they divide by is zero, so `idf1` is 0 for tracks without ground truth and NaN without any box.

Its `Hota` component reports `hota`, `deta`, `assa`, `detre`, `detpr`, `assre`, `asspr` and `loca`, and `hota_<class>` for every class with ground truth. The similarity of a ground truth and a tracked box is one minus their BEV center distance over `match_distance`, 1 at no distance and 0 from `match_distance` on. At a localization threshold a pair of boxes matches from that similarity on, where a similarity up to 1e-4 below a threshold reaches it, and every metric but `loca` is the mean over the thresholds 0.05 to 0.95 in steps of 0.05, so with a `match_distance` of 2 m the matches reach from 1.9 m down to 0.1 m. `deta` is the matches over the ground truth boxes plus the tracked boxes less the matches, `detre` their share of the ground truth boxes and `detpr` their share of the tracked boxes. The association accuracy of a match is the matches of its object and its track over the boxes of either in the stream, `assa` is its mean over the matches, and `assre` and `asspr` take the boxes of the object and of the track alone. `hota` is the geometric mean of `deta` and `assa` at every threshold, so a miss or a false positive and a box on a wrong track cost alike, where MOTA is led by detection and IDF1 by association. MOTA counts an ID switch once however long the wrong track lasts, the association accuracy falls with the time an object spends off its main track. MOTA also matches at `match_distance` alone and leaves the localization to `motp`, where `hota` itself falls with the distance of a track from its object: a track 1 m off at a `match_distance` of 2 m keeps a `mota` of 1 with a `motp` of 1.0 and has a `hota` of 0.526. `loca` is the mean similarity of the matches, averaged over the thresholds with a match. The overall values sum the counts of every class and stream at a threshold, as `Mota` and `Idf1` do, so `hota` is not the mean of `hota_<class>`. A frame pairs the boxes of a class one to one with the largest total similarity, each weighed by the share of their frames in which the object and the track lie near each other over the stream, so a track keeps its object where another box lies nearer. A tracked box `Mota` leaves out, as above, is paired as any other box, so the pairing is that of the stream without its ignored boxes: it can give a left out box the object that CLEAR MOT carried over to another track. At a threshold where the box has no match it counts as neither a false positive nor a box of its track. A frame has one pairing for every threshold, so where a left out box gets the object, the object is a miss at the thresholds above the similarity of the two and the box CLEAR MOT paired with it is a false positive there, where `Mota` counts a match. The metrics read the tracked boxes from `score_threshold` on and are NaN where the count they divide by is zero. The association metrics are 0 at a threshold without a match.

## How the tracking metrics match

Every tracking metric starts from the same gate of a class in a frame: the BEV center distance of
every ground truth and tracked box pair, and the pairs within `match_distance`. The metrics differ
in what they pair, over which frames, and by what they choose among the pairs within reach:

```mermaid
flowchart TD
    frame["Frame of a stream<br/>tracked boxes from score_threshold on"]
    gate["Gate, per class and frame<br/>distance, pairs within reach, similarity"]
    clear["CLEAR MOT match, frame by frame<br/>previous pair first, then smallest total distance"]
    ignored["Unpaired tracked boxes claim ignored boxes<br/>greedy in score order, as in detection"]
    identity["One pairing per stream, object to track<br/>most frames with both boxes within reach"]
    alignment["One pairing per frame, box to box<br/>largest total of similarity times alignment"]
    mota["Mota<br/>counts the pairs of every frame"]
    idf1["Idf1<br/>counts the boxes within reach of a paired object and track"]
    hota["Hota<br/>counts the pairs at every similarity threshold they reach"]

    frame --> gate --> clear --> ignored
    clear --> mota
    gate --> identity --> idf1
    gate --> alignment --> hota
    ignored --> mota
    ignored --> idf1
    ignored --> hota
```

| Metric | Pairs            | Looks at                     | Chooses by                          |
| ------ | ---------------- | ---------------------------- | ----------------------------------- |
| `Mota` | boxes, per frame | the frame and the one before | previous pair, then total distance  |
| `Idf1` | object and track | the whole stream             | most frames within reach            |
| `Hota` | boxes, per frame | the whole stream             | total of similarity times alignment |

- **`Mota`** - An object keeps the track of the previous frame while it stays within reach, even
  where another tracked box lies nearer. The pairs of a frame depend on no later frame.
- **`Idf1`** - Every object gets at most one track for the whole stream. A box on another track
  is a miss and that tracked box a false positive, however near the two lie.
- **`Hota`** - The alignment of an object and a track is what they share over the stream, so a
  track keeps its object where another box lies nearer. A frame has one pairing, and a pair
  matches at the localization thresholds its similarity reaches.

All three leave out the tracked boxes that claim an ignored box after the CLEAR MOT match, so a
box is left out of all of them or of none. `Mota` and `Idf1` match at `match_distance` alone,
`Hota` at 19 similarity thresholds within it.

How the matching differs from [the detection metrics](detection_3d.md#how-the-detection-metrics-match):

| Matching      | Detection                              | Tracking                            |
| ------------- | -------------------------------------- | ----------------------------------- |
| Assignment    | greedy, the highest score claims first | one to one with the best total      |
| Score         | orders the claims of every prediction  | keeps the boxes from a threshold on |
| Identity      | none                                   | track ids and instance ids          |
| Frames        | each on its own                        | in time order, per stream           |
| Cost          | center or corner distance              | center distance                     |
| Thresholds    | several distances, a match for each    | one match distance                  |
| Classes       | per class or class agnostic            | per class                           |
| Ignored boxes | claimed after the counted boxes        | claimed after the CLEAR MOT match   |
