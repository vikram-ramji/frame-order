# Notes

`order.py` reads every frame once, finds the shortest path through them, cuts that path
into shots, works out which way each shot plays, and then chooses the order of the shots.
The code is Python with numpy, OpenCV and numba. It runs on the CPU with no network.

## How it works

**1. Features** (`frame_order/features.py`). For each frame, in parallel, it computes:
- a 64-px colour thumbnail, for comparing content;
- nine 96×96 crops at full resolution, for noise and codec texture;
- a few full-frame statistics (high-frequency energy, 8×8 blockiness).

**2. Distance.** The frame distance is the RMS difference of thumbnails, averaged over the
6 most similar cells of a 3×3 grid, plus the RMS difference of the crops. Both terms are
scaled by their median.
- Trimming the cells keeps one region that flickers or moves on its own from swamping
  the rest. This was the biggest single gain on hard clips (TSP adjacency went from 0.946
  to 0.956 on the corpus suite).
- The crop term tells near-identical frames apart by how their noise changes.
- A third term counts the fraction of crop pixels that changed by more than 2 grey
  levels, for each frame's 24 nearest candidates. Consecutive frames share their static
  background almost exactly (same noise, skip blocks). Distant frames that only look
  alike do not, and a moving object changes only the pixels it covers, however large the
  change. This fixed a surveillance clip where the path ran 0→2, jumped to 439, ran back
  down to 3 and then on from 440. Overall it took neighbour accuracy on real footage from
  0.943 to 0.979 (below).
- That term can mislead. On slowly changing synthetic content (Game of Life with fading
  cells), the encoder's B-frame pattern makes frames two apart share more exact pixels
  than frames one apart. A per-video check catches this: if the term often prefers a
  frame's second neighbour over its first, its weight is turned down to zero.

**3. Path** (`frame_order/tsp.py`). This is an open-path TSP. It starts from a greedy
edge matching, then improves the path with 2-opt and Or-opt moves over 12-nearest-neighbour
candidate lists, compiled with numba. On 1,253 frames the search takes about a second.

**4. Shots.** An edge of the path counts as a cut when it is 4× the median of its
neighbouring edges and 3× the median edge of the whole path.

**5. Direction** (`frame_order/arrow.py`). This is where most of the work went. Pixels
alone can't tell forwards from backwards, but lossy codecs can:
- A keyframe is coded fresh, so sharpness steps up at the keyframe and then decays across
  the GOP. The result is a sawtooth that only reads one way.
- A keyframe shares almost no exactly-equal pixels with the frame before it, and many
  with the frame after it, because of skip blocks.
- With B-frames, the first B after a P-frame is blurrier than the last one.
- Encoders put a keyframe on the first frame of every shot.

I measure 15 time series at full resolution: sharpness, blockiness, and differences and
exact-pixel-equality at lags 1 to 4. From them I build features that are antisymmetric
under reversal, `f(reversed) = −f(run)`, and score them with a linear model that has no
intercept. The model scores 48-frame windows and adds them up across the shot, plus a
separate cue for the keyframe at the start of the shot. The window positions are mirrored
(every start `s` also gets `L − 48 − s`), so a reversed shot is cut into exactly the same
windows and always gets exactly the negated score. Without the mirroring, 122 of 192 shot
lengths broke this, and renaming the input files could flip a whole shot. `tests/` covers
it.

**6. Shot order.** A local search over the order and orientation of the shots. It
minimises the cost of joining one shot's last frame to the next shot's first frame, minus
the weighted direction evidence. Each move takes one shot out and puts it back at its best
position and orientation. All positions are priced at once from the joins they add and
remove, so 1,000 shots take under a second.

## How I tested it

I don't have the real test videos, so I built my own. The scripts are in `research/`.
- Clips from Blender open movies (Sintel, Tears of Steel, Elephants Dream; CC BY, ©
  Blender Foundation), plus a few synthetic ffmpeg sources.
- Each clip re-encoded with fixed settings: x264, x265, VP9, MPEG-4, MPEG-2, and
  near-lossless.
- Each clip also re-encoded 12 times with random realistic settings: codec, CRF or
  bitrate, preset, GOP length, B-frames, resolution.

That gives 249 encodes of 13 source clips. The direction model is trained and judged with
leave-one-clip-out cross-validation, so every number below comes from weights that never
saw that clip.

| suite | videos | adjacent pairs correct (either way) | adjacent and forwards | Kendall τ |
| --- | ---: | ---: | ---: | ---: |
| hand-picked mix | 17 | 0.937 | 0.729 | +0.26 |
| random encoder settings | 39 | 0.957 | 0.692 | +0.23 |

Direction alone, per true shot, across 892 shots: 69% for the window model, 64% for the
shot-start cue, and **73% combined**. By codec:

| codec | direction accuracy |
| --- | ---: |
| MPEG-2 / MPEG-4 | ~95–100% |
| VP9 | ~90% |
| x264 with short GOPs or no B-frames | ~75–80% |
| x264 defaults (long GOP, B-frames), x265 | 55–60% |
| near-lossless | 55–65% |

The two tables above were measured before the changed-pixel term was added. The corpus
lives on my own machine, so I haven't re-run them.

### Held-out check on other footage

Everything above uses the same 13 source clips. As a separate check I scored the pipeline on
footage it never saw: eight small public sample clips (OpenCV's sample and test videos,
including a street surveillance clip, a face-tracking clip, a trailer and an old Big Buck
Bunny encode, plus scikit-video's samples). Each clip is decoded as-is and re-encoded
four ways (x264 at two qualities, x265, VP9), giving 40 sets. On top of those are 8
multi-shot mixes cut from disjoint segments of different clips. `research/heldout.py`
downloads, builds and scores all of it.

| 48 held-out sets | adjacent pairs correct | adjacent and forwards | Kendall τ |
| --- | ---: | ---: | ---: |
| before the changed-pixel term | 0.943 | 0.583 | +0.08 |
| now | **0.979** | 0.552 | +0.02 |

27 sets improved, and 8 lost one or two pairs (half of them encodes of the Megamind trailer).
The multi-shot mixes went from 0.963 to 0.973. Forwards and τ hardly moved, and the small
change goes the wrong way. That comes from direction, which these numbers can't settle with
only eight distinct clips: on whole clips the direction model is right 72% of the time
(29 of 40), in line with the 73% above. A shot that flips changes τ a lot.

Synthetic content checks (Game of Life with and without fading, Mandelbrot zoom,
testsrc2), 300 frames each in x264: 0.880 before, 0.890 now.

### Speed and memory

A 1,253-frame 854×480 clip takes 17 s in the container, and 600 frames take 11 s. On a
4-core cloud machine, 4,000 frames at 854×480 take 33 s with a peak of 1.2 GB. The crop
distance and the direction series are computed in chunks, so memory no longer grows with
the length of a shot (before that change, the same run peaked at 5.6 GB).

## Where it still goes wrong

- **Direction on high-quality H.264/H.265 is close to a coin flip.** With long GOPs there
  is rarely a keyframe inside a shot, and the B-frame pattern is weak. A shot that comes
  out backwards keeps its adjacency but loses its τ, which is the gap between the two
  middle columns. I tried several motion cues (optical-flow divergence, vertical
  acceleration, change skewness) and all were at chance on my clips. A learned
  arrow-of-time model on optical flow is the obvious next step. It needs far more footage
  than I had.
- **Shot order across cuts** is chosen only by how well one shot's last frame matches the
  next shot's first. With unrelated shots, that is close to arbitrary. That is why τ stays
  low even when every shot is right.
- **Identical frames** (black leaders, held titles, a paused screen recording) have no
  recoverable order. They come out in whatever order the path search leaves them. A
  screen recording with long static stretches scores 0.55 adjacency.
- **Flicker and strobing** (the Elephants Dream clip with flashing background lights) still
  break the path into pieces (0.73 adjacency), even with the trimmed distance.
- **Cut detection uses fixed ratios.** Fast pans can be cut by mistake. On their own,
  those false cuts are harmless, because the shot search re-joins the pieces, but each
  piece gets its own direction guess.
- **Weak cuts between similar shots.** A cut only counts when the jump is 4× its
  neighbours. In the face-tracking clip, a real jump of about 2.5× goes undetected. The path
  then joins the two halves end to end in the wrong order: almost every neighbour is
  right, but τ is near 0.
- **Memory still grows as N².** The full distance matrix is kept, which is about 100 MB at
  5,000 frames. Much longer videos would need neighbour lists only.
- Everything is tuned on animation and one live-action film. Real archive footage with
  telecine, interlacing or frame-rate conversion may behave differently.

## Things I tried that didn't help

- Hundreds of generic cross-lag features: they overfit (73% at best, against 78% for the
  small set on the same data).
- Gradient boosting instead of the linear model: no better, and it loses exact
  antisymmetry.
- Learning each video's codec "signature" from the top eigenvector of its window
  features: 69%, worse, because the top eigenvector is content, not codec.
- Blurring the crops, or dropping them, for the frame distance: within noise.
