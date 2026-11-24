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
intercept. A reversed run therefore always gets exactly the negated score. The model
scores 48-frame windows and adds them up across the shot, plus a separate cue for the
keyframe at the start of the shot.

**6. Shot order.** A local search over the order and orientation of the shots. It
minimises the cost of joining one shot's last frame to the next shot's first frame, minus
the weighted direction evidence.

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

A 1,253-frame 854×480 clip takes 17 s in the container, and 600 frames take 11 s.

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
- **Memory grows as N².** The full distance matrix is kept, which is about 100 MB at 5,000
  frames. Much longer videos would need neighbour lists only.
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
