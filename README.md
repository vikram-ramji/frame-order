# Frame order

My solution to [Grist's frame order puzzle](https://github.com/gristlabs/frame-order):
given a folder of shuffled video frames, print them back in their original order.

It finds the shortest path through the frames, splits that path into shots, works out
which way each shot plays from traces left by the video codec, and then puts the shots
in order. It runs on the CPU, offline, in a few seconds per video.

| Measured on clips the model never saw | |
| --- | ---: |
| Neighbouring frames placed next to each other (48 held-out videos of real footage) | **97.9%** |
| Shots played in the right direction (892 shots, cross-validated) | **73%** (chance is 50%) |
| Runtime, 1,253 frames at 854×480 | 17 s |

[NOTES.md](NOTES.md) covers what I tried, the full results and where it still goes wrong.

## Run

```
docker build -t frame-order .
docker run --rm --network none -v /path/to/video/:/frames:ro frame-order
```

It prints every `.png` name in the folder exactly once, one per line. To run it without
Docker, use Python 3.12: `pip install -r requirements.txt`, then `python order.py <dir>`.

## How it works

1. **Features.** For each frame, in parallel: a small colour thumbnail, nine
   full-resolution crops, and a few sharpness and blockiness statistics.
2. **Distance.** Thumbnail difference on a 3×3 grid, keeping the 6 most similar cells so
   a flickering region can't dominate, plus the difference between the crops, so
   near-identical frames are told apart by their noise, plus the fraction of crop pixels
   that changed at all, so frames that merely look alike aren't mistaken for neighbours.
3. **Path.** An open-path TSP: a greedy start, then 2-opt and Or-opt moves compiled with
   numba.
4. **Shots.** The path is cut wherever one step is much longer than the steps around it.
5. **Direction.** Lossy codecs aren't time-symmetric. Sharpness steps up at each keyframe
   and decays after it, and later frames copy pixels exactly from earlier ones. A linear
   model reads these traces. It is built so that reversing a shot exactly negates its
   score.
6. **Shot order.** A search over the order and direction of the shots. It balances how
   well the shots join against the direction evidence.

## Layout

| Path | What it is |
| --- | --- |
| `order.py` | Entry point: lists the frames, prints the order |
| `frame_order/features.py` | Frame features and the distance matrix |
| `frame_order/tsp.py` | Shortest-path search (numba) |
| `frame_order/arrow.py` | Direction features and scoring |
| `frame_order/pipeline.py` | Shots, direction and shot order, plus tuned parameters |
| `frame_order/arrow_w48.npy` | Trained direction weights |
| `research/` | Scripts that built the test data, trained the model and scored everything |

## Reproducing the experiments

The scripts in `research/` keep their data in `research/work/`, or in the folder named by
`FRAME_WORK`. They need `pip install -r research/requirements.txt` on top of the runtime
requirements. None of the footage is committed. I used clips from the Blender
Foundation's open movies (Sintel, Tears of Steel, Elephants Dream; CC BY), cut with
ffmpeg. Put whole clips in `work/videos/` and short excerpts in `work/masters/`, then run:

```
python make_sets.py          # shuffled frame folders and ground truth, one per encoding
python gen_corpus.py 12      # 12 random re-encodings per clip, straight to features
python cache.py              # cache features for the frame folders
python train2.py 48          # cross-validate and train the direction model
python evalsuite.py corpus   # score the full pipeline with leave-one-clip-out weights
```

`score.py <set> <order-file>` scores a single run of `order.py`.

The held-out check needs no footage of your own. It downloads small public sample clips
and needs ffmpeg:

```
python heldout.py build      # download, re-encode and shuffle (a few minutes)
python heldout.py eval       # score the current code on all 48 sets
```

Regression tests: `python -m pytest tests` (about 15 seconds).
