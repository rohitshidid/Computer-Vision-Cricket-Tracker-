# Cricket Ball Tracker

Computer-vision tracker for a **side-on** camera. Detects the ball by colour,
draws its path in realtime, finds the bounce point, and classifies the delivery
**length**: Yorker / Full / Good length / Back of length / Short (or Full toss).

Works on recorded video **and** a live webcam.

**🎥 Demo Video:** [Watch the tracker in action](https://drive.google.com/file/d/1xz45KZAf9MEDz28wyRmJddk3lYsEBcab/view?usp=sharing)

## How it works

1. **Detect** — blur → HSV colour mask → clean up → take the **largest** colour
   blob → radius from min-enclosing-circle, centroid from image moments
   (`detector.py`). Follows the [pyimagesearch ball-tracking method](https://pyimagesearch.com/2015/09/14/ball-tracking-with-opencv/).
2. **Track** — centroids are chained into a path per delivery, with a tapering
   deque trail for the live overlay (`trajectory.py`, `main.py`).
3. **Bounce** — the lowest point of the path (max image-y, lightly smoothed) is the bounce.
4. **Length** — a one-time **homography** maps that bounce pixel to metres on the
   ground, measured from the batsman's stumps, then binned into a length zone
   (zones in `config.py`).

Single camera = 2D. The trick that makes length work: at the bounce the ball is
*on the ground*, so the ground-plane homography is valid exactly there.

## Setup

```bash
pip install -r requirements.txt
```

## 1. Calibrate (once per camera position)

Click the 4 pitch corners so the tracker knows real-world distances.

```bash
python calibrate.py --source clip.mp4     # or: --source 0   for a live webcam
```

Click order: **batsman crease near → bowler crease near → bowler crease far → batsman crease far**, then press **Enter**. Saves `calibration.json`.

## 2. Tune the ball colour (recommended)

Colour detection depends on the actual ball **and** your lighting, so the
built-in presets often miss. The tuner lets you dial it in and *see* the mask.

```bash
python tune.py --source 0          # live webcam
python tune.py --source clip.mp4   # recorded video (loops)
```

- **Click the ball** → it auto-samples the colour and centres the sliders on it.
- Left pane = camera (green circle = locked ball). Right pane = **mask**
  (white = matched pixels). Goal: only the ball is white.
- Adjust the HSV sliders until specks/background disappear.
- Press **s** → saves `color_profile.json`. Press **q** to quit.

`main.py` auto-loads `color_profile.json` if present.

### Tuning tips

- Orange/red balls are bright + saturated → keep **Slow ≥ 100** to drop pale
  background pixels.
- Still catching random points in the air? The mask shows scattered white specks.
  Raise `Slow` / `Vlow`, or bump `MIN_RADIUS` in `config.py`. The detector already
  takes the *largest* blob, so a clean mask matters most.
- Ball in shadow drops out? It got darker — re-click it in that lighting, or lower
  `Vlow`. A partly-occluded ball is fine now (largest contour + hole-filling handle it).

## 3. Run

```bash
# uses color_profile.json automatically if you ran tune.py
python main.py --source clip.mp4 --calib calibration.json

# live webcam (index 0)
python main.py --source 0 --calib calibration.json

# skip tuning and use a built-in preset instead
python main.py --source clip.mp4 --color orange --calib calibration.json

# also write an annotated video
python main.py --source clip.mp4 --save out.mp4
```

Press **q** to quit, **m** to toggle the mask view (debug detection). Each
classified delivery is printed and the latest result is overlaid on the video.

**Ball colour:** a tuned `color_profile.json` (from `tune.py`) wins. Otherwise
`--profile <file>` for a saved profile, or `--color` with a built-in preset:
`red`, `orange`, `white`, `pink`.

## Tuning (`config.py`)

- `BALL_COLORS` — HSV ranges. If detection is flaky, this is the first thing to adjust.
- `MIN/MAX_BALL_AREA`, `MIN_CIRCULARITY` — reject specks, big blobs, non-round shapes.
- `MAX_GAP_FRAMES`, `MIN_TRACK_POINTS` — how a single delivery is segmented.
- `LENGTH_ZONES` — the metre thresholds for each length label.

## Limitations / notes

- **Realtime needs FPS.** A pace ball is ~39 m/s. A 30 fps phone gives huge
  motion blur and only a handful of points per delivery. Use **120/240 fps slow-mo**
  (most phones have it) for clean tracking of fast bowling.
- **Lighting/background.** Colour thresholding wants the ball to contrast the
  background. Re-tune `BALL_COLORS` per ground/lighting. Red ball on a red-brick
  background will struggle — switch to a YOLO detector later if needed.
- **Full toss / no-bounce** detection is a heuristic (no clear bounce seen). A
  single 2D camera can't always tell a low full toss from a yorker — keep the
  camera square to the pitch for best results.
- This classifies **length only** (what you picked). Speed, line, and swing/turn
  are separate add-ons — the path data is already captured if you want them next.

## Files

| File | Role |
|------|------|
| `config.py`     | All tunables: colours, sizes, pitch geometry, length zones |
| `detector.py`   | HSV ball detection |
| `trajectory.py` | Path, bounce detection, length classification |
| `calibrate.py`  | Click 4 corners -> `calibration.json` |
| `tune.py`       | Live HSV tuner -> `color_profile.json` |
| `main.py`       | Run the tracker on video or webcam |
| `selftest.py`   | Headless pipeline check (no camera/display needed) |
