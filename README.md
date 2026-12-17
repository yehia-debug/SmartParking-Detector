# Smart Parking Occupancy Counter

Detects which marked parking bays are occupied in video from a fixed, high camera. Put a video in `data/raw`, run the
launcher, and get an annotated review video plus a per-bay occupancy log.

![Occupancy review: red bays are occupied, green bays are vacant, cyan boxes are detected cars](docs/demo.gif)

## How it works

1. **Frame extraction.** Each video is sampled at a fixed interval (one frame per second by default).
2. **Tiled detection.** Each frame is split into a 2×2 grid of overlapping tiles, and a fine-tuned YOLOv8n car detector
   runs on each tile at 1280 px. Tiling keeps small cars in 4K frames detectable.
3. **Bay decision.** A bay is occupied when a detected car box contains the bay centre.
4. **Output.** A review video and a CSV log are written for each input video.

## Quick start

1. Install [Python 3.10 or newer](https://www.python.org/downloads/). On Windows, tick **Add python.exe to PATH** in the installer.
2. Download this repository (**Code** > **Download ZIP**) and unzip it.
3. Copy your video (`.mp4`) into `data/raw`.
4. Start the analysis:
   - **Windows:** double-click `run.bat`.
     If Windows shows "Windows protected your PC", choose **More info** > **Run anyway**.
   - **macOS / Linux:** run `sh run.sh` in a terminal in the project folder.

The first run installs the dependencies, which takes a few minutes.

## Output

For each video `<name>.mp4` in `data/raw`, results are written to `data/output_yolo_frames/<name>/`:

| File | Contents |
|---|---|
| `review.mp4` | The video with bays coloured by state and detected cars boxed. Played at 2 frames per second. |
| `occupancy_yolo.csv` | One row per analysed frame and bay: `time_s`, `bay_id`, `occupied` (1 = occupied, 0 = vacant). |

## Options

Run the launcher with extra arguments, for example `run.bat --every 0.0334` or `sh run.sh --input path/to/video.mp4`.

| Option | Default | Meaning |
|---|---|---|
| `--input` | every `.mp4` in `data/raw` | One or more videos to analyse |
| `--every` | `1.0` | Seconds between analysed frames. `0.0334` analyses every frame of a 30 fps video (slow: roughly 20 minutes per 30-second clip on a CPU). |
| `--video-fps` | `2.0` | Playback speed of `review.mp4` |
| `--rois` | `data/raw/bays_fitted.json` | Bay polygons (four corner points per bay) |
| `--grid` | `2` | Tiles per side; `1` runs on the whole frame |
| `--imgsz` | `1280` | YOLO input size |
| `--conf` | `0.25` | Minimum detection confidence |

## Requirements for your video

- A fixed camera filmed from above, with the whole car park in view.
- A bay file that matches the camera. The included `data/raw/bays_fitted.json` is calibrated to the sample clip `lot.mp4`.
  For a different car park, the bay polygons must be redefined for that camera; otherwise occupancy readings will not be meaningful.

## Model

The detector is YOLOv8n, fine-tuned on a labelled car dataset (`src/yolo_detector.py`). The trained weights are in
`data/output_yolo/train/weights/best.pt`. To retrain, place the dataset in `data/raw/mydata` and run
`python -m src.yolo_detector --epochs 30` (about one hour on a CPU).

## Results

On a labelled still-image test split the detector reaches **99.6%** per-bay accuracy. This figure is optimistic: the same
test images were used to choose the checkpoint. No accuracy has yet been measured on video, as the sample clip has no hand labels.

## Limitations

- **Flicker.** Each frame is judged on its own with no temporal smoothing, so readings can change between frames.
- **Camera drift.** The bay polygons are fixed. The camera moves by up to about 50 px in the sample clip, so a bay can be read against a neighbouring car.
- **Camera distance.** The sample camera is high and far from the cars, so cars are small in the frame. A closer, higher-resolution camera may
  resolve most of these issues; this has not been tested.
- **Dark cars.** Dark vehicles are sometimes missed.
- **Double counting.** A car on the seam between two tiles can be detected twice. Bay readings are unaffected, but box totals are inflated.

## Classical pipeline (set aside)

An earlier version used background subtraction (MOG2), Canny edge density and grey-level spread inside an oval at each
bay. It reached 80.7% on the still-image test split, below the detector, and is no longer part of the run. Its code remains in
`src/cli.py`, `src/detector.py` and `src/tracker.py`.

## Project structure

```text
src/
  yolo_frames.py      # Video -> frames -> tiled detection -> occupancy CSV and review video
  yolo_detector.py    # Fine-tuning, car detection, bay occupancy rule
  rows.py             # Row fitting used to build the bay file
  eval_stills.py      # Still-image evaluation
  holdout.py          # Leave-one-scene-out evaluation (unfinished)
  detector.py, tracker.py, cli.py   # Classical pipeline (set aside)
tests/                # Unit tests
data/raw/             # Input videos and bay file
data/output_yolo/     # Trained weights
docs/demo.gif         # Demo
```

## Development

```
python -m pytest -q       # tests
python -m ruff check .    # lint
```

## License

[MIT](LICENSE)
