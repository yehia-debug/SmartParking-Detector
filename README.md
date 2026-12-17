# Smart Parking Occupancy Counter

Decides which marked parking bays are occupied, from video of a car park filmed by a fixed camera. It runs locally and
handles only the video you give it. A fine-tuned YOLOv8n car detector runs on each frame, split into overlapping tiles so small
cars are found, and a bay counts as occupied when a detected car contains the bay centre.

**Key result:** the YOLO car detector scores 99.6% on a labelled still-image test split. This is optimistic; see
[Limitations and challenges](#limitations-and-challenges). The drone clip has no hand labels, so there is no accuracy figure for it yet.

## Demo

![Last output on the lot.mp4 drone clip: red bays are occupied, green are vacant, cyan boxes are detected cars](docs/demo.gif)

## Quick start

1. Install [Python 3.10 or newer](https://www.python.org/downloads/).
   On Windows, tick **Add python.exe to PATH** in the installer.
2. On this GitHub page, click **Code** > **Download ZIP**, then unzip it.
3. Put your video in `data/raw`. It should come from a fixed, high camera that sees the whole lot. The bay file
   `data/raw/bays_fitted.json` is calibrated to the drone clip `lot.mp4`; for your own video you need your own bay file
   (see [Limitations](#limitations-and-challenges)).
4. Start it:
   - **Windows:** double-click `run.bat`. It analyses every `.mp4` in `data/raw`. The window stays open at the end.
     If Windows shows "Windows protected your PC", click **More info** > **Run anyway**.
   - **Mac / Linux:** run `sh run.sh` in a terminal in this folder.
5. Find the output video in `data/output_yolo_frames/<video name>/review.mp4`.

The first start downloads the requirements and takes a few minutes.

**Outputs** (per video, in `data/output_yolo_frames/<video name>/`):
- `review.mp4`: the video with each analysed frame annotated. Red bays are occupied, green are vacant, cyan boxes are detected cars.
- `occupancy_yolo.csv`: time in seconds, bay ID, occupied (1) or vacant (0), for each analysed frame.

By default one frame per second is analysed, and `review.mp4` plays at 2 frames per second. To analyse every frame (slow: about
20 minutes on a CPU for a 30-second clip), run `run.bat` with the video path and `--every 0.0334`, for example `run.bat --every 0.0334` (Windows) or
`sh run.sh --every 0.0334` (Mac / Linux). To analyse one specific file, add `--input path/to/video.mp4`. Extracted frames go to `data/frames/`, which can get large.

**Retraining the detector** needs the labelled car dataset in `data/raw/mydata` (not included): `python -m src.yolo_detector --epochs 30`.

## Limitations and challenges

**Limitations**
- **Flicker.** We wanted stable readings. Each frame is judged on its own with no smoothing, so readings flicker between frames.
  Not solved. The classical pipeline's smoothing was set aside with that approach.
- **Camera drift.** We wanted bays to follow the camera. The drone moves by up to about 50 px and the bay file is fixed, so a bay can be
  read against a neighbouring car. Not solved.
- **Camera distance.** The camera is high and far from the cars, so they are small in the frame. A closer, higher-resolution video may fix
  most of these issues; this has not been tested.
- **Accuracy.** YOLO scored 99.6% on a labelled still-image test split, but the same images were used to choose the checkpoint, so the
  score is optimistic. The drone clip has no hand labels, so its accuracy is unknown.

**Challenges**
- **Small and dark cars.** We wanted every car found in 4K frames. Whole-frame detection at 640 px missed many. Splitting each frame into
  overlapping 2×2 tiles at 1280 px helped, but dark cars are still sometimes missed. Worked around.
- **False boxes on road markings.** Whole-frame detection at 1280 px boxed road arrows and lane lines. Tiling removed most of them. Solved.
- **Double counting at tile seams.** A car on the edge between two tiles can be detected twice, which inflates box totals. Bay readings are
  not affected, because a bay only needs one car box over its centre. Worked around.
- **Classical pipeline.** Background subtraction with edge density reached 80.7% on the still-image test split, below YOLO, so it was set
  aside. Its code is kept but is not part of the run. Dropped.

## License

[MIT](LICENSE)
