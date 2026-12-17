"""Split a parking video into frames, run the YOLO car detector on each frame, and log bay occupancy.

    python -m src.yolo_frames --input data/raw/lot.mp4 --rois data/raw/bays_fitted.json

Writes frames to data/frames/<video name>/, annotated frames to data/output_yolo_frames/annotated/,
and occupancy to data/output_yolo_frames/occupancy_yolo.csv (time_s, bay_id, occupied).
"""
import argparse
import csv
from pathlib import Path

import cv2

from src.detector import load_bays
from src.yolo_detector import bay_occupied, car_boxes

WEIGHTS = "data/output_yolo/train/weights/best.pt"
GREEN, RED = (0, 200, 0), (0, 0, 230)


def extract_frames(video, out_dir, every_sec):
    """Save one JPEG every `every_sec` seconds. Returns [(time_s, path), ...]."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(fps * every_sec))
    frames, idx = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            t = idx / fps
            path = out_dir / f"frame_{t:08.2f}.jpg"
            cv2.imwrite(str(path), frame)
            frames.append((t, path))
        idx += 1
    cap.release()
    return frames


def tiled_boxes(model, img, conf, imgsz, grid=2, overlap=160):
    """Run YOLO on a grid x grid split of the frame (tiles overlap so cars on a seam are seen whole)."""
    h, w = img.shape[:2]
    tw, th = w // grid + overlap, h // grid + overlap
    boxes = []
    for ty in range(grid):
        for tx in range(grid):
            x0 = min(tx * (w // grid), w - tw)
            y0 = min(ty * (h // grid), h - th)
            for x_0, y_0, x_1, y_1 in car_boxes(model, img[y0:y0 + th, x0:x0 + tw], conf, imgsz):
                boxes.append((x_0 + x0, y_0 + y0, x_1 + x0, y_1 + y0))
    return boxes


def main(argv=None):
    ap = argparse.ArgumentParser(description="video -> frames -> YOLO -> bay occupancy")
    ap.add_argument("--input", required=True)
    ap.add_argument("--rois", default="data/raw/bays_fitted.json")
    ap.add_argument("--weights", default=WEIGHTS)
    ap.add_argument("--every", type=float, default=1.0, help="seconds between analysed frames")
    ap.add_argument("--imgsz", type=int, default=1280, help="YOLO input size; 640 misses small cars in 4K frames")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--grid", type=int, default=2, help="split each frame into grid x grid tiles (1 = whole frame)")
    ap.add_argument("--output-dir", default="data/output_yolo_frames")
    a = ap.parse_args(argv)

    from ultralytics import YOLO

    name = Path(a.input).stem
    out = Path(a.output_dir)
    (out / "annotated").mkdir(parents=True, exist_ok=True)
    bays = load_bays(a.rois)
    model = YOLO(a.weights)
    frames = extract_frames(Path(a.input), Path("data/frames") / name, a.every)

    with open(out / "occupancy_yolo.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "bay_id", "occupied"])
        for i, (t, path) in enumerate(frames):
            img = cv2.imread(str(path))
            boxes = tiled_boxes(model, img, a.conf, a.imgsz, grid=a.grid)
            for bay in bays:
                occ = bay_occupied(bay["points"], boxes)
                w.writerow([f"{t:.2f}", bay["id"], int(occ)])
                cv2.polylines(img, [bay["points"]], True, RED if occ else GREEN, 3)
            for x0, y0, x1, y1 in boxes:
                cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), (255, 255, 0), 2)
            cv2.imwrite(str(out / "annotated" / path.name), img)
            print(f"{i + 1}/{len(frames)} t={t:.1f}s cars={len(boxes)}", flush=True)
    print("wrote", out / "occupancy_yolo.csv")


if __name__ == "__main__":
    main()
