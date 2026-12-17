"""YOLO car detector (the one learned component; everything else in src/ is classical CV).

`train` fine-tunes yolov8n on the YOLO-format car dataset; `car_boxes` runs it on a frame;
`bay_occupied` marks a bay occupied when a detected car box contains the bay's centre.
"""
import argparse
from pathlib import Path

DATA = "data/raw/mydata/mydata"


def train(data=DATA, epochs=30, imgsz=640, project="data/output_yolo", weights="yolov8n.pt"):
    from ultralytics import YOLO

    root = Path(data).resolve()
    yaml = Path(project).resolve() / "mydata.yaml"
    yaml.parent.mkdir(parents=True, exist_ok=True)
    yaml.write_text(f"path: {root.as_posix()}\ntrain: images/train\nval: images/test\nnc: 1\nnames: ['car']\n")
    YOLO(weights).train(data=str(yaml), epochs=epochs, imgsz=imgsz, device="cpu", batch=8, workers=2,
                        project=str(Path(project).resolve()), name="train", exist_ok=True, plots=True)
    return Path(project) / "train" / "weights" / "best.pt"


def car_boxes(model, image, conf=0.25, imgsz=640):
    """[(x0, y0, x1, y1), ...] pixel boxes of detected cars."""
    r = model.predict(image, conf=conf, imgsz=imgsz, device="cpu", verbose=False)[0]
    return [tuple(float(v) for v in b) for b in r.boxes.xyxy.tolist()]


def bay_occupied(bay_points, boxes):
    """True if a detected car box contains the bay centre (the oval always sits on the centre)."""
    cx = sum(p[0] for p in bay_points) / len(bay_points)
    cy = sum(p[1] for p in bay_points) / len(bay_points)
    return any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in boxes)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="fine-tune YOLO on the car dataset")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=640)
    a = ap.parse_args()
    print("best weights:", train(epochs=a.epochs, imgsz=a.imgsz))
