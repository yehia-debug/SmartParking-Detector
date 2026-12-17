"""Leave-one-scene-out test for the YOLO detector.

For each of the 6 scenes: train a fresh yolov8n on the other 5 scenes, then score it on the held-out scene
(car recall + empty-oval specificity, same sampling as eval_stills). Uses the last checkpoint, so the
held-out scene is never used to pick a model. shortcut: fixed epochs, no tuning, CPU only.
"""
import argparse
import csv
import random
import re
from pathlib import Path

import cv2
from ultralytics import YOLO

from src.detector import vegetation_mask
from src.eval_stills import as_bay, read_boxes, sample_negatives
from src.yolo_detector import bay_occupied, car_boxes

DATA = Path("data/raw/mydata/mydata")
OUT = Path("data/output_holdout")


def scene_of(path):
    return int(re.match(r"(\d+)", path.name).group(1))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--imgsz", type=int, default=640)
    a = p.parse_args(argv)
    imgs = sorted(DATA.glob("images/*/*.jpg"))
    scenes = sorted({scene_of(f) for f in imgs})
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in scenes:
        fold = (OUT / f"scene_{s}").resolve()
        fold.mkdir(parents=True, exist_ok=True)
        tr = [f for f in imgs if scene_of(f) != s]
        te = [f for f in imgs if scene_of(f) == s]
        (fold / "train.txt").write_text("\n".join(f.resolve().as_posix() for f in tr))
        (fold / "val.txt").write_text("\n".join(f.resolve().as_posix() for f in te))
        yaml = fold / "data.yaml"
        yaml.write_text(f"train: {(fold / 'train.txt').as_posix()}\nval: {(fold / 'val.txt').as_posix()}\n"
                        "nc: 1\nnames: ['car']\n")
        best = fold / "train" / "weights" / "last.pt"
        done = fold / "done"  # last.pt alone also exists for an interrupted fold
        if not done.exists():
            if best.exists():
                YOLO(str(best)).train(resume=True)
            else:  # val=False: no per-epoch selection on the held-out scene
                YOLO("yolov8n.pt").train(data=str(yaml), epochs=a.epochs, imgsz=a.imgsz, device="cpu", batch=8,
                                         workers=2, project=str(fold), name="train", exist_ok=True,
                                         plots=False, val=False)
            done.touch()
        model = YOLO(str(best))
        rng = random.Random(0)
        pos, neg = [], []
        for f in te:
            im = cv2.imread(str(f))
            h, w = im.shape[:2]
            boxes = read_boxes(DATA / "labels" / f.parent.name / (f.stem + ".txt"), w, h)
            if not boxes:
                continue
            dets = car_boxes(model, im, imgsz=a.imgsz)
            pos += [bay_occupied(as_bay(b)["points"], dets) for b in boxes]
            negs = sample_negatives(boxes, im.shape, vegetation_mask(im), rng)
            neg += [bay_occupied(as_bay(b)["points"], dets) for b in negs]
        rec = sum(pos) / len(pos)
        spec = 1 - sum(neg) / len(neg)
        acc = (sum(pos) + (len(neg) - sum(neg))) / (len(pos) + len(neg))
        rows.append((s, len(te), len(pos), len(neg), rec, spec, acc))
        print(f"scene {s}: cars={len(pos)} empty={len(neg)} recall={rec:.3f} specificity={spec:.3f} "
              f"accuracy={acc:.3f}", flush=True)
    with open(OUT / "results.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["scene", "images", "cars", "empty", "recall", "specificity", "accuracy"])
        wr.writerows([(s, n, c, e, f"{r:.3f}", f"{sp:.3f}", f"{ac:.3f}") for s, n, c, e, r, sp, ac in rows])
    mean = [sum(r[i] for r in rows) / len(rows) for i in (4, 5, 6)]
    summary = (f"mean over {len(rows)} held-out scenes: recall={mean[0]:.3f} specificity={mean[1]:.3f} "
               f"accuracy={mean[2]:.3f}")
    (OUT / "summary.txt").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
