"""Score still images with the oval + Canny edge-density and grey-level-spread cues against YOLO car boxes.

Positives = an oval at each labelled car. Negatives = same-sized ovals auto-sampled where no
labelled car is and little foliage is. shortcut: negatives are not hand-checked (an unlabelled car
or shadow can land in one), so accuracy is a rough estimate; replace with hand-marked bays to be exact.
"""
import argparse
import csv
import random
from pathlib import Path

import cv2
import matplotlib
import numpy as np

from src.detector import polygon_masks, vegetation_mask

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_boxes(label_file, w, h):
    boxes = []
    for line in Path(label_file).read_text().split("\n"):
        if line.strip():
            _, x, y, bw, bh = map(float, line.split()[:5])
            boxes.append(((x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h))
    return boxes


def as_bay(b):
    x0, y0, x1, y1 = b
    return {"points": [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]}


def overlaps(a, b, margin=0.1):
    mx, my = margin * (a[2] - a[0]), margin * (a[3] - a[1])
    return not (a[2] + mx < b[0] or b[2] + mx < a[0] or a[3] + my < b[1] or b[3] + my < a[1])


def sample_negatives(boxes, shape, veg, rng, tries=300):
    h, w = shape[:2]
    out = []
    for _ in range(tries):
        if len(out) >= len(boxes):
            break
        t = rng.choice(boxes)
        bw, bh = t[2] - t[0], t[3] - t[1]
        if bw >= w or bh >= h:
            continue
        x0, y0 = rng.uniform(0, w - bw), rng.uniform(0, h - bh)
        c = (x0, y0, x0 + bw, y0 + bh)
        if any(overlaps(c, b) for b in boxes + out):
            continue
        m = polygon_masks([as_bay(c)], shape, oval=0.35)[0]
        if m.sum() and veg[m].mean() < 0.3:
            out.append(c)
    return out


def best_threshold(ed, y):
    ts = np.unique(ed)
    bal = [((ed[y == 1] >= t).mean() + (ed[y == 0] < t).mean()) / 2 for t in ts]
    return float(ts[int(np.argmax(bal))]), float(max(bal))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", default="data/raw/mydata/mydata")
    p.add_argument("--output-dir", default="data/output_mydata")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--yolo-weights", help="fine-tuned YOLO weights; adds a YOLO row (test split only: train was seen)")
    a = p.parse_args(argv)
    out = Path(a.output_dir)
    (out / "examples").mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    model = None
    if a.yolo_weights:
        from ultralytics import YOLO

        from src.yolo_detector import bay_occupied, car_boxes

        model = YOLO(a.yolo_weights)
    rows, cache = [], {}
    for split in ("train", "test"):
        for img_f in sorted((Path(a.data) / "images" / split).glob("*.jpg")):
            im = cv2.imread(str(img_f))
            h, w = im.shape[:2]
            boxes = read_boxes(Path(a.data) / "labels" / split / (img_f.stem + ".txt"), w, h)
            if not boxes:
                continue
            veg = vegetation_mask(im)
            gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
            edges[veg] = 0  # foliage is not a car
            negs = sample_negatives(boxes, im.shape, veg, rng)
            dets = car_boxes(model, im) if model else None
            for label, group in ((1, boxes), (0, negs)):
                for b, m in zip(group, polygon_masks([as_bay(b) for b in group], im.shape, oval=0.35)):
                    rows.append((split, img_f.name, label, b, np.count_nonzero(edges[m]) / max(int(m.sum()), 1),
                                 float(gray[m].std()),
                                 int(bay_occupied(as_bay(b)["points"], dets)) if model else -1))
            cache[img_f.name] = (split, im)
    split_a, y = np.array([r[0] for r in rows]), np.array([r[2] for r in rows]).astype(int)
    ed, sd = np.array([r[4] for r in rows]), np.array([r[5] for r in rows])
    tr = split_a == "train"
    te_, ts_ = best_threshold(ed[tr], y[tr])[0], best_threshold(sd[tr], y[tr])[0]
    # combined score mirrors the video pipeline: either cue reaching its threshold says "car"
    score = np.maximum(ed / te_, sd / ts_)
    thr = 1.0
    with open(out / "samples.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["split", "image", "is_car", "edge_density", "gray_std", "score", "pred_occupied"])
        for r, sc in zip(rows, score):
            wr.writerow([r[0], r[1], r[2], f"{r[4]:.4f}", f"{r[5]:.2f}", f"{sc:.3f}", int(sc >= thr)])
    lines = [f"edge threshold = {te_:.4f}, gray-std threshold = {ts_:.2f} (each best on train); combined = max of the two"]
    for name, sel in (("train", tr), ("test", ~tr)):
        for cue, pred in (("edge only", ed[sel] >= te_), ("gray-std only", sd[sel] >= ts_), ("combined", score[sel] >= thr)):
            yy = y[sel]
            lines.append(f"{name} {cue:13s}: recall={pred[yy == 1].mean():.3f} specificity={(~pred[yy == 0]).mean():.3f} "
                         f"accuracy={(pred == yy).mean():.3f}  (n={sel.sum()})")
    if model:
        yp = np.array([r[6] for r in rows])[~tr]
        yy = y[~tr]
        lines.append(f"test YOLO         : recall={(yp[yy == 1] == 1).mean():.3f} "
                     f"specificity={(yp[yy == 0] == 0).mean():.3f} accuracy={(yp == yy).mean():.3f}  (n={(~tr).sum()})")
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    plt.figure(figsize=(7, 4))
    plt.hist(ed[y == 1], 40, alpha=.6, label="car (labelled)", color="tab:red")
    plt.hist(ed[y == 0], 40, alpha=.6, label="empty (auto-sampled)", color="tab:green")
    plt.axvline(te_, color="k", ls="--", label=f"threshold {te_:.3f}")
    plt.xlabel("edge density inside oval")
    plt.ylabel("count")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "edge_hist.png", dpi=120)
    for name, (split, im) in cache.items():
        if split != "test":
            continue
        for r in rows:
            if r[1] == name:
                m = polygon_masks([as_bay(r[3])], im.shape, oval=0.35)[0]
                ov = im.copy()
                ov[m] = (0, 0, 255) if max(r[4] / te_, r[5] / ts_) >= thr else (0, 200, 0)
                im = cv2.addWeighted(ov, .5, im, .5, 0)
                cv2.rectangle(im, tuple(int(v) for v in r[3][:2]), tuple(int(v) for v in r[3][2:]),
                              (255, 255, 255) if r[2] else (255, 0, 255), 2)
        cv2.imwrite(str(out / "examples" / name), im)


if __name__ == "__main__":
    main()
