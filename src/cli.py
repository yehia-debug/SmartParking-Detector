"""Command line: interactive bay calibration and video processing.

    python -m src.cli --input data/raw/lot.mp4 --calibrate     # click 4 corners per bay
    python -m src.cli --input data/raw/lot.mp4 --debug         # annotate, log, chart
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from src.detector import BayDetector, Stabilizer, load_bays, save_bays, tile_row
from src.rows import refit_bays
from src.tracker import OccupancyLog, OccupancyTracker, plot_occupancy

GREEN, RED, YELLOW = (0, 200, 0), (0, 0, 230), (0, 220, 255)
DEBUG_DIR = Path("data/debug")
DEBUG_EVERY_SEC = 10  # debug keyframe spacing


def read_first_frame(path):
    cap = cv2.VideoCapture(str(path))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"cannot read a frame from {path}")
    return frame


def calibrate(video_path, rois_path):
    """Click 4 corners per bay. Keys: u = undo, s = save & exit, q / Esc = quit without saving."""
    frame = read_first_frame(video_path)
    bays, current = [], []

    def on_click(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            current.append([x, y])
            if len(current) == 4:
                bays.append({"id": str(len(bays) + 1), "points": np.array(current, np.int32)})
                current.clear()

    win = "Calibrate: click 4 corners per bay | u=undo  s=save  q=quit"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)  # resizable; click coords still map to image pixels
    cv2.setMouseCallback(win, on_click)
    while True:
        view = draw_bays(frame, bays, [False] * len(bays))
        for p in current:
            cv2.circle(view, tuple(p), 4, YELLOW, -1)
        if len(current) > 1:
            cv2.polylines(view, [np.array(current, np.int32)], False, YELLOW, 2)
        cv2.imshow(win, view)
        key = cv2.waitKey(30) & 0xFF
        if key == ord("u"):
            if current:
                current.pop()
            elif bays:
                bays.pop()
        elif key == ord("s"):
            if not bays:
                print("No complete bays yet; nothing saved.")
                continue
            save_bays(bays, rois_path)
            print(f"Saved {len(bays)} bays to {rois_path}")
            break
        elif key in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            print("Quit without saving.")
            break
    cv2.destroyAllWindows()


def calibrate_rows(video_path, rois_path, template_file, template_id):
    """Click the top-left of a row's first bay, then the top-right of its last bay; the template bay's
    size is repeated along the row. Keys: u = undo row, s = save & exit, q / Esc = quit."""
    template = next((b["points"] for b in load_bays(template_file) if b["id"] == template_id), None)
    if template is None:
        raise SystemExit(f"bay {template_id} not found in {template_file}")
    frame = read_first_frame(video_path)
    rows, current = [], []  # rows: list of lists of point arrays

    def on_click(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            current.append([x, y])
            if len(current) == 2:
                rows.append(tile_row(template, *current))
                current.clear()

    win = "Rows: click first bay TOP-LEFT, then last bay TOP-RIGHT | u=undo  s=save  q=quit"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_click)
    while True:
        flat = [{"id": "", "points": p} for r in rows for p in r]
        view = draw_bays(frame, flat, [False] * len(flat))
        for p in current:
            cv2.circle(view, tuple(p), 6, YELLOW, -1)
        cv2.imshow(win, view)
        key = cv2.waitKey(30) & 0xFF
        if key == ord("u"):
            if current:
                current.clear()
            elif rows:
                rows.pop()
        elif key == ord("s"):
            if not flat:
                continue
            save_bays([{"id": str(i + 1), "points": b["points"]} for i, b in enumerate(flat)], rois_path)
            print(f"Saved {len(flat)} bays from {len(rows)} rows to {rois_path}")
            break
        elif key in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            print("Quit without saving.")
            break
    cv2.destroyAllWindows()


def draw_bays(frame, bays, states, alpha=0.35):
    """Semi-transparent green/red polygons with outlines and bay IDs."""
    overlay = frame.copy()
    for bay, occ in zip(bays, states):
        cv2.fillPoly(overlay, [bay["points"]], RED if occ else GREEN)
    out = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)
    for bay, occ in zip(bays, states):
        cv2.polylines(out, [bay["points"]], True, RED if occ else GREEN, 2)
        cx, cy = bay["points"].mean(axis=0).astype(int)
        cv2.putText(out, bay["id"], (cx - 8, cy + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return out


def draw_hud(frame, states):
    occ, total = sum(states), len(states)
    text = f"Vacant: {total - occ} / Total: {total} | Occupancy: {100 * occ / total:.0f}%"
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 36), (0, 0, 0), -1)
    cv2.putText(frame, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return frame


def process(args):
    bays = load_bays(args.rois)
    cap = cv2.VideoCapture(str(args.input))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {args.input}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.debug:
        DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    video_path, csv_path, chart_path = (
        out_dir / "annotated.mp4", out_dir / "occupancy_log.csv", out_dir / "occupancy_chart.png")
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    ok, ref = cap.read()
    if not ok:
        raise SystemExit(f"no frames read from {args.input}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    stab = Stabilizer(ref)
    detector = BayDetector(bays, (h, w), ref_frame=ref, oval=args.oval)
    tracker = OccupancyTracker(len(bays), edge_thresh=args.edge_thresh, fg_thresh=args.fg_thresh)
    log_every = max(1, round(args.sample_interval * fps))
    debug_every = max(1, round(DEBUG_EVERY_SEC * fps))

    with OccupancyLog(csv_path) as log:
        idx = 0
        prev = [False] * len(bays)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            H = stab.estimate(frame)
            stable = cv2.warpPerspective(frame, H, (w, h), borderMode=cv2.BORDER_REPLICATE)
            states = tracker.update(detector.process(stable))
            inv = np.linalg.inv(H)  # bays live in reference coords; map them onto the moving frame
            moved = [{"id": b["id"], "points": cv2.perspectiveTransform(
                b["points"].reshape(-1, 1, 2).astype(np.float32), inv).reshape(-1, 2).astype(np.int32)}
                for b in bays]
            annotated = draw_hud(draw_bays(frame, moved, states), states)
            writer.write(annotated)
            for b, was, now in zip(bays, prev, states):
                if was != now:
                    print(f"t={idx / fps:5.1f}s bay {b['id']} -> {'OCCUPIED' if now else 'vacant'}", flush=True)
            prev = list(states)
            if idx % log_every == 0:
                log.log(idx / fps, states)
            if args.debug and idx % debug_every == 0:
                tag = f"{idx:06d}"
                cv2.imwrite(str(DEBUG_DIR / f"roi_{tag}.png"), annotated)
                cv2.imwrite(str(DEBUG_DIR / f"edges_{tag}.png"), detector.edges)
                cv2.imwrite(str(DEBUG_DIR / f"mog2_{tag}.png"), detector.fg)
            idx += 1
    cap.release()
    writer.release()

    if idx == 0:
        raise SystemExit(f"no frames read from {args.input}")
    plot_occupancy(csv_path, chart_path)
    print(f"Processed {idx} frames -> {video_path}, {csv_path}, {chart_path}")


def main(argv=None):
    p = argparse.ArgumentParser(description="Smart Parking Occupancy Counter (MOG2 + Canny edge density)")
    p.add_argument("--input", required=True, help="fixed-camera parking lot video")
    p.add_argument("--rois", default="data/raw/bays.json", help="bay polygons JSON")
    p.add_argument("--output-dir", default="data/output")
    p.add_argument("--calibrate", action="store_true", help="click bay corners on the first frame")
    p.add_argument("--sample-interval", type=float, default=1.0, help="log every N seconds of video")
    p.add_argument("--debug", action="store_true", help=f"save ROI/edge/MOG2 keyframes to {DEBUG_DIR}")
    p.add_argument("--edge-thresh", type=float, default=0.09, help="edge density counted as a car")
    p.add_argument("--fg-thresh", type=float, default=0.35, help="foreground ratio counted as a car")
    p.add_argument("--oval", type=float, default=0.0, help="score an ellipse at each bay centre, semi-axes = this x bay width/length (0 = whole bay)")
    p.add_argument("--calibrate-rows", action="store_true", help="click row ends; tile the template bay")
    p.add_argument("--template-file", default="data/raw/bays_all.json")
    p.add_argument("--template-id", default="20", help="bay in --template-file whose size is copied")
    p.add_argument("--refit-from", help="tiled bays JSON to refit to the painted lines; writes to --rois")
    args = p.parse_args(argv)

    if args.refit_from:
        save_bays(refit_bays(read_first_frame(args.input), load_bays(args.refit_from)), args.rois)
        print(f"Refitted bays written to {args.rois}")
    elif args.calibrate_rows:
        calibrate_rows(args.input, args.rois, args.template_file, args.template_id)
    elif args.calibrate:
        calibrate(args.input, args.rois)
    else:
        process(args)


if __name__ == "__main__":
    main()
