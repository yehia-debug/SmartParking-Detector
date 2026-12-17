"""Per-bay feature extraction: polygon masks, MOG2 foreground ratio and Canny edge density."""

import json
from pathlib import Path

import cv2
import numpy as np


def load_bays(path):
    """Load bays.json -> list of {"id": str, "points": int32 array of shape (4, 2)}."""
    data = json.loads(Path(path).read_text())
    bays = []
    for i, bay in enumerate(data.get("bays", [])):
        pts = np.asarray(bay.get("points", []), dtype=np.int32)
        if pts.shape != (4, 2):
            raise ValueError(f"bay #{i} must have exactly 4 [x, y] points, got {pts.tolist()}")
        bays.append({"id": str(bay.get("id", i + 1)), "points": pts})
    if not bays:
        raise ValueError(f"no bays defined in {path}; run with --calibrate first")
    return bays


def save_bays(bays, path):
    """Write bays (same structure as load_bays returns) to JSON."""
    out = {"bays": [{"id": b["id"], "points": np.asarray(b["points"]).tolist()} for b in bays]}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(out, indent=2))


def tile_row(template, p0, p1):
    """Repeat a template bay along a row. p0/p1 = top-left of the first bay / top-right of the last.
    Bay width and height come from the template (corner order tl, tr, br, bl); returns bay point arrays.
    shortcut: rectangles only, no perspective change along the row; fine for a top-down view."""
    t = np.asarray(template, np.float64)
    w = (np.linalg.norm(t[1] - t[0]) + np.linalg.norm(t[2] - t[3])) / 2
    h = (np.linalg.norm(t[3] - t[0]) + np.linalg.norm(t[2] - t[1])) / 2
    p0, p1 = np.asarray(p0, np.float64), np.asarray(p1, np.float64)
    length = np.linalg.norm(p1 - p0)
    if length < w / 2:
        return []
    n = max(1, round(length / w))
    step = (p1 - p0) / n
    down = np.array([-step[1], step[0]]) / np.linalg.norm(step) * h  # perpendicular, +y for a left-to-right row
    return [np.round([p0 + step * i, p0 + step * (i + 1), p0 + step * (i + 1) + down, p0 + step * i + down])
            .astype(np.int32) for i in range(n)]


def polygon_masks(bays, shape, erode_px=3, core=1.0, oval=0.0):
    """Boolean mask per bay. Slight erosion keeps painted bay lines out of the edge count; core < 1
    shrinks the polygon toward its centre so a neighbour's car overlapping the box edge is ignored.
    oval > 0 replaces the polygon by an ellipse at its centre with semi-axes = oval * bay width/length:
    a parked car always covers the centre, and the gap to the lines excludes neighbouring cars."""
    kernel = np.ones((2 * erode_px + 1, 2 * erode_px + 1), np.uint8)
    masks = []
    for bay in bays:
        mask = np.zeros(shape[:2], np.uint8)
        pts = np.asarray(bay["points"], np.float64)
        if oval > 0:
            wv, dv = pts[1] - pts[0], pts[3] - pts[0]
            cv2.ellipse(mask, tuple(int(v) for v in np.round(pts.mean(0))),
                        (max(1, round(oval * np.linalg.norm(wv))), max(1, round(oval * np.linalg.norm(dv)))),
                        float(np.degrees(np.arctan2(wv[1], wv[0]))), 0, 360, 255, -1)
            masks.append(mask > 0)
            continue
        pts = np.round(pts.mean(0) + (pts - pts.mean(0)) * core).astype(np.int32)
        cv2.fillPoly(mask, [pts], 255)
        eroded = cv2.erode(mask, kernel)
        masks.append((eroded if eroded.any() else mask) > 0)  # tiny bays: keep un-eroded mask
    return masks


def bay_features(edges, fg, masks):
    """(edge_density, fg_ratio) per bay: fraction of mask pixels that are edges / foreground."""
    feats = []
    for m in masks:
        n = max(int(m.sum()), 1)
        feats.append((np.count_nonzero(edges[m]) / n, np.count_nonzero(fg[m]) / n))
    return feats


def vegetation_mask(frame, dilate_px=7):
    """Green foliage pixels (trees/bushes move in wind, so they must not count as cars)."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    veg = cv2.inRange(hsv, (30, 50, 30), (90, 255, 255))
    return cv2.dilate(veg, np.ones((2 * dilate_px + 1,) * 2, np.uint8)) > 0


class Stabilizer:
    """Estimates the homography frame -> reference frame (ORB + RANSAC on a downscaled gray image)
    so bay polygons follow a drifting camera. Moving cars are outliers and are rejected by RANSAC.
    shortcut: one global homography, fine for a roughly planar lot seen from a drone."""

    def __init__(self, ref_frame, width=1280):
        self.scale = width / ref_frame.shape[1]
        self.orb = cv2.ORB_create(3000)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.kp, self.des = self._features(ref_frame)
        self.H = np.eye(3)

    def _features(self, frame):
        gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None, fx=self.scale, fy=self.scale)
        return self.orb.detectAndCompute(gray, None)

    def estimate(self, frame):
        """Return 3x3 H mapping this frame's pixels into reference pixels (keeps last H on failure)."""
        kp, des = self._features(frame)
        if des is None or self.des is None or len(kp) < 10:
            return self.H
        good = [m for m, n in (p for p in self.matcher.knnMatch(des, self.des, k=2) if len(p) == 2)
                if m.distance < 0.75 * n.distance]
        if len(good) < 15:
            return self.H
        src = np.float32([kp[m.queryIdx].pt for m in good])
        dst = np.float32([self.kp[m.trainIdx].pt for m in good])
        H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
        if H is None or inl.sum() < 15:
            return self.H
        S = np.diag([self.scale, self.scale, 1.0])
        self.H = np.linalg.inv(S) @ H @ S
        return self.H


class BayDetector:
    """Runs MOG2 + Canny on each frame and reduces them to per-bay features.

    MOG2 catches arriving/leaving cars (motion); Canny edge density catches cars that have
    been parked long enough for MOG2 to absorb them into the background.
    """

    def __init__(self, bays, frame_shape, history=500, var_threshold=25,
                 canny_low=50, canny_high=150, blur_ksize=5, ref_frame=None, core=0.7, oval=0.0):
        self.bays = bays
        self.masks = polygon_masks(bays, frame_shape, core=core, oval=oval)
        if ref_frame is not None:  # drop foliage pixels from every bay
            veg = vegetation_mask(ref_frame)
            self.masks = [m & ~veg if (m & ~veg).sum() > 0.2 * m.sum() else m for m in self.masks]
        self.mog2 = cv2.createBackgroundSubtractorMOG2(
            history=history, varThreshold=var_threshold, detectShadows=True)
        self.canny = (canny_low, canny_high)
        self.blur = (blur_ksize, blur_ksize)
        self.edges = self.fg = None  # last maps, kept for debug export

    def process(self, frame):
        """Return [(edge_density, fg_ratio), ...] for one BGR frame, one tuple per bay."""
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), self.blur, 0)
        self.edges = cv2.Canny(gray, *self.canny)
        # High-pass input: slow cloud/sun patches cancel out, vehicle structure stays.
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        hp = g - cv2.GaussianBlur(g, (0, 0), 25) + 128
        raw = self.mog2.apply(np.clip(hp, 0, 255).astype(np.uint8))
        self.fg = np.where(raw == 255, 255, 0).astype(np.uint8)  # drop shadow pixels (127)
        return bay_features(self.edges, self.fg, self.masks)
