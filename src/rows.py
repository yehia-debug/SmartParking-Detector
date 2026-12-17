"""Refit tiled bay rows to the painted lines (A), straighten each row (D)."""

import cv2
import numpy as np


def group_rows(bays, tol=3.0):
    """Split bays (tl, tr, br, bl order, as tile_row makes them) into rows of touching neighbours."""
    rows = []
    for b in bays:
        if rows and np.linalg.norm(rows[-1][-1]["points"][1] - b["points"][0]) <= tol:
            rows[-1].append(b)
        else:
            rows.append([b])
    return rows


def _strip(gray, origin, u, v, width, height):
    """Row-aligned strip: x runs along the row (u), y across it (v); returns strip and strip->image affine."""
    M = np.array([[u[0], v[0], origin[0]], [u[1], v[1], origin[1]]], np.float64)
    return cv2.warpAffine(gray, M, (width, height), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE), M


def _tophat(strip, kernel):
    return cv2.morphologyEx(strip, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, kernel)).astype(np.float32)


def refit_row(gray, row, pitch_tol=0.12, shift_max=18, segments=4, min_peak=2.0):
    """Return new bays for one row. Keeps the original row when the painted lines are not clear."""
    pts = np.array([b["points"] for b in row], np.float64)  # (n, 4, 2): tl tr br bl
    n = len(row)
    p0, p1 = pts[0][0], pts[-1][1]
    L = np.linalg.norm(p1 - p0)
    u = (p1 - p0) / L
    v = np.array([-u[1], u[0]])
    h = float(np.mean(np.linalg.norm(pts[:, 3] - pts[:, 0], axis=1)))
    w = L / n
    pad, vm = int(w), shift_max + 10
    W, H = int(L + 2 * pad), int(h + 2 * vm)
    strip, M = _strip(gray, p0 - u * pad - v * vm, u, v, W, H)

    # D: top-edge height along the row from thin horizontal painted lines, then a straight-line fit.
    hres = _tophat(strip, (1, 25))
    xs, dys = [], []
    for k in range(segments):
        a, b = int(pad + k * L / segments), int(pad + (k + 1) * L / segments)
        prof = cv2.GaussianBlur(hres[:, a:b].sum(1, keepdims=True), (1, 0), 2).ravel()
        win = prof[vm - shift_max: vm + shift_max + 1]
        if win.max() > min_peak * (np.median(prof) + 1e-6):
            xs.append((a + b) / 2)
            dys.append(int(np.argmax(win)) - shift_max)
    if len(xs) >= 2:
        slope, icpt = np.polyfit(xs, dys, 1)
    else:
        slope, icpt = 0.0, float(np.median(dys)) if dys else 0.0
    dy_at = lambda x: float(np.clip(icpt + slope * x, -shift_max, shift_max))

    # A: boundary positions from thin vertical painted lines -> best (start, pitch) comb.
    vres = _tophat(strip, (25, 1))
    y0 = int(vm + dy_at(pad + L / 2))
    prof = cv2.GaussianBlur(vres[y0: y0 + int(h)].sum(0, keepdims=True), (0, 1), 2).ravel()
    best = (-1, pad, w)
    for p in np.arange(w * (1 - pitch_tol), w * (1 + pitch_tol), 0.25):
        for x0 in np.arange(pad - 0.5 * p, pad + 0.5 * p, 1.0):
            xb = x0 + p * np.arange(n + 1)
            if xb[-1] >= W - 1 or xb[0] < 0:
                continue
            s = np.interp(xb, np.arange(W), prof).mean()
            if s > best[0]:
                best = (s, x0, p)
    if best[0] < min_peak * (prof.mean() + 1e-6):  # lines unclear: keep the clicked layout
        x0, p = pad, w
    else:
        _, x0, p = best

    n = max(1, round((L - (x0 - pad)) / p))  # refitted pitch may differ: keep covering the clicked span
    out = []
    for i in range(n):
        xl, xr = x0 + p * i, x0 + p * (i + 1)
        tl, tr = (xl, vm + dy_at(xl)), (xr, vm + dy_at(xr))
        quad = np.array([tl, tr, (tr[0], tr[1] + h), (tl[0], tl[1] + h)], np.float64)
        img = quad @ M[:, :2].T + M[:, 2]
        out.append({"id": "", "points": np.round(img).astype(np.int32)})
    return out


def refit_bays(frame, bays):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    fitted = [b for row in group_rows(bays) for b in refit_row(gray, row)]
    return [{"id": str(i + 1), "points": b["points"]} for i, b in enumerate(fitted)]
