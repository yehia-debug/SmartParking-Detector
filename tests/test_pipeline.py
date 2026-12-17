"""Unit tests on synthetic parking-lot frames: flat asphalt bays vs. textured 'car' rectangles."""

import csv
import json

import cv2
import numpy as np
import pytest

from src import cli
from src.detector import BayDetector, bay_features, load_bays, polygon_masks, save_bays
from src.tracker import OccupancyLog, OccupancyTracker, occupancy_score, plot_occupancy

H, W = 120, 240
BAYS = [  # two side-by-side bays
    {"id": "1", "points": np.array([[10, 20], [110, 20], [110, 110], [10, 110]], np.int32)},
    {"id": "2", "points": np.array([[130, 20], [230, 20], [230, 110], [130, 110]], np.int32)},
]


def asphalt():
    rng = np.random.default_rng(0)
    return np.clip(90 + rng.normal(0, 2, (H, W, 3)), 0, 255).astype(np.uint8)


def add_car(frame, x0, y0, x1, y1):
    """Car = high-contrast checker texture (windows, panels, trim -> many edges)."""
    yy, xx = np.mgrid[y0:y1, x0:x1]
    frame[y0:y1, x0:x1] = np.where(((xx // 8 + yy // 8) % 2 == 0)[..., None], 220, 30)
    return frame


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_load_save_roundtrip_and_validation(tmp_path):
    path = tmp_path / "bays.json"
    save_bays(BAYS, path)
    loaded = load_bays(path)
    assert [b["id"] for b in loaded] == ["1", "2"]
    assert np.array_equal(loaded[0]["points"], BAYS[0]["points"])

    path.write_text(json.dumps({"bays": [{"id": "x", "points": [[0, 0], [1, 1]]}]}))
    with pytest.raises(ValueError):
        load_bays(path)


def test_polygon_masks_cover_only_their_bay():
    m1, m2 = polygon_masks(BAYS, (H, W))
    assert m1[60, 60] and not m1[60, 180]
    assert m2[60, 180] and not m2[60, 60]
    assert not m1[20, 10]  # eroded away from the painted border


def test_edge_density_separates_car_from_asphalt():
    det = BayDetector(BAYS, (H, W))
    (e1, _), (e2, _) = det.process(add_car(asphalt(), 25, 35, 95, 95))
    assert e1 > 0.06 > e2  # car bay above default threshold, empty bay below


def test_mog2_flags_arriving_car_and_ignores_shadow_value():
    det = BayDetector(BAYS, (H, W))
    for _ in range(30):
        det.process(asphalt())
    (_, fg1), (_, fg2) = det.process(add_car(asphalt(), 25, 35, 95, 95))
    assert fg1 > 0.35 and fg2 < 0.05
    assert set(np.unique(det.fg)) <= {0, 255}  # shadow label 127 removed


def test_bay_features_are_fractions_of_mask():
    edges = np.zeros((H, W), np.uint8)
    edges[:, :120] = 255  # left half all edges
    (e1, f1), (e2, _) = bay_features(edges, np.zeros((H, W), np.uint8), polygon_masks(BAYS, (H, W)))
    assert e1 == 1.0 and e2 == 0.0 and f1 == 0.0


def test_score_uses_either_cue():
    assert occupancy_score(0.12, 0.0, 0.06, 0.35) >= 1  # parked car absorbed by MOG2
    assert occupancy_score(0.05, 0.5, 0.06, 0.35) >= 1  # moving car, few edges
    assert occupancy_score(0.0, 0.5, 0.06, 0.35) < 1  # foreground with no edges = lighting noise
    assert occupancy_score(0.01, 0.02, 0.06, 0.35) < 1


def test_smoothing_ignores_brief_pedestrian_but_follows_real_car():
    tr = OccupancyTracker(1)
    empty, busy = (0.01, 0.0), (0.2, 0.9)
    history = [tr.update([f])[0] for f in [empty] * 20 + [busy] * 2 + [empty] * 20]
    assert not any(history)  # 2-frame occlusion spike never flips the bay

    history = [tr.update([busy])[0] for _ in range(30)]
    assert history[-1] and not history[0]  # sustained car does flip it (after a delay)
    assert tr.update([empty])[0]  # hysteresis: one empty frame doesn't release it


def test_csv_log_and_chart(tmp_path):
    csv_path, png_path = tmp_path / "occupancy_log.csv", tmp_path / "occupancy_chart.png"
    with OccupancyLog(csv_path) as log:
        log.log(0.0, [False, False])
        log.log(1.0, [True, False])
        log.log(2.0, [True, True])
    rows = read_rows(csv_path)
    assert rows[1] == {"timestamp_sec": "1.00", "occupied_count": "1", "vacant_count": "1",
                       "occupancy_rate": "0.5000"}
    plot_occupancy(csv_path, png_path)
    assert png_path.stat().st_size > 0


def test_cli_end_to_end(tmp_path):
    video, rois, out = tmp_path / "lot.mp4", tmp_path / "bays.json", tmp_path / "out"
    save_bays(BAYS, rois)
    vw = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H))
    for i in range(40):  # car parks in bay 1 at frame 10
        vw.write(add_car(asphalt(), 25, 35, 95, 95) if i >= 10 else asphalt())
    vw.release()

    cli.main(["--input", str(video), "--rois", str(rois), "--output-dir", str(out)])
    rows = read_rows(out / "occupancy_log.csv")
    assert rows[0]["occupied_count"] == "0" and rows[-1]["occupied_count"] == "1"
    assert (out / "annotated.mp4").stat().st_size > 0 and (out / "occupancy_chart.png").exists()


def test_tile_row_copies_template_size():
    from src.detector import tile_row
    tpl = [[0, 0], [60, 0], [60, 100], [0, 100]]
    bays = tile_row(tpl, (10, 50), (190, 50))  # 180 px / 60 px = 3 bays
    assert len(bays) == 3
    assert bays[1].tolist() == [[70, 50], [130, 50], [130, 150], [70, 150]]


def test_oval_mask_is_centred_and_excludes_bay_edges():
    (m,) = polygon_masks([{"id": "1", "points": np.array([[0, 0], [60, 0], [60, 100], [0, 100]])}],
                         (120, 80), oval=0.35)
    assert m[50, 30] and not m[50, 5] and not m[50, 55] and not m[5, 30]
    assert abs(int(m.sum()) - np.pi * 21 * 35) < 150
