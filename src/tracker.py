"""Occupancy scoring, EMA + hysteresis smoothing, CSV logging and the occupancy chart."""

import csv

import matplotlib

matplotlib.use("Agg")  # file output only; no GUI backend needed
import matplotlib.pyplot as plt

LOG_FIELDS = ["timestamp_sec", "occupied_count", "vacant_count", "occupancy_rate"]


def occupancy_score(edge_density, fg_ratio, edge_thresh, fg_thresh):
    """Normalised score: >= 1 means at least one cue says 'car here'. Clipped so one huge
    spike cannot dominate the EMA."""
    # Foreground alone is untrustworthy (light patches fool MOG2); a real car also adds edges.
    fg_score = fg_ratio / fg_thresh if edge_density >= 0.8 * edge_thresh else 0.0
    return min(max(edge_density / edge_thresh, fg_score), 2.0)


class OccupancyTracker:
    """Per-bay EMA of the occupancy score with hysteresis.

    A bay turns occupied when its EMA rises to `on`, and vacant only when it falls to `off`.
    With alpha=0.05 a short pedestrian/shadow spike moves the EMA only a little, so it
    never crosses a threshold; a real car keeps the score high and flips it in ~0.5 s at 25 fps.
    """

    def __init__(self, n_bays, edge_thresh=0.09, fg_thresh=0.35, alpha=0.05, on=1.0, off=0.7):
        assert 0 < alpha <= 1 and off < on
        self.edge_thresh, self.fg_thresh = edge_thresh, fg_thresh
        self.alpha, self.on, self.off = alpha, on, off
        self.ema = [None] * n_bays
        self.occupied = [False] * n_bays

    def update(self, features):
        """features: [(edge_density, fg_ratio), ...] -> list of bool (True = occupied)."""
        for i, (edge, fg) in enumerate(features):
            s = occupancy_score(edge, fg, self.edge_thresh, self.fg_thresh)
            self.ema[i] = s if self.ema[i] is None else self.alpha * s + (1 - self.alpha) * self.ema[i]
            if self.ema[i] >= self.on:
                self.occupied[i] = True
            elif self.ema[i] <= self.off:
                self.occupied[i] = False
        return list(self.occupied)


class OccupancyLog:
    """Writes one CSV row per sample: timestamp, occupied, vacant, occupancy rate (0-1)."""

    def __init__(self, path):
        self.file = open(path, "w", newline="")  # noqa: SIM115 -- closed by close()/__exit__
        self.writer = csv.writer(self.file)
        self.writer.writerow(LOG_FIELDS)

    def log(self, timestamp_sec, states):
        occ = sum(states)
        total = len(states)
        self.writer.writerow([f"{timestamp_sec:.2f}", occ, total - occ, f"{occ / total:.4f}"])

    def close(self):
        self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def plot_occupancy(csv_path, png_path):
    """Line chart of occupancy rate (%) over time from an occupancy_log.csv."""
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    t = [float(r["timestamp_sec"]) for r in rows]
    rate = [100 * float(r["occupancy_rate"]) for r in rows]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t, rate, color="#c0392b", linewidth=2)
    ax.fill_between(t, rate, alpha=0.15, color="#c0392b")
    ax.set(xlabel="Time (s)", ylabel="Occupancy (%)", title="Parking occupancy rate", ylim=(0, 100))
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(png_path, dpi=120)
    plt.close(fig)
