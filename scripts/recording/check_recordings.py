import argparse
import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
RAW_VIDEOS_DIR = ROOT / "data" / "raw_videos"

CAMERA_NAMES = ["stred", "lava", "prava"]
FPS = 30
EXPECTED_GAP_MS = 1000 / FPS

# The same window that the training uses [start + 15frames, end + 15frames]
SHIFT_MS = 500
# A gap longer than this inside a training window is a problem (3 frames missing in a row)
BAD_GAP_MS = 100
# A window with fewer frames than this has low fps
MIN_FRAME_SHARE = 0.90
# Camera input is considered to be alright above this many fps
OK_FPS = 28.5


# Reads <prefix>_frames.csv, returns {camera: np.array of frame times in ms}
def load_frame_times(csv_path):
    times = {}

    for name in CAMERA_NAMES:
        times[name] = []

    with open(csv_path, "r", newline="", encoding="utf-8-sig") as csv_file:
        for row in csv.DictReader(csv_file):
            times[row["camera"]].append(float(row["t_ms"]))

    for name in CAMERA_NAMES:
        times[name] = np.array(times[name], dtype=np.float64)

    return times


# Reads <prefix>_events.csv, returns [(label, start_ms, end_ms), ...]
def load_events(csv_path):
    events = []

    with open(csv_path, "r", newline="", encoding="utf-8-sig") as csv_file:
        for row in csv.DictReader(csv_file):
            events.append((row["label"], float(row["start_ms"]), float(row["end_ms"])))

    return events


# Quality of one camera over the whole recording
def camera_stats(times_ms):
    if len(times_ms) < 2:
        return None

    gaps = np.diff(times_ms)
    duration_s = (times_ms[-1] - times_ms[0]) / 1000
    expected_frames = duration_s * FPS

    return {
        "frames": len(times_ms),
        "fps": (len(times_ms) - 1) / duration_s,
        "missing_percent": 100.0 * (expected_frames - len(times_ms)) / expected_frames,
        "gaps_over_50": int(np.sum(gaps > 1.5 * EXPECTED_GAP_MS)),
        "longest_gap": float(np.max(gaps)),
    }


# Quality of one camera inside the training window of every sign
# Returns (thin windows, windows with a long gap, total windows)
def segment_stats(times_ms, events):
    thin = 0
    with_gap = 0
    total = 0

    for label, start_ms, end_ms in events:
        window_start = start_ms + SHIFT_MS
        window_end = end_ms + SHIFT_MS
        first = int(np.searchsorted(times_ms, window_start, side="left"))
        last = int(np.searchsorted(times_ms, window_end, side="right"))
        total += 1

        expected = (window_end - window_start) / EXPECTED_GAP_MS
        if (last - first) < MIN_FRAME_SHARE * expected:
            thin += 1

        # Include one frame on each side, so a gap at the edge of the window is seen too
        part = times_ms[max(first - 1, 0):min(last + 1, len(times_ms))]
        if len(part) < 2 or np.max(np.diff(part)) > BAD_GAP_MS:
            with_gap += 1

    return thin, with_gap, total


def verdict(stats, thin, with_gap, total):
    if with_gap > 0.05 * total:
        return "SKONTROLOVAT (medzery)"
    if stats["fps"] < OK_FPS:
        return "NIZKE FPS - prepocitat na 30 fps"
    return "OK"


def main():
    parser = argparse.ArgumentParser(description="Quality of recorded rounds (fps, gaps, length of the show phase)")
    parser.add_argument("--videos-dir", type=Path, default=RAW_VIDEOS_DIR)
    parser.add_argument("--prefix", default="", help="only people whose code starts with this, e.g. F")
    parser.add_argument("--output", type=Path, default=Path("recording_quality.csv"))
    args = parser.parse_args()

    rows = []
    for events_path in sorted(args.videos_dir.glob("*_events.csv")):
        prefix = events_path.name.removesuffix("_events.csv")
        if not prefix.startswith(args.prefix):
            continue
        frames_path = args.videos_dir / f"{prefix}_frames.csv"
        if not frames_path.exists():
            print(f"WARNING: {prefix}: chyba frames.csv")
            continue

        events = load_events(events_path)
        frame_times = load_frame_times(frames_path)
        if not events:
            print(f"WARNING: {prefix}: ziadne znaky")
            continue

        durations = []
        for label, start_ms, end_ms in events:
            durations.append((end_ms - start_ms) / 1000)
        show_median = float(np.median(durations))
        print(f"\n{prefix}: {len(events)} znakov, ukazanie znaku: median {show_median:.2f} s "
              f"(min {min(durations):.2f}, max {max(durations):.2f})")

        for camera in CAMERA_NAMES:
            stats = camera_stats(frame_times[camera])
            if stats is None:
                print(f"  {camera:6} ZIADNE SNIMKY")
                continue
            thin, with_gap, total = segment_stats(frame_times[camera], events)
            result = verdict(stats, thin, with_gap, total)
            print(f"  {camera:6} {stats['fps']:5.1f} fps  chyba {stats['missing_percent']:4.1f} %  "
                  f"medzery>50ms: {stats['gaps_over_50']:4}  najdlhsia: {stats['longest_gap']:4.0f} ms  "
                  f"znaky s riedkym oknom: {thin}/{total}  s dlhou medzerou: {with_gap}/{total}  -> {result}")
            rows.append([prefix, camera, len(events), f"{show_median:.2f}", stats["frames"],
                         f"{stats['fps']:.2f}", f"{stats['missing_percent']:.1f}", stats["gaps_over_50"],
                         f"{stats['longest_gap']:.0f}", thin, with_gap, total, result])

    if not rows:
        print("ERR: ziadne nahravky")
        return

    with open(args.output, "w", newline="", encoding="utf-8-sig") as csv_file:
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(["recording", "camera", "signs", "show_median_s", "frames", "fps",
                             "missing_percent", "gaps_over_50ms", "longest_gap_ms",
                             "thin_windows", "windows_with_gap", "windows", "verdict"])
        csv_writer.writerows(rows)
    print(f"\nTabulka ulozena do {args.output}")


if __name__ == "__main__":
    main()
