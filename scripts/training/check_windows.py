import argparse
import csv
from pathlib import Path

import numpy as np

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from features import frame_features

ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = ROOT / "data"
LANDMARKS_DIR = DATA_DIR / "landmarks"
SEGMENTS_CSV = DATA_DIR / "segments.csv"

# The same shift that train_mlp.py and train_lstm.py use
SHIFT_FRAMES = 15
# Profile window around the start of each "UKÁŽ" prompt (the rest phase is over 90 frames after the prompt (the old protocol))
FRAMES_BEFORE = 15
FRAMES_AFTER = 90
PROFILE_STEP = 3
# Hands must be present (or absent) this many frames in a row to count as "appeared" (or "left")
CONFIRM_FRAMES = 5
FPS = 30
# Positions inside the 86 numbers of frame_features()
LEFT_FLAG = 84
RIGHT_FLAG = 85
LEFT_WRIST_Y = 41
RIGHT_WRIST_Y = 83


# Reads segments.csv
# Returns {recording: [(start, end, label), ...]}
def load_segments():
    segments_by_recording = {}
    with open(SEGMENTS_CSV, "r", newline="", encoding="utf-8-sig") as csv_file:
        for row in csv.DictReader(csv_file):
            recording = row["recording"]
            if recording not in segments_by_recording:
                segments_by_recording[recording] = []
            segments_by_recording[recording].append((int(row["start"]), int(row["end"]), row["label"]))
    return segments_by_recording


# Height of the highest hand above the shoulder centre (in shoulder widths), positive = above the shoulders
# features: 86 numbers of one frame
def hand_height(features):
    best_height = None
    if features[LEFT_FLAG] == 1.0:
        best_height = -features[LEFT_WRIST_Y]
    if features[RIGHT_FLAG] == 1.0:
        right_height = -features[RIGHT_WRIST_Y]
        if best_height is None or right_height > best_height:
            best_height = right_height
    return best_height


# Value below which `fraction` of the sorted values lie, e.g. fraction 0.5 = median
def percentile(sorted_values, fraction):
    return sorted_values[int(fraction * (len(sorted_values) - 1))]


def print_dataset_audit(segments_by_recording):
    count = {}          # count[person][label] = number of segments
    label_total = {}
    recording_count = 0
    for recording, segments in segments_by_recording.items():
        recording_count += 1
        person = recording.split("_")[0]
        if person not in count:
            count[person] = {}
        for start, end, label in segments:
            if label not in count[person]:
                count[person][label] = 0
            count[person][label] += 1
            if label not in label_total:
                label_total[label] = 0
            label_total[label] += 1

    print(f"nahrávok: {recording_count}   ľudí: {len(count)}   rôznych značiek: {len(label_total)}")
    print("\nsegmentov podľa človeka:")
    for person in sorted(count):
        total = 0
        for label in count[person]:
            total += count[person][label]
        print(f"  {person}: {total:5} segmentov, {len(count[person]):3} rôznych značiek")

    print("\nsegmentov podľa značky (koľko ľudí ju má):")
    for label in sorted(label_total):
        people_with_label = 0
        for person in count:
            if label in count[person]:
                people_with_label += 1
        print(f"  {label:>5}: {label_total[label]:5}   ({people_with_label} ľudí)")


def main():
    parser = argparse.ArgumentParser(description="Timing of hands around the prompt")
    parser.add_argument("--prefix", default="", help="only people whose code starts with this, e.g. R or F")
    args = parser.parse_args()

    segments_by_recording = {}
    for recording, segments in load_segments().items():
        if recording.split("_")[0].startswith(args.prefix):
            segments_by_recording[recording] = segments
    if not segments_by_recording:
        print("ERR: žiadne nahrávky pre tento prefix")
        return
    print_dataset_audit(segments_by_recording)

    profile_length = FRAMES_BEFORE + FRAMES_AFTER + 1
    present_count = [0] * profile_length     # in how many segments were hands present at this moment
    known_count = [0] * profile_length       # in how many segments the moment lies inside the video
    height_sum = [0.0] * profile_length
    height_count = [0] * profile_length

    reaction_frames = []
    leave_frames = []
    never_left = 0
    never_appeared = 0

    window_total = 0
    leading_missing = 0
    trailing_missing = 0
    interior_missing = 0
    empty_windows = 0
    segment_total = 0
    segment_lengths = []

    for recording, segments in segments_by_recording.items():
        with np.load(LANDMARKS_DIR / f"{recording}.npz") as data:
            hands = data["hands"]
            pose = data["pose"]
            width = int(data["width"])
            height = int(data["height"])
        frame_count = len(hands)

        for start, end, label in segments:
            segment_total += 1
            segment_lengths.append(end - start)

            # 1) Profile around the prompt: for every moment, are hands visible and how high are they
            hands_visible = []                  # True / False / None (= outside of the video)
            for r in range(-FRAMES_BEFORE, FRAMES_AFTER + 1):
                frame = start + r
                index = r + FRAMES_BEFORE
                if frame < 0 or frame >= frame_count:
                    hands_visible.append(None)
                    continue
                known_count[index] += 1
                features = frame_features(hands[frame], pose[frame], width, height)
                if features is None:
                    hands_visible.append(False)
                    continue
                hands_visible.append(True)
                present_count[index] += 1
                best_height = hand_height(features)
                if best_height is not None:
                    height_sum[index] += best_height
                    height_count[index] += 1

            # 2) When did the hands appear and when did they leave the picture
            reaction = None
            for index in range(0, profile_length - CONFIRM_FRAMES):
                all_present = True
                for k in range(CONFIRM_FRAMES):
                    if hands_visible[index + k] is not True:
                        all_present = False
                if all_present:
                    reaction = index
                    break
            if reaction is None:
                never_appeared += 1
            else:
                reaction_frames.append(reaction - FRAMES_BEFORE)
                leave = None
                for index in range(reaction + 10, profile_length - CONFIRM_FRAMES):
                    all_absent = True
                    for k in range(CONFIRM_FRAMES):
                        if hands_visible[index + k] is not False:
                            all_absent = False
                    if all_absent:
                        leave = index
                        break
                if leave is None:
                    never_left += 1
                else:
                    leave_frames.append(leave - FRAMES_BEFORE)

            # 3) What does the window used for training look like: where are the holes
            shifted_start = min(start + SHIFT_FRAMES, frame_count)
            shifted_end = min(end + SHIFT_FRAMES, frame_count)
            valid = []
            for frame in range(shifted_start, shifted_end):
                valid.append(frame_features(hands[frame], pose[frame], width, height) is not None)
            window_total += len(valid)
            first_valid = None
            last_valid = None
            for t in range(len(valid)):
                if valid[t]:
                    if first_valid is None:
                        first_valid = t
                    last_valid = t
            if first_valid is None:
                empty_windows += 1
                continue
            leading_missing += first_valid
            trailing_missing += len(valid) - 1 - last_valid
            for t in range(first_valid, last_valid + 1):
                if not valid[t]:
                    interior_missing += 1

    print("\n=== PROFIL okolo výzvy (r = snímok od začiatku výzvy 'UKÁŽ', 30 snímok = 1 s) ===")
    print("  r      čas    ruky v zábere   výška ruky nad ramenami")
    for r in range(-FRAMES_BEFORE, FRAMES_AFTER + 1, PROFILE_STEP):
        index = r + FRAMES_BEFORE
        if known_count[index] == 0:
            continue
        percent = 100.0 * present_count[index] / known_count[index]
        if height_count[index] > 0:
            height_text = f"{height_sum[index] / height_count[index]:6.2f}"
        else:
            height_text = "   -  "
        print(f"{r:4}  {r / FPS:5.2f} s   {percent:6.1f} %        {height_text}")

    print("\n=== Kedy sa ruky objavia (voči začiatku výzvy) ===")
    reaction_frames.sort()
    print(f"nikdy sa neobjavili: {never_appeared} z {segment_total} segmentov")
    for fraction in [0.1, 0.5, 0.9]:
        value = percentile(reaction_frames, fraction)
        print(f"  {int(fraction * 100):2}. percentil: snímok {value:4}  ({value / FPS:.2f} s)")

    print("\n=== Kedy ruky zmiznú zo záberu (voči začiatku výzvy; výzva trvá ~45 snímok) ===")
    leave_frames.sort()
    print(f"nezmizli do konca profilu: {never_left}")
    for fraction in [0.1, 0.5, 0.9]:
        value = percentile(leave_frames, fraction)
        print(f"  {int(fraction * 100):2}. percentil: snímok {value:4}  ({value / FPS:.2f} s)")
    segment_lengths.sort()
    typical_length = percentile(segment_lengths, 0.5)
    print(f"  okno použité pri trénovaní: snímok {SHIFT_FRAMES} až {typical_length + SHIFT_FRAMES}  (typický segment má {typical_length} snímok)")

    print("\n=== Diery v okne používanom pri trénovaní ===")
    print(f"snímok v oknách: {window_total}   okien úplne bez rúk: {empty_windows}")
    print(f"  chýbajúce na začiatku: {leading_missing} ({100.0 * leading_missing / window_total:.1f} %)")
    print(f"  chýbajúce na konci:    {trailing_missing} ({100.0 * trailing_missing / window_total:.1f} %)")
    print(f"  chýbajúce UPROSTRED:   {interior_missing} ({100.0 * interior_missing / window_total:.1f} %)")


if __name__ == "__main__":
    main()
