"""
Performs tests on already trained models: MLP, LSTM and transformer in the future

As it is now, two things are measured separately:
    1. MediaPipe - in how many frames were the hands found
    2. Neural networks - how many signs were recognized correctly
"""
import argparse
import csv
import math
from pathlib import Path
from collections import Counter

import joblib
import numpy as np
import torch

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from features import frame_features
from train_lstm import SignLSTM, pad_sequences, apply_scaler, predict, SHIFT_FRAMES, MIN_SEQUENCE_FRAMES

# Directory paths
ROOT = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = ROOT / "models"
RESULTS_CSV = ROOT / "results" / "evaluate.csv"
# Folder with landmarks/ and segments.csv
DEFAULT_DATA_DIR = Path(r"E:\bakalarka\personal_recordings\all_signs")

LSTM_MODEL = "lstm_final.pt"
MLP_MODEL = "mlp_mirror.joblib"

# Who is tested when --people is not used
DEFAULT_PEOPLE = ["T01", "T02", "T03", "T04"]
DESCRIPTIONS = {
    "T01": "bare hands, pilot format (R)",
    "T02": "gloves, pilot format (R)",
    "T03": "bare hands, final format (F)",
    "T04": "gloves, final format (F)",
}

# The pilot models know these signs without the suffix but the glove videos
# were recorded with *_Z and *_M labels
PILOT_NAMES = {"E_Z": "E", "É_Z": "É", "Ě_Z": "Ě", "C_M": "C", "Č_M": "Č"}
# S and Š were taught wrong in the pilot data
WRONG_IN_PILOT = ["S", "Š"]
# T03 and T04 show them correctly
CORRECT_S_PEOPLE = ["T03", "T04"]

# Constants to make code more readable (same as in landmarks_extraction.py)
LEFT_SLOT = 0
RIGHT_SLOT = 1
HAND_WRIST = 0

POSE_LEFT_SHOULDER = 0
POSE_RIGHT_SHOULDER = 1

POSE_IDX = list(range(11, 23))
POSE_LEFT_WRIST = POSE_IDX.index(15)
POSE_RIGHT_WRIST = POSE_IDX.index(16)

MIN_WRIST_VISIBILITY = 0.5

# During live demo I noticed how poorly MP detects landmarks on hand wearing glove
# Hand further than this from the wrist of the body is not considered a real hand
# It's just my own estimate to prevent random hands detenctions
MAX_WRIST_DISTANCE = 0.5

RESULTS_HEADER = ["person", "recording", "label", "sign", "frames", "one_hand", "two_hands",
                  "checked_hands", "false_hands", "usable_frames", "lstm", "mlp"]


# Returns rows of segments.csv that belong to the chosen people by parameter
# {"T01_dodatok1_stred": [(267, 312, "A"), ...]}
def load_segments(segments_csv, people):
    segments_by_recording = {}

    with open(segments_csv, "r", newline="", encoding="utf-8-sig") as csv_file:
        csv_reader = csv.DictReader(csv_file)
        for row in csv_reader:
            recording = row["recording"]
            if recording.split("_")[0] not in people:
                continue

            if recording not in segments_by_recording:
                segments_by_recording[recording] = []
            segments_by_recording[recording].append((int(row["start"]), int(row["end"]), row["label"]))

    return segments_by_recording


# Name of the sign as the pilot models know it, "" when they were never taught this sign
def pilot_sign(label, participant, known_signs):
    # If the name is not in POLOT_NAMES, returns the same label
    sign = PILOT_NAMES.get(label, label)

    if sign not in known_signs:
        return ""
    if (sign in WRONG_IN_PILOT) and (participant in CORRECT_S_PEOPLE):
        return ""

    return sign


# Checks if the detected hands lie near the wrists of the body
# Returns the ammount of hands detected and how many of them are most likely fake
def count_false_hands(hands, pose, pose_vis, width, height):
    shoulder_width = math.sqrt(((pose[POSE_LEFT_SHOULDER][0] - pose[POSE_RIGHT_SHOULDER][0]) * width) ** 2
                               + ((pose[POSE_LEFT_SHOULDER][1] - pose[POSE_RIGHT_SHOULDER][1]) * height) ** 2)
    if not shoulder_width >= 1:
        return 0, 0

    checked = 0
    false_hands = 0
    for slot, pose_wrist in [(LEFT_SLOT, POSE_LEFT_WRIST), (RIGHT_SLOT, POSE_RIGHT_WRIST)]:
        # Skip the hand that wasn't detected or when the wrist of the body can't be trusted
        if np.isnan(hands[slot][HAND_WRIST][0]) or pose_vis[pose_wrist] < MIN_WRIST_VISIBILITY:
            continue

        distance_x = (hands[slot][HAND_WRIST][0] - pose[pose_wrist][0]) * width
        distance_y = (hands[slot][HAND_WRIST][1] - pose[pose_wrist][1]) * height
        checked += 1

        if math.sqrt(distance_x ** 2 + distance_y ** 2) / shoulder_width > MAX_WRIST_DISTANCE:
            false_hands += 1

    return checked, false_hands


# Goes through all segments and measures how well MediaPipe was able to find hands
# Returns 2 lists of the same length:
#   rows      - one dictionary per shown sign (keys are RESULTS_HEADER)
#   sequences - frames of the sign that can be used by the networks, a frame is 86 numbers
def measure_detection(data_dir, segments_by_recording, known_signs):
    rows = []
    sequences = []

    for recording, segments in segments_by_recording.items():
        participant = recording.split("_")[0]
        with np.load(data_dir / "landmarks" / f"{recording}.npz") as data:
            hands = data["hands"]
            pose = data["pose"]
            pose_vis = data["pose_vis"]
            width = int(data["width"])
            height = int(data["height"])
        frame_count = len(hands)

        for start, end, label in segments:
            row = {"person": participant, "recording": recording, "label": label,
                   "sign": pilot_sign(label, participant, known_signs),
                   "frames": 0, "one_hand": 0, "two_hands": 0, "checked_hands": 0, "false_hands": 0}
            sequence = []

            # The same window as during training
            for frame in range(min(start + SHIFT_FRAMES, frame_count), min(end + SHIFT_FRAMES, frame_count)):
                hand_count = 0
                for slot in LEFT_SLOT, RIGHT_SLOT:
                    if not np.isnan(hands[frame][slot][HAND_WRIST][0]):
                        hand_count += 1

                row["frames"] += 1
                if hand_count >= 1:
                    row["one_hand"] += 1
                if hand_count == 2:
                    row["two_hands"] += 1

                checked, false_hands = count_false_hands(hands[frame], pose[frame], pose_vis[frame], width, height)
                row["checked_hands"] += checked
                row["false_hands"] += false_hands

                features = frame_features(hands[frame], pose[frame], width, height)
                if features is not None:
                    sequence.append(features)

            row["usable_frames"] = len(sequence)
            row["lstm"] = ""
            row["mlp"] = ""
            rows.append(row)
            sequences.append(sequence)

    return rows, sequences


# Both networks guess the signs, the guesses are written into rows
def guess_signs(rows, sequences, saved_lstm, mlp):
    # Only signs that the models know and in which the hands were found in enough frames
    chosen = []
    for i in range(len(rows)):
        if rows[i]["sign"] != "" and len(sequences[i]) >= MIN_SEQUENCE_FRAMES:
            chosen.append(i)
    if not chosen:
        return

    # LSTM - whole signs at once
    class_names = saved_lstm["class_names"]
    model = SignLSTM(len(class_names), saved_lstm["pooling"])
    model.load_state_dict(saved_lstm["weights"])

    chosen_sequences = []
    for i in chosen:
        chosen_sequences.append(sequences[i])

    data, lengths = pad_sequences(chosen_sequences)
    data = apply_scaler(data, lengths, saved_lstm["mean"].numpy(), saved_lstm["std"].numpy())

    predicted_ids = predict(model, data, lengths, torch.device("cpu"))
    for k in range(len(chosen)):
        rows[chosen[k]]["lstm"] = class_names[predicted_ids[k]]

    # MLP - every frame votes for one sign
    for i in chosen:
        votes = Counter(mlp.predict(np.array(sequences[i])))
        rows[i]["mlp"] = str(votes.most_common(1)[0][0])


# part / whole in percent as a text
def percent(part, whole):
    if whole == 0:
        return "-"
    return f"{100 * part / whole:.1f}%"


# Sum of one column
def total(rows, column):
    result = 0
    for row in rows:
        result += row[column]
    return result


# Number of signs guessed correctly
def correct_signs(rows, column):
    correct = 0
    for row in rows:
        if row[column] == row["sign"]:
            correct += 1
    return correct


# Prints two summary tables into stdout
def print_summary(rows, people):
    print("\n1. MediaPipe: were the hands found?")
    print(f"{'':6}{'videos':>8}{'signs':>8}{'min. 1 hand':>14}{'both hands':>13}{'false hands':>14}")
    for person in people:
        chosen = []
        recordings = set()
        for row in rows:
            if row["person"] == person:
                chosen.append(row)
                recordings.add(row["recording"])
        frames = total(chosen, "frames")
        print(f"{person:6}{len(recordings):8}{len(chosen):8}{percent(total(chosen, 'one_hand'), frames):>14}"
              f"{percent(total(chosen, 'two_hands'), frames):>13}"
              f"{percent(total(chosen, 'false_hands'), total(chosen, 'checked_hands')):>14}   {DESCRIPTIONS.get(person, '')}")
    print("(min. 1 hand, both hands = share of frames, false hands = share of detected hands far from the body's wrist)")

    print("\n2. Networks: were the signs recognised? (only signs known from the pilot)")
    print(f"{'':6}{'signs':>8}{'enough frames':>16}{'LSTM all':>11}{'MLP all':>10}{'LSTM enough':>14}{'MLP enough':>13}")
    for person in people:
        known = []
        enough = []
        for row in rows:
            if row["person"] == person and row["sign"] != "":
                known.append(row)
                if row["usable_frames"] >= MIN_SEQUENCE_FRAMES:
                    enough.append(row)
        lstm = correct_signs(enough, "lstm")
        mlp = correct_signs(enough, "mlp")
        print(f"{person:6}{len(known):8}{percent(len(enough), len(known)):>16}{percent(lstm, len(known)):>11}"
              f"{percent(mlp, len(known)):>10}{percent(lstm, len(enough)):>14}{percent(mlp, len(enough)):>13}")
    print("(all = a sign without hands counts as a mistake, enough = only signs with hands found in at least "
          f"{MIN_SEQUENCE_FRAMES} frames)")


# Share of frames with both hands for every sign
# It's used to see if signs such as numbers 11 - 19 are detected
# I noticed that MP has problem detecting those even without gloves
def print_signs(rows, people):
    labels = []
    for row in rows:
        if row["label"] not in labels:
            labels.append(row["label"])

    print("\n3. Frames with both hands found, for every sign (some signs are shown with one hand only)")
    header = f"{'sign':6}"
    for person in people:
        header += f"{person:>9}"
    print(header)
    for label in labels:
        line = f"{label:6}"
        for person in people:
            chosen = []
            for row in rows:
                if row["person"] == person and row["label"] == label:
                    chosen.append(row)
            line += f"{percent(total(chosen, 'two_hands'), total(chosen, 'frames')):>9}"
        print(line)


def main():
    # so that letters like š can be printed
    sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Tests trained models")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="folder with landmarks/ and segments.csv")
    parser.add_argument("--people", nargs="+", default=DEFAULT_PEOPLE, help="participant codes, e.g. T01 T02")
    args = parser.parse_args()

    # Load trained models
    saved_lstm = torch.load(MODELS_DIR / LSTM_MODEL, map_location="cpu")
    mlp = joblib.load(MODELS_DIR / MLP_MODEL)
    print(f"models: {LSTM_MODEL}, {MLP_MODEL}")

    segments_by_recording = load_segments(args.data_dir / "segments.csv", args.people)
    if not segments_by_recording:
        print(f"ERR: no extracted recordings of {args.people} in {args.data_dir}")
        return

    rows, sequences = measure_detection(args.data_dir, segments_by_recording, saved_lstm["class_names"])
    guess_signs(rows, sequences, saved_lstm, mlp)

    print_summary(rows, args.people)
    print_signs(rows, args.people)

    RESULTS_CSV.parent.mkdir(exist_ok=True)
    with open(RESULTS_CSV, "w", newline="", encoding="utf-8") as csv_file:
        csv_writer = csv.DictWriter(csv_file, fieldnames=RESULTS_HEADER)
        csv_writer.writeheader()
        csv_writer.writerows(rows)
    print(f"\nsaved: {RESULTS_CSV}")


if __name__ == "__main__":
    main()
