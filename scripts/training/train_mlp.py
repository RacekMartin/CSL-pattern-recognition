import csv
import time
import numpy as np
from pathlib import Path
from collections import Counter

from sklearn.metrics import classification_report, confusion_matrix
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import joblib

import sys

sys.path.append(str(Path(__file__).resolve().parent.parent))

from features import frame_features
from train_lstm import mirror_frame

# Directory paths
ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = ROOT / "data"
LANDMARKS_DIR = DATA_DIR / "landmarks"
SEGMENTS_CSV = DATA_DIR / "segments.csv"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"

# (file with results, file with the model, are mirrored copies added to the training data)
VARIANTS = [
    ("mlp.csv", "mlp_v1.joblib", False),
    ("mlp_mirror.csv", "mlp_mirror.joblib", True),
]

"""
During video recordings, the script was already performing segmentation. 
Due to respondents late reactions I will try to extend the segmentation window
by 15 frames which is ~0.5s. This should not overlap the following sign 
"""
SHIFT_FRAMES = 15


# Returns content of segments.csv as a dictionary {"R01_kolo1_lava":  [(267, 312, "A"), ...]}
def load_segments():
    segments_by_recording = {}

    with open(SEGMENTS_CSV, "r", newline="", encoding="utf-8-sig") as csv_file:
        csv_reader = csv.DictReader(csv_file)
        for row in csv_reader:
            recording = row["recording"]

            # Only the pilot group R is used for training
            if not recording.startswith("R"):
                continue

            if recording not in segments_by_recording:
                segments_by_recording[recording] = []

            # For example (268, 313, "A")
            segment = (int(row["start"]), int(row["end"]), row["label"])
            segments_by_recording[recording].append(segment)

    return segments_by_recording


# Creates the dataset - sklearn requires training table with one row per frame
# (only when a hand is visible). Returns 4 lists of the same length:
def build_dataset():
    features_rows = []  # features_rows - 86 numbers per frame (X in sklearn)
    labels = []  # labels        - shown sign per frame (y in sklearn)
    participants = []
    segment_ids = []
    segment_id = 0

    # Iterate through each recording
    for recording, segments in load_segments().items():
        participant = recording.split("_")[0]

        with np.load(LANDMARKS_DIR / f"{recording}.npz") as data:
            hands = data["hands"]
            pose = data["pose"]
            width = int(data["width"])
            height = int(data["height"])
        frame_count = len(hands)

        # Iterate through each segment of the recording
        for start, end, label in segments:
            # Shift the segmentation window
            shifted_start = min(start + SHIFT_FRAMES, frame_count)
            shifted_end = min(end + SHIFT_FRAMES, frame_count)

            # Iterate through each frame of the segment
            for frame in range(shifted_start, shifted_end):
                # Create input vector from frame's landmarks
                features = frame_features(hands[frame], pose[frame], width, height)
                if features is None:
                    continue

                features_rows.append(features)
                labels.append(label)
                participants.append(participant)
                segment_ids.append(segment_id)

            segment_id += 1

    return features_rows, labels, participants, segment_ids


# Creates new untrained model: scaler + MLP chained together
def create_model():
    return make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(128, 64),
            early_stopping=True,
            max_iter=300,
            random_state=0,
            # By default uses ReLU (instead of sigmoid)
            # etc. other setting with default values
        )
    )


# For each participant calculates the share of correctly classified frames
def print_accuracy_per_participant(labels, predictions, participants):
    # Number of frames per one participant
    total = Counter()
    # Number of correctly guessed frames per one participant
    correct = Counter()

    for i in range(len(labels)):
        total[participants[i]] += 1
        if predictions[i] == labels[i]:
            correct[participants[i]] += 1

    for participant in sorted(total):
        print(f"  {participant}: {(correct[participant] / total[participant]) * 100:.2f}%")


# Calculates the majority vote for one segment and  returns the accuracy of
# correctly_recognized_segments / all segments
def segment_accuracy(labels, predictions, segment_ids):
    # Every camera is a separate recording. Recording consists of multiple segments (perfomed signs),
    # each consists of ~40 frames. The MLP classifier predicts the correct answer for each frames within one segment.

    # Counter of predicted labels within segment
    votes = {}
    # Actual label (sign performed) in the processed segment
    true_label = {}

    # Iterate through all frames of dataset
    for i in range(len(labels)):
        if (segment_ids[i] not in votes):
            votes[segment_ids[i]] = Counter()
            true_label[segment_ids[i]] = labels[i]
        votes[segment_ids[i]][predictions[i]] += 1

    # Calculate the achieved results
    correct = 0
    for segment_id, counter in votes.items():
        winner, _ = counter.most_common(1)[0]
        if winner == true_label[segment_id]:
            correct += 1

    return correct / len(votes)


# Evaluate the performance of classifier - what signs are being mistaken for which.
# Prints the confusion matrix for my knowledge
def print_confusion_matrix(labels, predictions, label_names):
    #         predicted: A    Á    R
    #    actually A:     8    2    0
    #    actually Á:     3    7    0
    #    actually R:     0    0   10

    matrix = confusion_matrix(labels, predictions, labels=label_names)

    # Print the header
    header = "     predicted: "
    for name in label_names:
        header += f"{name:>5}"
    print(header)

    # Print the rows
    for row_index in range(len(label_names)):
        line = f"actually {label_names[row_index]:>5}: "
        for count in matrix[row_index]:
            line += f"{count:5d}"
        print(line)


# Leave-one-person-out: for each person trains a new MLP on the rest of the people
# and lets it guess the frames of the person it has never seen
# I did use sklearn builtin cross validation function, but it didn't allow me to add
# mirrored copies only to the training data
# Returns 2 lists, one item per frame, each item consists of 17 probabilities:
#   normal_probabilities   - guesses for the original frames
#   mirrored_probabilities - guesses for the mirrored frames (simulated left-handed person)
def predict_everyone(rows, mirrored_rows, labels, participants, use_mirror):
    normal_probabilities = [None] * len(labels)
    mirrored_probabilities = [None] * len(labels)

    for person in sorted(set(participants)):
        train_rows = []
        train_labels = []
        test_ids = []
        for i in range(len(labels)):
            if participants[i] == person:
                test_ids.append(i)
                continue

            train_rows.append(rows[i])
            train_labels.append(labels[i])
            if use_mirror:
                train_rows.append(mirrored_rows[i])
                train_labels.append(labels[i])

        # New NN for every person
        model = create_model()
        model.fit(np.array(train_rows), train_labels)

        test_rows = []
        test_mirrored_rows = []
        for i in test_ids:
            test_rows.append(rows[i])
            test_mirrored_rows.append(mirrored_rows[i])

        normal = model.predict_proba(np.array(test_rows))
        mirrored = model.predict_proba(np.array(test_mirrored_rows))

        # Put the guesses back to the positions of the original frames
        for k in range(len(test_ids)):
            normal_probabilities[test_ids[k]] = normal[k]
            mirrored_probabilities[test_ids[k]] = mirrored[k]

        print(f"  [{person}] training frames: {len(train_rows)}   test frames: {len(test_ids)}", flush=True)

    return normal_probabilities, mirrored_probabilities


# For each frame picks the sign with the highest probability
# Returns list of signs, one per frame: ["A", "A", "Á", ...]
def pick_best_signs(probabilities, label_names):
    predictions = []

    # Iterate through each frame
    for i in range(len(probabilities)):
        # Find the position of the highest probability
        best = 0
        for sign in range(len(label_names)):
            if probabilities[i][sign] > probabilities[i][best]:
                best = sign

        predictions.append(label_names[best])

    return predictions


# Majority vote - each frame of the segment votes for one sign
# Returns the winning sign of each segment: {0: "A", 1: "Č", ...}
def vote_per_segment(predictions, segment_ids):
    # Counter of predicted labels within segment
    votes = {}
    for i in range(len(predictions)):
        if segment_ids[i] not in votes:
            votes[segment_ids[i]] = Counter()
        votes[segment_ids[i]][predictions[i]] += 1

    winners = {}
    for segment_id, counter in votes.items():
        winner, _ = counter.most_common(1)[0]
        winners[segment_id] = winner

    return winners


# Calculates the average probability of each sign over all frames of the segment (needed for ROC and PR curves)
# Returns 17 probabilities for each segment: {0: [0.6, 0.4, ...], 1: [...], ...}
def average_per_segment(probabilities, segment_ids, sign_count):
    # Sum of probabilities within segment
    sums = {}
    # Number of frames within segment
    frame_counts = Counter()

    for i in range(len(probabilities)):
        if segment_ids[i] not in sums:
            sums[segment_ids[i]] = [0.0] * sign_count

        frame_counts[segment_ids[i]] += 1
        for sign in range(sign_count):
            sums[segment_ids[i]][sign] += probabilities[i][sign]

    averages = {}
    for segment_id in sums:
        averages[segment_id] = []
        for sign in range(sign_count):
            averages[segment_id].append(sums[segment_id][sign] / frame_counts[segment_id])

    return averages


# Saves one row per segment (performed sign) into a csv file,
# the format is the same as in train_lstm.py so that both models can be compared
def save_results(csv_path, labels, participants, segment_ids, label_names, winners, mirrored_winners, averages):
    # Find out which sign was performed in the segment and by whom
    true_label = {}
    participant_of_segment = {}
    for i in range(len(labels)):
        true_label[segment_ids[i]] = labels[i]
        participant_of_segment[segment_ids[i]] = participants[i]

    # Find out which recording the segment comes from (same order as in build_dataset)
    recording_of_segment = []
    for recording, segments in load_segments().items():
        for _ in segments:
            recording_of_segment.append(recording)

    # Names of the columns
    header = ["person", "recording", "sign", "predicted", "predicted_mirrored"]
    for name in label_names:
        header.append("p_" + name)

    with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(header)

        for segment_id in winners:
            row = [participant_of_segment[segment_id], recording_of_segment[segment_id],
                   true_label[segment_id], winners[segment_id], mirrored_winners[segment_id]]
            for probability in averages[segment_id]:
                row.append(f"{probability:.5f}")
            csv_writer.writerow(row)

    print(f"Saved results: {csv_path}")


# Final model for the live demo is trained on every person from dataset
def save_final_model(model_path, features_rows, mirrored_rows, labels, use_mirror):
    train_rows = []
    train_labels = []
    for i in range(len(labels)):
        train_rows.append(features_rows[i])
        train_labels.append(labels[i])
        if use_mirror:
            train_rows.append(mirrored_rows[i])
            train_labels.append(labels[i])

    model = create_model()
    model.fit(np.array(train_rows), train_labels)
    joblib.dump(model, model_path)
    print(f"Saved model: {model_path}")


def main():
    start_time = time.perf_counter()
    RESULTS_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)

    # Create dataset
    features_rows, labels, participants, segment_ids = build_dataset()
    label_names = sorted(set(labels))

    # Create mirrored copy of each frame (simulates left-handed person)
    mirrored_rows = []
    for row in features_rows:
        mirrored_rows.append(mirror_frame(row))

    # Print summary of the whole dataset
    print(f"frame: {len(labels)}   nb of different signs: {len(label_names)}   people count: {len(set(participants))}")
    print("Frame count per sign:", dict(sorted(Counter(labels).items())))

    # First without mirrored copies in training data, then with them
    for results_name, model_name, use_mirror in VARIANTS:
        print("")
        print(f"===== {model_name}   mirrored copies in training: {use_mirror} =====")

        # Leave-one-person-out - every frame is predicted by a model that never saw that person
        print("Leave-one-person-out")
        """
        Cross validation is performed 8 times - 8 different people, resulting in 8 models.
        Each model leaves one person out and is trained on the frames of 7 remaining people
        """
        normal_probabilities, mirrored_probabilities = predict_everyone(
            features_rows, mirrored_rows, labels, participants, use_mirror)

        # Turn 17 probabilities of each frame into one predicted sign
        predictions = pick_best_signs(normal_probabilities, label_names)
        mirrored_predictions = pick_best_signs(mirrored_probabilities, label_names)

        # Overall results
        correct_frames = 0
        for i in range(len(labels)):
            if predictions[i] == labels[i]:
                correct_frames += 1
        print(f"Accuracy (frames): {(correct_frames / len(labels)) * 100:.2f}%")
        print(f"Accuracy (signs, majority vote): {segment_accuracy(labels, predictions, segment_ids) * 100:.2f}%")
        print(
            f"Accuracy (MIRRORED signs, majority vote): {segment_accuracy(labels, mirrored_predictions, segment_ids) * 100:.2f}%")

        # Per person results
        print_accuracy_per_participant(labels, predictions, participants)
        print()
        print(classification_report(labels, predictions, labels=label_names, zero_division=0))
        print_confusion_matrix(labels, predictions, label_names)

        # Join frames of each segment into one result and save it
        print("")
        winners = vote_per_segment(predictions, segment_ids)
        mirrored_winners = vote_per_segment(mirrored_predictions, segment_ids)
        averages = average_per_segment(normal_probabilities, segment_ids, len(label_names))
        save_results(RESULTS_DIR / results_name, labels, participants, segment_ids, label_names,
                     winners, mirrored_winners, averages)

        print("Training the final model")
        save_final_model(MODELS_DIR / model_name, features_rows, mirrored_rows, labels, use_mirror)

    print(f"Done ({time.perf_counter() - start_time:.0f} s)")


if __name__ == "__main__":
    main()
