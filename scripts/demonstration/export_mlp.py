import csv
from collections import Counter

import numpy as np
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict

# Reuses the functions of train_mlp.py, so the MLP is exactly the same as before
from train_mlp import ROOT, load_segments, build_dataset, create_model

RESULTS_PATH = ROOT / "results" / "mlp.csv"


# Saves one row per shown sign (majority vote over its frames),
# in the same format as train_lstm.py, so the notebook can compare them
def main():
    features_rows, labels, participants, segment_ids = build_dataset()

    # Name of the recording for every segment id, in the same order as in build_dataset()
    recording_of_segment = []
    for recording, segments in load_segments().items():
        for segment in segments:
            recording_of_segment.append(recording)

    # Same leave-one-person-out evaluation as in train_mlp.py
    predictions = cross_val_predict(create_model(), np.array(features_rows), labels, groups=participants,
                                    cv=LeaveOneGroupOut(), n_jobs=4)

    # Collect the votes of all frames of each segment
    votes = {}
    true_label = {}
    person_of_segment = {}
    for i in range(len(labels)):
        if segment_ids[i] not in votes:
            votes[segment_ids[i]] = Counter()
            true_label[segment_ids[i]] = labels[i]
            person_of_segment[segment_ids[i]] = participants[i]
        votes[segment_ids[i]][predictions[i]] += 1

    RESULTS_PATH.parent.mkdir(exist_ok=True)
    correct = 0
    with open(RESULTS_PATH, "w", newline="", encoding="utf-8") as csv_file:
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(["person", "recording", "sign", "predicted"])
        for segment_id in votes:
            winner = votes[segment_id].most_common(1)[0][0]
            if winner == true_label[segment_id]:
                correct += 1
            csv_writer.writerow([person_of_segment[segment_id], recording_of_segment[segment_id],
                                 true_label[segment_id], winner])

    print(f"MLP sign accuracy (leave-one-person-out): {correct / len(votes):.4f}")
    print(f"saved: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
