import argparse
import copy
import csv
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from features import frame_features

ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = ROOT / "data"
LANDMARKS_DIR = DATA_DIR / "landmarks"
SEGMENTS_CSV = DATA_DIR / "segments.csv"
# Everything one run produces goes into one folder (--out-dir), run_experiments.py chooses it
DEFAULT_OUT_DIR = ROOT / "results" / "runs" / "manual"

# Same window was used for training mlp model
SHIFT_FRAMES = 15
END_TRIM_FRAMES = 0
# Sign with fewer usable frames than this is thrown away
MIN_SEQUENCE_FRAMES = 5
# The same 17 as the MLP learned
ALL_SIGNS = ["A", "Á", "E", "É", "Ě", "C", "Č", "R", "Ř", "S", "Š", "5", "6", "7", "8", "9", "10"]
# These dynamic signs undergo augmentation because the direction in which
# they are performed is different for each signer (á and é have to be performed from top to bottom)
HACEK_SIGNS = ["Č", "Ě", "Ř", "Š"]

# Input values
INPUT_FEATURE_COUNT = 86
HAND_FEATURE_COUNT = 42
LEFT_FLAG = 84
RIGHT_FLAG = 85

# Model and training settings
HIDDEN_SIZE = 128       # size of the LSTM memory (128 numbers)
LAYER_COUNT = 2         # two layers
DROPOUT = 0.3           # during training randomly zero 30% of values passed to the next layer
BATCH_SIZE = 64         # how many signs are processed before the weights are updated
LEARNING_RATE = 0.001   # step used for calculating new weights
DEFAULT_EPOCHS = 60     # how many times is all the training data processed

# The sign is recognised again from only the first 5 %, 10 %, ... 100 % of its frames
PERCENTS = list(range(5, 101, 5))

LOG_EVERY_EPOCHS = 10   # log the progress every 10 epochs
RANDOM_SEED = 0         # every training starts with the same random weights, so runs can be repeated

# Limits how many CPU threads can PyTorch use when script is run on SOPHIE
CPU_THREADS = 4

# Returns content of segments.csv as a dictionary {"R01_kolo1_lava":  [(267, 312, "A"), ...]}
def load_segments():
    segments_by_recording = {}

    with open(SEGMENTS_CSV, "r", newline="", encoding="utf-8-sig") as csv_file:
        csv_reader = csv.DictReader(csv_file)
        for row in csv_reader:
            recording = row["recording"]
            if recording not in segments_by_recording:
                segments_by_recording[recording] = []

            # For example (268, 313, "A")
            segment = (int(row["start"]), int(row["end"]), row["label"])
            segments_by_recording[recording].append(segment)

    return segments_by_recording


# Builds one sequence per shown sign
# Returns 5 values:
#   sequences    - list of sequences, a sequence is a list of frames, a frame is 86 numbers
#   labels       - performed sign captured by sequence
#   participants - participant code that performed the sign during the sequence
#   recordings   - name of the video the sequence comes from, f.e. "R01_kolo1_lava"
#   skipped      - how many signs were thrown away (for having too few usable frames)
# people_prefix specifies data of which participants are relevant, f.e. "R" only
# end_trim_frames represents how many frames should be cut off at the end of each window (zero by default)
def build_sequences(people_prefix, end_trim_frames):
    sequences = []
    labels = []
    participants = []
    recordings = []
    skipped = 0

    for recording, segments in load_segments().items():
        participant = recording.split("_")[0]
        if not participant.startswith(people_prefix):
            continue

        with np.load(LANDMARKS_DIR / f"{recording}.npz") as data:
            hands = data["hands"]
            pose = data["pose"]
            width = int(data["width"])
            height = int(data["height"])
        frame_count = len(hands)

        for start, end, label in segments:
            if label not in ALL_SIGNS:
                continue

            shifted_start = min(start + SHIFT_FRAMES, frame_count)
            shifted_end = min(end + SHIFT_FRAMES - end_trim_frames, frame_count)

            sequence = []
            for frame in range(shifted_start, shifted_end):
                features = frame_features(hands[frame], pose[frame], width, height)
                if features is None:
                    continue
                sequence.append(features)

            if len(sequence) < MIN_SEQUENCE_FRAMES:
                skipped += 1
                continue

            sequences.append(sequence)
            labels.append(label)
            participants.append(participant)
            recordings.append(recording)

    return sequences, labels, participants, recordings, skipped

# Mirrors one frame which represents signs performed by left-handed person
# The input param frame = 86 numbers and returns 86 augmented values
def mirror_frame(frame):
    # Initialize array
    mirrored = np.zeros(INPUT_FEATURE_COUNT, dtype=np.float32)

    for hand in range(2):
        # First hand = 0 - 41
        # Second hand = 42 - 83
        source_start = hand * HAND_FEATURE_COUNT
        # the left hand becomes the right one and vice versa
        target_start = (1 - hand) * HAND_FEATURE_COUNT

        for i in range(HAND_FEATURE_COUNT):
            # Read the feature value and mirror it only if it's the x coordinate
            value = frame[source_start + i]
            if i % 2 == 0:
                value = -value
            mirrored[target_start + i] = value

    # Change even the last two values representing the hands
    mirrored[LEFT_FLAG] = frame[RIGHT_FLAG]
    mirrored[RIGHT_FLAG] = frame[LEFT_FLAG]

    return mirrored


# Does three types of augmentation:
# - Letters with a caron ("č, ě, ř, š") can be performed in either direction
# - When left-handed person performs the sign, its coordinates are mirrored
# - Combination of the two mentioned above
# Receives on input the 3 lists produced by build_sequences and returns augmented data
def make_augmented(sequences, labels, participants, use_mirror, use_reverse):
    new_sequences = []
    new_labels = []
    new_participants = []

    for i in range(len(sequences)):
        if use_mirror:
            mirrored_sequence = []
            for t in range(len(sequences[i])):
                mirrored_sequence.append(mirror_frame(sequences[i][t]))

            new_sequences.append(mirrored_sequence)
            new_labels.append(labels[i])
            new_participants.append(participants[i])

        if use_reverse and labels[i] in HACEK_SIGNS:
            reversed_sequence = []
            for t in range(len(sequences[i]) - 1, -1, -1):
                reversed_sequence.append(sequences[i][t])

            new_sequences.append(reversed_sequence)
            new_labels.append(labels[i])
            new_participants.append(participants[i])

        if use_mirror and use_reverse and labels[i] in HACEK_SIGNS:
            mirrored_reversed_sequence = []
            for t in range(len(sequences[i]) - 1, -1, -1):
                mirrored_reversed_sequence.append(mirror_frame(sequences[i][t]))

            new_sequences.append(mirrored_reversed_sequence)
            new_labels.append(labels[i])
            new_participants.append(participants[i])

    return new_sequences, new_labels, new_participants


# Each sequence consists of a different number of frames. Therefore, one table with all sequences is needed.
# Shorter ones are appended with zeros up to the frame count of the longest sequence.
# sequences: list of sequences from build_sequences()
# Returns data[(sign count, longest sequence, 86 frame_features values), ...] and
# lengths[(sign count), ...] = real frame count of each sign
def pad_sequences(sequences):
    sequence_count = len(sequences)

    lengths = np.zeros(sequence_count, dtype=np.int64)
    for i in range(sequence_count):
        lengths[i] = len(sequences[i])

    max_length = 0
    for i in range(sequence_count):
        if lengths[i] > max_length:
            max_length = lengths[i]

    data = np.zeros((sequence_count, max_length, INPUT_FEATURE_COUNT), dtype=np.float32)
    for i in range(sequence_count):
        for t in range(lengths[i]):
            data[i][t] = sequences[i][t]

    return data, lengths


# Computes mean and standard deviation of each of the 86 features
# computed ONLY from the signs in train_ids so that testing is performed on unbiased data
def compute_scaler(data, lengths, train_ids):
    feature_sum = np.zeros(INPUT_FEATURE_COUNT, dtype=np.float64)
    frame_total = 0
    for i in train_ids:
        for t in range(lengths[i]):
            feature_sum += data[i][t]
            frame_total += 1
    mean = feature_sum / frame_total

    squared_difference_sum = np.zeros(INPUT_FEATURE_COUNT, dtype=np.float64)
    for i in train_ids:
        for t in range(lengths[i]):
            difference = data[i][t] - mean
            squared_difference_sum += difference * difference
    std = np.sqrt(squared_difference_sum / frame_total)

    # A feature that never changes would cause division by zero
    for feature in range(INPUT_FEATURE_COUNT):
        if std[feature] < 1e-6:
            std[feature] = 1.0

    return mean.astype(np.float32), std.astype(np.float32)


# Returns a scaled copy of data, padding stays zero
# Input parameters are calculated via compute_scaler(...)
def apply_scaler(data, lengths, mean, std):
    scaled = np.zeros_like(data)
    for i in range(len(data)):
        for t in range(lengths[i]):
            scaled[i][t] = (data[i][t] - mean) / std
    return scaled


class SignLSTM(nn.Module):
    # LSTM produces 128 values * 45 frames for each sign, which has to be reduced into 128 values
    # Moreover these 128 values are later converted to the 17 detected signs (That's what pooling is good for)
    # Two implemented ways of pooling:
    #    "mean" = average of the LSTM output over all frames,
    #    "last" = the state after the last frame
    def __init__(self, class_count, pooling):
        super().__init__()
        self.pooling = pooling
        # Creates LSTM with random starting values
        self.lstm = nn.LSTM(input_size=INPUT_FEATURE_COUNT,
                            hidden_size=HIDDEN_SIZE,
                            num_layers=LAYER_COUNT,
                            batch_first=True,
                            dropout=DROPOUT)
        self.dropout = nn.Dropout(DROPOUT)
        self.classifier = nn.Linear(HIDDEN_SIZE, class_count)

    # batch_data: (batch (64 signs), longest sequence, 86), lengths: (batch) real frame counts
    # Returns scores (batch, class count), one score per sign class

    # This function is invoked every time when model(data) is used
    def forward(self, batch_data, lengths):
        # Tells the LSTM where each sequence really ends, so the zero padding is ignored
        packed = pack_padded_sequence(batch_data, lengths, batch_first=True, enforce_sorted=False)
        packed_output, (last_hidden, _) = self.lstm(packed)

        if self.pooling == "last":
            summary = last_hidden[-1]
        else:
            output, _ = pad_packed_sequence(packed_output, batch_first=True)
            output_sum = output.sum(dim=1)
            real_lengths = lengths.to(output_sum.device).to(torch.float32)
            summary = output_sum / real_lengths.unsqueeze(1)

        return self.classifier(self.dropout(summary))


# Returns the predicted class id for each sign in data
def predict(model, data, lengths, device):
    model.eval() # turns dropout off
    data_tensor = torch.from_numpy(data).to(device)
    lengths_tensor = torch.from_numpy(lengths)

    predictions = []

    with torch.no_grad(): # while making predictions, gradients are not calculated
        for batch_start in range(0, len(data), BATCH_SIZE):
            batch_end = min(batch_start + BATCH_SIZE, len(data))
            batch_ids = list(range(batch_start, batch_end))

            scores = model(data_tensor[batch_ids], lengths_tensor[batch_ids])

            for predicted_id in scores.argmax(dim=1).tolist():
                predictions.append(predicted_id)

    return predictions


# Returns for each sign a list of probabilities
def predict_probabilities(model, data, lengths, device):
    model.eval()
    data_tensor = torch.from_numpy(data).to(device)
    lengths_tensor = torch.from_numpy(lengths)

    with torch.no_grad():
        scores = model(data_tensor, lengths_tensor)
        probabilities = torch.softmax(scores, dim=1)

    return probabilities.cpu().tolist()

# Returns one weight per class for the loss function, rarer signs get a bigger weight.
# Needed because of augmentation: a háček sign ends up in the training data twice as often as other signs
def compute_class_weights(label_ids, class_count):
    counts = [0] * class_count
    for label_id in label_ids:
        counts[label_id] += 1

    weights = []
    for class_id in range(class_count):
        weights.append(len(label_ids) / (class_count * counts[class_id]))

    return weights


# Predicts every sign from only the first part of its frames, f.e. 40 % of them.
# The LSTM reads frames in order, so its output at frame k depends only on frames 0..k
# Returns a list: for every percent a list of predicted class ids
def predict_from_beginning(model, data, lengths, device, percents):
    model.eval()
    data_tensor = torch.from_numpy(data).to(device)

    predictions = []
    for _ in percents:
        predictions.append([])

    with torch.no_grad():
        # output: (sign count, longest sequence, 128) = the LSTM answer after every frame
        output, _ = model.lstm(data_tensor)
        output = output.cpu()    # picking single frames is much faster in normal memory
        for p in range(len(percents)):
            summaries = []
            for i in range(len(data)):
                frame_count = max(1, round(lengths[i] * percents[p] / 100))
                if model.pooling == "last":
                    summaries.append(output[i][frame_count - 1])
                else:
                    summaries.append(output[i][:frame_count].mean(dim=0))

            scores = model.classifier(torch.stack(summaries).to(device))
            predictions[p] = scores.argmax(dim=1).tolist()

    return predictions


# Calculates the share of signs that LSTM model classified correctly
def accuracy(true_ids, predicted_ids):
    correct = 0
    for i in range(len(true_ids)):
        if true_ids[i] == predicted_ids[i]:
            correct += 1

    return correct / len(true_ids)


# Trains a new network from scratch and keeps the weights from the epoch that was best on the VALIDATION person
# (val_data = None: no validation, the weights after the last epoch are kept - used for the final model)
# Returns 4 values: the model with its best weights, the best epoch number, the validation accuracy of that epoch
# and the history [(epoch, loss, validation accuracy), ...] used for the training graph
def train_model(train_data: np.ndarray, train_lengths: np.ndarray, train_label_ids: Sequence[int],
                val_data: Optional[np.ndarray], val_lengths: Optional[np.ndarray],
                val_label_ids: Optional[Sequence[int]], class_count: int, epochs: int,
                pooling: str, balance: bool, device: torch.device):
    # Initializes the random number generator for initial values
    torch.manual_seed(RANDOM_SEED)

    model = SignLSTM(class_count, pooling).to(device)
    if balance:
        class_weights = compute_class_weights(train_label_ids, class_count)
        cost_fun = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32).to(device))
    else:
        cost_fun = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    data_tensor = torch.from_numpy(train_data).to(device)
    lengths_tensor = torch.from_numpy(train_lengths)  # must stay on CPU for pack_padded_sequence
    labels_tensor = torch.tensor(train_label_ids, dtype=torch.long).to(device)
    sample_count = len(train_label_ids)

    best_accuracy = -1.0
    best_epoch = 0
    best_weights = None
    history = []

    for epoch in range(1, epochs + 1):
        model.train()

        # For each epoch, process the signs in different order so the LSTM does not learn the order
        order = torch.randperm(sample_count).tolist()
        cost_sum = 0.0
        batch_count = 0

        for batch_start in range(0, sample_count, BATCH_SIZE):
            batch_ids = order[batch_start:batch_start + BATCH_SIZE]

            scores = model(data_tensor[batch_ids], lengths_tensor[batch_ids])
            cost = cost_fun(scores, labels_tensor[batch_ids])

            optimizer.zero_grad() # erase gradients from previous step
            cost.backward() # backpropagation
            nn.utils.clip_grad_norm_(model.parameters(), 1.0) # exploding gradient problem prevention
            optimizer.step() # update weights

            cost_sum += cost.item()
            batch_count += 1

        # The final model has no validation person, it simply trains for the given number of epochs
        if val_data is None:
            best_epoch = epoch
            best_weights = copy.deepcopy(model.state_dict())
            if epoch % LOG_EVERY_EPOCHS == 0 or epoch == 1:
                print(f"    epocha {epoch:3}/{epochs}   loss {cost_sum / batch_count:.4f}")
            continue

        # After every epoch, evaluate LSTM on a person who wasn't included in training data
        assert val_lengths is not None
        assert val_label_ids is not None
        val_predictions = predict(model, val_data, val_lengths, device)
        val_accuracy = accuracy(val_label_ids, val_predictions)
        history.append((epoch, cost_sum / batch_count, val_accuracy))

        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_epoch = epoch
            best_weights = copy.deepcopy(model.state_dict())

        if epoch % LOG_EVERY_EPOCHS == 0 or epoch == 1:
            print(f"    epocha {epoch:3}/{epochs}   loss {cost_sum / batch_count:.4f}   "
                  f"presnosť na validačnom človeku {val_accuracy:.3f}")

    model.load_state_dict(best_weights)
    return model, best_epoch, best_accuracy, history


# Trains one network on ALL people and saves it, this is the model for the live demo.
# There is nobody left to validate on, so the number of epochs is taken from the previous trainings
def save_final_model(data, lengths, label_ids, class_names, epochs, args, device, model_path):
    all_ids = list(range(len(label_ids)))
    mean, std = compute_scaler(data, lengths, all_ids)
    scaled_data = apply_scaler(data, lengths, mean, std)

    print(f"\nFinal model: training on all people, {epochs} epochs")
    model, _, _, _ = train_model(scaled_data, lengths, label_ids, None, None, None,
                                 len(class_names), epochs, args.pooling, args.balance, device)

    # Weights are moved to CPU, so the file can be opened on a PC without a GPU
    weights = {}
    for name, value in model.state_dict().items():
        weights[name] = value.cpu()

    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"weights": weights,
                "mean": torch.from_numpy(mean),
                "std": torch.from_numpy(std),
                "class_names": class_names,
                "pooling": args.pooling,
                "shift_frames": SHIFT_FRAMES,
                "end_trim": args.end_trim}, model_path)
    print(f"saved: {model_path}")


# Rows = shown sign, columns = what the network said
# Correct guesses are shown on the diagonal
def print_confusion_matrix(true_ids, predicted_ids, class_names):
    class_count = len(class_names)
    matrix = []
    for row in range(class_count):
        matrix.append([0] * class_count)
    for i in range(len(true_ids)):
        matrix[true_ids[i]][predicted_ids[i]] += 1

    print("\nConfusion matrix (rows = shown signs, columns = LSTM guess):")
    print("      " + "".join(f"{name:>5}" for name in class_names))
    for row in range(class_count):
        print(f"{class_names[row]:>5} " + "".join(f"{matrix[row][col]:5}" for col in range(class_count)))


# Writes one CSV table, header is the list of column names and rows is a list of rows
def save_csv(csv_path, header, rows):
    csv_path.parent.mkdir(exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(header)
        csv_writer.writerows(rows)
    print(f"saved: {csv_path}")


# Chooses the GPU. Without a GPU the script stops, unless --allow-cpu is used
# Returns the device, or None when the script should stop
def choose_device(allow_cpu):
    # safe_gpu picks a GPU which nobody else is using (recommended on SOPHIE).
    # It has to be called before the first torch.cuda command
    try:
        import safe_gpu
    except ImportError:
        safe_gpu = None
        print("WARNING: safe_gpu is not installed, using the default GPU")
    else:
        try:
            safe_gpu.claim_gpus()
        except Exception as error:
            print(f"WARNING: safe_gpu could not get a free GPU: {error}")
            if not allow_cpu:
                return None

    if torch.cuda.is_available():
        print(f"device: {torch.cuda.get_device_name(0)}")
        return torch.device("cuda")

    if allow_cpu:
        print("device: CPU")
        return torch.device("cpu")

    return None


def main():
    global RANDOM_SEED

    parser = argparse.ArgumentParser(description="LSTM leave-one-person-out evaluation")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="training epochs per fold")
    parser.add_argument("--max-folds", type=int, default=0, help="only the first N people (0 = everyone), for a quick test")
    parser.add_argument("--pooling", choices=["mean", "last"], default="mean", help="how the whole sign is summarised")
    parser.add_argument("--prefix", default="", help="only people whose code starts with this, e.g. R (the 8 pilot friends)")
    parser.add_argument("--end-trim", type=int, default=END_TRIM_FRAMES, help="frames cut off the end of each window")
    parser.add_argument("--mirror", action="store_true", help="add mirrored copies of the training signs")
    parser.add_argument("--reverse", action="store_true", help="add time-reversed copies of the háček signs")
    parser.add_argument("--balance", action="store_true", help="give every sign the same weight in training")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="folder for the files of this run")
    parser.add_argument("--allow-cpu", action="store_true", help="run even without a GPU")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="random seed")
    parser.add_argument("--no-model", action="store_true", help="skip the final model")

    args = parser.parse_args()
    RANDOM_SEED = args.seed

    start_time = time.perf_counter()
    torch.set_num_threads(CPU_THREADS)
    device = choose_device(args.allow_cpu)
    if device is None:
        print("ERR: no GPU available, stopping (use --allow-cpu to run on CPU)")
        raise SystemExit(1)

    print(f"settings: people='{args.prefix}'  pooling={args.pooling}  mirror={args.mirror}  reverse={args.reverse}  "
          f"balance={args.balance}  shift={SHIFT_FRAMES}  end_trim={args.end_trim}  epochs={args.epochs}")

    # Prepare data for training and evaluation
    sequences, labels, participants, recordings, skipped = build_sequences(args.prefix, args.end_trim)
    original_count = len(sequences)

    # Augmented copies are added at the end (is_augmented tells them apart from the real recordings)
    new_sequences, new_labels, new_participants = make_augmented(
        sequences, labels, participants, args.mirror, args.reverse)
    is_augmented = [False] * original_count + [True] * len(new_sequences)

    sequences = sequences + new_sequences
    labels = labels + new_labels
    participants = participants + new_participants

    data, lengths = pad_sequences(sequences)
    class_names = sorted(set(labels))
    label_ids = []
    for label in labels:
        label_ids.append(class_names.index(label))
    print(f"signs: {original_count} (+{len(new_sequences)} augmented)   class count: {len(class_names)}   "
          f"people: {len(set(participants))}   dropped: {skipped}   longest sign (frames): {data.shape[1]}")

    people = sorted(set(participants))
    if len(people) < 3:
        print("ERR: at least three people are necessary")
        return

    folds = people
    if args.max_folds > 0:
        folds = people[:args.max_folds]

    all_true = []
    all_predicted = []
    person_accuracies = []
    prediction_rows = []    # [person, recording, shown sign, predicted, predicted_mirrored, predicted_reversed]
    over_time_counts = {}   # (percent, sign) -> [correct, total]
    history_rows = []       # [person, epoch, loss, validation accuracy]
    best_epochs = []        # used to choose the number of epochs of the final model
    for person in folds:
        # The next person in the list is the validation person
        validation_person = people[(people.index(person) + 1) % len(people)]

        train_ids = []
        val_ids = []
        test_ids = []
        for i in range(len(labels)):
            if participants[i] == person:
                if not is_augmented[i]:
                    test_ids.append(i)
            elif participants[i] == validation_person:
                if not is_augmented[i]:
                    val_ids.append(i)
            else:
                train_ids.append(i)

        print(f"\n[{person}] test (signs): {len(test_ids)}   validation ({validation_person}): {len(val_ids)}   "
              f"training: {len(train_ids)}")
        mean, std = compute_scaler(data, lengths, train_ids)
        scaled_data = apply_scaler(data, lengths, mean, std)

        train_label_ids = []
        for i in train_ids:
            train_label_ids.append(label_ids[i])

        val_label_ids = []
        for i in val_ids:
            val_label_ids.append(label_ids[i])

        test_label_ids = []
        for i in test_ids:
            test_label_ids.append(label_ids[i])

        # Train new LSTM
        model, best_epoch, best_val_accuracy, history = train_model(
            scaled_data[train_ids], lengths[train_ids], train_label_ids,
            scaled_data[val_ids], lengths[val_ids], val_label_ids,
            len(class_names), args.epochs, args.pooling, args.balance, device)

        best_epochs.append(best_epoch)
        predicted_ids = predict(model, scaled_data[test_ids], lengths[test_ids], device)
        probabilities = predict_probabilities(model, scaled_data[test_ids], lengths[test_ids], device)
        person_accuracy = accuracy(test_label_ids, predicted_ids)
        person_accuracies.append(person_accuracy)

        # Mirrored test - simulates left-handed person
        mirrored_sequences = []
        for i in test_ids:
            mirrored_sign = []
            for t in range(len(sequences[i])):
                mirrored_sign.append(mirror_frame(sequences[i][t]))
            mirrored_sequences.append(mirrored_sign)

        mirrored_data, mirrored_lengths = pad_sequences(mirrored_sequences)
        # scaled with the same mean and std as the normal test signs
        mirrored_data = apply_scaler(mirrored_data, mirrored_lengths, mean, std)
        mirrored_ids = predict(model, mirrored_data, mirrored_lengths, device)
        print(f"  [{person}] mirrored accuracy: {accuracy(test_label_ids, mirrored_ids):.3f}")

        # Reversed test - háček signs with the movement played backwards
        hacek_ids = []
        for i in test_ids:
            if labels[i] in HACEK_SIGNS:
                hacek_ids.append(i)

        reversed_guess = {}    # sign index -> predicted class id
        if hacek_ids:
            reversed_sequences = []
            for i in hacek_ids:
                reversed_sequences.append(sequences[i][::-1])

            reversed_data, reversed_lengths = pad_sequences(reversed_sequences)
            reversed_data = apply_scaler(reversed_data, reversed_lengths, mean, std)
            reversed_ids = predict(model, reversed_data, reversed_lengths, device)
            for k in range(len(hacek_ids)):
                reversed_guess[hacek_ids[k]] = reversed_ids[k]

        # How many signs are already right after the first X % of frames
        beginning_ids = predict_from_beginning(model, scaled_data[test_ids], lengths[test_ids],
                                               device, PERCENTS)
        for p in range(len(PERCENTS)):
            for k in range(len(test_ids)):
                key = (PERCENTS[p], class_names[test_label_ids[k]])
                if key not in over_time_counts:
                    over_time_counts[key] = [0, 0]
                if beginning_ids[p][k] == test_label_ids[k]:
                    over_time_counts[key][0] += 1
                over_time_counts[key][1] += 1

        for k in range(len(test_ids)):
            all_true.append(test_label_ids[k])
            all_predicted.append(predicted_ids[k])
            # Test signs are never augmented, so recordings[test_ids[k]] exists
            reversed_name = ""    # only háček signs have a reversed test

            if test_ids[k] in reversed_guess:
                reversed_name = class_names[reversed_guess[test_ids[k]]]

            row = [person, recordings[test_ids[k]],
                   class_names[test_label_ids[k]],
                   class_names[predicted_ids[k]],
                   class_names[mirrored_ids[k]],
                   reversed_name]
            for value in probabilities[k]:
                row.append(f"{value:.5f}")
            prediction_rows.append(row)

        for epoch, loss, val_accuracy in history:
            history_rows.append([person, epoch, f"{loss:.5f}", f"{val_accuracy:.5f}"])
        print(f"  [{person}] best epoch {best_epoch} (validation {best_val_accuracy:.3f})   "
              f"sign accuracy: {person_accuracy:.3f}")

    print(f"\nsign accuracy (leave-one-person-out): {accuracy(all_true, all_predicted):.3f}")

    accuracy_sum = 0.0
    for value in person_accuracies:
        accuracy_sum += value

    person_mean = accuracy_sum / len(person_accuracies)
    squared_sum = 0.0

    for value in person_accuracies:
        squared_sum += (value - person_mean) ** 2

    person_std = (squared_sum / len(person_accuracies)) ** 0.5

    print(f"Mean over people: {person_mean:.3f} ± {person_std:.3f}   (every person has the same weight)")

    print("\nsign accuracy:")
    for class_id in range(len(class_names)):
        shown = 0
        right = 0
        for i in range(len(all_true)):
            if all_true[i] == class_id:
                shown += 1
                if all_predicted[i] == class_id:
                    right += 1
        if shown > 0:
            print(f"  {class_names[class_id]:>3}: {right / shown:.3f}  ({right}/{shown})")

    print_confusion_matrix(all_true, all_predicted, class_names)

    over_time_rows = []
    for (percent, sign), (correct, total) in over_time_counts.items():
        over_time_rows.append([percent, sign, correct, total])

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    header = ["person", "recording", "sign", "predicted", "predicted_mirrored", "predicted_reversed"]
    for name in class_names:
        header.append("p_" + name)
    save_csv(out_dir / "predictions.csv", header, prediction_rows)
    save_csv(out_dir / "history.csv", ["person", "epoch", "loss", "val_accuracy"], history_rows)
    save_csv(out_dir / "over_time.csv", ["percent", "sign", "correct", "total"], over_time_rows)

    if not args.no_model:
        epoch_sum = 0
        for value in best_epochs:
            epoch_sum += value
        final_epochs = round(epoch_sum / len(best_epochs))
        save_final_model(data, lengths, label_ids, class_names, final_epochs, args, device,
                         out_dir / "model.pt")

    print(f"\nrun time: {(time.perf_counter() - start_time) / 60:.1f} min")


if __name__ == "__main__":
    main()
