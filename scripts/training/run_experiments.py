"""
Trains and compares everything.

It trains every LSTM variant up to 5 times, joins the results into a few CSV files,
picks the final model and saves it as models/lstm_final.pt.
A finished run is skipped, so after an interruption just start the script again.
"""
import csv
import ctypes
import os
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent.parent
TRAIN_SCRIPT = SCRIPT_DIR / "train_lstm.py"
MLP_SCRIPT = SCRIPT_DIR / "export_mlp.py"
RESULTS_DIR = ROOT / "results"
RUNS_DIR = RESULTS_DIR / "runs"          # temporary, deleted when everything is finished
MODELS_DIR = ROOT / "models"
FINAL_MODEL = MODELS_DIR / "lstm_final.pt"

# Every variant is repeated with each seed (different random start of the network)
SEEDS = [0, 1, 2, 3, 4]

# (short name, name shown in tables and graphs, switches for train_lstm.py)
VARIANTS = [
    ("mean_none", "mean, bez augmentácie", []),
    ("mean_mirror", "mean, zrkadlenie", ["--mirror"]),
    ("mean_reverse", "mean, otočenie", ["--reverse"]),
    ("mean_all", "mean, všetky", ["--mirror", "--reverse"]),
    ("mean_all_balanced", "mean, všetky + vyváženie", ["--mirror", "--reverse", "--balance"]),
    ("last_all", "last, všetky", ["--pooling", "last", "--mirror", "--reverse"]),
    ("last_all_balanced", "last, všetky + vyváženie", ["--pooling", "last", "--mirror", "--reverse", "--balance"]),
    ("mean_trim10", "mean, orez 10 snímok", ["--end-trim", "10"]),
]

# The final model is one of these (all of them use all augmentations).
# The one with the best VALIDATION accuracy wins. When several are within TOLERANCE points
# of the best one, the one listed first here wins
CANDIDATES = ["mean_all_balanced", "mean_all", "last_all_balanced", "last_all"]
TOLERANCE = 1.0

SUMMARY_PATH = RESULTS_DIR / "lstm_summary.csv"


# The laptop stays usable and does not fall asleep while the script runs
def lower_priority_and_stay_awake():
    if os.name != "nt":
        return

    BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
    ES_CONTINUOUS = 0x80000000
    ES_SYSTEM_REQUIRED = 0x00000001

    kernel32 = ctypes.windll.kernel32
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    # train_lstm.py processes started from here get the same lower priority
    kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS)
    kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


def read_csv(path):
    with open(path, "r", newline="", encoding="utf-8") as csv_file:
        return list(csv.DictReader(csv_file))


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as csv_file:
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(header)
        csv_writer.writerows(rows)
    print(f"saved: {path}")


# Trains one variant with one seed, everything goes into its own folder
# Returns False when the training failed
def train_one(name, switches, seed, environment):
    out_dir = RUNS_DIR / f"{name}_seed{seed}"
    log_path = out_dir / "log.txt"
    # only the candidates for the final model save a model, and only for the first seed
    save_model = (name in CANDIDATES) and (seed == SEEDS[0])

    # "run time:" is the last line train_lstm.py prints, so everything is trained and saved
    if log_path.exists() and "run time:" in log_path.read_text(encoding="utf-8", errors="replace"):
        print("    already done")
        return True

    out_dir.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(TRAIN_SCRIPT), "--prefix", "R", "--seed", str(seed),
               "--out-dir", str(out_dir)] + switches
    if not save_model:
        command.append("--no-model")

    with open(log_path, "w", encoding="utf-8") as log_file:
        subprocess.run(command, stdout=log_file, stderr=subprocess.STDOUT, env=environment)

    # The exit code is not reliable on this laptop (crash while closing), the log is
    if "run time:" not in log_path.read_text(encoding="utf-8", errors="replace"):
        print(f"ERR: the run failed, look into {log_path}")
        return False
    return True


# Joins one kind of file from all runs, adds the columns "variant" and "seed"
def join_runs(file_name, out_path):
    header = []
    rows = []
    for name, label, switches in VARIANTS:
        for seed in SEEDS:
            for row in read_csv(RUNS_DIR / f"{name}_seed{seed}" / file_name):
                header = ["variant", "seed"] + list(row.keys())
                rows.append([name, seed] + list(row.values()))
    write_csv(out_path, header, rows)


# Share of equal values in two columns, in percent. Rows with an empty guess are left out
def accuracy(rows, column):
    correct = 0
    total = 0
    for row in rows:
        if row[column] == "":
            continue
        total += 1
        if row["sign"] == row[column]:
            correct += 1
    return 100 * correct / total


# Validation accuracy of the chosen epoch, average over all people and seeds
def validation_accuracy(history_rows):
    best = {}    # (seed, person) -> best validation accuracy
    for row in history_rows:
        key = (row["seed"], row["person"])
        value = float(row["val_accuracy"])
        if key not in best or value > best[key]:
            best[key] = value
    return 100 * sum(best.values()) / len(best)


# One row per variant: how good it is, and which one is the final model
def make_summary():
    predictions = read_csv(RESULTS_DIR / "lstm_predictions.csv")
    history = read_csv(RESULTS_DIR / "lstm_history.csv")

    values = {}
    for name, label, switches in VARIANTS:
        rows = []
        for row in predictions:
            if row["variant"] == name:
                rows.append(row)
        history_rows = []
        for row in history:
            if row["variant"] == name:
                history_rows.append(row)
        values[name] = [validation_accuracy(history_rows), accuracy(rows, "predicted"),
                        accuracy(rows, "predicted_mirrored"), accuracy(rows, "predicted_reversed")]

    best_validation = max(values[name][0] for name in CANDIDATES)
    winner = None
    for name in CANDIDATES:
        if values[name][0] >= best_validation - TOLERANCE:
            winner = name
            break

    summary_rows = []
    for name, label, switches in VARIANTS:
        row = [name, label]
        for value in values[name]:
            row.append(f"{value:.2f}")
        row.append("yes" if name == winner else "")
        summary_rows.append(row)

    return winner, summary_rows


def print_summary():
    print(f"\n{'LSTM variant':28}{'validation':>12}{'test':>8}{'mirrored':>10}{'reversed':>10}")
    for row in read_csv(SUMMARY_PATH):
        mark = "   <-- final model" if row["final"] == "yes" else ""
        print(f"{row['label']:28}{float(row['validation']):12.1f}{float(row['test']):8.1f}"
              f"{float(row['mirrored']):10.1f}{float(row['reversed']):10.1f}{mark}")


def main():
    # so that letters like š can be printed
    sys.stdout.reconfigure(encoding="utf-8")

    if SUMMARY_PATH.exists() and not list(RUNS_DIR.glob("*_seed*")):
        print("Everything is already trained. To train again, delete results/lstm_summary.csv")
        print_summary()
        return

    lower_priority_and_stay_awake()
    RESULTS_DIR.mkdir(exist_ok=True)
    # UTF-8 so that letters like Č can be written into the log
    environment = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1")

    if not (RESULTS_DIR / "mlp.csv").exists():
        print("MLP: running...", flush=True)
        subprocess.run([sys.executable, str(MLP_SCRIPT)], env=environment)

    total = len(SEEDS) * len(VARIANTS)
    number = 0
    # seeds are the outer loop: after the first round every variant has been tried once
    for seed in SEEDS:
        for name, label, switches in VARIANTS:
            number += 1
            print(f"[{number}/{total}] {name} seed {seed}", flush=True)
            if not train_one(name, switches, seed, environment):
                return

    print("\nJoining the results")
    join_runs("predictions.csv", RESULTS_DIR / "lstm_predictions.csv")
    join_runs("history.csv", RESULTS_DIR / "lstm_history.csv")
    join_runs("over_time.csv", RESULTS_DIR / "lstm_over_time.csv")

    winner, summary_rows = make_summary()
    MODELS_DIR.mkdir(exist_ok=True)
    shutil.copy(RUNS_DIR / f"{winner}_seed{SEEDS[0]}" / "model.pt", FINAL_MODEL)
    print(f"saved: {FINAL_MODEL}   (variant {winner})")
    write_csv(SUMMARY_PATH, ["variant", "label", "validation", "test", "mirrored", "reversed", "final"],
              summary_rows)

    shutil.rmtree(RUNS_DIR)    # logs and files of single runs are not needed any more
    print_summary()
    print("\nALL DONE")


if __name__ == "__main__":
    main()
