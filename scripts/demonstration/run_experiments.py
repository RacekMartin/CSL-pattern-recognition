"""
Runs the augmentation experiments one after another.
Start it from the project folder:  python scripts\\demonstration\\run_experiments.py

A run whose result file already exists is skipped, so after an interruption
just start the script again.
"""
import ctypes
import os
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent.parent
TRAIN_SCRIPT = SCRIPT_DIR / "train_lstm.py"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"
LOGS_DIR = ROOT / "logs"

# Every experiment is repeated with each seed
SEEDS = [0, 1, 2, 3, 4]

# (name of the run, switches for train_lstm.py)
RUNS = [
    # which augmentation lowers the accuracy
    ("trim0", ["--end-trim", "0"]),
    ("trim0_mirror", ["--end-trim", "0", "--mirror"]),
    ("trim0_reverse", ["--end-trim", "0", "--reverse"]),
    ("trim0_mirror_reverse", ["--end-trim", "0", "--mirror", "--reverse"]),
    # the same without the last 10 frames, where the hands are already going down
    ("trim10", ["--end-trim", "10"]),
    ("trim10_reverse", ["--end-trim", "10", "--reverse"]),
]

# Only this one run also saves a model, for the live demo (all augmentations)
DEMO_RUN = "trim0_mirror_reverse"
DEMO_SEED = 0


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


def main():
    lower_priority_and_stay_awake()
    LOGS_DIR.mkdir(exist_ok=True)
    # UTF-8 so that letters like Č can be written into the log
    environment = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1")

    total = len(SEEDS) * len(RUNS)
    number = 0
    for seed in SEEDS:
        for name, switches in RUNS:
            number += 1
            result_path = RESULTS_DIR / f"lstm_mean_{name}_seed{seed}.csv"
            model_path = MODELS_DIR / f"lstm_mean_{name}_seed{seed}.pt"
            save_model = (name == DEMO_RUN) and (seed == DEMO_SEED)

            if result_path.exists() and ((not save_model) or model_path.exists()):
                print(f"[{number}/{total}] {name} seed {seed}: already done")
                continue

            command = [sys.executable, str(TRAIN_SCRIPT), "--prefix", "R", "--seed", str(seed)] + switches
            if not save_model:
                command.append("--no-model")

            log_path = LOGS_DIR / f"{name}_seed{seed}.log"
            print(f"[{number}/{total}] {name} seed {seed}: running...", flush=True)
            with open(log_path, "w", encoding="utf-8") as log_file:
                finished = subprocess.run(command, stdout=log_file, stderr=subprocess.STDOUT, env=environment)

            if finished.returncode != 0:
                print(f"    note: exit code {finished.returncode}")

            # "run time:" is the last line train_lstm.py prints, so if it is in the log,
            # everything is trained and saved, even if Python crashed while closing
            log_text = log_path.read_text(encoding="utf-8", errors="replace")
            if "run time:" not in log_text:
                # The other runs would fail for the same reason, so stop here
                print(f"ERR: the run failed, look into {log_path}")
                return

    print("ALL DONE")


if __name__ == "__main__":
    main()
