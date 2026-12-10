#!/bin/bash
# Runs all experiments one after another and saves every output into logs/
# Start it inside tmux:   bash run_all.sh

# Go to the folder where this script is
cd "$(dirname "$0")"
mkdir -p ../../logs
export PYTHONUTF8=1
export PYTHONUNBUFFERED=1

# 1) MLP predictions for the comparison
python export_mlp.py 2>&1 | tee ../../logs/mlp.log

# 2) LSTM variants, each one changes one thing
python train_lstm.py --prefix R --pooling mean --end-trim 0  2>&1 | tee ../../logs/lstm_mean_trim0.log
python train_lstm.py --prefix R --pooling mean --end-trim 10 2>&1 | tee ../../logs/lstm_mean_trim10.log
python train_lstm.py --prefix R --pooling mean --end-trim 0 --mirror --reverse  2>&1 | tee ../../logs/lstm_mean_trim0_aug.log
python train_lstm.py --prefix R --pooling mean --end-trim 10 --mirror --reverse 2>&1 | tee ../../logs/lstm_mean_trim10_aug.log
python train_lstm.py --prefix R --pooling last --end-trim 0  2>&1 | tee ../../logs/lstm_last_trim0.log

echo "ALL DONE"
