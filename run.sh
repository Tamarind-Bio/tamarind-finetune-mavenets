#!/bin/bash
# Runs under set -u. The same script serves training and prediction: the SDK reads TAMARIND_MODE=predict and
# @tm.training_run then serves the trained model (predictor.py) instead of training one.
# Every declared input has a fallback here; train.py reads them from the environment.
set -euo pipefail
cd /app
for name in trainFile validFile idColumn sequenceColumn fitnessColumn; do
  export "$name=${!name:-}"
done
export mavenetsModel="${mavenetsModel:-mlp}"
python train.py
