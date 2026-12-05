"""MAVE / DMS fitness-landscape training (MLP or transformer, trained from scratch). Port of the built-in mavenets-finetune
(tamarind-utils @ 902329d6fde8543587ff656785029af3b68cfbf8: run_scripts/run_mavenets_finetune.py, get_inputs.py
mavenets_finetune), reporting through tm_track.

    python train.py          # on the platform: trains. With TAMARIND_MODE=predict: serves the trained model through
                             # predictor.py (the SDK switches inside @tm.training_run).
"""

import os
import shutil
import tempfile
from pathlib import Path

import tamarind as tm

import tm_track
from job_inputs import get_text, resolve_file


@tm.training_run(
    gpu="T4",
    memory="24Gi",
    cpu=4,
    timeout_hours=16,
    hyperparameters={
        "epochs": tm.Int(1000, description="Number of Epochs to train the model for (early stopping usually ends the run sooner)"),
        "learningRate": tm.Float(3e-4, description="Learning rate for model training"),
        "batchSize": tm.Int(32, description="Training batch size"),
        "seed": tm.Int(42, description="Random seed for reproducibility"),
        "hiddenLayers": tm.Str("128,32", description="MLP only: comma-separated hidden layer sizes (e.g. '128,32' or '256,128,64')"),
        "numBlocks": tm.Int(4, description="Transformer only: number of transformer blocks"),
        "numHeads": tm.Int(8, description="Transformer only: number of attention heads per block"),
        "embeddingSize": tm.Int(32, description="Transformer only: size of the embedding vector"),
        "mhaDropout": tm.Float(0.2, description="Transformer only: dropout rate for multi-head attention"),
        "mlpDropout": tm.Float(0.1, description="Transformer only: dropout rate for the MLP inside transformer blocks"),
        "finalDropout": tm.Float(0.2, description="Transformer only: dropout rate for the final head"),
        "finalLayers": tm.Int(1, description="Transformer only: number of layers in the final head"),
    },
    objective=("val/loss", "min"),
    artifact="model",
    plots=[
        {"type": "curve", "metric": "val/loss"},
        {"type": "curve", "metric": "train/loss"},
        {"type": "distribution", "metric": "val/loss"},
        {"type": "scatter", "metric": "val/loss", "x": "learningRate"},
    ],
)
def main():
    hp = tm.hyperparameters()
    import mave_port
    from mave_tracking import Tracker

    train_file = resolve_file("trainFile", extensions=("csv",))
    valid_file = resolve_file("validFile", extensions=("csv",))
    if train_file is None or valid_file is None:
        raise FileNotFoundError("the trainFile and validFile inputs are both required")
    id_col, seq_col, fit_col = get_text("idColumn"), get_text("sequenceColumn"), get_text("fitnessColumn")
    base_model = get_text("mavenetsModel", default="mlp")

    work = Path(os.environ.get("MAVE_WORKDIR") or tempfile.mkdtemp(prefix="mavenets-"))
    work.mkdir(parents=True, exist_ok=True)
    try:
        train_csv, valid_csv = work / "train.csv", work / "valid.csv"
        n_train = mave_port.prepare_csv(train_file, id_col, seq_col, fit_col, train_csv)
        n_valid = mave_port.prepare_csv(valid_file, id_col, seq_col, fit_col, valid_csv)
        if n_train == 0 or n_valid == 0:
            raise ValueError(f"no complete rows: training {n_train}, validation {n_valid}")

        tracker = Tracker(base_model=base_model, settings={
            "epochs": int(hp["epochs"]), "lr": float(hp["learningRate"]), "batch_size": int(hp["batchSize"]), "seed": int(hp["seed"])})

        def on_model_built(model, architecture, n_train_rows, n_valid_rows):
            tracker.set_architecture(architecture)
            # Both architectures train from scratch and no weights are baked (Dockerfile), so the architecture built is
            # what is recorded.
            tm.base_model(f"mavenets-{architecture['baseModel']}")
            # Same rows for every run on these two files: the user's own split decides, no hyperparameter does.
            import pandas as pd

            cols = ["id", "sequence", "fitness"]
            tm_track.log_dataset_safe(pd.read_csv(train_csv, header=None, names=cols), role="train", key="sequence")
            tm_track.log_dataset_safe(pd.read_csv(valid_csv, header=None, names=cols), role="validation", key="sequence")

        result = mave_port.run_training(base_model=base_model, train_csv=train_csv, valid_csv=valid_csv, hp=hp,
                                        on_model_built=on_model_built, report_hook=tracker)
        if tracker.checkpoints == 0:
            raise RuntimeError("training finished without a finite validation loss: nothing to register")
        # No held-out test set exists (the validation file is the only score); log the library's smoothed best.
        tm_track.log(mave_port.smoothed_summary(result["best_epoch"], result["best_val_loss"], tracker.best_step))
    finally:
        if not os.environ.get("MAVE_WORKDIR"):
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
