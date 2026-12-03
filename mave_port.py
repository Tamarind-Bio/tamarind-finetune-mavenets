"""The mavenets-finetune training path, ported from the built-in tool.

Ported from tamarind-utils (pin 902329d6fde8543587ff656785029af3b68cfbf8):
  run_scripts/run_mavenets_finetune.py   main() (lines 56-278): data loading, the two architectures, the optimizer, the call
                                         to mavenets.tools.train_tunable_model
  get_inputs.py                          mavenets_finetune() (38697-38730): column selection and the headerless CSVs
Not ported (README, "Differences"): run_scripts/mavenets_best_state.py and the end-of-run comparison of the best report's
weights with the final weights; the registered weights are chosen by the platform from the checkpoints this repo records.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

WEIGHT_DECAY = 0.005  # run_mavenets_finetune.py:65 (not a form setting)
REPORT_STRIDE = 5
GRAD_CLIP = 300
REPORTING_BATCH_SIZE = 2048
FAN = {"n_heads": 8, "fan_size": 16}
ALPHABET_SIZE = 256  # the transformer's embedding alphabet, as built


class InputError(ValueError):
    """A problem with the user's input."""


def smoothed_summary(best_epoch: Any, best_val_loss: Any, best_step: Any) -> dict[str, float]:
    """The step-less summary of a finished run.

    The library's best epoch is the centre of a 3-report rolling median of the validation loss (a report every 5 epochs). With
    fewer than three reports (epochs 1 to 10) every smoothed value is NaN, the library still returns a "best epoch" (0) and
    `best_val_loss` is NaN: those two are not reported then, instead of logging a meaningless epoch. The registered model does
    not depend on them (it comes from the checkpoints).
    """
    import math

    out: dict[str, float] = {}
    if best_step is not None:
        out["final/best_step"] = float(best_step)
    try:
        loss = float(best_val_loss)
    except (TypeError, ValueError):
        return out
    if math.isfinite(loss):
        out["final/best_epoch_smoothed"] = float(best_epoch)
        out["final/best_val_loss_smoothed"] = loss
    else:
        print("Fewer than three reports (epochs below 11): no smoothed best epoch or loss to report.")
    return out


def parse_hidden_layers(layer_str: str) -> list[int]:
    try:
        return [int(x.strip()) for x in layer_str.split(",") if x.strip()]
    except ValueError:
        print(f"Warning: Invalid hiddenLayers format '{layer_str}'. Using default [128, 32].")
        return [128, 32]


def prepare_csv(path: str | os.PathLike[str], id_col: str, seq_col: str, fit_col: str, out_path: Path) -> int:
    """get_inputs.mavenets_finetune.prep: read with header, keep id, sequence, fitness in that order, drop incomplete rows,
    write headerless (the layout the mavenets loader reads). Returns the number of rows kept."""
    import pandas as pd

    named = [id_col, seq_col, fit_col]
    if not all(named):
        raise InputError("idColumn, sequenceColumn and fitnessColumn are required (the CSV headers)")
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    missing = [c for c in named if c not in df.columns]
    if missing:
        raise InputError(f"Column(s) {missing} not found in {os.path.basename(str(path))}. Available: {df.columns.tolist()}")
    df = df[named].dropna()
    df.to_csv(out_path, index=False, header=False)
    return len(df)


def build_model(base_model: str, train_dataset: Any, hp: dict[str, Any], device: str):
    """The architectures of run_mavenets_finetune.py:96-147. Returns (model, architecture) where `architecture` is
    everything needed to rebuild the model from its weights: the built-in's config.json recorded only part of it."""
    from mavenets.network import MLP, SharedFanTuner, SumTransformer

    sample_x, _, _ = train_dataset[0]
    if base_model == "mlp":
        hidden_str = str(hp.get("hiddenLayers") or "128,32")
        hidden_sizes = parse_hidden_layers(hidden_str)
        in_size = sample_x.shape[0] * sample_x.shape[1]
        print(f"Initializing MLP with layers {hidden_sizes} and input size {in_size}...")
        underlying = MLP(in_size=in_size, out_size=1, hidden_sizes=hidden_sizes, pre_flatten=True, post_squeeze=True)
        architecture = {"baseModel": "mlp", "hiddenLayers": hidden_sizes, "sequenceLength": int(sample_x.shape[0])}
    elif base_model == "transformer":
        arch = {
            "numBlocks": int(hp["numBlocks"]), "numHeads": int(hp["numHeads"]), "embeddingSize": int(hp["embeddingSize"]),
            "mhaDropout": float(hp["mhaDropout"]), "mlpDropout": float(hp["mlpDropout"]),
            "finalDropout": float(hp["finalDropout"]), "finalLayers": int(hp["finalLayers"]),
        }
        actual_seq_len = int(sample_x.shape[0])
        print(f"Initializing Transformer: {arch['numBlocks']} blocks, {arch['numHeads']} heads, {arch['embeddingSize']} emb..., "
              f"{actual_seq_len} max_seq...")
        underlying = SumTransformer(
            alphabet_size=ALPHABET_SIZE, n_transformers=arch["numBlocks"], emb_size=arch["embeddingSize"],
            max_sequence_size=actual_seq_len, n_heads=arch["numHeads"], block_mlp_dropout=arch["mlpDropout"],
            block_mha_dropout=arch["mhaDropout"], n_final_layers=arch["finalLayers"], final_dropout=arch["finalDropout"],
        )
        architecture = {"baseModel": "transformer", **arch, "sequenceLength": actual_seq_len}
    else:
        raise ValueError(f"Unknown baseModel: {base_model}")
    return SharedFanTuner(underlying, **FAN).to(device), architecture


def run_training(*, base_model: str, train_csv: Path, valid_csv: Path, hp: dict[str, Any], on_model_built=None,
                 report_hook=None) -> dict[str, Any]:
    """run_mavenets_finetune.main(): returns what the library returns plus the architecture."""
    import torch
    import mavenets.tools as mavenets_tools
    from mavenets.data import DataSpec, get_datasets
    from mavenets.tools import train_tunable_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed = int(hp["seed"])
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    batch_size = int(hp["batchSize"])
    learning_rate = float(hp["learningRate"])
    epochs = int(hp["epochs"])
    print(f"Starting Run: Model={base_model}, Device={device}, Seed={seed}")

    custom_spec = DataSpec(name="custom_user_data", train_filename=train_csv, valid_filename=valid_csv,
                           test_filename=valid_csv, index=999)
    feat_type = "onehot" if base_model == "mlp" else "integer"
    print(f"Loading data from {train_csv} and {valid_csv} with mode '{feat_type}'...")
    train_dataset, valid_dataset = get_datasets(
        device=device, train_specs=[custom_spec], val_specs=[custom_spec], parent_path=Path("/"),
        feat_type=feat_type, include_test=False,
    )
    report_datasets = {"custom_valid": valid_dataset}  # evaluated a second time per report, as in the built-in

    model, architecture = build_model(base_model, train_dataset, hp, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, fused=bool(device == "cuda"), weight_decay=WEIGHT_DECAY)
    if on_model_built is not None:
        on_model_built(model, architecture, len(train_dataset), len(valid_dataset))

    # MAVE_COMPILE=0 exists for the CPU smoke test (torch.compile needs a toolchain); the platform path compiles.
    compile_model = os.environ.get("MAVE_COMPILE", "1") != "0"
    mavenets_tools.REPORT_HOOK = report_hook
    try:
        print("Starting training...")
        best_epoch, best_val, results_df = train_tunable_model(
            model=model, optimizer=optimizer, device=device, n_epochs=epochs, train_dataset=train_dataset,
            valid_dataset=valid_dataset, report_datasets=report_datasets, train_batch_size=batch_size,
            reporting_batch_size=REPORTING_BATCH_SIZE, compile=compile_model, grad_clip=GRAD_CLIP,
            report_stride=REPORT_STRIDE, progress_bar=True,
        )
    finally:
        mavenets_tools.REPORT_HOOK = None
    print(f"Training complete. Best Epoch: {best_epoch}, Best Val Loss: {round(best_val, 4)}")
    return {"best_epoch": int(best_epoch), "best_val_loss": float(best_val), "results": results_df,
            "architecture": architecture, "model": model}
