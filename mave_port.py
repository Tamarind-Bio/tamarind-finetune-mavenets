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

from mave_tracking import TRAIN_ROW_WEIGHTED, VALID_ROW_WEIGHTED  # noqa: E402  (after the sys.path line above)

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


def row_weighted_eval(tools_module, store: dict[int, float]):
    """A replacement for `mavenets.tools._eval_dataset` that returns the library's own number and records the loss weighted
    by ROWS in `store[id(dataset)]`.

    The library averages the per-batch mean losses of a dataset equally (`sequence_mean(losses)`, tools.py `_eval_dataset`), so
    with batches of 2,048 rows and a validation set of 2,049 rows the last row counts as much as the other 2,048 together.
    The built-in does the same, and the library's number still drives its early stopping, so that stays as it is: what changes
    is the number THIS tool reports as val/loss and train/loss and selects the best checkpoint on (the row-weighted mean:
    the sum of batch loss x rows over the total rows). It is the same evaluator, loader order and loss parameter, in one pass.
    """
    library_eval = tools_module._eval_dataset

    def eval_dataset(evaler, dataset, batch_size, loss_param, graph=False):
        if graph:  # the graph networks are not used by this tool
            return library_eval(evaler=evaler, dataset=dataset, batch_size=batch_size, loss_param=loss_param, graph=graph)
        from torch.utils.data import DataLoader

        losses, weighted, rows = [], 0.0, 0
        for inp, signal, dataset_index in DataLoader(dataset, batch_size=batch_size):
            loss = evaler(inp=(inp, dataset_index), reference=signal, loss_param=loss_param).item()
            losses.append(loss)
            weighted += loss * len(signal)
            rows += len(signal)
        store[id(dataset)] = weighted / rows
        return tools_module.sequence_mean(losses)

    return eval_dataset


def with_row_weighted_losses(report_hook, store: dict[int, float], train_dataset, valid_dataset):
    """Wrap the report hook so each report row also carries the row-weighted train and validation losses recorded by
    `row_weighted_eval` (the library's row is left as it is). None stays None."""
    if report_hook is None:
        return None

    def hook(rep, model):
        extra = {key: store[id(dataset)] for key, dataset in
                 ((TRAIN_ROW_WEIGHTED, train_dataset), (VALID_ROW_WEIGHTED, valid_dataset)) if id(dataset) in store}
        report_hook({**rep, **extra}, model)

    return hook


def parse_hidden_layers(layer_str: str) -> list[int]:
    """The layer sizes of a comma-separated list such as "128,32".

    The built-in (run_mavenets_finetune.py:44-49) printed a warning and trained with [128, 32] on a value it could not parse
    (`256,12a`), while the run kept the typo as its hyperparameter, so the recorded setting and the trained architecture
    disagreed. A malformed value is refused here. Empty items are still skipped ("128,32," is [128, 32]); every other item
    must be a positive integer (a negative size crashes the network constructor, a zero size leaves a constant model), and
    at least one must be there.
    """
    sizes: list[int] = []
    for item in (part.strip() for part in layer_str.split(",") if part.strip()):
        try:
            size = int(item)
        except ValueError:
            size = 0
        if size < 1:
            raise InputError(
                f"hiddenLayers {layer_str!r} must be comma-separated positive integers such as '128,32'; {item!r} is not one"
            )
        sizes.append(size)
    if not sizes:
        raise InputError(f"hiddenLayers {layer_str!r} lists no layer size; give positive integers such as '128,32'")
    return sizes


def architecture_settings(base_model: str, hp: dict[str, Any]) -> dict[str, Any]:
    """Validate the architecture settings of the model that was picked and return them parsed.

    The one rule for both `run_training` (before any data is loaded) and `build_model`. The settings of the model that was NOT
    picked are ignored, as in the built-in. Each refusal is a value the network constructors raise on, which the built-in
    only reached after loading the data, with a message about a torch internal: embeddingSize must be at least 1 whatever
    numBlocks is (the token embedding is always built with it: a negative size raises; zero builds a model whose output
    cannot depend on the sequence, refused like a zero-width hidden layer); with at least one transformer block,
    `nn.MultiheadAttention` needs numHeads at least 1 with embeddingSize divisible by it, and the two block dropouts must lie
    in 0 to 1; `SumTransformer` raises on a negative finalLayers, and with at least one final layer on a finalDropout outside
    0 to 1. A setting of a layer that does not exist (numHeads and the block dropouts with numBlocks 0, finalDropout with
    finalLayers 0) is not checked, so every other value the constructors accept (measured on torch 2.5.1) is accepted as before.
    """
    if base_model == "mlp":
        return {"hiddenLayers": parse_hidden_layers(str(hp.get("hiddenLayers") or "128,32"))}
    if base_model != "transformer":
        raise ValueError(f"Unknown baseModel: {base_model}")
    arch = {
        "numBlocks": int(hp["numBlocks"]), "numHeads": int(hp["numHeads"]), "embeddingSize": int(hp["embeddingSize"]),
        "mhaDropout": float(hp["mhaDropout"]), "mlpDropout": float(hp["mlpDropout"]),
        "finalDropout": float(hp["finalDropout"]), "finalLayers": int(hp["finalLayers"]),
    }
    heads, emb = arch["numHeads"], arch["embeddingSize"]
    if emb < 1:  # whatever numBlocks is: the token embedding is always built with this size
        raise InputError(f"embeddingSize ({emb}) must be at least 1")
    if arch["numBlocks"] >= 1:
        if heads < 1:
            raise InputError(f"numHeads ({heads}) must be at least 1")
        if emb % heads:
            nearest = max(1, round(emb / heads)) * heads
            raise InputError(
                f"embeddingSize ({emb}) must be a multiple of numHeads ({heads}): attention splits the embedding evenly "
                f"across the heads. Change one of them (for example embeddingSize {nearest})"
            )
    if arch["finalLayers"] < 0:
        raise InputError(f"finalLayers ({arch['finalLayers']}) must be 0 or more")
    in_use = {"mhaDropout": arch["numBlocks"] >= 1, "mlpDropout": arch["numBlocks"] >= 1, "finalDropout": arch["finalLayers"] >= 1}
    for name, used in in_use.items():
        if used and not 0.0 <= arch[name] <= 1.0:
            raise InputError(f"{name} ({arch[name]}) must be between 0 and 1")
    return arch


def training_settings(hp: dict[str, Any]) -> tuple[int, int, float]:
    """Validate the run settings the library cannot start from and return (epochs, batch size, learning rate).

    Refused here, with a message, instead of failing after the data and the model were built (measured on torch 2.5.1 in
    `run_training`): `epochs` below 1 (the epoch loop reports nothing and the results table has no `epoch` column: a
    KeyError), `batchSize` below 1 (the DataLoader raises) and a negative or NaN `learningRate` (AdamW raises). A learning
    rate of 0 is accepted as before (the weights just never change).
    """
    epochs, batch_size, learning_rate = int(hp["epochs"]), int(hp["batchSize"]), float(hp["learningRate"])
    if epochs < 1:
        raise InputError(f"epochs ({epochs}) must be at least 1")
    if batch_size < 1:
        raise InputError(f"batchSize ({batch_size}) must be at least 1")
    if not learning_rate >= 0.0:  # also true for NaN
        raise InputError(f"learningRate ({learning_rate}) must be a number of 0 or more")
    return epochs, batch_size, learning_rate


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

    settings = architecture_settings(base_model, hp)
    sample_x, _, _ = train_dataset[0]
    if base_model == "mlp":
        hidden_sizes = settings["hiddenLayers"]
        in_size = sample_x.shape[0] * sample_x.shape[1]
        print(f"Initializing MLP with layers {hidden_sizes} and input size {in_size}...")
        underlying = MLP(in_size=in_size, out_size=1, hidden_sizes=hidden_sizes, pre_flatten=True, post_squeeze=True)
        architecture = {"baseModel": "mlp", "hiddenLayers": hidden_sizes, "sequenceLength": int(sample_x.shape[0])}
    else:
        arch = settings
        actual_seq_len = int(sample_x.shape[0])
        print(f"Initializing Transformer: {arch['numBlocks']} blocks, {arch['numHeads']} heads, {arch['embeddingSize']} emb..., "
              f"{actual_seq_len} max_seq...")
        underlying = SumTransformer(
            alphabet_size=ALPHABET_SIZE, n_transformers=arch["numBlocks"], emb_size=arch["embeddingSize"],
            max_sequence_size=actual_seq_len, n_heads=arch["numHeads"], block_mlp_dropout=arch["mlpDropout"],
            block_mha_dropout=arch["mhaDropout"], n_final_layers=arch["finalLayers"], final_dropout=arch["finalDropout"],
        )
        architecture = {"baseModel": "transformer", **arch, "sequenceLength": actual_seq_len}
    return SharedFanTuner(underlying, **FAN).to(device), architecture


def run_training(*, base_model: str, train_csv: Path, valid_csv: Path, hp: dict[str, Any], on_model_built=None,
                 report_hook=None) -> dict[str, Any]:
    """run_mavenets_finetune.main(): returns what the library returns plus the architecture."""
    import torch
    import mavenets.tools as mavenets_tools
    from mavenets.data import DataSpec, get_datasets
    from mavenets.tools import train_tunable_model

    architecture_settings(base_model, hp)  # refuse an impossible architecture before any data is loaded
    epochs, batch_size, learning_rate = training_settings(hp)  # and run settings the library cannot start from
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed = int(hp["seed"])
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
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
    row_weighted: dict[int, float] = {}
    library_eval = mavenets_tools._eval_dataset
    mavenets_tools._eval_dataset = row_weighted_eval(mavenets_tools, row_weighted)
    mavenets_tools.REPORT_HOOK = with_row_weighted_losses(report_hook, row_weighted, train_dataset, valid_dataset)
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
        mavenets_tools._eval_dataset = library_eval
    print(f"Training complete. Best Epoch: {best_epoch}, Best Val Loss: {round(best_val, 4)}")
    return {"best_epoch": int(best_epoch), "best_val_loss": float(best_val), "results": results_df,
            "architecture": architecture, "model": model}
