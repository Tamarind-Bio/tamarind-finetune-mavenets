"""Reporting for the mavenets trainer, through the one seam the library has.

`mavenets.tools.train_tunable_model` has no callback. The vendored copy calls `REPORT_HOOK(rep, model)` right after it appends a
report row (every 5 epochs: `epoch`, `loss_param`, `train`, `valid` and the duplicate `custom_valid`). This tracker is that
hook: it reports the row, and records a checkpoint holding the COMPLETE model (model.pt + config.json + the architecture
sidecar) whenever the raw validation loss is the lowest so far, ties going to the later report, which is the rule of the
built-in's mavenets_best_state.LowestValidationState. The platform registers the checkpoint with the lowest `val/loss`, and on
equal values it keeps the FIRST one (`min` over the records, and the SDK's own pruning likewise). So a tie is settled here, once,
in `outcome`: the later report is recorded and the earlier tied checkpoint's directory is removed, which leaves the later one the
only candidate with that value.

    train -> train/loss    valid -> val/loss    loss_param -> train/loss_param    (custom_valid repeats valid: not reported)
    train / valid are the ROW-weighted losses when the report row carries them (TRAIN_ROW_WEIGHTED, VALID_ROW_WEIGHTED).
"""

from __future__ import annotations

import json
import math
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import tm_track

OBJECTIVE = ("val/loss", "min")
# Keys `mave_port.with_row_weighted_losses` adds to a report row: the train and validation losses averaged over ROWS. The
# library's own "train" / "valid" are the mean of per-batch means (batches of 2,048 rows), so a short last batch counts as much
# as a full one. The tracker reports and selects on the row-weighted numbers when they are there.
TRAIN_ROW_WEIGHTED = "train_row_weighted"
VALID_ROW_WEIGHTED = "valid_row_weighted"


class Tracker:
    def __init__(self, *, base_model: str, settings: Mapping[str, Any]) -> None:
        self.base_model = base_model
        self.settings = dict(settings)  # epochs, lr, batch_size, seed: the built-in's config.json fields
        self.architecture: dict[str, Any] = {}
        self.best: float | None = None
        self.best_step: int | None = None
        self.best_path: Path | None = None  # the directory of the checkpoint that holds `best`
        self.checkpoints = 0

    def set_architecture(self, architecture: Mapping[str, Any]) -> None:
        self.architecture = dict(architecture)

    # ---------------------------------------------------------------- the hook
    def __call__(self, rep: Mapping[str, Any], model: Any) -> None:
        step = int(rep["epoch"])
        train = rep.get(TRAIN_ROW_WEIGHTED, rep.get("train"))
        valid_loss = rep.get(VALID_ROW_WEIGHTED, rep.get("valid"))
        metrics = {"train/loss": train, "val/loss": valid_loss, "train/loss_param": rep.get("loss_param")}
        tm_track.log(metrics, step=step)
        valid = tm_track._as_float(valid_loss)
        outcome = self.outcome(valid)
        if outcome == "worse":
            return
        previous = self.best_path
        path = tm_track.save_checkpoint(
            step,
            {"val/loss": valid, "train/loss": train},
            lambda path: self.write_bundle(path, model, step, valid),
            sidecar=self.sidecar(),
        )
        self.best, self.best_step, self.best_path = valid, step, path
        self.checkpoints += 1
        if outcome == "tie" and previous is not None:
            shutil.rmtree(previous, ignore_errors=True)  # only after the later one is safely written

    def outcome(self, valid: float | None) -> str:
        """The one tie rule. "worse": not recorded (a missing, NaN or infinite loss is never a candidate, and a higher loss
        is no improvement); "better": the lowest so far; "tie": equal to the lowest so far, which the LATER report wins."""
        if valid is None or not math.isfinite(valid):
            return "worse"
        if self.best is None or valid < self.best:
            return "better"
        return "tie" if valid == self.best else "worse"

    # ---------------------------------------------------------------- what a checkpoint holds
    def sidecar(self) -> dict[str, Any]:
        return {"tool": "mavenets-finetune", "format": 1, "architecture": self.architecture}

    def config_json(self, saved_epoch: int, saved_valid_loss: float) -> dict[str, Any]:
        """The built-in's config.json fields, plus the ones it left out (finalLayers, the dropouts, the trained sequence
        length) so the weights directory describes the whole architecture. The library's smoothed best_epoch and
        best_val_loss are known only when training ends and are not part of a checkpoint."""
        a = self.architecture
        out: dict[str, Any] = {
            "baseModel": self.base_model, **self.settings,
            "saved_epoch": saved_epoch, "saved_valid_loss": saved_valid_loss,
            "hiddenLayers": ",".join(str(x) for x in a["hiddenLayers"]) if self.base_model == "mlp" else None,
            "transformer_config": None,
            "sequence_length": a.get("sequenceLength"),
        }
        if self.base_model == "transformer":
            out["transformer_config"] = {
                "blocks": a["numBlocks"], "heads": a["numHeads"], "emb": a["embeddingSize"],
                "mha_dropout": a["mhaDropout"], "mlp_dropout": a["mlpDropout"], "final_dropout": a["finalDropout"],
                "final_layers": a["finalLayers"],
            }
        return out

    def write_bundle(self, path: Path, model: Any, step: int, valid: float) -> None:
        import torch

        torch.save(model.state_dict(), path / "model.pt")
        (path / "config.json").write_text(json.dumps(self.config_json(step, valid), indent=2))
