"""Reporting for the mavenets trainer, through the one seam the library has.

`mavenets.tools.train_tunable_model` has no callback. The vendored copy calls `REPORT_HOOK(rep, model)` right after it appends a
report row (every 5 epochs: `epoch`, `loss_param`, `train`, `valid` and the duplicate `custom_valid`). This tracker is that
hook: it reports the row, and records a checkpoint holding the COMPLETE model (model.pt + config.json + the architecture
sidecar) whenever the raw validation loss is the lowest so far, ties going to the later report, which is the rule of the
built-in's mavenets_best_state.LowestValidationState. The platform registers the checkpoint with the lowest `val/loss`.

    train -> train/loss    valid -> val/loss    loss_param -> train/loss_param    (custom_valid repeats valid: not reported)
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import tm_track

OBJECTIVE = ("val/loss", "min")


class Tracker:
    def __init__(self, *, base_model: str, settings: Mapping[str, Any]) -> None:
        self.base_model = base_model
        self.settings = dict(settings)  # epochs, lr, batch_size, seed: the built-in's config.json fields
        self.architecture: dict[str, Any] = {}
        self.best: float | None = None
        self.best_step: int | None = None
        self.checkpoints = 0

    def set_architecture(self, architecture: Mapping[str, Any]) -> None:
        self.architecture = dict(architecture)

    # ---------------------------------------------------------------- the hook
    def __call__(self, rep: Mapping[str, Any], model: Any) -> None:
        step = int(rep["epoch"])
        metrics = {"train/loss": rep.get("train"), "val/loss": rep.get("valid"), "train/loss_param": rep.get("loss_param")}
        tm_track.log(metrics, step=step)
        valid = tm_track._as_float(rep.get("valid"))
        if valid is None or not math.isfinite(valid):
            return  # a diverged evaluation is never a candidate
        if self.best is not None and valid > self.best:
            return
        self.best, self.best_step = valid, step
        tm_track.save_checkpoint(
            step,
            {"val/loss": valid, "train/loss": rep.get("train")},
            lambda path: self.write_bundle(path, model, step, valid),
            sidecar=self.sidecar(),
        )
        self.checkpoints += 1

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
