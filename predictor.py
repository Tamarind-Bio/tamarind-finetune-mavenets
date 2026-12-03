"""Serve a model trained by this tool. Port of the built-in mavenets-inference
(tamarind-utils @ 902329d6fde8543587ff656785029af3b68cfbf8: run_scripts/run_mavenets_inference.py, get_inputs.py
mavenets_inference).

The model is rebuilt from the weights directory alone: tamarind_sidecar.json carries the architecture, including what the
built-in's config.json left out (finalLayers, the dropouts, the trained sequence length), so nothing is read from the query data
or from a model row.

Two modes (`inferenceMode`):
  score  one row per input row: every input column plus `predicted_fitness`. NaN (empty cell) for a sequence that is empty or
         whose length is not the trained length. Predictions are the underlying network's output, as in the built-in (the
         fan-tuner heads are bypassed).
  mcmc   a Metropolis-style walk from `startSequence`: one row per recorded frame with `step`, `energy`, `sequence`.
         `predicted_fitness` repeats `energy` (the network's output for that frame) so both modes share the declared column.
         The proposal is biased towards the start residues (`nativeBias`) and the acceptance rule has no proposal-ratio
         correction (the library says so in mavenets/sample/step.py), exactly as in the built-in tool: the rows are a walk
         that favours the start sequence, not an exact sample of exp(-beta x fitness).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import tamarind as tm

from job_inputs import get_text, read_inputs_json, resolve_file

BATCH_SIZE = 512


@tm.predictor(
    gpu="T4",
    memory="24Gi",
    task="score",
    inputs=[
        {"name": "inferenceMode", "type": "dropdown", "options": ["score", "mcmc"], "default": "score", "required": True,
         "displayName": "Inference Mode", "descr": "score: predict the fitness of each sequence in a CSV. mcmc: a biased Metropolis walk through the fitness landscape starting at one sequence."},
        {"name": "inputCsv", "type": "file", "extension": ["csv"], "required": False,
         "displayName": "Sequences (score mode)", "descr": "CSV with the sequences to score"},
        {"name": "sequenceColumn", "type": "text", "required": False,
         "displayName": "Sequence Column (score mode)", "descr": "Header of the sequence column; default: sequence"},
        {"name": "startSequence", "type": "text", "required": False,
         "displayName": "Start Sequence (mcmc mode)", "descr": "Wild-type sequence to start from; must have the length the model was trained on"},
        {"name": "mcmcSteps", "type": "number", "default": 100000, "lowerBound": 1, "required": False,
         "displayName": "MCMC Steps", "descr": "Number of Metropolis steps"},
        {"name": "beta", "type": "number", "default": -10.0, "required": False,
         "displayName": "Beta", "descr": "Inverse temperature; the sign follows the built-in tool (negative favours higher fitness)"},
        {"name": "nativeBias", "type": "number", "default": 0.9, "lowerBound": 0, "upperBound": 1, "required": False,
         "displayName": "Native Bias", "descr": "Probability bias towards reverting to the start sequence's residue"},
        {"name": "maxMutations", "type": "number", "default": 9, "lowerBound": 0, "required": False,
         "displayName": "Max Mutations", "descr": "Maximum number of mutations from the start sequence"},
    ],
    outputs={"predicted_fitness": "number"},
)
class MavenetsPredictor:
    def load(self, artifact_dir):
        import torch
        from mavenets.network import MLP, SharedFanTuner, SumTransformer

        weights = Path(artifact_dir)
        side = json.loads((weights / "tamarind_sidecar.json").read_text())
        arch = side["architecture"]
        self.arch = arch
        self.seq_len = int(arch["sequenceLength"])
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if arch["baseModel"] == "mlp":
            underlying = MLP(in_size=21 * self.seq_len, out_size=1, hidden_sizes=[int(x) for x in arch["hiddenLayers"]],
                             pre_flatten=True, post_squeeze=True)
        elif arch["baseModel"] == "transformer":
            underlying = SumTransformer(
                alphabet_size=256, n_transformers=int(arch["numBlocks"]), emb_size=int(arch["embeddingSize"]),
                max_sequence_size=self.seq_len, n_heads=int(arch["numHeads"]), block_mlp_dropout=float(arch["mlpDropout"]),
                block_mha_dropout=float(arch["mhaDropout"]), n_final_layers=int(arch["finalLayers"]),
                final_dropout=float(arch["finalDropout"]),
            )
        else:
            raise ValueError(f"unknown baseModel in the model's sidecar: {arch['baseModel']!r}")
        self.model = SharedFanTuner(underlying, n_heads=8, fan_size=16)
        state_dict = torch.load(weights / "model.pt", map_location=self.device, weights_only=True)
        self.model.load_state_dict(state_dict)  # strict: a wrong architecture fails here, not silently
        self.model.to(self.device)
        self.model.eval()

    # ------------------------------------------------------------------ score
    def _forward(self, x_int):
        from mavenets.data import int_to_floatonehot
        from mavenets.network import MLP

        base = self.model.base_model
        return base(int_to_floatonehot(x_int, 21)) if isinstance(base, MLP) else base(x_int)

    def _score(self, values: dict[str, Any]) -> list[dict[str, Any]]:
        import pandas as pd
        import torch
        from mavenets.data import get_default_int_encoder

        csv_path = resolve_file("inputCsv", values, extensions=("csv",))
        if csv_path is None:
            raise FileNotFoundError("score mode needs the inputCsv input")
        column = get_text("sequenceColumn", values) or "sequence"
        df = pd.read_csv(csv_path)
        if df.empty:
            raise ValueError("Uploaded CSV is empty.")
        df = df.dropna(how="all")
        df.columns = df.columns.str.strip()
        if column not in df.columns:
            raise ValueError(f"Column '{column}' not found. Available: {df.columns.tolist()}")
        sequences = df[column].fillna("").astype(str).tolist()

        enc = get_default_int_encoder()
        preds: list[float] = [float("nan")] * len(sequences)
        usable = [i for i, s in enumerate(sequences) if len(s) == self.seq_len]
        for i, s in enumerate(sequences):
            if len(s) != self.seq_len and len(s) > 0:
                print(f"Warning: Skipping sequence of length {len(s)} (expected {self.seq_len})")
        with torch.no_grad():
            for start in range(0, len(usable), BATCH_SIZE):
                chunk = usable[start:start + BATCH_SIZE]
                x_int = enc.batch_encode([sequences[i] for i in chunk]).to(self.device)
                out = self._forward(x_int).flatten().cpu().tolist()
                for i, value in zip(chunk, out):
                    preds[i] = value
        df["predicted_fitness"] = preds
        return [{k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in row.items()}
                for row in df.astype(object).to_dict(orient="records")]

    # ------------------------------------------------------------------ mcmc
    def _mcmc(self, values: dict[str, Any]) -> list[dict[str, Any]]:
        import torch
        from mavenets.data import get_default_int_encoder
        from mavenets.sample import BiasedIntMutate, MetSim

        start = get_text("startSequence", values)
        if not start:
            raise ValueError("startSequence is required for MCMC mode.")
        if len(start) != self.seq_len:
            raise ValueError(f"startSequence has {len(start)} residues; this model was trained on sequences of {self.seq_len}.")
        steps = int(float(get_text("mcmcSteps", values, "100000")))
        beta = float(get_text("beta", values, "-10.0"))
        native_bias = float(get_text("nativeBias", values, "0.9"))
        max_muts = int(float(get_text("maxMutations", values, "9")))
        print(f"Starting MCMC: Steps={steps}, Beta={beta}, Bias={native_bias}, MaxMuts={max_muts}")

        with torch.no_grad():
            enc = get_default_int_encoder()
            center_seq = enc.encode(start, tensor=True).to(self.device)
            mut = BiasedIntMutate(0, 20, bias=native_bias, center=center_seq)
            sim = MetSim(model=self._forward, proposer=mut, beta=beta, compile=False, center=center_seq,
                         max_distance_to_center=max_muts)
            frames = sim.run(steps, start=center_seq, device=self.device)
            sequences = enc.batch_decode([x.sequence for x in frames])
            rows = []
            for frame, seq in zip(frames, sequences):
                energy = frame.energy
                if energy is None:  # the initial frame carries no energy: compute it
                    energy = self._forward(frame.sequence.unsqueeze(0)).item()
                rows.append({"step": frame.index, "energy": float(energy), "sequence": seq, "predicted_fitness": float(energy)})
        return rows

    def predict(self, inputs: dict[str, Any]):
        values = dict(inputs or {})
        if not values:
            values = read_inputs_json()
        mode = get_text("inferenceMode", values, "score")
        if mode == "score":
            return self._score(values)
        if mode == "mcmc":
            return self._mcmc(values)
        raise ValueError(f"Unknown inferenceMode: {mode}")
