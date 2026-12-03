"""CPU smoke through the REAL code path: `python train.py` (decorators, the vendored mavenets library and its training loop,
the report hook) on a generated 80/24-row table for both architectures, then the predictor on the registered checkpoint in
score and MCMC mode, then the conformance checker. Nothing is stubbed except the GPU (CPU, fp32/bf16 autocast) and
torch.compile (MAVE_COMPILE=0: it needs a C++ toolchain, and the platform path compiles).
"""

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import make_mave_tables

ROOT = Path(__file__).resolve().parent.parent
pytest.importorskip("torch")
pytest.importorskip("torch_geometric")
pytest.importorskip("mdtraj")

RUN_TRAIN = [sys.executable, "-c",
             "import torch; torch.backends.mps.is_available = lambda: False; import runpy; "
             "runpy.run_path('train.py', run_name='__main__')"]


def _env(tmp_path, train, valid, base_model, **extra):
    env = {**os.environ, "TAMARIND_RUN_DIR": str(tmp_path / "run"), "TAMARIND_HYPERPARAMETERS": "", "MAVE_COMPILE": "0",
           "mavenetsModel": base_model, "trainFile": str(train), "validFile": str(valid), "idColumn": "mutant",
           "sequenceColumn": "sequence", "fitnessColumn": "score", "epochs": "16", "batchSize": "16", "learningRate": "3e-3"}
    env.update(extra)
    return env


def _chosen(run_dir: Path) -> Path:
    records = [json.loads(line) for line in (run_dir / "checkpoints.jsonl").read_text().splitlines() if line.strip()]
    best = min(records, key=lambda r: r["metrics"]["val/loss"])
    path = Path(best["path"])
    return path if path.is_absolute() else run_dir / path


def _predict(tmp_path, env, weights, name, *inputs):
    out = tmp_path / name
    args = [sys.executable, "-m", "tamarind.finetune", "predict", "--predictor", "predictor.py:MavenetsPredictor",
            "--weights", str(weights), "--out", str(out)]
    for item in inputs:
        args += ["--input", item]
    done = subprocess.run(args, capture_output=True, text=True, cwd=ROOT, check=False,
                          env={**env, "TAMARIND_RUN_DIR": str(tmp_path / f"serve-{name}")})
    assert done.returncode == 0, (done.stdout + done.stderr)[-3000:]
    return list(csv.DictReader(out.read_text().splitlines())), out


@pytest.mark.parametrize("base_model,extra", [
    ("mlp", {}),
    ("transformer", {"numBlocks": "2", "numHeads": "4", "embeddingSize": "16", "finalLayers": "2"}),
])
def test_train_then_serve(tmp_path, base_model, extra):
    train, valid = make_mave_tables(tmp_path)
    env = _env(tmp_path, train, valid, base_model, **extra)
    trained = subprocess.run(RUN_TRAIN, capture_output=True, text=True, cwd=ROOT, env=env, check=False)
    assert trained.returncode == 0, (trained.stdout + trained.stderr)[-4000:]

    run_dir = tmp_path / "run"
    check = subprocess.run(
        [sys.executable, "dev/check_conformance.py", str(run_dir), "--objective", "val/loss:min", "--require-file", "model.pt",
         "--require-file", "config.json", "--require-file", "tamarind_sidecar.json", "--source", "train.py", "predictor.py"],
        capture_output=True, text=True, cwd=ROOT, check=False)
    assert check.returncode == 0, check.stdout + check.stderr
    metrics = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    assert {"train/loss", "val/loss", "train/loss_param", "final/best_epoch_smoothed"} <= {k for m in metrics for k in m}
    assert sorted(json.loads(line)["role"] for line in (run_dir / "datasets.jsonl").read_text().splitlines()) == ["train", "validation"]

    weights = _chosen(run_dir)
    arch = json.loads((weights / "tamarind_sidecar.json").read_text())["architecture"]
    assert arch["sequenceLength"] == 12
    if base_model == "transformer":
        assert arch["finalLayers"] == 2 and arch["numBlocks"] == 2  # what the built-in's config.json never recorded

    # score mode: a wrong-length row gets an empty prediction; the rest are scored; two calls agree
    scored = tmp_path / "query.csv"
    lines = valid.read_text().splitlines()
    scored.write_text("\n".join(lines[:10] + ["vshort,ACDE,0.1"]) + "\n")  # header + 9 rows + 1 short = 10 data rows
    inputs = ("inferenceMode=score", f"inputCsv={scored}", "sequenceColumn=sequence")
    rows, out = _predict(tmp_path, env, weights, "score0.csv", *inputs)
    again, _ = _predict(tmp_path, env, weights, "score1.csv", *inputs)
    assert rows == again and len(rows) == 10 and {"mutant", "sequence", "score", "predicted_fitness"} <= set(rows[0])
    assert rows[-1]["predicted_fitness"] == "" and all(r["predicted_fitness"] != "" for r in rows[:-1])
    done = subprocess.run([sys.executable, "dev/check_conformance.py", str(run_dir), "--predictions", str(out), "--columns",
                           "predicted_fitness"], capture_output=True, text=True, cwd=ROOT, check=False)
    assert "PASS  score0.csv" in done.stdout

    # mcmc mode
    start = lines[1].split(",")[1]
    walk, _ = _predict(tmp_path, env, weights, "mcmc.csv", "inferenceMode=mcmc", f"startSequence={start}", "mcmcSteps=40",
                       "maxMutations=3")
    assert walk and {"step", "energy", "sequence", "predicted_fitness"} <= set(walk[0])
    assert walk[0]["sequence"] == start and all(len(r["sequence"]) == 12 for r in walk)
