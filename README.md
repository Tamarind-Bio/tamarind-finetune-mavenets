# MAVE/DMS Fitness Landscape Training (mavenets)

Train a fitness-landscape model on your own deep mutational scanning or MAVE data on Tamarind, watch the loss curves live,
compare runs in Experiments, and use the trained model to score sequences or to run a biased walk through the landscape. Open source; fork
it to change the training.

This is the Tamarind built-in `mavenets-finetune` tool rebuilt as a custom finetuning tool so its runs report to the
Experiments page. The library, defaults and data preparation are the built-in's; the differences are listed below.

## What it trains

A model of sequence to fitness, trained **from scratch** (there are no pretrained weights): either an MLP over a one-hot
encoding or a small transformer over integer-encoded residues, wrapped in the mavenets multi-head "fan tuner" and trained
with AdamW and mavenets' mixed-MSE loss, whose mixing parameter ramps from 0.5 to 0 over the first 20 epochs. Training stops
early when the validation loss has not improved for 50 epochs.

**All sequences in one run must have the same length** (the MLP's input size and the transformer's position table are fixed
by the training data).

### Input format

Two CSV files with a header row and the same column names: a training file and a validation file. Any extra columns are
ignored; you name three of them in the settings.

```csv
mutant,sequence,score
wt,MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ,0.00
A4G,MKTGYIAKQRQISFVKSHFSRQLEERLGLIEVQ,-0.31
```

(`idColumn` = `mutant`, `sequenceColumn` = `sequence`, `fitnessColumn` = `score`). Rows with an empty cell in any of the three
columns are dropped. For scoring, a CSV with a sequence column is enough.

## Settings

| Setting | Kind | Default | Applies to |
|---|---|---|---|
| `mavenetsModel` | input (dropdown) | `mlp` | `mlp` or `transformer` |
| `trainFile`, `validFile` | inputs (CSV) | | training and validation data |
| `idColumn`, `sequenceColumn`, `fitnessColumn` | inputs (text) | | headers of the three columns |
| `epochs` | hyperparameter (int) | 1000 | maximum epochs (early stopping usually ends the run sooner) |
| `learningRate` | hyperparameter (float) | 3e-4 | AdamW learning rate |
| `batchSize` | hyperparameter (int) | 32 | |
| `seed` | hyperparameter (int) | 42 | initialisation and shuffling; it does not change which rows are validated |
| `hiddenLayers` | hyperparameter (string) | `128,32` | MLP only |
| `numBlocks`, `numHeads`, `embeddingSize` | hyperparameters (int) | 4, 8, 32 | transformer only |
| `mhaDropout`, `mlpDropout`, `finalDropout` | hyperparameters (float) | 0.2, 0.1, 0.2 | transformer only |
| `finalLayers` | hyperparameter (int) | 1 | transformer only |

The architecture settings of the model you did not pick are accepted and ignored, as in the built-in. Fixed, as in the
built-in: weight decay 0.005, gradient clipping at 300 (applied after the step, see below), a report every 5 epochs, fan tuner with 8 heads and fan size 16,
bfloat16 forward pass, `torch.compile`.

## What it reports

- Live, every 5 epochs (so at most 200 points per series): `train/loss`, `val/loss`, `train/loss_param` (the mixing
  parameter). The built-in's second evaluation of the validation file (`custom_valid`, the same number as `valid`) is not
  reported.
- **Objective: `val/loss`, min.** A checkpoint holding the complete model is recorded whenever the raw validation loss is the
  lowest so far (a tie goes to the later report: the platform keeps the first of equal values, so the earlier tied checkpoint is removed and the later one is the one registered). The platform registers the lowest.
- **No held-out validation: ranked on the validation file.** The built-in has no test split; the validation file you give is
  both the early-stopping signal and the only score, so `val/loss` of the best checkpoint is optimistically selected (the
  lowest of several noisy values). Evaluate on data the run never saw before relying on it.
- Summary (only for runs of 11 or more epochs: with fewer than three reports the library has no smoothed value, and nothing is reported
  for it; the registered model does not depend on it): `final/best_epoch_smoothed` and `final/best_val_loss_smoothed` (the library's own best epoch, the centre of a
  3-report rolling median, and the smoothed loss there; these are not the registered checkpoint) and `final/best_step`.
- Datasets (`tm.log_dataset`): `train` and `validation`. The two files are yours, so no hyperparameter changes which rows are
  validated and runs can be ranked together.

## Serving the model

`@tm.predictor`, two modes (`inferenceMode`):

- `score`: inputs `inputCsv` and `sequenceColumn` (default `sequence`). Output `predictions.csv`: every column of your CSV plus
  `predicted_fitness`. An empty sequence, or one whose length is not the trained length, gets an empty prediction (the
  built-in did this for the MLP; the transformer used to fail on such a row).
- `mcmc`: inputs `startSequence` (the trained length), `mcmcSteps` (100000), `beta` (-10), `nativeBias` (0.9),
  `maxMutations` (9). A Metropolis-style walk from the start sequence (the library's `MetSim` with a proposal biased towards
  the start residues and no proposal-ratio correction, as in the built-in, so the rows are not an exact sample of the
  model's fitness distribution and favour the start sequence); output one row per recorded frame with `step`,
  `energy` and `sequence`, and `predicted_fitness` repeating `energy` so both modes share the declared output column. The
  number of rows is the number of frames the sampler keeps, which is not the number of steps; neither it nor the run time at
  100000 steps was measured here.

The model is rebuilt from the weights directory alone: `tamarind_sidecar.json` records the architecture, including
`finalLayers`, the three dropouts and the sequence length that the built-in's `config.json` omitted. Models trained by this
tool only. As in the built-in, predictions come from the underlying network, not through the fan-tuner heads.

## Differences from the built-in Tamarind tool

- **The `baseModel` input is called `mavenetsModel`.** A custom tool that serves its models cannot have a setting named `baseModel` (nor `model`, `modelId`, `trainingJob` or `task`): the platform reads a submit that sets one as attaching a finetuned model. Same dropdown, same options (`mlp`, `transformer`).
- **Memory 24Gi** (the built-in asked for 16Gi, which a custom tool cannot declare). GPU T4 and cpu 4 unchanged; the time
  limit stays at 16 hours (the built-in's default).
- **The registered weights come from checkpoints chosen by the platform.** The built-in kept the weights of the lowest raw
  validation loss, then re-measured them and the final weights under the final loss parameter and shipped whichever was
  lower (`mavenets_best_state`). That step is not ported. Here each report with the lowest raw loss so far is a checkpoint and
  the registered one is the lowest. The two differ only when the final weights re-measure better than the best report's
  (training stopped on a non-report epoch, or the best report is from the first 20 epochs, when the loss parameter was still
  changing).
- **The sidecar.** `config.json` in the model keeps the built-in's fields (`hiddenLayers` now holds the layers actually used,
  not the empty string the built-in wrote for an unset input) and adds `finalLayers`, the dropouts, the sequence length. It has
  no `best_epoch` / `best_val_loss`: those are known only when training ends. A copy of the architecture is in
  `tamarind_sidecar.json`.
- **Architecture settings that cannot build the network are refused before any data is loaded.** `hiddenLayers` must be
  comma-separated positive integers (the built-in printed a warning and trained `128,32` on a value it could not parse, such as
  `256,12a`, so the recorded setting and the trained architecture disagreed; empty items like `128,32,` are still skipped and
  an empty field is still the default). For the transformer, `embeddingSize` must be at least 1 (a negative size raised after the
  data had loaded; zero builds a model whose output cannot depend on the sequence); with at least one block, `embeddingSize`
  must be a multiple of `numHeads` (at least 1) and `mhaDropout` / `mlpDropout` must lie in 0 to 1; `finalLayers` must be 0 or
  more and, when it is 1 or more, `finalDropout` in 0 to 1. Each made a network constructor raise (or crash the first step)
  after the data had loaded, except the two zero sizes (a zero embedding size, a zero-width hidden layer), which built a
  degenerate model; every other value the constructors accept is accepted as before. The settings of the model you did not
  pick are still ignored.
- **`val/loss` and `train/loss` are averaged over rows.** The library averages the per-batch mean losses of a dataset equally (batches of
  2,048 rows), so a short last batch counts as much as a full one (with 2,049 validation rows the last row was half of the number). The
  built-in does the same. This tool still lets the library's number drive early stopping (as in the built-in) but reports, and selects the
  best checkpoint on, the loss weighted by rows, recorded in the same pass. Reported `val/loss` and `train/loss` change only for a dataset
  whose size is not a multiple of 2,048 (a set of up to 2,048 rows has one batch: no change); `train/loss_param`, `final/best_step` and the
  checkpoint rule are as before, and `final/best_val_loss_smoothed` stays the library's (unweighted) number.
- **Run settings the library cannot start from are refused up front.** `epochs` below 1 (the built-in loaded the data, built the model,
  then failed with a `KeyError` on the empty results table), `batchSize` below 1 (the data loader raises) and a negative or NaN
  `learningRate` (AdamW raises). A learning rate of 0 is accepted as before.
- **Inputs:** two CSV file inputs and three text inputs for the column names (custom tools have no column picker).
- **Prediction:** a model must be served from the weights directory (no model row); the transformer no longer fails on a
  wrong-length row; MCMC output gains `predicted_fitness`.
- torch 2.5.1 (cu124), Python 3.10, no `torch-scatter` (only the unused graph network needs it). The image has no weights.

Not changed on purpose (known upstream behaviour): gradient clipping at 300 is applied after the optimizer step, so it never limits
an update (`mavenets/tools.py:155-156`: `optimizer.step()` and then `clip_grad_norm_`; the next `zero_grad()` discards the clipped
values); the fan-tuner heads never act, because the custom dataset is given experiment
index 999 while the tuner has 8 heads (indices 0 to 7), so the tuned output equals the raw output, the heads get no gradient and
the mixed loss is the raw MSE; the validation file picks the model and is also the reported score; the
validation file is evaluated twice per report; `compile=True` with `reduce-overhead`.

## Upstream and licences

- Code: [SztainLab/mavenets](https://github.com/SztainLab/mavenets) @ `b30cb161a4de99eff738422d91d1e62d303b45c6`, MIT;
  vendored with one reporting hook ([`mavenets/VENDORED.md`](mavenets/VENDORED.md)); licence text in `THIRD_PARTY_LICENSES/`.
- Weights: none (models train from scratch).

## Develop locally (CPU, no Docker)

```bash
# unit tests: no torch
uv run --python 3.12 --with pytest --with numpy --with pandas \
  --with https://github.com/Tamarind-Bio/tamarind-cli/archive/c8aca7ebf7a488032334caa7f3eb719caeb75183.tar.gz \
  pytest tests/test_unit.py -q

# the real path on CPU (Python 3.10, the Dockerfile's pins with the CPU torch build); skipped without torch
pytest tests/test_smoke_cpu.py -q
```

`MAVE_COMPILE=0` (set by the smoke test) turns `torch.compile` off; the platform path compiles.
`tm_track.py` and `dev/check_conformance.py` are shared across the Tamarind finetuning repos and identical in each.
