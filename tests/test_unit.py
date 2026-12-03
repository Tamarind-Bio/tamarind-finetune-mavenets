"""Pure-Python checks (no torch): the CSV preparation, the architecture settings, the reporting hook, the sidecar contents,
and config.json vs the decorators. One wiring check runs only when torch is installed."""

import ast
import json
import math
from pathlib import Path

import pytest
from conftest import make_mave_tables

import mave_port
from mave_tracking import Tracker

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def run_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("TAMARIND_RUN_DIR", str(tmp_path / "run"))
    monkeypatch.delenv("TAMARIND_METRICS_FILE", raising=False)
    monkeypatch.delenv("TAMARIND_OBJECTIVE", raising=False)
    from tamarind.finetune import runtime

    runtime._managed.clear()
    runtime._next_index = 0
    return tmp_path / "run"


def metrics_of(run_dir):
    return [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]


def checkpoints_of(run_dir):
    return [json.loads(line) for line in (run_dir / "checkpoints.jsonl").read_text().splitlines() if line.strip()]


# ---------------------------------------------------------------- inputs
def test_prepare_csv_selects_columns_in_id_sequence_fitness_order_without_header(tmp_path):
    train, _ = make_mave_tables(tmp_path)
    out = tmp_path / "prepared.csv"
    assert mave_port.prepare_csv(train, "mutant", "sequence", "score", out) == 80
    first = out.read_text().splitlines()[0].split(",")
    assert first[0] == "t0" and len(first[1]) == 12 and float(first[2]) == pytest.approx(float(first[2]))
    # reordered selection is honoured: fitness first
    mave_port.prepare_csv(train, "score", "sequence", "mutant", out)
    assert out.read_text().splitlines()[0].split(",")[2] == "t0"


def test_prepare_csv_drops_incomplete_rows_and_names_missing_columns(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("id, sequence ,score\na,AAAA,1.0\nb,CCCC,\nc,DDDD,2.0\n")
    out = tmp_path / "o.csv"
    assert mave_port.prepare_csv(path, "id", "sequence", "score", out) == 2  # header whitespace is stripped; empty score dropped
    with pytest.raises(mave_port.InputError, match=r"\['nope'\] not found"):
        mave_port.prepare_csv(path, "id", "sequence", "nope", out)
    with pytest.raises(mave_port.InputError, match="required"):
        mave_port.prepare_csv(path, "", "sequence", "score", out)


@pytest.mark.parametrize("spec,sizes", [("256, 128,64", [256, 128, 64]), ("128,32", [128, 32]), ("64", [64]),
                                        ("128,32,", [128, 32]), ("128,,32", [128, 32])])  # empty items are skipped, as before
def test_hidden_layers_parse(spec, sizes):
    assert mave_port.parse_hidden_layers(spec) == sizes


@pytest.mark.parametrize("spec", ["256,12a", "128,abc", "128.5", "1e2", "128;32", "-5", "0", "128,0,32", ",", "  "])
def test_a_malformed_hidden_layer_spec_is_refused_instead_of_replaced_by_the_default(spec):
    # the built-in trained [128, 32] on the first five; it passed the rest to the network (-5: constructor error, 0: a
    # constant model, no size: a linear model)
    with pytest.raises(mave_port.InputError, match="hiddenLayers"):
        mave_port.parse_hidden_layers(spec)


GOOD_HP = {"hiddenLayers": "128,32", "numBlocks": 4, "numHeads": 8, "embeddingSize": 32, "mhaDropout": 0.2, "mlpDropout": 0.1,
           "finalDropout": 0.2, "finalLayers": 1}


@pytest.mark.parametrize("base_model,change,refused", [
    # refused: each of these makes the network constructors raise, found only after the data had loaded
    ("transformer", {"embeddingSize": 30}, "multiple of numHeads"),  # 30 / 8 heads: nn.MultiheadAttention asserts
    ("transformer", {"numHeads": 3}, "multiple of numHeads"),
    ("transformer", {"numHeads": 0}, "at least 1"),
    ("transformer", {"numHeads": -4}, "at least 1"),
    ("transformer", {"embeddingSize": 0}, "embeddingSize"),
    ("transformer", {"numBlocks": 0, "embeddingSize": -1}, "embeddingSize"),  # no blocks: the token embedding still raises
    ("transformer", {"numBlocks": 0, "embeddingSize": 0}, "embeddingSize"),  # no blocks: a model that ignores the sequence
    ("transformer", {"finalLayers": -1}, "finalLayers"),
    ("transformer", {"mhaDropout": 1.5}, "mhaDropout"),
    ("transformer", {"mlpDropout": -0.1}, "mlpDropout"),
    ("transformer", {"finalDropout": 2.0}, "finalDropout"),
    ("mlp", {"hiddenLayers": "256,12a"}, "hiddenLayers"),
    # accepted exactly as before
    ("transformer", {}, None),
    ("transformer", {"embeddingSize": 64, "numHeads": 4}, None),
    ("transformer", {"mhaDropout": 1.0, "mlpDropout": 0.0, "finalDropout": 1.0}, None),
    ("transformer", {"hiddenLayers": "256,12a"}, None),  # the MLP's setting is ignored by the transformer, as in the built-in
    ("transformer", {"numBlocks": 0, "embeddingSize": 15, "numHeads": 4, "mhaDropout": 1.5, "mlpDropout": 1.5}, None),  # no blocks
    ("transformer", {"numBlocks": 0, "embeddingSize": 15, "numHeads": 0}, None),  # no blocks: the heads are never built
    ("transformer", {"finalLayers": 0, "finalDropout": 1.5}, None),  # no final layers: the dropout is never built
    ("mlp", {"embeddingSize": 30, "numHeads": 0, "finalLayers": -1, "mhaDropout": 9}, None),  # the transformer's are ignored
    ("mlp", {"hiddenLayers": ""}, None),  # an unset field is the default, as in the built-in
])
def test_architecture_settings_refuse_what_the_network_constructors_raise_on(base_model, change, refused):
    hp = {**GOOD_HP, **change}
    if refused is None:
        mave_port.architecture_settings(base_model, hp)
    else:
        with pytest.raises(mave_port.InputError, match=refused):
            mave_port.architecture_settings(base_model, hp)


@pytest.mark.parametrize("change,refused", [
    ({"epochs": 0}, "epochs"),            # no report is produced: KeyError on the missing epoch column after training "ran"
    ({"epochs": -3}, "epochs"),
    ({"batchSize": 0}, "batchSize"),      # the DataLoader raises
    ({"batchSize": -4}, "batchSize"),
    ({"learningRate": -1.0}, "learningRate"),  # AdamW raises
    ({"learningRate": float("nan")}, "learningRate"),
    ({}, None),
    ({"epochs": 1, "batchSize": 1}, None),
    ({"learningRate": 0.0}, None),        # accepted as before: the weights just never change
])
def test_training_settings_refuse_what_the_library_cannot_start_from(change, refused):
    hp = {"epochs": 1000, "batchSize": 32, "learningRate": 3e-4, **change}
    if refused is None:
        assert mave_port.training_settings(hp) == (hp["epochs"], hp["batchSize"], hp["learningRate"])
    else:
        with pytest.raises(mave_port.InputError, match=refused):
            mave_port.training_settings(hp)


def test_an_unset_hidden_layers_field_is_the_default():
    assert mave_port.architecture_settings("mlp", {"hiddenLayers": ""}) == {"hiddenLayers": [128, 32]}


def test_the_refusal_comes_before_any_data_is_loaded_and_again_before_a_network_is_built(tmp_path):
    torch = pytest.importorskip("torch")
    hp = {**GOOD_HP, "hiddenLayers": "256,12a", "seed": 1, "batchSize": 8, "learningRate": 1e-3, "epochs": 1}
    missing = tmp_path / "no_such_file.csv"  # a run that loaded data first would fail on this file instead
    with pytest.raises(mave_port.InputError, match="hiddenLayers"):
        mave_port.run_training(base_model="mlp", train_csv=missing, valid_csv=missing, hp=hp)
    with pytest.raises(mave_port.InputError, match="epochs"):
        mave_port.run_training(base_model="mlp", train_csv=missing, valid_csv=missing, hp={**hp, "hiddenLayers": "128,32", "epochs": 0})

    class Rows:  # build_model only reads the shape of the first row
        def __getitem__(self, i):
            return torch.zeros(12, 21), 0.0, 0

    with pytest.raises(mave_port.InputError, match="multiple of numHeads"):
        mave_port.build_model("transformer", Rows(), {**GOOD_HP, "embeddingSize": 30}, "cpu")
    model, architecture = mave_port.build_model("transformer", Rows(), {**GOOD_HP, "embeddingSize": 32}, "cpu")
    assert architecture["embeddingSize"] == 32 and architecture["sequenceLength"] == 12


@pytest.mark.parametrize("best_val,expected", [
    (0.0179, {"final/best_step": 5.0, "final/best_epoch_smoothed": 5.0, "final/best_val_loss_smoothed": 0.0179}),
    (float("nan"), {"final/best_step": 5.0}),  # fewer than three reports: the library's "best epoch" 0 is not reported
])
def test_the_smoothed_summary_is_reported_only_when_the_library_could_compute_it(best_val, expected):
    assert mave_port.smoothed_summary(5, best_val, 5) == expected


# ---------------------------------------------------------------- the reporting hook
ARCH_TRANSFORMER = {"baseModel": "transformer", "numBlocks": 2, "numHeads": 4, "embeddingSize": 16, "mhaDropout": 0.2,
                    "mlpDropout": 0.1, "finalDropout": 0.2, "finalLayers": 3, "sequenceLength": 12}
ARCH_MLP = {"baseModel": "mlp", "hiddenLayers": [128, 32], "sequenceLength": 12}


def make_tracker(monkeypatch, base_model="mlp", arch=None):
    tracker = Tracker(base_model=base_model, settings={"epochs": 100, "lr": 3e-4, "batch_size": 32, "seed": 42})
    tracker.set_architecture(arch or (ARCH_MLP if base_model == "mlp" else ARCH_TRANSFORMER))

    def fake_bundle(self, path, model, step, valid):
        (path / "model.pt").write_bytes(b"weights")
        (path / "config.json").write_text(json.dumps(self.config_json(step, valid)))

    monkeypatch.setattr(Tracker, "write_bundle", fake_bundle)
    return tracker


def test_report_row_becomes_curves_and_a_checkpoint_when_validation_improves(run_dir, monkeypatch):
    tracker = make_tracker(monkeypatch)
    rows = [
        {"epoch": 0, "loss_param": 0.5, "train": 1.0, "valid": 0.9, "custom_valid": 0.9},
        {"epoch": 5, "loss_param": 0.4, "train": 0.8, "valid": 0.95, "custom_valid": 0.95},  # worse: no checkpoint
        {"epoch": 10, "loss_param": 0.3, "train": 0.6, "valid": 0.7, "custom_valid": 0.7},
    ]
    for row in rows:
        tracker(row, model=None)
    points = metrics_of(run_dir)
    assert [(p["step"], p["val/loss"], p["train/loss"], p["train/loss_param"]) for p in points] == [
        (0, 0.9, 1.0, 0.5), (5, 0.95, 0.8, 0.4), (10, 0.7, 0.6, 0.3)]
    assert not any("custom_valid" in k for p in points for k in p)
    assert [c["step"] for c in checkpoints_of(run_dir)] == [0, 10]
    assert tracker.best_step == 10 and tracker.checkpoints == 2


def test_a_tie_goes_to_the_later_report_and_a_diverged_loss_is_never_a_candidate(run_dir, monkeypatch):
    tracker = make_tracker(monkeypatch)
    tracker({"epoch": 0, "loss_param": 0.5, "train": 1.0, "valid": 0.5}, None)
    tracker({"epoch": 5, "loss_param": 0.4, "train": 1.0, "valid": 0.5}, None)  # tie
    tracker({"epoch": 10, "loss_param": 0.3, "train": 1.0, "valid": float("nan")}, None)
    tracker({"epoch": 15, "loss_param": 0.2, "train": 1.0, "valid": math.inf}, None)
    assert [c["step"] for c in checkpoints_of(run_dir)] == [0, 5]
    assert tracker.best_step == 5
    # what the platform registers: its rule (the conformance checker's copy of choose_checkpoint) over the records
    assert chosen_step(run_dir) == 5


def chosen_step(run_dir):
    """The step of the checkpoint the platform would register: min over the objective, the first of equal values wins."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("check_conformance", ROOT / "dev" / "check_conformance.py")
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    _, record = checker.chosen_checkpoint(checkpoints_of(run_dir), ("val/loss", "min"), run_dir)
    return record["step"]


@pytest.mark.parametrize("losses,steps_kept,registered", [
    ([0.5, 0.5], [0, 5], 5),                      # a tie: the later report is the one the platform registers
    ([0.5, 0.5, 0.5], [0, 5, 10], 10),            # a run of ties: the last
    ([0.5, 0.4, 0.4, 0.6], [0, 5, 10], 10),       # a tie at a new low, then a worse report
    ([0.5, 0.6, 0.5], [0, 10], 10),               # the tie is with an earlier, not the latest, best
    ([0.5, 0.4], [0, 5], 5),                      # no tie: unchanged
    ([0.4, 0.5], [0], 0),                         # no tie, later is worse: unchanged
    ([float("nan"), 0.5], [5], 5),                # a diverged FIRST report is never a candidate (nothing to compare it with)
    ([math.inf, 0.5], [5], 5),
])
def test_the_platform_registers_the_later_of_equal_validation_losses(run_dir, monkeypatch, losses, steps_kept, registered):
    tracker = make_tracker(monkeypatch)
    for i, loss in enumerate(losses):
        tracker({"epoch": 5 * i, "loss_param": 0.5, "train": 1.0, "valid": loss}, None)
    assert [c["step"] for c in checkpoints_of(run_dir)] == steps_kept
    assert chosen_step(run_dir) == registered == tracker.best_step
    assert tracker.best_path.is_dir() and any(tracker.best_path.iterdir())  # the registered directory holds the model
    assert all("NaN" not in line and "Infinity" not in line for line in (run_dir / "metrics.jsonl").read_text().splitlines())


def test_the_tracker_reports_and_selects_on_the_row_weighted_losses_when_the_row_carries_them(run_dir, monkeypatch):
    tracker = make_tracker(monkeypatch)
    tracker({"epoch": 0, "loss_param": 0.5, "train": 1.0, "valid": 0.9, "train_row_weighted": 1.5, "valid_row_weighted": 0.8}, None)
    # the library's number improves (0.7), the row-weighted one does not (0.85): no checkpoint; no weighted train: falls back
    tracker({"epoch": 5, "loss_param": 0.4, "train": 1.0, "valid": 0.7, "valid_row_weighted": 0.85}, None)
    assert [(p["step"], p["val/loss"], p["train/loss"]) for p in metrics_of(run_dir)] == [(0, 0.8, 1.5), (5, 0.85, 1.0)]
    assert [c["step"] for c in checkpoints_of(run_dir)] == [0] and tracker.best_step == 0
    assert checkpoints_of(run_dir)[0]["metrics"] == {"val/loss": 0.8, "train/loss": 1.5}


def test_the_reported_loss_is_weighted_by_rows_and_the_library_number_is_unchanged():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from torch.utils.data import TensorDataset

    def table(signal):
        return TensorDataset(torch.zeros(len(signal), 3), torch.tensor(signal), torch.zeros(len(signal), dtype=torch.long))

    tools = SimpleNamespace(_eval_dataset=None, sequence_mean=lambda s: sum(s) / len(s))
    evaler = lambda inp, reference, loss_param: reference.mean()  # noqa: E731  a batch MEAN, like mixed_MSE
    store = {}
    evaluate = mave_port.row_weighted_eval(tools, store)
    uneven = table([0.0, 0.0, 0.0, 0.0, 10.0])  # batches of 2, 2 and 1 rows: the last row is 1/5 of the data, not 1/3
    assert evaluate(evaler, uneven, 2, None) == pytest.approx(10 / 3)  # the library's mean of batch means, unchanged
    assert store[id(uneven)] == pytest.approx(2.0)  # the mean over rows
    even = table([1.0, 2.0, 3.0, 4.0])  # equal batches: the two agree
    assert evaluate(evaler, even, 2, None) == pytest.approx(store[id(even)])


def test_the_wrapped_hook_adds_the_row_weighted_losses_without_touching_the_library_row():
    train, valid = object(), object()
    seen = []
    row = {"epoch": 0, "train": 1.0, "valid": 0.9}
    hook = mave_port.with_row_weighted_losses(lambda rep, model: seen.append((rep, model)), {id(train): 1.5, id(valid): 0.8}, train, valid)
    hook(row, "model")
    assert seen == [({**row, "train_row_weighted": 1.5, "valid_row_weighted": 0.8}, "model")] and row == {
        "epoch": 0, "train": 1.0, "valid": 0.9}
    seen.clear()
    mave_port.with_row_weighted_losses(lambda rep, model: seen.append(rep), {}, train, valid)(row, None)  # nothing recorded yet
    assert seen == [row]
    assert mave_port.with_row_weighted_losses(None, {}, train, valid) is None


def test_checkpoint_directory_holds_the_complete_artifact(run_dir, monkeypatch):
    tracker = make_tracker(monkeypatch, "transformer")
    tracker({"epoch": 0, "loss_param": 0.5, "train": 1.0, "valid": 0.9}, None)
    (record,) = checkpoints_of(run_dir)
    folder = Path(record["path"]) if Path(record["path"]).is_absolute() else run_dir / record["path"]
    assert {p.name for p in folder.iterdir()} == {"model.pt", "config.json", "tamarind_sidecar.json"}
    arch = json.loads((folder / "tamarind_sidecar.json").read_text())["architecture"]
    # everything the predictor needs to rebuild the transformer from the weights directory alone
    assert arch == ARCH_TRANSFORMER and arch["finalLayers"] == 3 and arch["sequenceLength"] == 12


def test_config_json_keeps_the_built_in_fields_and_adds_what_it_left_out(monkeypatch):
    mlp = make_tracker(monkeypatch).config_json(10, 0.7)
    assert mlp["baseModel"] == "mlp" and mlp["hiddenLayers"] == "128,32" and mlp["transformer_config"] is None
    assert {"epochs", "lr", "batch_size", "seed", "saved_epoch", "saved_valid_loss", "sequence_length"} <= set(mlp)
    transformer = make_tracker(monkeypatch, "transformer").config_json(10, 0.7)
    assert transformer["hiddenLayers"] is None
    assert transformer["transformer_config"] == {"blocks": 2, "heads": 4, "emb": 16, "mha_dropout": 0.2, "mlp_dropout": 0.1,
                                                 "final_dropout": 0.2, "final_layers": 3}


# ---------------------------------------------------------------- config.json agrees with the decorators
def _decorator_kwargs(path, name):
    tree = ast.parse((ROOT / path).read_text())
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call) and getattr(dec.func, "attr", "") == name:
                    out = {}
                    for kw in dec.keywords:
                        try:
                            out[kw.arg] = ast.literal_eval(kw.value)
                        except ValueError:  # holds a tm.Int(...) call
                            out[kw.arg] = None
                    return out
    raise AssertionError(f"no @tm.{name} in {path}")


def test_resources_match_and_respect_the_platform_limits():
    config = json.loads((ROOT / "config.json").read_text())
    train = _decorator_kwargs("train.py", "training_run")
    predictor = _decorator_kwargs("predictor.py", "predictor")
    assert (config["gpuType"], config["memory"], config["cpu"]) == (train["gpu"], train["memory"], train["cpu"])
    assert train["memory"] == "24Gi" and predictor["memory"] == "24Gi"  # the built-in's 16Gi is not declarable
    assert train["timeout_hours"] <= 24 and predictor["outputs"] == {"predicted_fitness": "number"}


def test_hyperparameters_are_the_forms_twelve():
    tree = ast.parse((ROOT / "train.py").read_text())
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == "hyperparameters":
            names = [k.value for k in node.value.keys]
    assert names == ["epochs", "learningRate", "batchSize", "seed", "hiddenLayers", "numBlocks", "numHeads", "embeddingSize",
                     "mhaDropout", "mlpDropout", "finalDropout", "finalLayers"]


def test_predictor_inputs_avoid_the_names_the_platform_stamps_on_a_prediction_job():
    inputs = _decorator_kwargs("predictor.py", "predictor")["inputs"]
    assert not {i["name"] for i in inputs} & {"model", "modelId", "baseModel", "trainingJob", "task"}
