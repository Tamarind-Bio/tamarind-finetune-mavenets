# Vendored mavenets

Upstream: https://github.com/SztainLab/mavenets, commit `b30cb161a4de99eff738422d91d1e62d303b45c6` (MIT,
`THIRD_PARTY_LICENSES/mavenets-MIT.txt`), the `src/mavenets` package without its `example/` scripts and tests. The built-in
tool runs this commit unmodified; the only change here is the reporting seam:

| File | Difference from upstream |
|---|---|
| `tools.py` | A module-level `REPORT_HOOK` (default `None`) and one call right after `records.append(rep)` in `train_tunable_model`: `REPORT_HOOK(rep, model)`. `rep` holds `epoch`, `loss_param`, `train`, `valid` and one entry per report dataset; `model` is the model being trained. With the hook unset the function behaves exactly as upstream. |
