# Changelog

All notable changes to FrontFinder are listed here. The format follows [Keep a Changelog](https://keepachangelog.com).

Versions track the model: `vX.Y.Z` of this package is the release whose weights are published as `vX.Y.Z.keras` on
[Hugging Face](https://huggingface.co/aaaTman/FrontFinder), so the model and the code that runs it always move together.
Each entry below is the code side of that model release.

## [Unreleased]

## [2.0.2] - 2026-12-16

This release goes with the **`v2.0.2.keras` weights** on Hugging Face:
[latest](https://huggingface.co/aaaTman/FrontFinder/blob/main/v2.0.2.keras), or
[pinned to tag v2.0.2](https://huggingface.co/aaaTman/FrontFinder/resolve/v2.0.2/v2.0.2.keras). The model takes the
same 27-channel input stack as `v2.0.1.keras`, with the same architecture, output classes, and normalization layer.
You can swap it in for v2.0.1 with no change to the inputs.

What changed since 2.0.1: `v2.0.2.keras` trains on front labels rebuilt from the raw XML, which hold the fronts at
0-10°E. Its training also adds early stopping (12 epochs with no `val_loss` gain). It is the `dil1_pool25` run of a new
dilation vs. pooling ablation (run `ablation_regen_nodew_dil1_pool25`).

### Results

**`v2.0.2.keras` has no evaluation scores yet.** Its eval (the 2019 test year over the whole USAD domain, the same
eval as v2.0.1) runs at the end of its training job on OSCER, and its numbers are not in this release. Until they are,
do not read v2.0.2 as better than v2.0.1.

What is known:

- **The label fix barely moves the scores.** `v2.0.1.keras`, scored on the 2019 test year against the old and the new
  labels, changes by 0.004 CSI or less for every front type (best CSI within 100 km):

  | Front | Old labels | New labels | Change |
  | --- | --- | --- | --- |
  | Cold | 0.640 | 0.636 | -0.004 |
  | Warm | 0.497 | 0.494 | -0.003 |
  | Stationary | 0.419 | 0.416 | -0.003 |
  | Occluded | 0.601 | 0.599 | -0.002 |
  | Dryline | 0.488 | 0.492 | +0.004 |
  | Trough | 0.400 | 0.397 | -0.003 |
  | Tropical trough | 0.192 | 0.194 | +0.002 |

  The 0-10°E strip is 40 of the 960 grid columns, so it adds little to a whole-domain score. The fix matters most for
  work inside that strip, such as the front frequency maps. Because the truth barely changed, any gap between v2.0.2
  and v2.0.1 will come from training, not from the labels used to score them.
- **Open risk: a training-time gap.** In W&B, a no-dewpoint ablation run scored about 0.128 on a validation score, where
  the v2.0.1 run scored about 0.145 at the same epoch. The cause is not known. Code changes since v2.0.1, more steps
  per epoch, and seed noise are all still possible. The end-of-training eval will show whether the gap holds.
- No global (TWC analysis) eval has been run for v2.0.2.

### Why

- **Why the ablation.** v2.0.1's probabilities top out at 0.78-0.88, never near 100%. The likely cause is that analysts
  place the same front a cell or more apart, so the labels themselves are not certain at the exact pixel. Label
  dilation and loss pooling are the two settings that tolerate that spread. The ablation trains three variants on the
  regenerated labels to see which one gets the probabilities closer to 100% and scores best: 1-pixel dilation with
  25 km pooling (the v2.0.1 setup), 1-pixel dilation with no pooling, and no dilation with 25 km pooling. All three are
  scored against the same 1-pixel dilated truth.
- **Why `dil1_pool25`.** It led the three variants during training in W&B, in an earlier round of the runs that still
  had dewpoint. No scores from that round were written down. It is also the v2.0.1 setup, and the only variant that
  trains on the same 1-pixel dilated labels it is scored on. The end-of-training scores for the three no-dewpoint
  variants are not in yet, so this choice should be checked against them.
- **Why 2 m dewpoint stays dropped.** v2.0.1 dropped it so inference needs no dewpoint field. v2.0.2 keeps the same 27
  inputs, so it is a drop-in swap for v2.0.1. It also keeps the comparison with v2.0.1 fair: the first ablation round
  had dewpoint by mistake, which made it unfit to compare with v2.0.1.

### Fixed

- **Missing fronts at 0-10°E.** The old USAD front labels had almost no fronts between 0°E and 10°E. For 2019 at
  30-60°N they held 123,944 front pixels at 350-360°E but only 155 at 0-10°E. The new converter (below) shifts
  longitudes into the USAD domain (130-369.75°E), so 0-10°E lands at 360-370°E. `v2.0.2.keras` is trained on labels
  rebuilt this way from the raw XML.
- **Wrong valid times for 2025 fronts.** The converter read the analysis time from the file name's HHMM field. That
  field is when the file was issued, not the analysis time, so all 1,060 of the 2025 files got times off the 6-hourly
  synoptic hours. It now reads the trailing cycle hour (00, 06, 12 or 18 UTC).
- **Broken time encoding in the fronts store.** Appending those off-hour times to the store's whole-hour time array
  hit a `virtualizarr` writer behavior. It re-scaled the new values to a finer unit without updating the array's units,
  so the appended times decoded wrong (reading them warned about dates out of range). Appends now reuse the store's
  existing time units and calendar. `scripts/diagnose_fronts_time_encoding.py` (read-only) shows the time array at the
  last two snapshots. `scripts/rollback_fronts_time_corruption.py` moved the old store's `main` branch back past the
  bad append. It deletes nothing, and it holds the snapshot IDs of that one store, so it is a record, not a general
  tool.
- **XML files the converter could not read.** Some 2025 files hold several XML documents back to back, and some of
  those documents stop partway. Each document is now parsed on its own, and a broken one is skipped with a warning.
  Archive files from 2014, 2017 and 2018 hold stray non-UTF-8 bytes (such as 0xba and 0xfd), which stopped that whole
  year's conversion. Those bytes are now replaced, so the file still parses.
- **Front lines with fewer than two points.** One such line stopped the conversion of its whole XML file (and its year's
  Slurm task). It is now skipped with a warning.
- `wandb_config.entity` was never read, so runs went to the default W&B account. It now reaches `wandb.init`.
- `scripts/sooner_eval_global_smoke.sbatch` and `scripts/sooner_eval_no_dewpoint.sbatch` edit your `GLOBAL_CONFIG`
  with `sed`. They now stop if the edit missed, instead of running the full eval or feeding 28 channels to a
  27-channel model.

### Added

- **Front labels from raw XML.** `fronts.data.generate_fronts` converts NOAA front XML files (the 2006-2024 archive and
  the 2025 files) to netCDF and registers them in an icechunk store as virtual chunks (`virtualizarr`). Each front
  point goes on the nearest grid cell, and points outside the grid are dropped. It skips non-front lines and broken
  XML fragments, keeps the store's time encoding on append, and runs as one Slurm task per
  year. `configs/regenerate_fronts.yaml` rebuilds every year into a new store, through
  `scripts/sooner_regenerate_fronts.sbatch` and then `scripts/sooner_register_fronts.sbatch`.
  `configs/generate_fronts.yaml` (the `generate-fronts` pixi task) only adds 2025 to the old store.
- `scripts/verify_generate_fronts.py` draws maps of one year of the front store, to check a conversion by eye.
- **Dilation vs. pooling ablation.** Three training configs (`configs/sooner_train_ablation_*.yaml`) that differ only
  in label dilation and loss pooling, trained on the regenerated labels without 2 m dewpoint. A test keeps them in
  step. `v2.0.2.keras` is the `dil1_pool25` variant (1-pixel dilation, 25 km pooling). Jobs:
  `scripts/sooner_train_dilation_pooling_ablation.sbatch` and `scripts/sooner_eval_benchmark_regenerated.sbatch`, with
  `configs/sooner_eval_regenerated.yaml`.
- **Front frequency maps.** `fronts.evaluation.front_frequency` maps how many analyses had each front type near each
  grid point, in the style of Justin et al. (2025) Fig. 6. Job: `scripts/sooner_front_frequency.sbatch`.
- Training logs a reliability panel next to the CSI panel in the W&B performance diagram, and the highest forecast
  probability per front type (`test/max_probability/<front type>`).
- `scripts/pull_best_loss.sh` copies `_best_loss.keras` from the newest finished run on OSCER.
- **Neighborhood calibration.** `fronts.neighborhood_calibration` fits an isotonic regression (a fit that never
  decreases) to the 50-250 km reliability curves from `fronts.evaluate`. It maps a raw probability to the chance of a
  front within that radius. The AIES paper used this scale for its maps. The module is a port of the legacy
  `calibrate_model.py` with two changes. Each bin is weighted by its pixel count. Pixels forecast below 0.01 get
  their own bin. The case-study plot uses the table when `predict_config.calibration_path` is set.
- Eval stats now include `nbhd_truth_{ft}`. It is the weighted count of pixels within each radius of a front.

### Changed

- New dependencies for front-label generation: `shapely`, `netcdf4`, `defusedxml`, and `virtualizarr` (>=2.4,<2.7).
  `zarr` is pinned below 3.2, because `virtualizarr` below 2.7 needs it, and 2.7 needs a newer numpy than TensorFlow
  allows.

## [2.0.1] - 2026-11-24

This release goes with the **`v2.0.1.keras` weights** on
[Hugging Face](https://huggingface.co/aaaTman/FrontFinder/blob/main/v2.0.1.keras), which are the model to use with it.
The architecture, output classes, built-in normalization layer, and terrain input are all as in 2.0.0, but the model is
trained **without the 2 m dewpoint input**: its input stack is 27 channels instead of 28 (the 2.0.0 channel order with
the dewpoint channel dropped), so inference needs no dewpoint field. The two checkpoints are not interchangeable —
`v2.0.0.keras` still expects 28 channels. `configs/sooner_eval_regions_v2.0.1.yaml` is the 27-channel eval config for
the new model; every other config in `configs/` still builds the 28-channel stack.

The code side is global evaluation against the TWC global surface analysis, plus the SLURM and Weights & Biases
helpers that came out of running it. No changes to config schema or checkpoint format.

**Note on data availability.** Neither the TWC fronts nor the global surface analyses behind them are published, so
`fronts.data.gml`, `scripts/gml_to_zarr.py`, and `fronts.evaluation.global_eval` cannot run on open data. They are in
the release so the scoring the team does internally lives with the code it scores, and nothing else in this release
needs them.

### Added

- **Global evaluation.** `fronts.evaluation.global_eval` scores a checkpoint against the TWC global surface analysis.
  Because the model was trained on northern-hemisphere fronts, each timestep is run twice: `direct` (inputs as they
  are, scored over lat >= 0) and `flipped` (inputs mirrored about the equator with the meridional wind negated and
  the predictions mirrored back, scored over lat < 0). Their union, the `composite`, is the model's global skill and
  the only result written. Time is processed in chunks so predictions and targets stay in memory.
- **GML analysis reader.** `fronts.data.gml` parses TWC surface-analysis GML files and rasterizes their `FRONT`
  features onto the model's lat/lon grid using the original front codes, so the existing `remap_fronts` path applies
  unchanged. Unrecognized `FRONT_TYPE` strings are counted and skipped, never guessed.
- **`scripts/gml_to_zarr.py`**, which rasterizes a directory of GML files into one zarr of front codes in parallel,
  chunked one timestep at a time.
- **v2.0.1 eval config.** `configs/sooner_eval_regions_v2.0.1.yaml` scores the no-dewpoint run over the USAD office
  regions. It is `configs/sooner_eval_regions.yaml` with `2m_dewpoint_temperature` dropped and the run name swapped,
  and a test pins the two together so they cannot drift apart.
- **Global data config**: `configs/generate_icechunk_global.yaml` (global ERA5 inputs, same variables and levels as
  the regional store). The global eval's own config is deliberately not committed, because it names the checkpoint,
  the ERA5 store, and where the rasterized TWC fronts live: the three global SLURM scripts take it as `GLOBAL_CONFIG`,
  and `GlobalEvalConfig` in `fronts.evaluation.global_eval` documents every field it needs.
- **SLURM scripts**: `scripts/sooner_eval_global.sbatch`, a one-week smoke test
  (`scripts/sooner_eval_global_smoke.sbatch`), and `scripts/sooner_eval_no_dewpoint.sbatch`, which scores the 2.0.1
  (no 2 m dewpoint) model on both USAD regions and the globe. Each takes your own global config as `GLOBAL_CONFIG`
  and the no-dewpoint one derives the 27-channel variant from it. Each stage skips its work when its outputs already
  exist, so a cancelled job resumes where it stopped.
- **Weights & Biases helpers**: `scripts/wandb_finalize_run.py` tags and summarizes a finished run, and
  `scripts/wandb_backfill_from_csv.py` re-logs epochs missing from a run using the training run's
  `metrics_epoch.csv`, which is written independently of W&B. Dry run by default.

### Changed

- `fronts.evaluate.accumulate_stats` takes `spatial`, which skips the per-pixel TP/FP/TN/FN counts. On a global grid
  those are (n_fronts, lat, lon, 5, 100) float32 arrays and dominate both memory and run time; when skipped,
  `spatial_ds` is `None` and `compute_derived_stats` omits `spatial_csi_{ft}`. Defaults to `True`, so existing
  callers are unaffected.
- `scripts/wandb_finalize_run.py` makes `--name` optional when `--run_id` is given.

## [2.0.0] - 2026-10-30

Version 2 is a rewrite. The code is now an installable, typed, tested Python package (`fronts`) driven by YAML configs.
1.x models do not load directly in 2.0. Use the `model_1702` harness listed below to run them.

### Added

- **Package layout.** All code lives under `src/fronts/`: `data/` (generation, inputs, targets, datasets), `layers/`
  (losses, metrics, modules), `evaluation/`, `plot/`, `model_1702/`, and the top-level `train`, `evaluate`,
  `calibrate`, `importance`, and `pipeline` modules.
- **YAML configs** in `configs/` for every run: data generation, training, evaluation, ablations, and the pipeline.
- **ERA5 input stores.** `fronts.data.generate` builds an icechunk store from the public Arraylake ERA5 data, with
  derived variables (equivalent potential temperature, virtual temperature, dewpoint, and others), terrain, and a
  choice of pressure levels and time resolution. It can run on SLURM through `dask-jobqueue`.
- **Nine target classes:** no front, cold, warm, stationary, occluded, dryline, trough, tropical trough, and instability
  axis. Forming and dissipating fronts merge into their parent type.
- **2D and 3D UNet3+.** The 3D model treats pressure levels as a depth axis, matching the AIES architecture.
- **Losses:** neighborhood Brier score with latitude-aware windows, multiclass weighted binary cross-entropy, fractions
  skill score, CSI, Brier skill score, and POD, with separate class weights for losses and metrics.
- **Training features:** a `PyDataset` data loader, batch-level shuffling, EMA weight averaging, learning-rate decay,
  early stopping, checkpointing, multi-GPU training with `MirroredStrategy`, and Weights & Biases logging of the full
  config, data shapes and date ranges, per-front-type losses and metrics, and test-set prediction maps.
- **Evaluation:** TP/FP/FN statistics across 50-250 km neighborhoods and 100 probability thresholds, land and ocean
  masks, per-region stats for five forecast-office regions, and performance diagrams.
- **Temperature-scaling calibration** (`fronts.calibrate`) and a calibrated-versus-uncalibrated comparison.
- **Permutation importance** (`fronts.importance`) for ranking input variables.
- **`model_1702` harness** that loads the published AIES FrontFinder model, rebuilds its original inputs, and scores it
  with the same code as 2.0 models.
- **`fronts.pipeline`**, which runs generate, train, and evaluate in order and skips stages whose outputs exist.
- **Tooling:** `pixi` environments with lockfiles (including a `schooner` env for OU's clusters), a `pytest` suite,
  `ruff` and `pyrefly` checks, pre-commit hooks, and GitHub Actions for tests, lint, types, and lockfiles.

### Changed

- Runs on Python 3.12 with TensorFlow 2.16 or later (Keras 3). Models save in the `.keras` format.
- Dependencies are declared in `pyproject.toml` instead of `requirements.txt`.

### Removed

- The 1.x root-level scripts (such as `train_model.py`, `models.py`, and `file_manager.py`) and their custom loss and
  activation files.

## [1.0.0] - 2025-09-18

- FrontFinder workflow 1.0.0.

[2.0.2]: https://github.com/ai2es/fronts/releases/tag/v2.0.2
[2.0.1]: https://github.com/ai2es/fronts/releases/tag/v2.0.1
[2.0.0]: https://github.com/ai2es/fronts/releases/tag/v2.0.0
[1.0.0]: https://github.com/ai2es/fronts/releases/tag/v1.0.0
