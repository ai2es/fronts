# NOAA FrontFinder

FrontFinder finds weather fronts in ERA5 reanalysis data with a UNet3+ neural network. This repository is the updated
version of NOAA's FrontFinder code. Andrew Justin (@andrewjustin) created it and Taylor Mandelbaum (@aaTman) updated it.

The model labels each grid point with one of nine classes: no front, cold front, warm front, stationary front, occluded
front, dryline, trough, tropical trough, and instability axis. Forming and dissipating fronts are merged into their
parent type.

The pretrained v2.0.2 weights (`v2.0.2.keras`) are on Hugging Face:
[aaaTman/FrontFinder](https://huggingface.co/aaaTman/FrontFinder). Use them with this version of the code. They take the
same 27 input channels as `v2.0.1.keras`. `v2.0.0.keras` is also published there (it is the model served at
fronts.espr.ai), but it takes a different input stack (see v2.0.1 below).

## Key updates for v2.0.2

- **Fronts at 0-10°E.** The old USAD front labels had almost no fronts between 0°E and 10°E. `v2.0.2.keras` is trained
  on labels rebuilt from the raw front XML, which hold them. Inputs, architecture, and output classes are the same as
  v2.0.1.
- **Front labels from raw XML.** `fronts.data.generate_fronts` turns front XML files into netCDF and a virtual icechunk
  store. To rebuild the labels v2.0.2 trains on, run `scripts/sooner_regenerate_fronts.sbatch` and then
  `scripts/sooner_register_fronts.sbatch` (both use `configs/regenerate_fronts.yaml`). The `generate-fronts` pixi task
  uses `configs/generate_fronts.yaml`, which only adds 2025 to the old label store.
- **Front frequency maps** (`fronts.evaluation.front_frequency`) and a dilation vs. pooling training ablation
  (`configs/sooner_train_ablation_*.yaml`). See `CHANGELOG.md` for the full list.

## Key updates for v2.0.1

- **No 2 m dewpoint input.** `v2.0.1.keras` is the same UNet3+, the same output classes, and the same normalization
  and terrain inputs as 2.0.0, but it is trained on 27 channels instead of 28: the 2.0.0 channel order with the
  `2m_dewpoint_temperature` channel removed. Inference therefore needs no dewpoint field. The two checkpoints are
  not interchangeable: `configs/sooner_eval_regions_v2.0.1.yaml` is the committed 27-channel eval config for this
  model, and every other config in `configs/` still builds the 28-channel stack.
- **Global evaluation.** `fronts.evaluation.global_eval` scores a checkpoint against the TWC global surface analysis,
  running each timestep direct over the northern hemisphere and hemisphere-flipped over the southern one, and reports
  the composite as the model's global skill. The TWC fronts are a NOAA product and are not published, so this scoring
  only works where you have those analyses: it is not usable on the open data this repository otherwise runs on. Its
  config is therefore not committed either — the three global `scripts/*.sbatch` jobs take yours as `GLOBAL_CONFIG`,
  and `GlobalEvalConfig` in `fronts.evaluation.global_eval` documents every field it needs.

## Key updates for v2.0.0

- **YAML configs.** Every run is driven by one YAML file in `configs/`. The YAML is meant to be the
  single source of truth and each config is versioned with the code.
- **Typed, linted code.** All code is type-checked with `pyrefly` and linted and formatted with `ruff`. Both run as
  pre-commit hooks.
- **Keras 3 and TensorFlow 2.16+.** The model saves as a `.keras` file, which is
  [easier to manage](https://www.tensorflow.org/tutorials/keras/save_and_load#new_high-level_keras_format) than previous
  formats.
- **icechunk data stores.** Inputs and targets live in [icechunk](https://icechunk.io) stores, which are ACID-transaction
  based zarr stores.
- **2D or 3D models.** The UNet3+ can treat pressure levels as channels (2D) or as a depth axis (3D convolutions). The
  most recent version, and version tentatively in the forthcoming update paper, is 2D (lat x lon x channel).
- **Experiment tracking.** Training logs losses, per-front-type metrics, and test-set prediction maps to Weights & Biases.
- **`pixi` environments.** FrontFinder trains on OU's supercomputer (Sooner), which pin `glibc` to 2.17.
  `pixi` handles that, mixes conda-forge and PyPI packages in one `pyproject.toml`, and locks every environment. It is
  also much faster than conda. Use `pixi-pack` to move an environment to a machine without `pixi`. Recent updates to Sooner
  have removed this requirement.

## Installing

Clone the repository and install the default environment:

```
git clone https://github.com/ai2es/fronts.git
cd fronts
pixi install
```

The environments are:

| Environment | Use it for                                                    |
|-------------|---------------------------------------------------------------|
| `default`   | Running tests.                                                |
| `data`      | Building the ERA5 input store.                                |
| `linux`     | Training and evaluation on a generic Linux GPU machine.       |
| `schooner`  | Training and evaluation on OU's clusters (adds version pins). |

All environments target `linux-64`.

## Data

### Inputs (ERA5)

The input store is built from the public ERA5 dataset on Arraylake (`arraylake://earthmover-public/era5`). This
downloads 2007-2025 at 6-hour steps, so it takes a long time:

```
pixi run -e data generate
```

That task uses `configs/generate_icechunk.yaml`. To use your own config, or to run the work on a SLURM cluster
through `dask-jobqueue`:

```
pixi run -e data python -m fronts.data.generate --config /path/to/your.yaml --slurm
```

The config sets the variables, pressure levels, dates, domain, and the output store path (`icechunk_storage_config`).

### Targets (fronts)

The front labels are available on request. Training reads them from the icechunk store named in
`data_config.targets_icechunk_config`.

## Training

```
pixi run -e schooner train
```

That task runs `python -m fronts.train --config configs/sooner_train.yaml`. Call the module directly to use another
config. The config has one section per part of the run: `train_config` (loss, learning rate, epochs), `data_config` (stores,
variables, levels, train/val/test years), `model_config` (UNet3+ shape), `callbacks_config` (early stopping,
checkpoints), and `wandb_config`. 2019 is held out for testing and 2018 for validation. Training uses every visible GPU
through TensorFlow's `MirroredStrategy`.

`configs/sooner_train_3d.yaml` trains the 3D model. Set `data_config.volume_inputs: true` to feed volumes instead of
stacked channels.

To fit a temperature-scaling calibration to a trained model on the validation set, use the command below. It keeps the
per-pixel scale. For maps on the scale of the AIES paper, see [Neighborhood calibration](#neighborhood-calibration).

```
pixi run -e schooner python -m fronts.calibrate --config_path configs/sooner_train.yaml
```

### Full pipeline

`fronts.pipeline` runs generate, train, and evaluate in order. It skips any stage whose outputs already exist, and any
stage whose section is missing from the config:

```
pixi run -e schooner python -m fronts.pipeline --config configs/schooner_pipeline.yaml
```

## Evaluation

Evaluation runs the model over the test period and counts hits, misses, and false alarms within 50-250 km of each
labeled front, across 100 probability thresholds. It writes NetCDF stats files.

| Command                                                                                 | What it does                                                         |
|-----------------------------------------------------------------------------------------|----------------------------------------------------------------------|
| `python -m fronts.evaluate --config_path configs/sooner_eval.yaml [--mask land\|ocean]` | Stats for the full domain, or only land or ocean points.             |
| `python -m fronts.evaluation.region_eval --config_path configs/sooner_eval_regions.yaml` | Stats per region: full domain, land, ocean, and five forecast-office regions. |
| `python -m fronts.evaluation.figures --stats_dir /path/to/stats`                        | Performance diagrams and maps from a stats directory.                |
| `python -m fronts.importance --config_path configs/schooner_importance.yaml`            | Ranks input variables by permutation importance.                     |

Run each one inside an environment, for example `pixi run -e schooner python -m fronts.evaluate ...`. The `eval` task
is a shortcut for the first row: `pixi run -e schooner eval --mask land`.

The `scripts/` folder holds the SLURM batch files used on sooner, such as `scripts/sooner_eval_regions.sbatch`.

### Neighborhood calibration

A raw probability answers this question: "is this pixel inside the analyst's dilated label band?" Analysts draw
fronts one or two grid cells away from where the fields put them. The offset changes from case to case. For this
reason, raw values reach only about 0.8.

Neighborhood calibration answers a wider question: "is a front of this type within N km?" The Justin et al. 2025 paper
drew its maps on this scale (100 km). `fronts.neighborhood_calibration` is a port of the legacy `calibrate_model.py`.
It fits an isotonic regression (a fit that never decreases) to each 50-250 km reliability curve.

1. Run `fronts.evaluate` with this version on a year that was not in the training data, such as the 2018 validation
   year. It writes the per-radius truth counts (`nbhd_truth_{ft}`) that the fit needs.
2. Fit the table:

   ```
   python -m fronts.neighborhood_calibration --stats_path /path/to/stats/stats_aggregate.nc \
       --output_path /path/to/neighborhood_calibration.nc
   ```

3. Set `calibration_path` in `predict_config`. Set `calibration_km` too if you want a radius other than 100. The
   case-study maps then use the calibrated scale.

On sooner, `sbatch scripts/sooner_eval_2018_calibration.sbatch` runs steps 1 and 2 for v2.0.0. It uses
`configs/sooner_eval_2018.yaml`. It also draws the 2018 performance diagrams.

The mapping keeps the order of the values. It changes the numbers on a map. It does not change CSI, POD, or HSS.

### Comparing with the Justin et al. 2025 model

`fronts.model_1702` loads the published AIES FrontFinder model (`model_1702`) and rebuilds its original inputs, so it
can be scored with the same code as v2 models. Its configs are in `configs/model_1702/`:

```
python -m fronts.model_1702.store --config configs/model_1702/generate_conus.yaml
python -m fronts.evaluation.region_eval --config_path configs/model_1702/eval_1702_conus.yaml
python -m fronts.model_1702.compare --stats_root /path/to/stats --out comparison.csv
```

## Development

Run the tests:

```
pixi run test
```

Every PR runs three checks:

- **Tests:** `pytest` on Python 3.12, installed with `uv sync --group test`. Every pixi environment uses 3.12, and the
  locked TensorFlow has no wheels for newer versions.
- **Lint and Type Check:** `ruff check`, `ruff format --check`, and `pyrefly check`.
- **Check Lock Files:** `pixi lock --check` and `uv lock --check`.

CI only reports problems. It never commits fixes, because merging requires signed commits and bot commits are not
signed. Run `ruff format .` yourself before you push, and sign your commits.

Any edit to `pyproject.toml` makes `pixi.lock` stale, even one that doesn't touch dependencies, because the lock stores
a hash of the file. After editing it, run `uv lock`, then run `pixi lock` on Linux (sooner works) with pixi 0.67.2.
That version keeps the lock in format v6, which is what CI checks against. pixi 0.68 and later rewrite it as v7.

Install the pre-commit hooks so `ruff` and `pyrefly` run on every commit, with the same versions and settings as CI:

```
uv run --python 3.12 pre-commit install
```
