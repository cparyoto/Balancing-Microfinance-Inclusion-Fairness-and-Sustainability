# Microfinance Decision Simulation Code for Balancing Microfinance Inclusion, Fairness, and Sustainability

This folder contains the publishable experiment runner and the algorithm modules used by the microfinance experiments. The algorithm modules are preserved from the research implementation; `run_experiment.py` provides a single configuration-based interface for selecting them.

## Contents

- `run_experiment.py`: configuration loader, experiment loop, and result writer.
- `microfinance/algorithms/`: SVM, MLP, AdaBoost, random forest, XGBoost, and MFSGA implementations, including labeling classification, probabilistic classification, greedy regression, adaptive regression, and GAIN-imputed greedy regression variants.
- `configs/`: example experiment configurations.
- `data/`: place the prepared `.npy` or `.npz` datasets in this folder at the repository root. The example configs refer to files here using paths such as `data/lending_club_preprocessed.npy`. Dataset preparation and hyperparameter search are outside this release; the selected hyperparameters are already set in the algorithm modules.
- `simulation_results/`: generated `.npz` result archives and matching `.json` configuration records.

## Environment

Use Python 3.11. The modules require NumPy, SciPy, scikit-learn, XGBoost, and TensorFlow. Install the dependencies with:

```bash
python -m pip install -r requirements.txt
```

TensorFlow is only needed for MLP and GAIN variants. XGBoost is only needed for the XGBoost variants.

## Input data format

The runner resolves relative `dataset.path` values from the repository root. Place each prepared dataset in `data/` and set its config path accordingly, for example `data/lending_club_preprocessed.npy`. A `.npy` file should contain a pickled dictionary; an `.npz` file should contain named arrays. The data must provide:

- `features`: a two-dimensional array of applicant features;
- `amount`: loan principal values;
- `rate`: interest rates;
- `status`: Boolean outcomes, where `True` means paid and `False` means defaulted.

The runner applies the same amount normalization as the original experiment runners by dividing amounts by their maximum. Keep dataset feature columns and ordering consistent with the corresponding experiments.

**Drift data ordering:** the simulation modules sample from the first half of the dataset during periods 1–200 and from the second half starting at period 201. For a drift experiment, store the pre-change distribution in the first half and the post-change distribution in the second half. This split is also used for datasets without an intended change; randomly ordered records avoid a systematic distribution shift.

**Group data:** the existing modules infer group size from the first feature when group lending is enabled. Supply the prepared group-lending dataset with the feature convention expected by the original implementation.

## Run an experiment

From this directory, run:

```bash
python run_experiment.py --config configs/missingness.json
```

You can override paths without editing the config:

```bash
python run_experiment.py --config configs/missingness.json \
  --data /path/to/prepared_dataset.npy \
  --output-dir /path/to/results
```

The runner refuses to overwrite an existing result unless `--overwrite` is supplied. Set a different `run_id` in the config to keep multiple runs side by side.

## Choosing a method

For ML methods, set `model` to `svm`, `mlp`, `adaboost`, `random_forest`, or `xgboost`. Set `policy` to one of:

- `labeling_classification`
- `probabilistic_classification`
- `greedy_regression`
- `adaptive_regression`
- `gain_imputed_greedy_regression`

MFSGA is a separate algorithm, rather than one of the ML model families. To run it, set `policy` to `mf_sga` and omit `model`. Set `policy_options.mf_sga_use_case` to `labeling_classification` or `probabilistic_classification` to select the use case. The selected use case is included in the result filename and metadata.

The runner passes the same inputs to the corresponding modules. In this implementation, the configurable fairness treatment is passed to the ML regression policies; it is not applied to the classification policies or MFSGA.

## Experiment settings and results

`scenario.missing_rates`, `scenario.inclusion_factors`, `scenario.fairness_factors`, and `scenario.group_lending_values` are swept as a Cartesian product. Use one value in each list for a single run. The default trial count is 100, matching the thesis experiments; `simulation.trials` can override it for a short run.

Each result name records the dataset, model, policy, missing rate, inclusion factor, fairness settings, group setting, trial count, periods, applicants per period, training limit, and seed. The adjacent JSON file records the complete config and resolved input path. The NPZ archive contains rewards, acceptance rates, default rates, model parameters, and decision histories. Because the legacy algorithm modules return Python objects in the parameter dictionaries, load result archives with `allow_pickle=True`.

## Scope

The prepared datasets are provided separately and should be placed in the repository's `data/` folder. The hyperparameter-tuning workflow is intentionally not included; the tuned model settings are already present in the algorithm modules. Document any distribution-specific ordering required for drift experiments.
