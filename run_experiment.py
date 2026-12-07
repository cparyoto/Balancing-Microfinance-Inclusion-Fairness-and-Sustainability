#!/usr/bin/env python3
"""Run one or more configured microfinance simulation experiments."""

from __future__ import annotations

import argparse
import copy
import importlib
import itertools
import json
import re
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parent

MODELS = {
    "svm": "SVM",
    "mlp": "MLP",
    "adaboost": "AdaBoost",
    "random_forest": "RF",
    "xgboost": "XGBoost",
}
POLICIES = {
    "labeling_classification": "classification",
    "probabilistic_classification": "classification_prob",
    "greedy_regression": "regression",
    "adaptive_regression": "regression_adapt",
    "gain_imputed_greedy_regression": "regression_GAIN",
}


def slug(value: Any) -> str:
    """Return a compact, filename-safe value."""
    if isinstance(value, float):
        rendered = f"{value:.3f}".rstrip("0").rstrip(".")
    else:
        rendered = str(value)
    rendered = rendered.replace("-", "m").replace(".", "p")
    return re.sub(r"[^A-Za-z0-9]+", "-", rendered).strip("-").lower() or "none"


def parse_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        config = json.load(handle)
    for key in ("dataset", "simulation", "scenario"):
        if key not in config:
            raise ValueError(f"Config is missing required section: {key}")
    return config


def select_module(model: str, policy: str):
    if policy == "mf_sga":
        module_name = "MFI_simulation_SGA_withInit"
    else:
        if model not in MODELS:
            raise ValueError(f"Unknown model {model!r}; choose one of {sorted(MODELS)}")
        if policy not in POLICIES:
            raise ValueError(f"Unknown policy {policy!r}; choose one of {sorted(POLICIES)} or 'mf_sga'")
        module_name = f"MFI_simulation_{MODELS[model]}_{POLICIES[policy]}"
    return importlib.import_module(f"microfinance.algorithms.{module_name}")


def result_stem(config: dict[str, Any], missing: float, inclusion: float,
                fairness_factor: float, group_lending: bool, seed: int | None) -> str:
    dataset = slug(config["dataset"].get("name", Path(config["dataset"]["path"]).stem))
    sim = config["simulation"]
    scenario = config["scenario"]
    model = slug(config.get("model", "mf_sga"))
    policy = slug(config["policy"])
    fair = scenario.get("fairness", {})
    if config["policy"] in (
        "greedy_regression", "adaptive_regression", "gain_imputed_greedy_regression"
    ):
        fair_tag = f"f{slug(fair.get('type', 1))}-w{slug(fairness_factor)}-target{slug(fair.get('target_ratio', 0.4))}"
    else:
        fair_tag = "fair-na"
    parts = [
        dataset, model, policy,
        f"miss{slug(missing)}", f"incl{slug(inclusion)}", fair_tag,
        f"group{int(group_lending)}",
        f"n{int(sim.get('trials', 100))}",
        f"t{int(sim.get('periods', 500))}",
        f"app{slug(sim.get('applicants_per_period', [10, 10]))}",
        f"train{slug(sim.get('training_limit', 100))}",
        f"seed{slug(seed) if seed is not None else 'trial-index'}",
        f"randomize{int(bool(sim.get('randomize', False)))}",
    ]
    policy_options = config.get("policy_options", {})
    if config["policy"] == "mf_sga":
        parts.append(f"usecase-{slug(policy_options.get('mf_sga_use_case', 'labeling_classification'))}")
    run_id = config.get("run_id")
    if run_id:
        parts.append(slug(run_id))
    return "__".join(parts)


def run_one(config: dict[str, Any], dataset_path: Path, missing: float,
            inclusion: float, fairness_factor: float, group_lending: bool,
            output_dir: Path, overwrite: bool = False) -> Path:
    model = config.get("model", "mf_sga")
    policy = config["policy"]
    module = select_module(model, policy)

    loaded = np.load(dataset_path, allow_pickle=True)
    if isinstance(loaded, np.lib.npyio.NpzFile):
        try:
            if len(loaded.files) == 1 and loaded.files[0] == "arr_0":
                loan_data = loaded["arr_0"].item()
            else:
                loan_data = {key: loaded[key] for key in loaded.files}
        finally:
            loaded.close()
    else:
        loan_data = loaded.item() if loaded.shape == () else loaded
    if not isinstance(loan_data, dict):
        raise ValueError("Dataset must contain a pickled dictionary or named arrays")
    required = {"features", "amount", "rate", "status"}
    absent = required.difference(loan_data)
    if absent:
        raise ValueError(f"Dataset is missing required keys: {sorted(absent)}")

    loan_data = copy.deepcopy(loan_data)
    loan_data["amount"] = np.asarray(loan_data["amount"], dtype=float)
    amount_max = np.nanmax(loan_data["amount"])
    if amount_max <= 0:
        raise ValueError("Dataset amount values must have a positive maximum")
    # Match the normalization performed by the existing experiment runners.
    loan_data["amount"] = loan_data["amount"] / amount_max

    sim = config.get("simulation", {})
    scenario = config.get("scenario", {})
    fairness_config = scenario.get("fairness", {})
    seed = sim.get("seed")
    trials = int(sim.get("trials", 100))
    periods = int(sim.get("periods", 500))
    nlim = sim.get("applicants_per_period", [10, 10])
    case_option = {
        "Nlim": tuple(nlim),
        "r_empty": float(missing),
        "e": float(inclusion),
        "ninfo": int(np.asarray(loan_data["features"]).shape[1] + 2),
        "t": periods,
    }
    fairness = {
        "type": int(fairness_config.get("type", 1)),
        "feature_id": int(fairness_config.get("feature_id", 10)),
        "attributes": np.asarray(fairness_config.get("attributes", [31 / 49, 7 / 49])),
        "factor": float(fairness_factor),
        "target_ratio": float(fairness_config.get("target_ratio", 0.4)),
    }
    train_limit = sim.get("training_limit", 100)
    train_limit = np.inf if train_limit is None else int(train_limit)
    randomize = bool(sim.get("randomize", False))

    rewards, acceptances, defaults, parameters, decisions = [], [], [], [], []
    for trial in range(trials):
        trial_seed = trial if seed is None else int(seed) + trial
        if policy in ("labeling_classification", "probabilistic_classification", "mf_sga"):
            arguments = (
                case_option, train_limit, loan_data, randomize,
                bool(group_lending), trial_seed,
            )
            if policy == "mf_sga":
                action_rule = config.get("policy_options", {}).get(
                    "mf_sga_use_case", "labeling_classification"
                )
                output = module.simulation(*arguments, action_rule=action_rule)
            else:
                output = module.simulation(*arguments)
        else:
            output = module.simulation(
                case_option, fairness, train_limit, loan_data, randomize,
                bool(group_lending), trial_seed,
            )
        reward, acceptance, default, parameter, decision = output
        rewards.append(reward)
        acceptances.append(acceptance)
        defaults.append(default)
        parameters.append(parameter)
        decisions.append(decision)
        print(f"{policy} trial {trial + 1}/{trials} (missing={missing}, inclusion={inclusion})")

    stem = result_stem(config, missing, inclusion, fairness_factor,
                       group_lending, seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    archive_path = output_dir / f"{stem}.npz"
    metadata_path = output_dir / f"{stem}.json"
    if not overwrite and (archive_path.exists() or metadata_path.exists()):
        raise FileExistsError(f"Output already exists: {archive_path}; use --overwrite or set run_id")
    np.savez_compressed(
        archive_path,
        rewards=np.asarray(rewards, dtype=object),
        acceptance=np.asarray(acceptances, dtype=object),
        defaults=np.asarray(defaults, dtype=object),
        parameters=np.asarray(parameters, dtype=object),
        decisions=np.asarray(decisions, dtype=object),
    )
    metadata = copy.deepcopy(config)
    metadata["resolved_run"] = {
        "dataset_path": str(dataset_path.resolve()),
        "model": model,
        "policy": policy,
        "missing_rate": float(missing),
        "inclusion_factor": float(inclusion),
        "fairness_factor": float(fairness_factor),
        "group_lending": bool(group_lending),
        "trial_seeds": [i if seed is None else int(seed) + i for i in range(trials)],
        "randomize": randomize,
        "fairness_applied_by_policy": policy in (
            "greedy_regression", "adaptive_regression", "gain_imputed_greedy_regression"
        ),
        "result_file": archive_path.name,
    }
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(f"Saved {archive_path}")
    return archive_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="Path to a JSON experiment configuration")
    parser.add_argument("--data", type=Path, help="Override dataset path from the config")
    parser.add_argument("--output-dir", type=Path, help="Override output directory")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing result with the same name")
    args = parser.parse_args()

    config_path = args.config if args.config.is_absolute() else ROOT / args.config
    config = parse_config(config_path)
    configured_data = Path(config["dataset"]["path"])
    dataset_path = args.data or (configured_data if configured_data.is_absolute() else ROOT / configured_data)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}. See README.md for the expected format.")
    output_dir = args.output_dir or (ROOT / config.get("output_dir", "simulation_results"))
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir

    scenario = config.get("scenario", {})
    fairness = scenario.get("fairness", {})
    missing_values = scenario.get("missing_rates", [0.0])
    inclusion_values = scenario.get("inclusion_factors", [0.0])
    fairness_is_supported = config["policy"] in (
        "greedy_regression", "adaptive_regression", "gain_imputed_greedy_regression"
    )
    fairness_values = (
        scenario.get("fairness_factors", [fairness.get("factor", 0.2)])
        if fairness_is_supported else [0.0]
    )
    group_values = scenario.get("group_lending_values", [scenario.get("group_lending", False)])
    for missing, inclusion, fair_factor, group in itertools.product(
        missing_values, inclusion_values, fairness_values, group_values
    ):
        run_one(config, dataset_path, float(missing), float(inclusion),
                float(fair_factor), bool(group), output_dir, args.overwrite)


if __name__ == "__main__":
    main()
