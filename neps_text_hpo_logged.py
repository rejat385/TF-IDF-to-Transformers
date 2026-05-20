from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np
import neps
import time
import pandas as pd
import pytz
import torch

from datetime import datetime
from automl.core import TextAutoML
from automl.datasets import (
    AGNewsDataset,
    AmazonReviewsDataset,
    DBpediaDataset,
    IMDBDataset,
    BaseTextDataset
)
import hashlib
import json

logger = logging.getLogger(__name__)
berlin_time = datetime.now(pytz.timezone("Europe/Berlin"))


def get_config_hash(config: dict) -> str:
    """
    Creates a short hash identifier for a NEPS trial config to avoid recomputation and allow checkpointing.
    """
    # Convert config to sorted JSON to ensure consistency
    config_str = json.dumps(config, sort_keys=True)
    return hashlib.md5(config_str.encode()).hexdigest()[:8]


def run_pipeline(**config):
    """
    Objective function for NEPS HPO run. Trains models on all four datasets and
    returns average validation error as objective to minimize.

    Args:
        **config: Hyperparameters sampled by NEPS.

    Returns:
        dict: Includes 'objective_to_minimize', 'cost', and 'info_dict'.
    """

    start_time = time.time()
    seed = 42
    approach = config["approach"]
    fidelity_epochs = config.pop("epochs")
    val_size = 0.2
    data_path = Path("data")

    logger.info(f"[{berlin_time.strftime('%Y-%m-%d %H:%M:%S')}] Starting trial")
    logger.info(f"→ Approach: {approach}, Epochs: {fidelity_epochs}")
    logger.info(f"→ Full config: {config}")

    regressor_obj = TextAutoML(
        approach=approach,
        epochs=fidelity_epochs,
        batch_size=config.get("batch_size"),
        lr=config.get("lr"),
        weight_decay=config.get("weight_decay"),
        optimizer_name=config["optimizer_name"],

        # FFNN-specific
        ffnn_hidden=config.get("ffnn_hidden") if approach in ["tfidf", "word2vec"] else None,
        ffnn_dropout=config.get("ffnn_dropout") if approach in ["tfidf", "word2vec"] else None,

        # Common
        token_length=config.get("token_length") if approach in ["transformer", "lstm"] else None,
        warmup_steps=config.get("warmup_steps") if approach in ["word2vec", "lstm"] else None,

        # LSTM-specific
        lstm_emb_dim=config.get("lstm_emb_dim") if approach == "lstm" else None,
        lstm_hidden_dim=config.get("lstm_hidden_dim") if approach == "lstm" else None,
        lstm_num_layers=config.get("lstm_num_layers") if approach == "lstm" else None,
        lstm_dropout=config.get("lstm_dropout") if approach == "lstm" else None,
        lstm_bidirectional=config.get("lstm_bidirectional") if approach == "lstm" else None,

        # Transformer-specific
        fraction_layers_to_finetune=config.get("fraction_layers_to_finetune") if approach == "transformer" else None,

        # Word2Vec-specific
        vector_size=config.get("vector_size") if approach == "word2vec" else None,
    )

    val_err_sum = 0
    total_train_rows = 0

    for dataset in ["amazon", "imdb", "dbpedia", "ag_news"]:
        logger.info(f"→ Running on dataset: {dataset}")

        data_fraction = 0.4
        match dataset:
            case "amazon": dataset_class = AmazonReviewsDataset
            case "imdb": dataset_class = IMDBDataset
            case "dbpedia":
                dataset_class = DBpediaDataset
                data_fraction = 0.08
            case "ag_news": dataset_class = AGNewsDataset
            case _: raise ValueError(f"Invalid dataset: {dataset}")

        use_lemmatization = (approach == "word2vec")
        data_info = dataset_class(data_path).create_dataloaders(
            val_size=val_size, random_state=seed, dataset_name=dataset, use_lemmatization=use_lemmatization
        )
        train_df = BaseTextDataset.balance_dataset(data_info["train_df"], dataset)
        train_df = train_df.iloc[np.random.choice(
            len(train_df),
            size=int(data_fraction * len(train_df)),
            replace=False)]
        val_df = data_info.get("val_df")

        # Dynamically set MAX_VAL_ROWS to 20% of the current training data size
        MAX_VAL_ROWS = int(0.2 * len(train_df))
        if len(val_df) > MAX_VAL_ROWS:
            val_df = val_df.sample(n=MAX_VAL_ROWS, random_state=seed)

        num_classes = int(data_info["num_classes"])
        logger.info(f"Train size: {len(train_df)}, "
                    f"Validation size: {len(val_df)}, "
                    f"Test size: {len(data_info['test_df'])}")
        logger.info(f"Number of classes: {num_classes}")

        config_hash = get_config_hash(config)

        checkpoint_dir = Path(f"/content/drive/MyDrive/AutoML/checkpoints/{dataset}/{approach}")
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        trial_dir = checkpoint_dir / f"trial_{config_hash}"

        val_err = regressor_obj.fit(
            train_df,
            val_df,
            num_classes=num_classes,
            load_path=trial_dir if trial_dir.exists() else None,
            save_path=trial_dir,
        )

        logger.info(f"Validation error on {dataset}: {val_err:.4f}")
        val_err_sum += val_err * len(train_df)
        total_train_rows += len(train_df)

    mean_val_err = val_err_sum / total_train_rows
    total_time = time.time() - start_time
    logger.info(f"Finished trial — mean validation error: {mean_val_err:.4f}")

    if np.isnan(mean_val_err):
        raise ValueError("Validation error is NaN")

    return {
        "objective_to_minimize": mean_val_err,
        "cost": total_time,
        "info_dict": {
            "pid": os.getpid(),
        }
    }


if __name__ == "__main__":
    output_path = (
        Path.cwd().absolute() /
        "results"
    )
    output_path = Path(output_path).absolute()
    output_path.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, filename=output_path / "neps_objective_dev.log")
    print("training start!!")

    run_path = "/content/drive/MyDrive/AutoML/hpo_tuning_code_v1/neps_runs"

    pipeline_space = {
        # Core choices
        "approach": neps.Categorical(choices=["tfidf", "word2vec", "lstm", "transformer"]),
        "epochs": neps.Integer(lower=3, upper=25, is_fidelity=True),
        "batch_size": neps.Categorical(choices=[32, 64]),
        "lr": neps.Float(lower=1e-4, upper=1e-1, log=True),
        "weight_decay": neps.Float(lower=1e-3, upper=1e-1, log=True),
        "optimizer_name": neps.Categorical(choices=["adamw", "sgd"]),

        # Shared for all
        "token_length": neps.Categorical(choices=[128, 256, 512]),

        # word2vec
        "vector_size": neps.Categorical(choices=[50, 100]),

        # FFNN-specific
        "ffnn_hidden": neps.Categorical(choices=[8, 16, 64, 128, 256, 512]),
        "ffnn_dropout": neps.Float(lower=0.1, upper=0.5),

        # LSTM-specific
        "lstm_emb_dim": neps.Categorical(choices=[128, 256, 512, 1024]),
        "lstm_hidden_dim": neps.Categorical(choices=[128, 256, 512, 1024]),
        "lstm_num_layers": neps.Integer(lower=1, upper=3),
        "lstm_bidirectional": neps.Categorical(choices=[True, False]),
        "lstm_dropout": neps.Float(lower=0.0, upper=0.5),

        # Transformer-specific
        "warmup_steps": neps.Integer(lower=3, upper=15),
        "fraction_layers_to_finetune": neps.Float(lower=0.5, upper=1.0)
    }

    neps.run(
        evaluate_pipeline=run_pipeline,                     # Objective function
        pipeline_space=pipeline_space,
        root_directory=run_path,
        max_evaluations_total=40,                           # Total number of trials
        overwrite_working_directory=False,                  # Don't erase old results
        continue_until_max_evaluation_completed=True,       # Continue from where it left off
        post_run_summary=True,                              # Save summary CSV
        ignore_errors=True,                                 # Skip broken trials
        optimizer="hyperband"                               # Chosen HPO strategy
    )

    try:
        neps_path = Path("neps_hpo_runs")
        # load the results from the task
        df = pd.read_csv(f"{neps_path}/summary/full.csv", index_col=0)
        # sort by time sample finished evaluation, this order is accurate even for parallel evaluations
        best = df.sort_values("objective_to_minimize").iloc[0]
        # log best config after run
        logger.info("\nBest hyperparameter configuration:")
        for k, v in best.drop(["cost", "objective_to_minimize"]).items():
            logger.info(f"    {k}: {v}")

        logger.info(f"\n🏆 Best Score: {1 - best['objective_to_minimize']:.4f}")
        logger.info(f"️ Trial Cost: {best['cost']:.2f} seconds")

        best.drop(["cost", "objective_to_minimize"]).to_json("best_config.json", indent=2)
        logger.info("📄 Saved best config to best_config.json")

    except Exception as e:
        logger.warning(f"Could not load best result: {e}")

    logger.info(f"[{berlin_time.strftime('%Y-%m-%d %H:%M:%S')}] Ending trial")

    # Show best config after run
    try:
        results_path = sorted(Path("neps_runs").glob("*/full.csv"))[-1]
        df = pd.read_csv(results_path)
        best = df.sort_values("objective_to_minimize").iloc[0]
        print("\nBest hyperparameter configuration:")
        print(best.drop(["cost", "objective_to_minimize"]))
        print(f"\nScore: {1 - best['objective_to_minimize']:.4f} | Cost: {best['cost']:.2f}s")
    except Exception as e:
        print("Could not load best result:", e)
