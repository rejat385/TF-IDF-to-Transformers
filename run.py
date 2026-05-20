"""
For a test run:
1) Download datasets (see, README) at chosen path
2) Run the script:
```
python run.py \
    --data-path <path-to-downloaded-data> \
    --dataset amazon \
    --epochs 1

Entry point script for training and evaluating an AutoML text classification system.
Supports different feature extraction approaches: TF-IDF, LSTM, Word2Vec, Transformer.
"""

from __future__ import annotations

import argparse
import logging
import numpy as np
from pathlib import Path
from sklearn.metrics import accuracy_score, classification_report
import yaml

from automl.core import TextAutoML
from automl.datasets import (
    AGNewsDataset,
    AmazonReviewsDataset,
    DBpediaDataset,
    IMDBDataset,
    YelpDataset
)

logger = logging.getLogger(__name__)

FINAL_TEST_DATASET = "yelp"


def main_loop(
        dataset: str,
        output_path: Path,
        data_path: Path,
        seed: int,
        approach: str,
        val_size: float = 0.2,
        vocab_size: int = 10000,
        token_length: int = 128,
        warmup_steps: int = 10,
        epochs: int = 5,
        batch_size: int = 32,
        lr: float = 0.0001,
        optimizer_name: str = "adamw",
        weight_decay: float = 0.01,
        ffnn_hidden: int = 128,
        ffnn_dropout: float = 0.3,
        lstm_emb_dim: int = 128,
        lstm_hidden_dim: int = 128,
        lstm_num_layers: int = 1,
        lstm_dropout: float = 0.0,
        lstm_bidirectional: bool = False,
        fraction_layers_to_finetune: float = 1.0,
        vector_size: int = 50,
        data_fraction: int = 1.0,
        ) -> None:
    """
    Main training and inference loop for the AutoML system.

    This function loads a specified text dataset, initializes the AutoML pipeline
    using the selected approach (e.g., TF-IDF, LSTM, Word2Vec, Transformer), trains
    the model, and generates predictions on the test set. Predictions are saved in
    `.npy` format, and performance metrics (validation error, test accuracy if labels are available)
    are logged and saved.

    Args:
        dataset (str): Name of the dataset to use. One of ['ag_news', 'imdb', 'amazon', 'dbpedia', 'yelp'].
        output_path (Path): Directory to save results, including test predictions and metrics.
        data_path (Path): Path to the dataset root directory (should contain subfolders per dataset).
        seed (int): Random seed for reproducibility (affects data splits, subsampling).
        approach (str): AutoML strategy to use. One of ['tfidf', 'word2vec', 'lstm', 'transformer'].
        val_size (float): Fraction of training data to use for validation (default: 0.2).
        vocab_size (int): Vocabulary size for tokenizers/vectorizers (TF-IDF, LSTM, Transformer).
        token_length (int): Max token length for LSTM and Transformer models.
        warmup_steps (int): Number of warmup steps for learning rate scheduler.
        epochs (int): Total number of training epochs.
        batch_size (int): Number of samples per batch.
        lr (float): Learning rate for the optimizer.
        optimizer_name (str): Name of optimizer to use ('adamw' or 'sgd').
        weight_decay (float): Weight decay (L2 regularization) for optimizer.
        ffnn_hidden (int): Number of hidden units in FFNN (used with TF-IDF and Word2Vec).
        ffnn_dropout (float): Dropout rate for FFNN layers.
        lstm_emb_dim (int): Embedding dimension for LSTM.
        lstm_hidden_dim (int): Hidden size of LSTM layers.
        lstm_num_layers (int): Number of stacked LSTM layers.
        lstm_dropout (float): Dropout rate between LSTM layers.
        lstm_bidirectional (bool): Whether to use bidirectional LSTM.
        fraction_layers_to_finetune (float): Portion of transformer layers to fine-tune (0.0–1.0).
        vector_size (int): Embedding vector size for Word2Vec models.
        data_fraction (float): Fraction of training data to use (subsampling for fast experiments).

    Returns:
        None. Results are saved to disk, including:
            - `test_preds.npy`: Predictions for test set
            - `score.yaml`: Validation/test metrics
            - `predictions.npy`: GitHub Classroom output (if dataset == 'yelp')
    """

    match dataset:
        case "ag_news":
            dataset_class = AGNewsDataset
        case "imdb":
            dataset_class = IMDBDataset
        case "amazon":
            dataset_class = AmazonReviewsDataset
        case "dbpedia":
            dataset_class = DBpediaDataset
        case "yelp":
            dataset_class = YelpDataset
        case _:
            raise ValueError(f"Invalid dataset: {dataset}")

    logger.info("Fitting Text AutoML")

    # You do not need to follow this setup or API it's merely here to provide
    # an example of how your AutoML system could be used.
    # As a general rule of thumb, you should **never** pass in any
    # test data to your AutoML solution other than to generate predictions.

    # Get the dataset and create dataloaders
    data_path = Path(data_path) if isinstance(data_path, str) else data_path
    use_lemmatization = (approach == "word2vec")
    data_info = dataset_class(data_path).create_dataloaders(
        val_size=val_size, random_state=seed, dataset_name=dataset, use_lemmatization=use_lemmatization
    )
    train_df = data_info['train_df']

    _subsample = np.random.choice(
        list(range(len(train_df))),
        size=int(data_fraction * len(train_df)),
        replace=False,
    )
    train_df = train_df.iloc[_subsample]

    val_df = data_info.get('val_df', None)
    test_df = data_info['test_df']
    num_classes = data_info['num_classes']
    logger.info(
        f"Train size: {len(train_df)}, Validation size: {len(val_df)}, Test size: {len(test_df)}"
    )
    logger.info(f"Number of classes: {num_classes}")

    # Initialize the TextAutoML instance with the best parameters
    automl = TextAutoML(
        approach=approach,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        optimizer_name=optimizer_name,

        # FFNN-specific
        ffnn_hidden=ffnn_hidden if approach in ["tfidf", "word2vec"] else None,
        ffnn_dropout=ffnn_dropout if approach in ["tfidf", "word2vec"] else None,

        # Common
        token_length=token_length if approach in ["transformer", "lstm"] else None,
        warmup_steps=warmup_steps if approach in ["word2vec", "lstm"] else None,

        # LSTM-specific
        lstm_emb_dim=lstm_emb_dim if approach == "lstm" else None,
        lstm_hidden_dim=lstm_hidden_dim if approach == "lstm" else None,
        lstm_num_layers=lstm_num_layers if approach == "lstm" else None,
        lstm_dropout=lstm_dropout if approach == "lstm" else None,
        lstm_bidirectional=lstm_bidirectional if approach == "lstm" else None,

        # Transformer-specific
        fraction_layers_to_finetune=fraction_layers_to_finetune if approach == "transformer" else None,

        # Word2Vec-specific
        vector_size=vector_size if approach == "word2vec" else None
    )

    checkpoint_dir = Path(f"checkpoints/{dataset}/{approach}")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Fit the AutoML model on the training and validation datasets
    val_err = automl.fit(
        train_df,
        val_df,
        num_classes=num_classes,
        load_path=checkpoint_dir,
        save_path=checkpoint_dir,
    )
    logger.info("Training complete")

    # Predict on the test set
    test_preds, test_labels = automl.predict(test_df)

    # Write the predictions of X_test to disk
    logger.info("Writing predictions to disk")
    with (output_path / "score.yaml").open("w") as f:
        yaml.safe_dump({"val_err": float(val_err)}, f)
    logger.info(f"Saved validataion score at {output_path / 'score.yaml'}")
    with (output_path / "test_preds.npy").open("wb") as f:
        np.save(f, test_preds)
    logger.info(f"Saved test prediction at {output_path / 'test_preds.npy'}")

    # In case of running on the final exam data, also add the predictions.npy
    # to the correct location for auto evaluation.
    if dataset == FINAL_TEST_DATASET:
        test_output_path = output_path / "predictions.npy"
        test_output_path.parent.mkdir(parents=True, exist_ok=True)
        with test_output_path.open("wb") as f:
            np.save(f, test_preds)

    # Check if test_labels has missing data
    if not np.isnan(test_labels).any():
        acc = accuracy_score(test_labels, test_preds)
        logger.info(f"Accuracy on test set: {acc}")
        with (output_path / "score.yaml").open("a+") as f:
            yaml.safe_dump({"test_err": float(1-acc)}, f)

        # Log detailed classification report for better insight
        logger.info("Classification Report:")
        logger.info(f"\n{classification_report(test_labels, test_preds)}")
    else:
        # This is the setting for the exam dataset, you will not have access to the labels
        logger.info(f"No test labels available for dataset '{dataset}'")

    return val_err


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="The name of the dataset to run on.",
        choices=["ag_news", "imdb", "amazon", "dbpedia", "yelp"]
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
        help=(
            "The path to save the predictions to."
            " By default this will just save to the cwd as `./results`."
        )
    )

    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help=(
            "The path to laod the data from."
            " By default this will look up cwd for `./.data/`."
        )
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help=(
            "Random seed for reproducibility if you are using any randomness,"
            " i.e. torch, numpy, pandas, sklearn, etc."
        )
    )
    parser.add_argument(
        "--approach",
        type=str,
        default="tfidf",
        choices=["tfidf", "lstm", "transformer", "word2vec"],
        help=(
            "The approach to use for the AutoML system. "
            "Options are 'tfidf', 'lstm', 'word2vec' or 'transformer'."
        )
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=1000,
        help="The size of the vocabulary to use for the text dataset."
    )
    parser.add_argument(
        "--token-length",
        type=int,
        default=128,
        help="The maximum length of tokens to use for the text dataset."
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=5,
        help="The number of epochs to train the model for."
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="The batch size to use for training and evaluation."
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.01,
        help="The learning rate to use for the optimizer."
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.01,
        help="The weight decay to use for the optimizer."
    )

    parser.add_argument(
        "--lstm-emb-dim",
        type=int,
        default=64,
        help="The embedding dimension to use for the LSTM model."
    )

    parser.add_argument(
        "--lstm-hidden-dim",
        type=int,
        default=64,
        help="The hidden size to use for the LSTM model."
    )

    parser.add_argument(
        "--ffnn-hidden",
        type=int,
        default=64,
        help="The hidden size to use for the model."
    )

    parser.add_argument(
        "--data-fraction",
        type=float,
        default=1,
        help="Subsampling of training set, in fraction (0, 1]."
    )

    parser.add_argument(
        "--optimizer-name",
        type=str,
        default="adamw",
        help="The name of the optimizer to use (e.g. 'sgd', 'adamw')."
    )

    parser.add_argument(
        "--ffnn-dropout",
        type=float,
        default=0.3,
        help="Dropout to use for FFNN head (used in tfidf/word2vec approaches)."
    )

    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=10,
        help="Warmup steps for LR scheduler (used in word2vec/lstm)."
    )

    parser.add_argument(
        "--lstm-num-layers",
        type=int,
        default=1,
        help="Number of LSTM layers (used in lstm approach)."
    )

    parser.add_argument(
        "--lstm-dropout",
        type=float,
        default=0.0,
        help="Dropout for LSTM layers (used in lstm approach)."
    )

    parser.add_argument(
        "--lstm-bidirectional",
        type=bool,
        default=False,
        help="Use bidirectional LSTM (used in lstm approach)."
    )

    parser.add_argument(
        "--vector-size",
        type=int,
        default=50,
        help="Embedding vector size for Word2Vec (used in word2vec approach)."
    )

    parser.add_argument(
        "--fraction-layers-to-finetune",
        type=float,
        default=1,
        help="Embedding vector size for Word2Vec (used in word2vec approach)."
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to a config YAML file (overrides CLI args if provided)."
    )

    args = parser.parse_args()

    # Load config.yaml if provided
    if args.config is not None:
        with open(args.config, "r") as f:
            config_dict = yaml.safe_load(f)
        for key, value in config_dict.items():
            if key == "epochs":
                continue  # skip overriding epochs from config file
            if hasattr(args, key):
                setattr(args, key, value)

    logger.info(f"Running text dataset {args.dataset}\n{args}")

    if args.output_path is None:
        args.output_path = (
            Path.cwd().absolute() /
            "results" /
            f"dataset={args.dataset}" /
            f"seed={args.seed}"
        )
    if args.data_path is None:
        args.data_path = Path.cwd().absolute() / ".data"

    args.output_path = Path(args.output_path).absolute()
    args.output_path.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(level=logging.INFO, filename=args.output_path / "run.log")

    main_loop(
        dataset=args.dataset,
        output_path=Path(args.output_path).absolute(),
        data_path=Path(args.data_path).absolute(),
        seed=args.seed,
        approach=args.approach,
        vocab_size=args.vocab_size,
        token_length=args.token_length,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        optimizer_name=args.optimizer_name,
        weight_decay=args.weight_decay,
        ffnn_hidden=args.ffnn_hidden,
        ffnn_dropout=args.ffnn_dropout if args.approach in ["tfidf", "word2vec"] else None,
        warmup_steps=args.warmup_steps if args.approach in ["word2vec", "lstm"] else None,
        lstm_emb_dim=args.lstm_emb_dim,
        lstm_hidden_dim=args.lstm_hidden_dim,
        lstm_num_layers=args.lstm_num_layers if args.approach == "lstm" else None,
        lstm_dropout=args.lstm_dropout if args.approach == "lstm" else None,
        lstm_bidirectional=args.lstm_bidirectional if args.approach == "lstm" else None,
        vector_size=args.vector_size if args.approach == "word2vec" else None,
        fraction_layers_to_finetune=args.fraction_layers_to_finetune if args.approach == "transformer" else None,
        data_fraction=args.data_fraction,
    )

# end of file
