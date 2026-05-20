"""
Unified interface to train and evaluate different text classification approaches.
Supports TF-IDF + FFNN, Word2Vec + FFNN, LSTM, and Transformer pipelines.
Handles class balancing, early stopping, and model checkpointing.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
from sklearn.utils.class_weight import compute_class_weight
from automl.models import SimpleFFNN, LSTMClassifier
from automl.utils import SimpleTextDataset
from pathlib import Path
import logging
from typing import Tuple
from collections import Counter
from transformers import get_scheduler


try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

logger = logging.getLogger(__name__)


class TextAutoML:
    def __init__(
            self,
            seed=42,
            approach='auto',
            vocab_size=10000,
            token_length=128,
            epochs=5,
            batch_size=64,
            lr=1e-4,
            weight_decay=0.0,
            ffnn_hidden=128,
            ffnn_dropout=0.3,
            lstm_emb_dim=128,
            lstm_hidden_dim=128,
            lstm_num_layers=1,
            lstm_dropout=0.0,
            lstm_bidirectional=False,
            vector_size=50,
            fraction_layers_to_finetune: float = 1.0,
            warmup_steps=10,
            optimizer_name='adamw'
    ):
        self.seed = seed
        np.random.seed(seed)
        torch.manual_seed(seed)

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.approach = approach
        self.vocab_size = vocab_size
        self.token_length = token_length
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay

        self.ffnn_hidden = ffnn_hidden
        self.ffnn_dropout = ffnn_dropout
        self.lstm_emb_dim = lstm_emb_dim
        self.lstm_hidden_dim = lstm_hidden_dim
        self.lstm_num_layers = lstm_num_layers
        self.lstm_dropout = lstm_dropout
        self.lstm_bidirectional = lstm_bidirectional
        self.vector_size = vector_size
        self.fraction_layers_to_finetune = fraction_layers_to_finetune

        self.warmup_steps = warmup_steps
        self.optimizer_name = optimizer_name

        self.model = None
        self.tokenizer = None
        self.vectorizer = None
        self.num_classes = None
        self.train_texts = []
        self.train_labels = []
        self.val_texts = []
        self.val_labels = []
        self.w2v_emb_layer = None
        self.w2v_word2idx = None
        self.warmup_steps = warmup_steps if warmup_steps is not None else 0

    def fit(
            self,
            train_df: pd.DataFrame,
            val_df: pd.DataFrame,
            num_classes: int,
            approach=None,
            vocab_size=None,
            token_length=None,
            epochs=None,
            batch_size=None,
            lr=None,
            weight_decay=None,
            ffnn_hidden=None,
            ffnn_dropout=None,
            lstm_emb_dim=None,
            lstm_hidden_dim=None,
            lstm_num_layers=None,
            lstm_dropout=None,
            lstm_bidirectional=None,
            vector_size=None,
            fraction_layers_to_finetune=None,
            warmup_steps=None,
            optimizer_name=None,
            load_path: Path = None,
            save_path: Path = None,
    ):
        """
        Fits a model to the given dataset.

        Parameters:
            - train_df (pd.DataFrame): Training data containing 'text' and 'label' columns.
            - val_df (pd.DataFrame): Validation data with the same format as train_df.
            - num_classes (int): Number of output classes for classification.
            - approach (str, optional): Model type to use. One of ['tfidf', 'word2vec', 'lstm', 'transformer'].
            - vocab_size (int, optional): Vocabulary size for tokenizers (TF-IDF, LSTM, Transformer).
            - token_length (int, optional): Max token length (for LSTM/Transformer).
            - epochs (int, optional): Number of training epochs.
            - batch_size (int, optional): Mini-batch size.
            - lr (float, optional): Learning rate for the optimizer.
            - weight_decay (float, optional): Weight decay (L2 regularization).
            - ffnn_hidden (int, optional): Hidden dimension for FFNN (TF-IDF/Word2Vec).
            - ffnn_dropout (float, optional): Dropout for FFNN layers.
            - lstm_emb_dim (int, optional): Embedding size for LSTM input layer.
            - lstm_hidden_dim (int, optional): Hidden dimension of the LSTM.
            - lstm_num_layers (int, optional): Number of LSTM layers.
            - lstm_dropout (float, optional): Dropout between LSTM layers.
            - lstm_bidirectional (bool, optional): Whether the LSTM is bidirectional.
            - vector_size (int, optional): Embedding vector size for Word2Vec embeddings.
            - fraction_layers_to_finetune (float, optional): Fraction of transformer layers to fine-tune.
            - warmup_steps (int, optional): Warmup steps for learning rate scheduler.
            - optimizer_name (str, optional): Optimizer name ('adamw' or 'sgd').
            - load_path (Path, optional): Directory to load a checkpoint from.
            - save_path (Path, optional): Directory to save the best model checkpoint to.

        Returns:
            float: Validation error (1 - validation accuracy).
        """

        if approach is not None:
            self.approach = approach
        if vocab_size is not None:
            self.vocab_size = vocab_size
        if token_length is not None:
            self.token_length = token_length
        if epochs is not None:
            self.epochs = epochs
        if batch_size is not None:
            self.batch_size = batch_size
        if lr is not None:
            self.lr = lr
        if weight_decay is not None:
            self.weight_decay = weight_decay
        if ffnn_hidden is not None:
            self.ffnn_hidden = ffnn_hidden
        if ffnn_dropout is not None:
            self.ffnn_dropout = ffnn_dropout
        if lstm_emb_dim is not None:
            self.lstm_emb_dim = lstm_emb_dim
        if lstm_hidden_dim is not None:
            self.lstm_hidden_dim = lstm_hidden_dim
        if lstm_num_layers is not None:
            self.lstm_num_layers = lstm_num_layers
        if lstm_dropout is not None:
            self.lstm_dropout = lstm_dropout
        if lstm_bidirectional is not None:
            self.lstm_bidirectional = lstm_bidirectional

        if vector_size is not None:
            self.vector_size = vector_size
        if fraction_layers_to_finetune is not None:
            self.fraction_layers_to_finetune = fraction_layers_to_finetune

        if warmup_steps is not None:
            self.warmup_steps = warmup_steps
        if optimizer_name is not None:
            self.optimizer_name = optimizer_name

        logger.info("Loading and preparing data...")

        # Clean up missing texts
        train_df.loc[:, 'text'] = train_df['text'].fillna('')
        val_df.loc[:, 'text'] = val_df['text'].fillna('')

        self.train_texts = train_df['text'].tolist()
        self.train_labels = train_df['label'].tolist()
        self.val_texts = val_df['text'].tolist()
        self.val_labels = val_df['label'].tolist()
        self.num_classes = num_classes
        logger.info(f"Train class distribution: {Counter(self.train_labels)}")
        logger.info(f"Val class distribution: {Counter(self.val_labels)}")

        dataset = None
        if self.approach == 'tfidf':
            self.vectorizer = TfidfVectorizer(
                max_features=self.vocab_size,
                lowercase=True,
                min_df=2,  # ignore words appearing in less than 2 sentences
                max_df=0.8,  # ignore words appearing in > 80% of sentences
                sublinear_tf=True,  # use log-spaced term-frequency scoring
            )
            X = self.vectorizer.fit_transform(self.train_texts).toarray()
            dataset = torch.utils.data.TensorDataset(
                torch.tensor(X, dtype=torch.float32),
                torch.tensor(self.train_labels)
            )
            # models and dataloaders
            train_loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)
            X = self.vectorizer.transform(self.val_texts).toarray()
            _dataset = torch.utils.data.TensorDataset(
                torch.tensor(X, dtype=torch.float32),
                torch.tensor(self.val_labels)
            )
            val_loader = DataLoader(_dataset, batch_size=self.batch_size, shuffle=False)
            self.model = SimpleFFNN(
                X.shape[1], hidden=self.ffnn_hidden, output_dim=self.num_classes, dropout=self.ffnn_dropout
            )

        elif self.approach == 'word2vec':
            tokenized_train_texts = [sent.split() for sent in self.train_texts]
            tokenized_val_texts = [sent.split() for sent in self.val_texts]

            def load_glove_txt(path: str) -> dict[str, np.ndarray]:
                embeddings = {}
                with open(path, 'r', encoding='utf-8') as f:
                    for line in f:
                        parts = line.strip().split()
                        word = parts[0]
                        vector = np.array(parts[1:], dtype=np.float32)
                        embeddings[word] = vector
                return embeddings

            # Usage
            if self.vector_size == 50:
                w2v_model = load_glove_txt("data/glove.6B.50d.txt")
            else:
                w2v_model = load_glove_txt("data/glove.6B.100d.txt")

            # ---- Create vocabulary and embedding matrix using pretrained GloVe ----
            vocab = set(w for sent in tokenized_train_texts for w in sent)
            word2idx = {w: i + 1 for i, w in enumerate(vocab)}  # 0 reserved for unknown

            embedding_matrix = np.zeros((len(word2idx) + 1, self.vector_size))
            for word, i in word2idx.items():
                if word in w2v_model:
                    embedding_matrix[i] = w2v_model[word]
                else:
                    # Random small initialization for OOV words
                    embedding_matrix[i] = np.random.normal(scale=0.6, size=(self.vector_size,))

            emb_layer = nn.Embedding.from_pretrained(
                torch.tensor(embedding_matrix, dtype=torch.float32),
                freeze=True
            ).to(self.device)

            self.w2v_emb_layer = emb_layer
            self.w2v_word2idx = word2idx

            # ---- GPU embedding of train/val texts ----
            X_train = embed_batch_in_chunks(tokenized_train_texts, word2idx, emb_layer, self.device, batch_size=64)
            X_val = embed_batch_in_chunks(tokenized_val_texts, word2idx, emb_layer, self.device, batch_size=64)

            dataset = torch.utils.data.TensorDataset(
                torch.tensor(X_train, dtype=torch.float32),
                torch.tensor(self.train_labels)
            )
            _dataset = torch.utils.data.TensorDataset(
                torch.tensor(X_val, dtype=torch.float32),
                torch.tensor(self.val_labels)
            )

            train_loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
            val_loader = DataLoader(_dataset, batch_size=self.batch_size, shuffle=False)

            self.model = SimpleFFNN(
                input_dim=self.vector_size,
                hidden=self.ffnn_hidden,
                output_dim=self.num_classes,
                dropout=self.ffnn_dropout
            )
        elif self.approach in ['lstm', 'transformer']:
            model_name = 'distilbert-base-uncased'
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.vocab_size = self.tokenizer.vocab_size
            dataset = SimpleTextDataset(
                self.train_texts, self.train_labels, self.tokenizer, self.token_length
            )
            train_loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)
            _dataset = SimpleTextDataset(
                self.val_texts, self.val_labels, self.tokenizer, self.token_length
            )
            val_loader = DataLoader(_dataset, batch_size=self.batch_size, shuffle=False)

            match self.approach:
                case "lstm":
                    self.model = LSTMClassifier(
                        len(self.tokenizer),
                        self.lstm_emb_dim,
                        self.lstm_hidden_dim,
                        self.num_classes,
                        num_layers=self.lstm_num_layers,
                        dropout=self.lstm_dropout,
                        bidirectional=self.lstm_bidirectional
                    )
                case "transformer":
                    if TRANSFORMERS_AVAILABLE:
                        self.model = AutoModelForSequenceClassification.from_pretrained(
                            model_name,
                            num_labels=self.num_classes
                        )
                        freeze_layers(self.model, self.fraction_layers_to_finetune)
                    else:
                        raise ValueError(
                            "Need `AutoTokenizer`, `AutoModelForSequenceClassification` "
                            "from `transformers` package."
                        )
                case _:
                    raise ValueError("Unsupported approach or missing transformers.")

        else:
            raise ValueError(f"Unrecognized approach: {self.approach}")

        # Training and validating
        self.model.to(self.device)
        assert dataset is not None, f"`dataset` cannot be None here!"
        actual_classes = set(np.unique(self.train_labels))
        expected_classes = set(range(self.num_classes))
        if actual_classes != expected_classes:
            logger.warning(f"Label mismatch! Expected {expected_classes}, got {actual_classes}")
        val_acc = self._train_loop(
            train_loader,
            val_loader,
            load_path=load_path,
            save_path=save_path,
        )
        if val_acc is None:
            logger.warning("Validation accuracy is None — returning default error of 1.0")
            return 1.0

        return 1 - val_acc

    def _train_loop(
            self,
            train_loader: DataLoader,
            val_loader: DataLoader,
            load_path: Path = None,
            save_path: Path = None,
    ):
        """
        Internal training loop supporting early stopping and checkpointing.

        Args:
            train_loader (DataLoader), val_loader (DataLoader),
            load_path (Path), save_path (Path)

        Returns:
            float: Best validation accuracy achieved.
        """

        if self.optimizer_name == "adamw":
            optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        elif self.optimizer_name == "sgd":
            optimizer = torch.optim.SGD(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay,
                                        momentum=0.9)
        else:
            raise ValueError(f"Unsupported optimizer: {self.optimizer_name}")

        if self.approach == 'transformer':
            total_steps = len(train_loader) * self.epochs
            self.warmup_steps = int(0.05 * total_steps)
            scheduler = get_scheduler(
                name="linear",
                optimizer=optimizer,
                num_warmup_steps=self.warmup_steps,
                num_training_steps=total_steps
            )
        else:
            scheduler = torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=0.1, total_iters=self.warmup_steps
            ) if self.warmup_steps > 0 else None

        # --- CLASS WEIGHTS ---
        labels_array = np.array(self.train_labels)
        present_classes = np.unique(labels_array)

        # Compute weights only for present classes
        weights_present = compute_class_weight(
            class_weight='balanced',
            classes=present_classes,
            y=labels_array
        )

        # Fill in missing class weights with 0
        class_weights = np.zeros(self.num_classes, dtype=np.float32)
        for i, cls in enumerate(present_classes):
            class_weights[cls] = weights_present[i]
        # Replace any NaNs or infinities with 0
        class_weights = np.nan_to_num(class_weights, nan=0.0, posinf=0.0, neginf=0.0)
        logger.info(f"Class weights used: {class_weights}")
        # Convert to tensor
        class_weights = torch.tensor(class_weights, dtype=torch.float).to(self.device)

        # Use weighted loss
        criterion = nn.CrossEntropyLoss(weight=class_weights)

        start_epoch = 0
        best_val_acc = 0.0

        # --- LOAD CHECKPOINT IF EXISTS ---
        if load_path is not None and (load_path / "checkpoint.pth").exists():
            _states = torch.load(load_path / "checkpoint.pth", map_location='cpu')
            try:
                self.model.load_state_dict(_states["model_state_dict"])
            except RuntimeError as e:
                logger.warning(f"Checkpoint loading skipped due to mismatch: {e}")
                _states = None  # Don't load optimizer or epoch either
            if _states is not None:
                optimizer.load_state_dict(_states["optimizer_state_dict"])
                start_epoch = _states["epoch"]
                best_val_acc = _states.get("best_val_acc", 0.0)
                logger.info(f"Resuming from checkpoint at epoch {start_epoch}")

        patience = 5
        patience_counter = 0

        for epoch in range(start_epoch, self.epochs):
            total_loss = 0
            for batch in train_loader:
                self.model.train()
                optimizer.zero_grad()
                if isinstance(self.model, AutoModelForSequenceClassification):
                    inputs = {k: v.to(self.device) for k, v in batch.items()}
                    outputs = self.model(**inputs).logits
                    labels = inputs['labels']
                else:
                    match self.approach:
                        case "tfidf" | "word2vec":
                            x, y = batch[0].to(self.device), batch[1].to(self.device)
                            outputs, labels = self.model(x), y
                        case "lstm" | "transformer":
                            inputs = {k: v.to(self.device) for k, v in batch.items()}
                            outputs, labels = self.model(**inputs), inputs["labels"]
                            if self.approach == "transformer":
                                outputs = outputs.logits

                loss = criterion(outputs, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()

                if scheduler is not None:
                    scheduler.step()
                total_loss += loss.item()

            lr = optimizer.param_groups[0]["lr"]
            print(f"Epoch {epoch + 1}")

            logger.info(f"Epoch {epoch + 1}, Loss: {total_loss:.4f}")

            if self.val_texts:
                val_preds, val_labels = self._predict(val_loader)
                val_acc = accuracy_score(val_labels, val_preds)
                logger.info(f"Epoch {epoch + 1}, Validation Accuracy: {val_acc:.4f}")

                # EARLY STOPPING
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    patience_counter = 0

                    # Save best checkpoint
                    if save_path is not None:
                        save_path = Path(save_path) if not isinstance(save_path, Path) else save_path
                        save_path.mkdir(parents=True, exist_ok=True)
                        torch.save(
                            {
                                "model_state_dict": self.model.state_dict(),
                                "optimizer_state_dict": optimizer.state_dict(),
                                "epoch": epoch + 1,
                                "best_val_acc": best_val_acc,
                            },
                            save_path / "checkpoint.pth"
                        )
                        logger.info("Saved new best checkpoint.")
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        logger.info(f"Early stopping triggered at epoch {epoch + 1}.")
                        break

        torch.cuda.empty_cache()
        return float(best_val_acc) if best_val_acc is not None else 0.0

    def _predict(self, val_loader: DataLoader):
        self.model.eval()
        preds = []
        labels = []
        with torch.no_grad():
            for batch in val_loader:
                if isinstance(self.model, AutoModelForSequenceClassification):
                    # Inference-safe: remove 'labels' to avoid loss computation
                    inputs = {k: v.to(self.device) for k, v in batch.items() if k != 'labels'}
                    logits = self.model(**inputs).logits
                    label_batch = batch['labels'].to(self.device) if 'labels' in batch else None

                else:
                    match self.approach:
                        case "tfidf" | "word2vec":
                            x, y = batch[0].to(self.device), batch[1].to(self.device)
                            logits = self.model(x)
                            label_batch = y
                        case "lstm" | "transformer":
                            # Exclude 'labels' from input dict here to avoid crash
                            inputs = {k: v.to(self.device) for k, v in batch.items() if k != 'labels'}
                            logits = self.model(**inputs)
                            if self.approach == "transformer":
                                logits = logits.logits
                            label_batch = batch['labels'].to(self.device) if 'labels' in batch else None
                        case _:
                            raise ValueError("Oops! Wrong approach.")

                probs = F.softmax(logits, dim=1)
                preds.extend(torch.argmax(probs, dim=1).cpu().numpy())
                labels.extend(label_batch.cpu().numpy() if label_batch is not None else [-1] * logits.shape[0])

        if labels:
            assert len(preds) == len(labels), "Mismatch between predictions and ground truth labels!"
        return np.array(preds), np.array(labels)

    def predict(self, test_data: pd.DataFrame | DataLoader) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generates predictions for given test data using the trained model.
        Supports input as Pandas DataFrame or DataLoader.

        Returns:
            Tuple[np.ndarray, np.ndarray]: Predicted labels and ground-truth (if present).
        """

        assert isinstance(test_data, DataLoader) or isinstance(test_data, pd.DataFrame), \
            f"Input data type: {type(test_data)}; Expected: pd.DataFrame | DataLoader"

        if isinstance(test_data, DataLoader):
            return self._predict(test_data)

        if self.approach == 'tfidf':
            _X = self.vectorizer.transform(test_data['text'].tolist()).toarray()
            _labels = test_data['label'].tolist()
            _dataset = torch.utils.data.TensorDataset(
                torch.tensor(_X, dtype=torch.float32),
                torch.tensor(_labels)
            )
            _loader = DataLoader(_dataset, batch_size=self.batch_size, shuffle=False)
        elif self.approach == 'word2vec':
            tokenized = [sent.split() for sent in test_data['text'].tolist()]

            # Reconstruct word2idx from emb_layer
            word2idx = self.w2v_word2idx

            _X = embed_batch_in_chunks(tokenized, word2idx, self.w2v_emb_layer, self.device, batch_size=self.batch_size)
            _labels = test_data['label'].tolist()

            _dataset = torch.utils.data.TensorDataset(
                torch.tensor(_X, dtype=torch.float32),
                torch.tensor(_labels)
            )
            _loader = DataLoader(_dataset, batch_size=self.batch_size, shuffle=False)
        elif self.approach in ['lstm', 'transformer']:
            _dataset = SimpleTextDataset(
                test_data['text'].tolist(),
                test_data['label'].tolist(),
                self.tokenizer,
                self.token_length
            )
            _loader = DataLoader(_dataset, batch_size=self.batch_size, shuffle=False)
        else:
            raise ValueError(f"Unrecognized approach: {self.approach}")
            # handling any possible tokenization

        return self._predict(_loader)


def embed_batch_in_chunks(tokenized_sentences, word2idx, emb_layer, device, batch_size=64):
    emb_layer.eval()
    all_embeddings = []

    with torch.no_grad():
        for i in range(0, len(tokenized_sentences), batch_size):
            batch = tokenized_sentences[i:i + batch_size]
            indexed_tensors = [
                torch.tensor([word2idx.get(w, 0) for w in sent], dtype=torch.long)
                for sent in batch
            ]
            padded_tensor = pad_sequence(indexed_tensors, batch_first=True, padding_value=0).to(device)
            embedded = emb_layer(padded_tensor).mean(dim=1)
            all_embeddings.append(embedded.cpu())

    return torch.cat(all_embeddings, dim=0).numpy()


def freeze_layers(model, fraction_layers_to_finetune: float = 1.0) -> None:
    """
    Freezes the lower layers of the transformer model, leaving the last
    `fraction_layers_to_finetune` portion trainable.
    Supports BERT, DistilBERT, and RoBERTa.
    """
    # Identify the encoder layer stack based on the model type
    if hasattr(model, "bert"):
        encoder_layers = model.bert.encoder.layer
    elif hasattr(model, "distilbert"):
        encoder_layers = model.distilbert.transformer.layer
    elif hasattr(model, "roberta"):
        encoder_layers = model.roberta.encoder.layer
    else:
        raise ValueError("Unsupported model type for layer freezing.")

    total_layers = len(encoder_layers)
    num_layers_to_finetune = int(fraction_layers_to_finetune * total_layers)
    layers_to_freeze = total_layers - num_layers_to_finetune

    for layer in encoder_layers[:layers_to_freeze]:
        for param in layer.parameters():
            param.requires_grad = False

    logger.info(f"Froze {layers_to_freeze} out of {total_layers} layers")
