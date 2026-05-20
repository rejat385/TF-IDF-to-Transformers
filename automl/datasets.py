"""Dataset classes for NLP AutoML tasks."""
from abc import ABC, abstractmethod
from pathlib import Path
import pandas as pd
from typing import Tuple, Optional, Dict, Any
import string
import spacy
from sklearn.model_selection import train_test_split
from sklearn.utils import resample
import swifter

# Load SpaCy's English model
nlp = spacy.load("en_core_web_sm")


class BaseTextDataset(ABC):
    """Base class for text datasets."""

    def __init__(self, data_path: Optional[Path] = None):
        self.data_path = Path(data_path) if isinstance(data_path, str) else data_path
        self.vocab_size = 10000  # Default vocab size
        self.max_length = 512    # Default max sequence length
        self.dataset_name = None

    @abstractmethod
    def load_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Load train and test data."""
        pass

    @abstractmethod
    def get_num_classes(self) -> int:
        """Return number of classes."""
        pass

    def preprocess_text(self, text: str, use_lemmatization=False) -> str:
        """Basic text preprocessing with optional lemmatization and stopword removal."""
        # Convert to lowercase
        text = text.lower()
        # Remove punctuation
        text = text.translate(str.maketrans('', '', string.punctuation))
        # Remove extra whitespace
        text = ' '.join(text.split())

        # Lemmatize using SpaCy
        if use_lemmatization:
            doc = nlp(text)
            lemmatized_tokens = [
                token.lemma_ for token in doc
                if not token.is_stop and not token.is_space]
            text = ' '.join(lemmatized_tokens)

        return text

    def preprocess_and_cache(self, df, split_name: str, dataset_name: str, use_lemmatization: bool):
        cache_dir = Path("cached_datasets") / dataset_name
        cache_dir.mkdir(parents=True, exist_ok=True)
        cached_file = cache_dir / f"preprocessed_{split_name}.csv"

        if cached_file.exists():
            return pd.read_csv(cached_file)

        df = df.copy()
        try:
            df['text'] = df['text'].swifter.apply(self.preprocess_text, args=(use_lemmatization,))
        except (ImportError, AttributeError):
            print("[INFO] Swifter not found. Falling back to regular apply().")
            df['text'] = df['text'].apply(self.preprocess_text, args=(use_lemmatization,))

        df.to_csv(cached_file, index=False)
        return df

    def create_dataloaders(
        self,
        val_size: float = 0.2,
        random_state: int = 42,
        dataset_name: str = None,
        use_lemmatization=False
    ) -> Dict[str, Any]:
        """Create train/validation/test dataloaders and preprocessing objects."""

        cache_dir = Path("cached_datasets") / dataset_name
        cached_file_train = cache_dir / f"preprocessed_train.csv"
        cached_file_val = cache_dir / f"preprocessed_val.csv"
        cached_file_test = cache_dir / f"preprocessed_test.csv"

        if cached_file_train.exists() and cached_file_val.exists() and cached_file_test.exists():
            train_df = pd.read_csv(cached_file_train)
            val_df = pd.read_csv(cached_file_val)
            test_df = pd.read_csv(cached_file_test)
        else:
            train_df, test_df = self.load_data()  # not implemented in base class `BaseTextDataset`
            self.dataset_name = dataset_name
            # Split training data into train/validation
            if val_size > 0:
                train_df, val_df = train_test_split(
                    train_df, test_size=val_size, random_state=random_state,
                    stratify=train_df['label'] if 'label' in train_df.columns else None
                )
            else:
                val_df = None

            # Preprocess text
            train_df = self.preprocess_and_cache(train_df, "train", self.dataset_name, use_lemmatization)
            val_df = self.preprocess_and_cache(val_df, "val", self.dataset_name,
                                               use_lemmatization) if val_df is not None else None
            test_df = self.preprocess_and_cache(test_df, "test", self.dataset_name, use_lemmatization)

        return {
            'train_df': train_df,
            'val_df': val_df,
            'test_df': test_df,
            'num_classes': self.get_num_classes()
        }

    @staticmethod
    def balance_dataset(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
        """
        Balances the training dataset by upsampling underrepresented classes.
        Only implemented for Amazon (3-class problem).
        """

        if dataset_name == "amazon":
            # Upsample class 0 and 1 to match majority class 2
            df_majority = df[df.label == 2]
            df_minority_0 = df[df.label == 0]
            df_minority_1 = df[df.label == 1]

            df_0_upsampled = resample(df_minority_0, replace=True, n_samples=len(df_majority), random_state=42)
            df_1_upsampled = resample(df_minority_1, replace=True, n_samples=len(df_majority), random_state=42)

            return pd.concat([df_majority, df_0_upsampled, df_1_upsampled])

        elif dataset_name in {"dbpedia", "ag_news", "imdb", "yelp"}:
            return df  # Already balanced

        else:
            raise ValueError("No balancing strategy defined for dataset: {dataset_name}")


class AGNewsDataset(BaseTextDataset):
    """AG News dataset for news categorization (4 classes)."""

    def get_num_classes(self) -> int:
        return 4

    def load_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Load AG News data."""
        # This assumes CSV files with columns: label, text
        train_path = self.data_path / "ag_news" / "train.csv"
        test_path = self.data_path / "ag_news" / "test.csv"

        if train_path.exists() and test_path.exists():
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)
        else:
            raise FileNotFoundError(f"Data files not found at {train_path}, generating dummy data...")

        return train_df, test_df


class IMDBDataset(BaseTextDataset):
    """IMDB movie review sentiment dataset (2 classes)."""

    def get_num_classes(self) -> int:
        return 2

    def load_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Load IMDB data."""
        train_path = self.data_path / "imdb" / "train.csv"
        test_path = self.data_path / "imdb" / "test.csv"

        if train_path.exists() and test_path.exists():
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)
        else:
            raise FileNotFoundError(f"Data files not found at {train_path}, generating dummy data...")

        return train_df, test_df


class AmazonReviewsDataset(BaseTextDataset):
    """Amazon product reviews dataset (5 classes for categories)."""

    def get_num_classes(self) -> int:
        # return 5
        train_path = self.data_path / "amazon" / "train.csv"
        train_df = pd.read_csv(train_path)
        return train_df['label'].nunique()

    def load_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Load Amazon reviews data."""
        train_path = self.data_path / "amazon" / "train.csv"
        test_path = self.data_path / "amazon" / "test.csv"

        if train_path.exists() and test_path.exists():
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)
        else:
            raise FileNotFoundError(f"Data files not found at {train_path}, generating dummy data...")

        return train_df, test_df


class DBpediaDataset(BaseTextDataset):
    """DBpedia ontology classification dataset (14 classes)."""

    def get_num_classes(self) -> int:
        return 14

    def load_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Load DBpedia ontology data."""
        train_path = self.data_path / "dbpedia" / "train.csv"
        test_path = self.data_path / "dbpedia" / "test.csv"

        if train_path.exists() and test_path.exists():
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)
        else:
            raise FileNotFoundError(f"Data files not found at {train_path}, generating dummy data...")

        # Crucial handling of negative class label
        train_df['label'] = train_df['label'].replace(-1, self.get_num_classes() - 1)
        test_df['label'] = test_df['label'].replace(-1, self.get_num_classes() - 1)

        return train_df, test_df


class YelpDataset(BaseTextDataset):
    """Yelp Reviews 5-star rating dataset."""

    def get_num_classes(self) -> int:
        return 5

    def load_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Load Yelp 5-star data."""
        train_path = self.data_path / "yelp" / "train.csv"
        test_path = self.data_path / "yelp" / "test.csv"

        if train_path.exists() and test_path.exists():
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)
        else:
            raise FileNotFoundError(f"Data files not found at {train_path}, generating dummy data...")

        return train_df, test_df
