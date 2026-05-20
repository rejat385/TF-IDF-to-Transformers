import numpy as np
import pandas as pd
from pathlib import Path
import torch
from automl.core import TextAutoML
from automl.datasets import YelpDataset  # Replace if needed

# === SETTINGS ===
dataset_name = "yelp"
data_path = Path(".data")  # Replace with the actual path to your data
checkpoint_path = Path(f"checkpoints/{dataset_name}/transformer")  # adjust if approach is different
output_path = Path("results/inference")
output_path.mkdir(parents=True, exist_ok=True)

# === LOAD DATA ===
dataset = YelpDataset(data_path)
data_info = dataset.create_dataloaders(val_size=0.2, random_state=42, dataset_name=dataset_name)
test_df = data_info['test_df']
num_classes = data_info['num_classes']

# === LOAD MODEL ===
automl = TextAutoML(
    approach='transformer',         # Adjust if you're using 'lstm', 'tfidf', or 'word2vec'
    token_length=128,
    batch_size=32,
)
automl.fit(
    train_df=pd.DataFrame({'text': [], 'label': []}),
    val_df=pd.DataFrame({'text': [], 'label': []}),
    num_classes=num_classes,
    load_path=checkpoint_path,
    save_path=None
)

# === PREDICT ===
test_preds, _ = automl.predict(test_df)

# === SAVE PREDICTIONS ===
np.save(output_path / "predictions.npy", test_preds)
print(f"Predictions saved to {output_path / 'predictions.npy'}")
