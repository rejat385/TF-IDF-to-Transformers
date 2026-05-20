# Reproducibility Instructions

This guide details how to *reproduce the final test predictions* (final_test_preds.npy) for the *Yelp* dataset using our AutoML system. All commands are intended to be run from a *fresh environment*, such as a Google Colab notebook or any Linux-based machine with GPU support.

---

## 1. Environment Setup

Before running the training or prediction code, ensure you have the right Python packages and NEPS installed.
Make sure your local path structure includes the downloaded dataset in the following format:

.data/
└── yelp/
    ├── train.csv
    └── test.csv

```bash
# Create and activate a virtual environment (optional but recommended)
python3 -m venv automl-env
source automl-env/bin/activate
```

### Install dependencies:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121 -q
pip install numpy==1.26.4 scipy==1.13.1 -q
pip install tsfresh gensim opencv-python opencv-contrib-python optuna -q
git clone --branch automlss25 https://github.com/automl/neps.git
cd neps
pip install -e .
cd ..

pip install botorch==0.12.0 gpytorch==1.13.0 jaxtyping==0.2.19 linear-operator==0.5.3 --quiet
pip install ifbo==0.3.12 --quiet
pip install portalocker==2.7.0 networkx==2.8.8 --quiet
pip install swifter
pip install scipy==1.9.3 --force-reinstall --quiet
```

---


## 2. Train the Final Model

This script trains a DistilBERT-based model using the transformer approach and saves both the model and test predictions on the final test dataset *yelp*.
The script will also automatically save final_test_preds.npy.

bash
python run.py --data-path ./data --dataset yelp --config neps_runs/configs/config_21_0/config.yaml --epochs 5 --seed 42



This command will:
- Load the yelp dataset from .data/yelp/
- Preprocess and cache the dataset
- Set the random seed to 42 for reproducibility
- Train the model (with transformer approach)
- Save predictions to:
  - results/dataset=yelp/seed=42/test_preds.npy  (main predictions file)
  - and for auto-eval: results/dataset=yelp/seed=42/predictions.npy  (used for GitHub auto-evaluation)

---

## 3. Export Predictions: final_test_preds.npy

After the above command finishes, copy the predictions to the correct location:

bash
cp results/dataset=yelp/seed=42/test_preds.npy data/exam_dataset/predictions.npy


Commit and push predictions.npy to the data/exam_dataset/ directory on the test branch of your GitHub repository to trigger the evaluation workflow.

---

## Notes

- All missing imports are handled in the source code:
  - Common ones: torch, pandas, numpy, argparse, yaml, matplotlib, gensim, spacy, etc.
  - Transformers: AutoTokenizer, AutoModelForSequenceClassification
- Ensure your local path structure includes the downloaded .data/yelp/train.csv and test.csv before running run.py.
- Total runtime for training and prediction is under 24 hours on a single NVIDIA GPU.
- The final final_test_preds.npy must contain a 1D NumPy array of predicted class labels in the exact order as in test.csv.

## Team Information

This solution was developed by Team Automaus. For evaluation, refer to the predictions in final_test_preds.npy on the test branch.