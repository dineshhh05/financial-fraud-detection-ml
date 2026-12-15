# Financial Fraud Detection Using Machine Learning

## Overview

The objective is to evaluate machine learning techniques for detecting fraudulent financial transactions in a highly imbalanced dataset while minimizing false alerts.

Two classification algorithms are compared:

- Decision Tree
- Random Forest

Each algorithm is evaluated using original, oversampled and undersampled training data.

## Dataset

The project uses the PaySim synthetic financial transaction dataset.

Dataset source: https://www.kaggle.com/datasets/ealaxi/paysim1

| Category | Transactions |
|---|---:|
| Legitimate | 1,047,433 |
| Fraudulent | 1,142 |
| Total | 1,048,575 |

Fraudulent transactions represent approximately 0.109% of the dataset.

## Methodology

- Remove unsuitable features and features associated with potential data leakage.
- Derive an hour-of-day feature from the simulation step.
- Apply one-hot encoding to transaction categories.
- Perform a stratified 60/20/20 training, validation and testing split.
- Apply random oversampling and random undersampling to the training set only, using a fraud-to-legitimate ratio of 1:10.
- Select model hyperparameters by maximizing validation Average Precision (AP).
- Analyze precision-recall trade-offs at multiple recall targets.
- Select the classification threshold that minimizes validation FAR while achieving a minimum recall of 50%.
- Evaluate both default and optimized classification thresholds on the unchanged test set.

## Project Structure

```text
financial-fraud-detection-ml/
├── data/
│   └── paysim_dataset.csv
├── src/
│   ├── eda.py
│   ├── preprocessing.py
│   ├── resampling.py
│   ├── decision_tree.py
│   ├── random_forest.py
│   ├── threshold.py
│   ├── evaluation.py
│   └── visualizations.py
├── results/
│   ├── predictions/
│   ├── visualizations/
│   ├── eda_results.txt
│   ├── preprocessing_results.txt
│   ├── experiment_results.txt
│   └── final_evaluation.csv
├── main.py
├── requirements.txt
└── README.md
```

## Installation

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Download the PaySim dataset and place it at:

```text
data/paysim_dataset.csv
```

## Running the Project

Execute the following commands from the project root.

### Exploratory Data Analysis

```bash
mkdir -p results
python -u -m src.eda | tee results/eda_results.txt
```

### Data Preprocessing

```bash
python -u -m src.preprocessing | tee results/preprocessing_results.txt
```

### Model Training and Evaluation

```bash
python -u main.py 2>&1 | tee results/experiment_results.txt
```

### Generate Visualizations

```bash
python -m src.visualizations
```

## Evaluation Metrics

- Confusion matrix
- Accuracy
- Recall
- Precision
- F1-score
- False Negative Rate
- False Alert Rate
- Average Precision
- Specificity

ROC curves and precision-recall curves are also generated to compare model performance across classification thresholds.

## Experimental Results

The following results were obtained using validation-selected classification thresholds.

| Model | Training Scenario | Recall | FAR | AP |
|---|---|---:|---:|---:|
| Decision Tree | Original | 57.46% | 7.75% | 0.6144 |
| Decision Tree | Oversampled | 54.82% | 14.97% | 0.5608 |
| Decision Tree | Undersampled | 55.26% | 64.80% | 0.4499 |
| Random Forest | Original | 58.33% | 3.62% | 0.6519 |
| Random Forest | Oversampled | 55.70% | 20.62% | 0.6131 |
| Random Forest | Undersampled | 53.95% | 39.11% | 0.5865 |

Random Forest trained on the original imbalanced dataset achieved the highest Average Precision and the strongest observed balance between recall and false alerts among the optimized configurations.

The results demonstrate that resampling can improve recall at the default threshold but may substantially increase false alerts. Classification threshold optimization helps manage this trade-off.

## Limitations

The limited input features, synthetic nature of the dataset and extreme class imbalance restrict fraud detection performance. Previous exploratory experiments also involved examining the same test set, limiting its independence as a final holdout.

The results are intended for academic analysis rather than production deployment.

## Technologies

- Python
- pandas
- NumPy
- scikit-learn
- imbalanced-learn
- Matplotlib