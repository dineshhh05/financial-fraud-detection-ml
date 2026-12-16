# Financial Fraud Detection — Machine Learning

<img width="1000" alt="Precision-recall curves for Decision Tree and Random Forest" src="results/visualizations/precision_recall_curves.png" />

A comparative machine learning study exploring fraud detection in highly imbalanced financial transaction data. Using the PaySim dataset, Decision Tree and Random Forest classifiers were evaluated under three sampling scenarios to investigate the effects of resampling, model selection and threshold optimization on fraud detection performance.

---

## Research Objectives

- **Fraud Detection** — Identify fraudulent transactions despite their extremely low prevalence.
- **Model Comparison** — Compare Decision Tree and Random Forest classifiers.
- **Class Imbalance** — Evaluate the effects of random oversampling and undersampling.
- **Model Selection** — Select hyperparameters using validation Average Precision (AP).
- **Threshold Optimization** — Analyze the trade-off between recall and false alert rate.
- **Performance Evaluation** — Assess all configurations on the same unchanged test set.

---

## Dataset & Methodology

The study uses the first 1,048,575 records of the [PaySim dataset](https://www.kaggle.com/datasets/ealaxi/paysim1), which originally contains 6,362,620 simulated mobile money transactions.

| Dataset | Transactions | Fraud Cases |
|---|---:|---:|
| Training (60%) | 629,145 | 685 |
| Validation (20%) | 209,715 | 229 |
| Testing (20%) | 209,715 | 228 |
| **Total** | **1,048,575** | **1,142** |

Only approximately **0.109%** of the transactions are fraudulent, making accuracy alone an unsuitable measure of detection performance.

### Experimental Pipeline

1. **Preprocessing** — Remove unsuitable features, prevent potential data leakage, derive hour of day and one-hot encode transaction types.
2. **Data Splitting** — Create stratified training, validation and testing sets using a 60/20/20 split.
3. **Resampling** — Apply random oversampling and undersampling to the training set only, using a minority-to-majority ratio of 0.1.
4. **Model Training** — Train and evaluate 72 hyperparameter candidates across both algorithms and the three sampling scenarios.
5. **Validation** — Select models using AP, then select classification thresholds that minimize false alert rate while achieving at least 50% validation recall.
6. **Final Evaluation** — Evaluate the six selected models at both the default (0.5) and optimized thresholds on the same test set.

---

## Experimental Results

The Random Forest trained on the original imbalanced data achieved the highest Average Precision. Using its validation-selected threshold of 0.321393, it detected **133 of 228** fraudulent test transactions while generating only **5 false alerts**.

| Metric | Result |
|---|---:|
| Average Precision (AP) | **0.6519** |
| Precision | **96.38%** |
| Recall | **58.33%** |
| F1-score | **0.7268** |
| False Alert Rate (1 − Precision) | **3.62%** |
| Fraud Detected | 133 |
| Fraud Missed | 95 |
| False Alerts | 5 |

### Model Comparison — Optimized Thresholds

| Model | Sampling | Precision | Recall | F1-score | AP |
|---|---|---:|---:|---:|---:|
| Decision Tree | Original | 92.25% | 57.46% | 0.7081 | 0.6144 |
| Decision Tree | Oversampled | 85.03% | 54.82% | 0.6667 | 0.5608 |
| Decision Tree | Undersampled | 35.20% | 55.26% | 0.4300 | 0.4499 |
| **Random Forest** | **Original** | **96.38%** | **58.33%** | **0.7268** | **0.6519** |
| Random Forest | Oversampled | 79.38% | 55.70% | 0.6546 | 0.6131 |
| Random Forest | Undersampled | 60.89% | 53.95% | 0.5721 | 0.5865 |

*All results are measured on the unchanged test set. AP summarizes the precision–recall relationship across thresholds.*

### Recall–False Alert Rate Trade-off

<img width="1000" alt="Validation recall versus minimum false alert rate" src="results/visualizations/recall_far_tradeoff.png" />

Increasing the recall target beyond 50% substantially increased the minimum achievable false alert rate for several configurations. The selected threshold strategy emphasizes detecting fraud without generating an excessive volume of incorrect alerts.

### Confusion Matrices

<img width="1000" alt="Test confusion matrices using optimized classification thresholds" src="results/visualizations/confusion_matrices_optimized.png" />

Additional plots, prediction files and experimental logs are available in the [results directory](results/).

---

## Key Findings & Limitations

- Random Forest outperformed Decision Tree in AP across all three sampling scenarios.
- Resampling increased recall at the default threshold but introduced considerably more false alerts.
- Threshold optimization improved the observed precision–recall balance.
- The strongest configuration still missed 95 of 228 test fraud cases; these results do not establish production readiness.
- The dataset is simulated, and random stratified splits do not verify generalization to future transactions or unseen accounts.

**Future research** could explore time-based validation, the full PaySim dataset, customer transaction history, additional leakage-safe features and cost-sensitive threshold selection.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Resampling | Imbalanced-learn |
| Visualization | Matplotlib |
| Version Control | Git, GitHub |

---

## Project Structure

```
financial-fraud-detection-ml/
│
├── data/                       # PaySim dataset (download separately)
├── src/                        # Preprocessing, training, tuning and evaluation
├── results/
│   ├── predictions/            # Raw test-set predictions
│   ├── visualizations/         # Performance charts
│   ├── eda_results.txt         # Exploratory data analysis
│   ├── preprocessing_results.txt
│   ├── resampling_results.txt
│   ├── experiment_results.txt
│   └── final_evaluation.csv    # Consolidated metrics
├── main.py                     # Experiment pipeline
├── requirements.txt
└── README.md
```

---

## Reproducing the Experiment

### 1. Clone and set up the repository

```bash
git clone https://github.com/dineshhh05/financial-fraud-detection-ml.git
cd financial-fraud-detection-ml
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For Windows, activate the virtual environment using `.venv\Scripts\activate`.

### 2. Download the dataset

Download the [PaySim dataset from Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1) and place the extracted CSV at `data/paysim_dataset.csv`. The original dataset is excluded from the repository due to its size.

### 3. Run the experiment and generate visualizations

```bash
python main.py
python -m src.visualizations
```

---

## Authors

**Saidinesh Ponraj** · **Sahitya Varanasi**  
Computer Science · York University
