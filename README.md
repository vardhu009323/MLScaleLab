# MLScaleLab

**MLScaleLab** is a machine learning experimentation platform designed to train, evaluate, compare, and analyze multiple classification models on astronomical data.

The project compares Logistic Regression, Decision Tree, and Random Forest models for classifying astronomical objects into **Galaxy, Quasar (QSO), and Star** categories.

It evaluates models using predictive performance, class-wise metrics, computational cost, and execution time to identify the most suitable model for different criteria.


## Features

- Astronomical dataset loading and analysis
- Data quality checks for missing values and duplicates
- Stratified train-test splitting
- Feature scaling using StandardScaler
- Training and evaluation of multiple machine learning models
- Accuracy and classification report analysis
- Confusion matrix evaluation
- Class-wise F1-score comparison
- Training and prediction time benchmarking
- Experiment results stored in JSON
- Model comparison tables exported to CSV
- Performance visualizations
- Criterion-based model recommendations

## Technologies Used

- **Programming Language:** Python
- **Data Processing:** NumPy, Pandas
- **Machine Learning:** Scikit-learn
- **Data Visualization:** Matplotlib
- **Dataset Management:** Hugging Face Datasets
- **Experiment Storage:** JSON
- **Data Export:** CSV
- **Development Environment:** Linux (WSL2), VS Code

## Dataset

This project uses the **Star-Galaxy-Quasar Classification** dataset obtained through Hugging Face Datasets.

The dataset contains astronomical observations and features used to classify objects into three categories:

- **GALAXY**
- **QSO (Quasar)**
- **STAR**

### Dataset Features

The model uses the following five photometric features:

| Feature | Description |
|---|---|
| `u` | Ultraviolet photometric measurement |
| `g` | Green photometric measurement |
| `r` | Red photometric measurement |
| `i` | Near-infrared photometric measurement |
| `z` | Infrared photometric measurement |

### Target Variable

The target variable is `class`, which represents the astronomical object category.

## Methodology

### 1. Data Loading
The astronomical dataset is loaded using the Hugging Face Datasets library and converted into a Pandas DataFrame.

### 2. Data Preparation
The input features are selected using the photometric measurements (`u`, `g`, `r`, `i`, `z`), while the target variable is `class`.

### 3. Train-Test Split
The dataset is divided into training and testing sets using an 80:20 split.

Stratified sampling is used to preserve the class distribution in both sets.

### 4. Feature Scaling
StandardScaler is applied to the features used by Logistic Regression.

The scaler is fitted on the training data and then applied to the testing data to prevent data leakage.

Decision Tree and Random Forest models are trained using the original feature values.

### 5. Model Training
Three classification algorithms are trained:

- Logistic Regression
- Decision Tree
- Random Forest

### 6. Model Evaluation
Models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

### 7. Computational Benchmarking
Training time and prediction time are measured using `time.perf_counter()`.

### 8. Experiment Comparison
The experiment results are saved in JSON format and loaded for comparative analysis.

The models are ranked based on accuracy, and computational cost is analyzed to identify the fastest model for training and prediction.

## Results

### Model Performance Comparison

| Model | Accuracy | Training Time (s) | Prediction Time (s) |
|---|---:|---:|---:|
| Random Forest | **93.81%** | 0.8760 | 0.02263 |
| Logistic Regression | 93.19% | 0.1607 | **0.000383** |
| Decision Tree | 89.31% | **0.05054** | 0.00218 |

### Class-wise F1-Score

| Model | GALAXY | QSO | STAR |
|---|---:|---:|---:|
| Decision Tree | 0.9054 | 0.8397 | 0.8891 |
| Random Forest | **0.9474** | **0.8830** | **0.9381** |
| Logistic Regression | 0.9436 | 0.8506 | 0.9339 |

### Key Findings

- Random Forest achieved the highest overall accuracy of **93.81%**.
- Random Forest achieved the highest F1-score across all three classes.
- Logistic Regression achieved the fastest prediction time in this experiment.
- Decision Tree achieved the fastest training time.
- Logistic Regression achieved competitive accuracy while requiring less training time than Random Forest.

### Model Recommendations

| Criterion | Recommended Model | Reason |
|---|---|---|
| Highest Accuracy | Random Forest | Highest predictive accuracy |
| Fastest Training | Decision Tree | Lowest training time |
| Fastest Prediction | Logistic Regression | Lowest prediction time |

*Execution times are dependent on hardware, system load, and runtime conditions. Results represent a single experimental run and should not be interpreted as universal benchmarks.*

## Project Structure

```text
MLScaleLab/
├── main.py
├── requirements.txt
├── README.md
├── src/
│   ├── data_loader.py
│   └── experiment_comparison.py
└── results/
    ├── logistic_regression.json
    ├── decision_tree.json
    ├── random_forest.json
    ├── model_comparison.csv
    ├── model_accuracy.png
    ├── training_time.png
    ├── prediction_time.png
    ├── classwise_f1_comparison.png
    └── confusion_matrix plots

## Installation and Usage

### Clone the repository

```bash
git clone https://github.com/vardhu009323/MLScaleLab.git
cd MLScaleLab
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py


## Limitations

- The experiments use a single train-test split.
- Model performance may vary with different random splits.
- Execution times depend on hardware and system conditions.
- The comparison currently includes three classification algorithms.
- Hyperparameter tuning has not been performed.
