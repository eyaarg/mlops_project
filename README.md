
# MLOps Workshop 2 - Code Modularization

## 1. Project Overview

This project implements a modular Machine Learning pipeline
for predicting customer churn using the Churn_Modelling dataset.

The objective is to separate the different stages of the
Machine Learning workflow into reusable Python functions.

## 2. Dataset

Dataset: Churn_Modelling.csv

- Number of records: 10,000
- Target variable: Exited
- Problem type: Binary Classification

The target variable indicates whether a customer has left the bank.

## 3. Project Structure

```text
ml_project/
│
├── Churn_Modelling.csv
├── model_pipeline.py
├── main.py
├── test_model_pipeline.py
├── test_environment.py
├── requirements.txt
├── README.md
├── .gitignore
└── churn_model.joblib
```

## 4. Technologies Used

- Python 3.12
- Pandas
- NumPy
- Scikit-learn
- Joblib
- MLflow
- FastAPI
- Uvicorn

## 5. Installation

Clone or download the project.

Create a virtual environment:

```bash
python3 -m venv venv
```

Activate the environment:

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 6. Environment Verification

Run:

```bash
python test_environment.py
```

## 7. Execute the Pipeline

Run the complete Machine Learning pipeline:

```bash
python main.py
```

You can also specify the dataset and model paths:

```bash
python main.py --data Churn_Modelling.csv --model churn_model.joblib
```

## 8. Run Tests

Execute the function tests:

```bash
python test_model_pipeline.py
```

## 9. Pipeline Functions

The file model_pipeline.py contains five functions:

- prepare_data(): loads and prepares the dataset.
- train_model(): builds and trains the Random Forest model.
- evaluate_model(): evaluates model performance.
- save_model(): saves the trained model.
- load_model(): loads a saved model.

## 10. Model Performance

The current model achieved:

- Accuracy: 86.1%
- Precision (class 1): 0.76
- Recall (class 1): 0.46
- F1-score (class 1): 0.57

The model uses a Random Forest Classifier with 100 estimators.

## 11. Model Persistence

The trained model is saved using Joblib in:

churn_model.joblib
