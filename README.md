# Customer Churn Prediction & Analytics

A machine learning and business intelligence portfolio project that analyses customer behaviour, identifies churn patterns, predicts customer churn and presents business insights through an interactive Power BI dashboard.

## Project Overview

Customer churn is an important business challenge, particularly for subscription-based companies. Understanding why customers leave can help businesses improve retention strategies and customer satisfaction.

This project uses Python and machine learning to analyse customer churn and predict customers who are more likely to leave. Power BI is used to communicate the findings through an interactive business intelligence dashboard.

## Project Objectives

- Analyse customer demographics and behaviour.
- Identify factors associated with customer churn.
- Perform exploratory data analysis (EDA).
- Develop and compare machine learning classification models.
- Evaluate model performance using classification metrics.
- Build an interactive Power BI dashboard for business insights.

## Dataset

**Dataset:** IBM Telco Customer Churn

**Source:** [Kaggle – Telco Customer Churn Dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

- Total records: 7,043 customers
- Features: 20 input features
- Target variable: Churn
- Churned customers: 1,869
- Retained customers: 5,174

The dataset contains customer demographics, account information, subscribed services, contract types and billing details.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Data analysis and machine learning |
| Pandas & NumPy | Data manipulation |
| Matplotlib & Seaborn | Data visualisation |
| Scikit-learn | Machine learning and evaluation |
| Joblib | Model persistence |
| Jupyter Notebook | Exploratory analysis |
| Power BI | Interactive business intelligence dashboard |
| Git & GitHub | Version control and project documentation |

## Project Workflow

### 1. Data Inspection and Cleaning

- Inspected the dataset structure and data types.
- Checked missing values and duplicate records.
- Converted `TotalCharges` into a numerical data type.
- Handled 11 missing `TotalCharges` values by assigning zero to customers with zero tenure.
- Exported the cleaned dataset for further analysis.

### 2. Exploratory Data Analysis

Explored customer churn patterns through visualisations covering:

- Customer churn distribution.
- Customer demographics.
- Customer tenure.
- Monthly and total charges.
- Contract types.
- Payment methods.
- Internet services.
- Correlation between numerical features.

### 3. Machine Learning

Two classification algorithms were developed and compared:

**Logistic Regression**
- Maximum iterations: 1,000
- Class weighting: Balanced

**Random Forest**
- Number of estimators: 200
- Maximum depth: 12
- Minimum samples split: 5
- Minimum samples leaf: 2
- Class weighting: Balanced

The dataset was divided into training and testing sets using an 80/20 split, with stratified sampling.

Preprocessing included:
- StandardScaler for numerical features.
- OneHotEncoder for categorical features.
- ColumnTransformer to combine preprocessing steps.
- Pipeline to integrate preprocessing and model training.

### 4. Model Evaluation

Models were evaluated using Accuracy, Precision, Recall, F1 Score and ROC-AUC.

| Metric | Random Forest | Logistic Regression |
|---|---:|---:|
| Accuracy | 76.01% | 73.81% |
| Precision | 53.47% | 50.43% |
| Recall | 74.06% | 78.34% |
| F1 Score | 62.11% | 61.36% |
| ROC-AUC | 83.72% | 84.16% |

**Selected Model: Random Forest**

Random Forest achieved the highest F1 Score and was selected as the final model.

Logistic Regression achieved slightly higher Recall and ROC-AUC, demonstrating a useful trade-off between the two approaches.

### 5. Power BI Dashboard

An interactive Power BI dashboard was developed to present customer churn insights.

Dashboard features include:

- Customer churn distribution.
- Customer churn risk distribution.
- Actual versus predicted churn.
- Customer churn by contract type.
- Customer segmentation and filters.
- Prediction results with churn probabilities and risk categories.
- Key business performance indicators.

## Project Structure

```text
customer-churn-prediction/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   └── customer_churn_analysis.ipynb
│
├── src/
│   ├── __init__.py
│   ├── data_inspection.py
│   ├── data_cleaning.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── eda.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── models/
│
├── reports/
│   ├── figures/
│   └── metrics/
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/customer-churn-prediction.git
cd customer-churn-prediction
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the dataset

Download the IBM Telco Customer Churn dataset from Kaggle and place the original CSV file inside:

```text
data/raw/
```

### 5. Run data cleaning

```bash
python src/data_cleaning.py
```

### 6. Generate EDA visualisations

```bash
python src/eda.py
```

### 7. Train the machine learning models

```bash
python src/train.py
```

### 8. Evaluate the trained model

```bash
python src/evaluate.py
```

## Limitations

- The dataset is an existing public telecom customer dataset.
- Model performance is dependent on the available data and selected features.
- Some customers predicted to churn may actually remain with the company.
- Predictions should support, rather than replace, business decision-making.

## Future Improvements

- Hyperparameter optimisation.
- Further feature engineering.
- Model explainability using SHAP.
- Testing additional classification algorithms.
- Improving prediction precision.
- Developing more advanced customer retention strategies.

## Author

**Mahrose Siddiqui**

MSc Big Data Technologies | Data Analytics | Machine Learning | Business Intelligence

---

*This project was developed as part of a personal data analytics and machine learning portfolio.*