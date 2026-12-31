# Customer Churn Prediction in the Telecom Industry
## Live Demo

[Launch Customer Churn Prediction App](https://aamir-telecom-churn.streamlit.app/)
## Project Overview

This project uses machine learning to predict whether a telecom customer is likely to discontinue their services. The objective is to identify customers at risk of churn and support data-driven customer retention strategies.

## Business Objective

- Identify customers likely to leave the service.
- Analyze factors associated with customer churn.
- Support targeted customer retention strategies.
- Help businesses reduce potential revenue loss.

## Dataset

The project uses the IBM Telco Customer Churn dataset.

| Attribute | Details |
|-----------|---------|
| Total Records | 7,043 |
| Total Columns | 21 |
| Target Variable | Churn |
| Problem Type | Binary Classification |

[Download Dataset from Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

## Technologies Used

- Python
- Pandas
- Matplotlib
- Scikit-learn
- Imbalanced-learn
- Jupyter Notebook

## Project Workflow

1. Data Collection
2. Data Understanding
3. Data Cleaning
4. Feature and Target Selection
5. Train-Test Splitting
6. Categorical Feature Encoding
7. Feature Scaling
8. Handling Class Imbalance using SMOTENC
9. Model Training using Random Forest
10. Model Evaluation

## Key Features

- Customer Tenure
- Contract Type
- Monthly Charges
- Total Charges
- Internet Service
- Payment Method
- Technical Support

## Model Evaluation

The Random Forest classifier was evaluated on 1,409 test customers.

| Evaluation Metric | Result |
|-------------------|--------|
| Accuracy | 76.37% |
| Churn Precision | 55.04% |
| Churn Recall | 59.89% |
| Churn F1-Score | 0.574 |

### Confusion Matrix

| Actual / Predicted | Non-Churn | Churn |
|--------------------|-----------|-------|
| Non-Churn | 852 | 183 |
| Churn | 150 | 224 |

## Key Findings

- Approximately 26.5% of customers in the dataset churned.
- Monthly charges, tenure and total charges were the three most important features according to the Random Forest model.
- SMOTENC balanced the training dataset while preserving the original test distribution.
- The model correctly identified 224 out of 374 actual churn customers.

## Data Visualizations

The notebook includes the following visualizations:

- Customer Churn Distribution
- Confusion Matrix Heatmap
- Top 10 Feature Importance Analysis

## Project Implementation

[View Jupyter Notebook](Customer_Churn_Prediction_using_ML.ipynb)

## Installation and Execution

### Clone the repository

```bash
git clone https://github.com/Aamir-Khan378/Customer-Churn-Prediction-in-Telecom-Industry.git
```

### Navigate to the project directory

```bash
cd Customer-Churn-Prediction-in-Telecom-Industry
```

### Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Run the project

Open the Jupyter Notebook in VS Code, select the Python environment containing the installed dependencies and execute all cells sequentially.

## Future Improvements

- Optimize model performance through hyperparameter tuning.
- Compare additional classification algorithms.
- Improve recall for churn customers.
- Develop an interactive prediction dashboard using Streamlit.

## Author

**Mohd Aamir**

[GitHub Profile](https://github.com/Aamir-Khan378)