# Customer Churn Prediction

This project is a machine learning model built to predict customer churn for a fictional telecom company. The goal is to identify customers who are at high risk of leaving, allowing the business to proactively offer incentives and reduce churn.

This repository contains the full workflow, from data cleaning and exploration to model training and deployment as a simple web app.

## 🗂️ Dataset

The data used is the Telco Customer Churn dataset from Kaggle.
[You can find the dataset here.](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

## ⚙️ Project Workflow

The project follows a standard data science pipeline:

1.  Data Loading: The `WA_Fn-UseC_-Telco-Customer-Churn.csv` file is loaded into a Pandas DataFrame.
2.  Data Cleaning & Preprocessing:
    - Converted `TotalCharges` from an 'object' type to a numeric type, handling missing values.
    - Dropped the non-predictive `customerID` column.
    - Label Encoded binary 'Yes'/'No' columns (like `Partner`, `Dependents`, `Churn`) into 1s and 0s.
    - One-Hot Encoded multi-category columns (like `InternetService`, `PaymentMethod`) to create numerical dummy variables.
3.  Feature Scaling:
    - Used `StandardScaler` from Scikit-learn to scale numerical features (`tenure`, `MonthlyCharges`, `TotalCharges`).
4.  Model Training:
    - Split the data into 80% training and 20% testing sets.
    - Trained two models for comparison:
        - `LogisticRegression` (as a baseline)
        - `RandomForestClassifier` (a more complex ensemble model)
5.  Model Evaluation:
    - Evaluated both models on the test set using `classification_report` and `confusion_matrix`.
6.  Deployment:
    - Built an interactive web app using Streamlit (`app.py`) to serve the best-performing model.
    - The model (`churn_model.pkl`), scaler (`scaler.pkl`), and column list (`model_columns.pkl`) were saved using `joblib`.

## 📈 Results

Interestingly, while both models had the same 79% accuracy, the simpler **Logistic Regression** model was the better choice for this business problem.

The key metric for a churn problem is **Recall** for the churn class (1) - we want to find as many actual churners as possible. The Logistic Regression model had a higher recall (0.51) than the Random Forest (0.46), meaning it successfully identified a larger percentage of customers who were at risk of leaving.

Model Performance Comparison (Target: Churn = 1):

| Model | Accuracy | Precision (for '1') | Recall (for '1') | F1-Score (for '1') |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.79 | 0.62 | 0.51 | 0.56 |
| Random Forest | 0.79 | 0.64 | 0.46 | 0.54 |


## 🛠️ Technologies Used

- Python
- Pandas
- Scikit-learn (sklearn)
- Streamlit
- Jupyter Notebook

## 🚀 How to Run

1.  Clone this repository:
    ```bash
    git clone [https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git](https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git)
    ```
2.  Navigate to the project directory:
    ```bash
    cd customer-churn-prediction
    ```
3.  Install the required libraries (preferably in a virtual environment):
    ```bash
    pip install -r requirements.txt
    ```
4.  To run the web app demo:
    ```bash
    streamlit run app.py
    ```
5.  To explore the analysis, open and run the `churn_analysis.ipynb` notebook:
    ```bash
    jupyter notebook churn_analysis.ipynb
    ```