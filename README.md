# Census Income Prediction using XGBoost

An advanced machine learning project implementing the XGBoost algorithm to solve a complex binary classification problem. This project demonstrates the power of "Gradient Boosting" in handling large-scale datasets with high accuracy and computational efficiency.

## Overview

XGBoost is a state-of-the-art implementation of gradient boosted decision trees designed for speed and performance. In this project, we analyze the UCI Census Income dataset to predict if a person earns more than $50,000 per year. The model leverages advanced features like regularization and parallel processing to outperform standard boosting techniques.

## Dataset

- **Source:** UCI Census Income Dataset (`29_census-income-dataset.csv`).
- **Target Variable:** `annual_income` (<=50K or >50K).
- **Key Features:**
  - `age`, `workclass`, `education-num`.
  - `marital-status`, `occupation`, `relationship`.
  - `race`, `sex`.
  - `capital-gain`, `capital-loss`, `hours-per-week`.

## Objectives

- Understand the core principles of **Gradient Boosting** and how XGBoost improves upon it.
- Preprocess categorical data using **Label Encoding** and **One-Hot Encoding**.
- Handle high-dimensional data efficiently using XGBoost's built-in handling of sparse matrices.
- Explore the internal mechanisms of XGBoost:
  - **Regularization:** Adding penalties ($L1$ and $L2$) to prevent overfitting.
  - **Parallelization:** Optimizing split-finding for massive speed gains.
  - **Tree Pruning:** Using depth-first approaches to save processing time.

## Methods and Analysis

The project follows a robust machine learning pipeline:

- **Data Wrangling**
  - Cleaning the dataset and handling missing values (often marked as '?' in census data).
  - Feature encoding to convert categorical variables into numerical formats compatible with XGBoost.

- **The XGBoost Advantage**
  - Unlike simple Decision Trees, XGBoost builds trees sequentially, where each new tree corrects the errors made by the previous ones.
  - Implementation of `XGBClassifier` with default and tuned parameters.



- **Model Training & Evaluation**
  - Splitting the data into training and testing sets.
  - Evaluating performance using the **Accuracy Score**.
  - Generating a **Confusion Matrix** to analyze the trade-off between precision and recall for both income classes.



## Tech Stack

- **Language:** Python 3
- **Libraries:**
  - `pandas` and `numpy`: Data manipulation.
  - `matplotlib` and `seaborn`: Exploratory Data Analysis (EDA).
  - `xgboost`: The primary Gradient Boosting library.
  - `scikit-learn`: Data splitting and performance metrics.
- **Environment:** Jupyter / Google Colab

## How to Run

1. **Clone this repository:**
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/census-income-xgboost.git
   cd census-income-xgboost

2. *Create and activate a virtual environment (optional but recommended):*
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate

3. *Install dependencies:*
   pip install pandas numpy seaborn matplotlib xgboost scikit-learn

4. *Open the notebook:*
   jupyter notebook 29_XG_Boost.ipynb
   
5. Ensure the dataset is present: Place 29_census-income-dataset.csv in the root folder.
