# Telco Customer Churn Prediction

## Objective
Predict whether a telecom customer will churn using machine learning.

## Dataset
Telco Customer Churn Dataset (Kaggle)

## Data Cleaning
- Removed customerID column
- Converted TotalCharges to numeric
- Filled missing values using median
- Encoded categorical variables

## EDA Findings
- Dataset is imbalanced (~26% churn)
- Month-to-month contracts show highest churn
- Higher monthly charges → higher churn risk
- Longer tenure → lower churn probability

## Train / Validation Split
Used stratified 80/20 split to preserve class distribution.

## Models Used
Baseline: Logistic Regression  
Improved: Random Forest

## Metrics Reported
- Accuracy
- Precision
- Recall
- F1 score
- Confusion Matrix

## Results

Logistic Regression:
Accuracy ≈ 0.80  
Churn Recall = 0.55  

Random Forest:
Accuracy ≈ 0.79  
Churn Recall = 0.49  

## Error Analysis
Random Forest confusion matrix:
[[929 106]
 [191 183]]
Model misses many churn customers (false negatives high). Future improvement can use class balancing or boosting models.
## Best Model
Logistic Regression performed slightly better on churn recall and F1 score.
