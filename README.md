# Customer Complaint Intelligence

## Project Overview
Customer Complaint Intelligence is a Machine Learning and Natural Language Processing (NLP) project that predicts the product category of a customer complaint based on its text description.

## Objective
To automatically classify customer complaints into relevant product categories using machine learning algorithms.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib
- TF-IDF Vectorization

## Machine Learning Algorithms
1. Logistic Regression
2. Multinomial Naive Bayes
3. Linear Support Vector Machine (SVM)

## Project Workflow
1. Load the customer complaints dataset.
2. Perform data cleaning and preprocessing.
3. Analyse product category distribution.
4. Convert complaint text into numerical features using TF-IDF.
5. Split the dataset into training and testing sets.
6. Train multiple machine learning models.
7. Evaluate models using Accuracy, Precision, Recall and F1-score.
8. Compare models and select the best-performing model.
9. Save the trained model.
10. Predict product categories for new complaints.

## Dataset
Dataset: [Customer Complaints Dataset](https://huggingface.co/datasets/Laveshh-18/customer-complaints)

Download `customer-complaints.csv` and place it in the project folder before running the program.

The dataset is not included in this repository.

## Installation

Install the required libraries:

```bash
pip install -r requirements.txt
```

## Run the Project

```bash
python customer_complaint_intelligence.py
```

## Evaluation Metrics
- Accuracy
- Precision
- Recall
- Weighted F1-score
- Confusion Matrix

## Project Type
Machine Learning | Natural Language Processing | Text Classification