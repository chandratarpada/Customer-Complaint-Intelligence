
# ================================================================
# CUSTOMER COMPLAINT INTELLIGENCE
# NLP + MACHINE LEARNING PROJECT
# ================================================================
#
# Objective:
# Predict the product category from a customer complaint.
#
# Dataset:
# customer-complaints.csv
#
# Input:
# Consumer_complaint_narrative
#
# Output:
# Product
#
# Algorithms:
# 1. Logistic Regression
# 2. Multinomial Naive Bayes
# 3. Linear SVM
#
# ================================================================


# 1. IMPORT LIBRARIES
# ================================================================

import re
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import warnings
warnings.filterwarnings("ignore")


# 2. PROJECT CONFIGURATION
# ================================================================

DATASET_FILE = "customer-complaints.csv"

TEXT_COLUMN = "Consumer_complaint_narrative"
TARGET_COLUMN = "Product"

MODEL_FILE = "customer_complaint_model.pkl"

RANDOM_STATE = 42


# 3. LOAD DATASET USING PANDAS
# ================================================================

print("\nLoading customer complaints dataset...")

try:
    df = pd.read_csv(DATASET_FILE)

except FileNotFoundError:
    print("\nERROR: Dataset file not found!")
    print("Place customer-complaints.csv in the project folder.")
    raise SystemExit

print("\nDataset loaded successfully!")

print("\nDataset Shape:")
print(df.shape)

print("\nFirst Five Records:")
print(df.head())

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())


# 4. SELECT REQUIRED COLUMNS
# ================================================================

print("\nSelecting required columns...")

if TEXT_COLUMN not in df.columns:
    raise ValueError(
        f"Column not found: {TEXT_COLUMN}"
    )

if TARGET_COLUMN not in df.columns:
    raise ValueError(
        f"Column not found: {TARGET_COLUMN}"
    )

df = df[[TEXT_COLUMN, TARGET_COLUMN]].copy()


# 5. DATA CLEANING
# ================================================================

print("\nCleaning dataset...")

# Remove rows with missing values
df.dropna(
    subset=[TEXT_COLUMN, TARGET_COLUMN],
    inplace=True
)

# Convert columns into strings
df[TEXT_COLUMN] = df[TEXT_COLUMN].astype(str)
df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(str)

# Remove empty complaint descriptions
df = df[
    df[TEXT_COLUMN].str.strip().ne("")
]

# Remove empty target categories
df = df[
    df[TARGET_COLUMN].str.strip().ne("")
]

# Remove duplicate records
df.drop_duplicates(
    subset=[TEXT_COLUMN, TARGET_COLUMN],
    inplace=True
)


# Text cleaning function
def clean_text(text):

    # Convert text to lowercase
    text = text.lower()

    # Remove HTML tags
    text = re.sub(r"<.*?>", " ", text)

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", " ", text)

    # Remove special characters
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


# Apply text cleaning
df[TEXT_COLUMN] = df[TEXT_COLUMN].apply(clean_text)

# Remove empty text after cleaning
df = df[
    df[TEXT_COLUMN].str.len() > 0
]

print("\nData cleaning completed!")

print("Cleaned Dataset Shape:", df.shape)


# 6. EXPLORATORY DATA ANALYSIS
# ================================================================

print("\n" + "=" * 60)
print("EXPLORATORY DATA ANALYSIS")
print("=" * 60)

# Count complaints in each product category
category_counts = df[TARGET_COLUMN].value_counts()

print("\nProduct Category Distribution:")
print(category_counts)

print("\nTotal Complaints:", len(df))

print(
    "Total Product Categories:",
    df[TARGET_COLUMN].nunique()
)

# Plot category distribution
plt.figure(figsize=(12, 6))

category_counts.plot(kind="bar")

plt.title("Customer Complaints by Product Category")
plt.xlabel("Product Category")
plt.ylabel("Number of Complaints")
plt.xticks(rotation=45, ha="right")

plt.tight_layout()
plt.savefig("category_distribution.png")
plt.show()


# 7. PREPARE INPUT AND TARGET
# ================================================================

print("\nPreparing input and target variables...")

# X = complaint text
X = df[TEXT_COLUMN]

# y = product category
y = df[TARGET_COLUMN]

print("\nInput Shape:", X.shape)
print("Target Shape:", y.shape)


# 8. TRAIN-TEST SPLIT
# ================================================================

print("\nSplitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))


# 9. DEFINE MACHINE LEARNING MODELS
# ================================================================

models = {

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=RANDOM_STATE
    ),

    "Multinomial Naive Bayes": MultinomialNB(
        alpha=0.5
    ),

    "Linear SVM": LinearSVC(
        class_weight="balanced",
        random_state=RANDOM_STATE,
        max_iter=3000
    )
}


# 10. TRAIN AND EVALUATE MODELS
# ================================================================

print("\n" + "=" * 60)
print("MODEL TRAINING AND EVALUATION")
print("=" * 60)

results = []
trained_models = {}

for model_name, classifier in models.items():

    print("\nTraining:", model_name)

    # Create NLP and ML pipeline
    pipeline = Pipeline([

        (
            "tfidf",
            TfidfVectorizer(
                max_features=20000,
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.95,
                sublinear_tf=True
            )
        ),

        (
            "classifier",
            classifier
        )

    ])

    # Train model
    pipeline.fit(X_train, y_train)

    # Predict test records
    y_pred = pipeline.predict(X_test)

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    # Store results
    results.append({

        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1

    })

    # Store trained model
    trained_models[model_name] = pipeline

    print("\nModel:", model_name)
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))


# 11. MODEL COMPARISON
# ================================================================

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

results_df = pd.DataFrame(results)

# Sort models by weighted F1 score
results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
)

print("\nModel Performance:")
print(results_df.to_string(index=False))

# Save comparison
results_df.to_csv(
    "model_comparison.csv",
    index=False
)

# Plot model comparison
results_df.set_index("Model")[
    ["Accuracy", "Precision", "Recall", "F1 Score"]
].plot(
    kind="bar",
    figsize=(11, 6)
)

plt.title("Machine Learning Model Comparison")
plt.xlabel("Models")
plt.ylabel("Evaluation Score")
plt.ylim(0, 1.05)
plt.xticks(rotation=20)
plt.tight_layout()

plt.savefig("model_comparison.png")
plt.show()


# 12. SELECT BEST MODEL
# ================================================================

best_model_name = results_df.iloc[0]["Model"]

best_model = trained_models[best_model_name]

print("\nBest Model:", best_model_name)

print(
    "Best F1 Score:",
    round(results_df.iloc[0]["F1 Score"], 4)
)


# 13. CLASSIFICATION REPORT
# ================================================================

print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

best_predictions = best_model.predict(X_test)

print(
    classification_report(
        y_test,
        best_predictions,
        zero_division=0
    )
)


# 14. CONFUSION MATRIX
# ================================================================

print("\nGenerating confusion matrix...")

class_labels = best_model.classes_

cm = confusion_matrix(
    y_test,
    best_predictions,
    labels=class_labels
)

fig, ax = plt.subplots(figsize=(13, 10))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_labels
)

display.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=90,
    values_format="d"
)

plt.title("Confusion Matrix - Best Model")
plt.tight_layout()

plt.savefig("confusion_matrix.png")
plt.show()


# 15. IMPORTANT WORDS FOR EACH CATEGORY
# ================================================================

print("\n" + "=" * 60)
print("IMPORTANT WORDS")
print("=" * 60)

tfidf = best_model.named_steps["tfidf"]

classifier = best_model.named_steps["classifier"]

feature_names = tfidf.get_feature_names_out()

if hasattr(classifier, "coef_"):

    coefficients = classifier.coef_

    for index, category in enumerate(classifier.classes_):

        top_indices = np.argsort(
            coefficients[index]
        )[-10:][::-1]

        print("\nCategory:", category)
        print("Important Words:")

        for feature_index in top_indices:

            print(
                feature_names[feature_index],
                "->",
                round(
                    coefficients[index][feature_index],
                    4
                )
            )

elif hasattr(classifier, "feature_log_prob_"):

    for index, category in enumerate(classifier.classes_):

        top_indices = np.argsort(
            classifier.feature_log_prob_[index]
        )[-10:][::-1]

        print("\nCategory:", category)
        print("Important Words:")

        for feature_index in top_indices:

            print(feature_names[feature_index])


# 16. SAVE BEST MODEL
# ================================================================

print("\nSaving best model...")

joblib.dump(
    best_model,
    MODEL_FILE
)

print("Model saved successfully:", MODEL_FILE)


# 17. LOAD SAVED MODEL
# ================================================================

print("\nLoading saved model...")

loaded_model = joblib.load(
    MODEL_FILE
)

print("Model loaded successfully!")


# 18. NEW CUSTOMER COMPLAINT PREDICTION
# ================================================================

print("\n" + "=" * 60)
print("NEW CUSTOMER COMPLAINT PREDICTION")
print("=" * 60)


def predict_complaint(complaint_text):

    if not isinstance(complaint_text, str):
        raise ValueError("Complaint must be text.")

    if not complaint_text.strip():
        raise ValueError("Complaint cannot be empty.")

    # Clean complaint
    cleaned_complaint = clean_text(
        complaint_text
    )

    # Predict category
    prediction = loaded_model.predict(
        [cleaned_complaint]
    )

    return prediction[0]


# Example complaint
sample_complaint = (
    "I noticed incorrect information on my credit report. "
    "I contacted the company several times but the problem "
    "has not been resolved."
)

predicted_category = predict_complaint(
    sample_complaint
)

print("\nSample Complaint:")
print(sample_complaint)

print("\nPredicted Product Category:")
print(predicted_category)


# 19. SAVE TEST PREDICTIONS
# ================================================================

print("\nSaving test predictions...")

prediction_df = pd.DataFrame({

    "Actual Category": y_test.values,

    "Predicted Category": best_predictions,

    "Complaint": X_test.values

})

prediction_df.to_csv(
    "test_predictions.csv",
    index=False
)

print("Test predictions saved successfully!")

print("\nFirst 10 Predictions:")
print(
    prediction_df.head(10).to_string(index=False)
)


# 20. INTERACTIVE PREDICTION
# ================================================================

print("\n" + "=" * 60)
print("INTERACTIVE CUSTOMER COMPLAINT PREDICTION")
print("=" * 60)

print("\nEnter a complaint to predict its category.")
print("Type 'exit' to stop.")

while True:

    user_complaint = input(
        "\nEnter Customer Complaint: "
    )

    if user_complaint.strip().lower() == "exit":

        print("\nPrediction system stopped.")
        break

    if not user_complaint.strip():

        print("Please enter a valid complaint.")
        continue

    try:

        result = predict_complaint(
            user_complaint
        )

        print("\nPredicted Product Category:")
        print(result)

    except Exception as error:

        print("\nPrediction Error:", error)


# 21. FINAL PROJECT SUMMARY
# ================================================================

print("\n" + "=" * 60)
print("PROJECT EXECUTION COMPLETED")
print("=" * 60)

print("\nTotal Dataset Records:", len(df))

print(
    "Product Categories:",
    y.nunique()
)

print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))

print("Models Trained:", len(models))

print("Best Model:", best_model_name)

print(
    "Accuracy:",
    round(results_df.iloc[0]["Accuracy"], 4)
)

print(
    "Weighted F1 Score:",
    round(results_df.iloc[0]["F1 Score"], 4)
)

print("\nGenerated Files:")

print("1. customer_complaint_model.pkl")
print("2. model_comparison.csv")
print("3. test_predictions.csv")
print("4. category_distribution.png")
print("5. model_comparison.png")
print("6. confusion_matrix.png")

print("\nProject execution completed successfully!")

print("=" * 60)
