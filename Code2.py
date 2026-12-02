
# =====================================================
# INDIAN JOB FRAUD DETECTION
# CODE 2 - ADVANCED MODEL TRAINING
# =====================================================

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.sparse import hstack, csr_matrix

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report,
    confusion_matrix
)

# =====================================================
# STEP 1: LOAD DATASET
# =====================================================

print("\nLOADING PROCESSED DATASET...")

folder = os.path.dirname(os.path.abspath(__file__))

"""df = pd.read_csv(
    os.path.join(folder, "P:\sem 7\capston\job\processed_indian_jobs.csv")
)"""
df = pd.read_csv(
    os.path.join(folder, "processed_indian_jobs.csv")
)

df = df.dropna(subset=["full_text", "label"])
df = df.drop_duplicates(subset=["full_text"])

X_text = df["full_text"].astype(str)
y = df["label"].astype(int)

print("Dataset Shape:", df.shape)
print("\nLabel Distribution:")
print(y.value_counts())

# =====================================================
# STEP 2: SELECT STRUCTURED FEATURES
# =====================================================

print("\nSELECTING STRUCTURED FEATURES...")

feature_columns = [
    "desc_length",
    "word_count",
    "exclamation_count",
    "uppercase_ratio",
    "has_fee",
    "has_upfront_payment",
    "has_guarantee",
    "has_mnc_claim",
    "has_urgent_hiring",
    "has_no_experience",
    "has_aadhaar_pan",
    "has_bank_details",
    "has_whatsapp",
    "has_personal_email",
    "has_phone_number",
    "salary_min",
    "salary_max",
    "salary_range_width",
    "salary_monthly",
    "salary_lpa",
    "has_high_salary_claim"
]

feature_columns = [
    col for col in feature_columns if col in df.columns
]

X_structured = df[feature_columns].copy()

X_structured = X_structured.replace(
    [np.inf, -np.inf], np.nan
).fillna(0)

print("Structured Features:", len(feature_columns))

# =====================================================
# STEP 3: TRAIN TEST SPLIT
# =====================================================

X_text_train, X_text_test, X_struct_train, X_struct_test, y_train, y_test = train_test_split(
    X_text,
    X_structured,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Records:", len(y_train))
print("Testing Records:", len(y_test))

# =====================================================
# STEP 4: TF-IDF VECTORIZATION
# =====================================================

print("\nCONVERTING TEXT INTO TF-IDF FEATURES...")

tfidf = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    sublinear_tf=True,
    stop_words="english"
)

X_train_text = tfidf.fit_transform(X_text_train)
X_test_text = tfidf.transform(X_text_test)

# =====================================================
# STEP 5: SCALE STRUCTURED FEATURES
# =====================================================

print("\nSCALING STRUCTURED FEATURES...")

scaler = StandardScaler()

X_train_struct = scaler.fit_transform(X_struct_train)
X_test_struct = scaler.transform(X_struct_test)

# Combine text and structured data

X_train = hstack([
    X_train_text,
    csr_matrix(X_train_struct)
]).tocsr()

X_test = hstack([
    X_test_text,
    csr_matrix(X_test_struct)
]).tocsr()

print("Final Training Shape:", X_train.shape)
print("Final Testing Shape:", X_test.shape)

# =====================================================
# STEP 6: DEFINE MODELS
# =====================================================

models = {
    "Logistic Regression": LogisticRegression(
        C=0.5,
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ),

    "Linear SVM": LinearSVC(
        C=0.5,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "Extra Trees": ExtraTreesClassifier(
        n_estimators=300,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}

# =====================================================
# STEP 7: TRAIN AND EVALUATE MODELS
# =====================================================

results = []
trained_models = {}
predictions = {}

for name, model in models.items():

    print("\n====================================")
    print("TRAINING:", name)
    print("====================================")

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        y_prob = model.decision_function(X_test)
    else:
        y_prob = y_pred

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(
        y_test, y_pred, zero_division=0
    )
    recall = recall_score(
        y_test, y_pred, zero_division=0
    )
    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )
    auc = roc_auc_score(y_test, y_prob)

    print("Accuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1 Score :", round(f1, 4))
    print("ROC-AUC  :", round(auc, 4))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        target_names=["Genuine", "Fake"],
        zero_division=0
    ))

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": auc
    })

    trained_models[name] = model
    predictions[name] = y_pred

    # Confusion matrix

    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Genuine", "Fake"],
        yticklabels=["Genuine", "Fake"]
    )

    plt.title(name + " Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()

    safe_name = name.replace(" ", "_")

    plt.savefig(
        os.path.join(
            folder,
            safe_name + "_confusion_matrix.png"
        ),
        dpi=300
    )

    plt.close()

# =====================================================
# STEP 8: MODEL COMPARISON
# =====================================================

print("\n====================================")
print("FINAL MODEL COMPARISON")
print("====================================")

results_df = pd.DataFrame(results)

print(results_df.to_string(index=False))

results_df.to_csv(
    os.path.join(folder, "code2_model_comparison.csv"),
    index=False
)

# =====================================================
# STEP 9: PERFORMANCE GRAPH
# =====================================================

plt.figure(figsize=(6, 4))

results_df.set_index("Model")[
    ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
].plot(kind="bar", figsize=(11, 6))

plt.title("Advanced Model Performance Comparison")
plt.ylabel("Score")
plt.ylim(0, 1.05)
plt.xticks(rotation=20)
plt.tight_layout()

plt.savefig(
    os.path.join(folder, "code2_model_comparison.png"),
    dpi=300
)

plt.show()

# =====================================================
# STEP 10: SELECT BEST MODEL
# =====================================================

best_index = results_df["F1 Score"].idxmax()
best_name = results_df.loc[best_index, "Model"]

best_model = trained_models[best_name]

print("\nBEST MODEL:", best_name)

# =====================================================
# STEP 11: SAVE BEST MODEL AND PREPROCESSORS
# =====================================================

joblib.dump(
    {
        "model": best_model,
        "tfidf": tfidf,
        "scaler": scaler,
        "feature_columns": feature_columns
    },
    os.path.join(folder, "code2_best_job_fraud_model.pkl")
)

# =====================================================
# STEP 12: SAVE PREDICTIONS
# =====================================================

prediction_df = pd.DataFrame({
    "Actual_Label": y_test.values,
    "Predicted_Label": predictions[best_name]
})

prediction_df.to_csv(
    os.path.join(folder, "code2_best_predictions.csv"),
    index=False
)

# =====================================================
# FINAL SUMMARY
# =====================================================

print("\n====================================")
print("CODE 2 MODEL TRAINING COMPLETED")
print("====================================")

print("Best Model:", best_name)

print("\nGENERATED FILES:")
print("1. code2_model_comparison.csv")
print("2. code2_model_comparison.png")
print("3. code2_best_job_fraud_model.pkl")
print("4. code2_best_predictions.csv")
print("5. Confusion matrix images")
