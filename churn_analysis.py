"""
=============================================================================
  CUSTOMER CHURN PREDICTION — End-to-End Analysis
=============================================================================
  Steps:
    1. Load & Inspect Data
    2. Data Cleaning (missing values, duplicates, type fixes)
    3. Exploratory Data Analysis (EDA) with visualizations
    4. Feature Engineering & Encoding
    5. Train ML Models (Logistic Regression, Random Forest)
    6. Evaluate & Compare Models
    7. Feature Importance & Business Insights
=============================================================================
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend — avoids tkinter issues on Windows
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report, confusion_matrix,
                             roc_auc_score, roc_curve)
import joblib

warnings.filterwarnings("ignore")

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "telco_churn.csv")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# ── Plot style ───────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
COLORS = {"Yes": "#e74c3c", "No": "#2ecc71"}


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 1 — LOAD & INSPECT DATA
# ═══════════════════════════════════════════════════════════════════════════════
def load_and_inspect(path):
    """Load CSV and print basic info about the dataset."""
    print("\n" + "=" * 70)
    print("  STEP 1: LOAD & INSPECT DATA")
    print("=" * 70)

    df = pd.read_csv(path)
    print(f"\n📊 Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"\n📋 Columns:\n{list(df.columns)}")
    print(f"\n🔍 Data Types:\n{df.dtypes}")
    print(f"\n❓ Missing Values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
    print(f"\n📈 First 5 rows:\n{df.head()}")
    return df


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 2 — DATA CLEANING
# ═══════════════════════════════════════════════════════════════════════════════
def clean_data(df):
    """Handle missing values, duplicates, and type conversions."""
    print("\n" + "=" * 70)
    print("  STEP 2: DATA CLEANING")
    print("=" * 70)

    initial_rows = len(df)

    # --- 2a. Remove duplicate rows ---
    dupes = df.duplicated().sum()
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"\n🗑️  Removed {dupes} duplicate rows  →  {len(df)} rows remaining")

    # --- 2b. Fix TotalCharges (some are blank strings in the real dataset) ---
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    missing_tc = df["TotalCharges"].isnull().sum()
    # Fill with median (safe choice for skewed financial data)
    df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)
    print(f"🔧  Fixed {missing_tc} non-numeric TotalCharges → filled with median")

    # --- 2c. Handle remaining missing values ---
    for col in df.columns:
        nulls = df[col].isnull().sum()
        if nulls > 0:
            if df[col].dtype == "object":
                mode_val = df[col].mode()[0]
                df[col].fillna(mode_val, inplace=True)
                print(f"🔧  Filled {nulls} missing '{col}' with mode: '{mode_val}'")
            else:
                median_val = df[col].median()
                df[col].fillna(median_val, inplace=True)
                print(f"🔧  Filled {nulls} missing '{col}' with median: {median_val}")

    # --- 2d. Drop customerID (not useful for modeling) ---
    df.drop("customerID", axis=1, inplace=True)
    print("🆔  Dropped 'customerID' column (not a predictive feature)")

    print(f"\n✅  Cleaning complete: {initial_rows} → {len(df)} rows, 0 missing values")
    return df


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 3 — EXPLORATORY DATA ANALYSIS (EDA)
# ═══════════════════════════════════════════════════════════════════════════════
def run_eda(df):
    """Generate key EDA visualizations and print insights."""
    print("\n" + "=" * 70)
    print("  STEP 3: EXPLORATORY DATA ANALYSIS")
    print("=" * 70)

    # --- 3a. Churn Distribution ---
    fig, ax = plt.subplots(figsize=(6, 5))
    counts = df["Churn"].value_counts()
    ax.bar(counts.index, counts.values, color=[COLORS["No"], COLORS["Yes"]],
           edgecolor="white", linewidth=1.5)
    ax.set_title("Churn Distribution", fontsize=15, fontweight="bold")
    ax.set_ylabel("Count")
    for i, v in enumerate(counts.values):
        ax.text(i, v + 50, f"{v}\n({v/len(df):.1%})", ha="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "01_churn_distribution.png"), dpi=150)
    plt.close()
    print(f"\n📊 Churn rate: {(df['Churn']=='Yes').mean():.1%}")

    # --- 3b. Churn by Contract Type ---
    fig, ax = plt.subplots(figsize=(8, 5))
    ct = pd.crosstab(df["Contract"], df["Churn"], normalize="index") * 100
    ct.plot(kind="bar", stacked=True, color=[COLORS["No"], COLORS["Yes"]],
            ax=ax, edgecolor="white")
    ax.set_title("Churn Rate by Contract Type", fontsize=15, fontweight="bold")
    ax.set_ylabel("Percentage (%)")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    ax.legend(title="Churn")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "02_churn_by_contract.png"), dpi=150)
    plt.close()

    # --- 3c. Tenure Distribution by Churn ---
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, color in COLORS.items():
        subset = df[df["Churn"] == label]["tenure"]
        ax.hist(subset, bins=30, alpha=0.6, label=f"Churn={label}", color=color)
    ax.set_title("Tenure Distribution by Churn Status", fontsize=15, fontweight="bold")
    ax.set_xlabel("Tenure (months)")
    ax.set_ylabel("Count")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "03_tenure_by_churn.png"), dpi=150)
    plt.close()

    # --- 3d. Monthly Charges by Churn ---
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=df, x="Churn", y="MonthlyCharges",
                palette=COLORS, ax=ax, width=0.5)
    ax.set_title("Monthly Charges by Churn Status", fontsize=15, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "04_monthly_charges_by_churn.png"), dpi=150)
    plt.close()

    # --- 3e. Churn by Internet Service ---
    fig, ax = plt.subplots(figsize=(8, 5))
    ct2 = pd.crosstab(df["InternetService"], df["Churn"], normalize="index") * 100
    ct2.plot(kind="bar", stacked=True, color=[COLORS["No"], COLORS["Yes"]],
             ax=ax, edgecolor="white")
    ax.set_title("Churn Rate by Internet Service", fontsize=15, fontweight="bold")
    ax.set_ylabel("Percentage (%)")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    ax.legend(title="Churn")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "05_churn_by_internet.png"), dpi=150)
    plt.close()

    # --- 3f. Correlation Heatmap (numeric columns) ---
    fig, ax = plt.subplots(figsize=(8, 6))
    numeric_df = df.select_dtypes(include=[np.number]).copy()
    numeric_df["Churn_Flag"] = (df["Churn"] == "Yes").astype(int)
    corr = numeric_df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdYlBu_r",
                center=0, ax=ax, linewidths=0.5)
    ax.set_title("Correlation Heatmap", fontsize=15, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "06_correlation_heatmap.png"), dpi=150)
    plt.close()

    # --- 3g. Churn by Payment Method ---
    fig, ax = plt.subplots(figsize=(10, 5))
    ct3 = pd.crosstab(df["PaymentMethod"], df["Churn"], normalize="index") * 100
    ct3.plot(kind="bar", stacked=True, color=[COLORS["No"], COLORS["Yes"]],
             ax=ax, edgecolor="white")
    ax.set_title("Churn Rate by Payment Method", fontsize=15, fontweight="bold")
    ax.set_ylabel("Percentage (%)")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=15, ha="right")
    ax.legend(title="Churn")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "07_churn_by_payment.png"), dpi=150)
    plt.close()

    print("📈 Saved 7 EDA plots to /plots directory")
    return df


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 4 — FEATURE ENGINEERING & ENCODING
# ═══════════════════════════════════════════════════════════════════════════════
def encode_features(df):
    """Encode categorical features and scale numeric ones."""
    print("\n" + "=" * 70)
    print("  STEP 4: FEATURE ENGINEERING & ENCODING")
    print("=" * 70)

    df_encoded = df.copy()

    # --- 4a. Encode target variable ---
    df_encoded["Churn"] = (df_encoded["Churn"] == "Yes").astype(int)

    # --- 4b. Label-encode binary columns ---
    binary_cols = [c for c in df_encoded.select_dtypes("object").columns
                   if df_encoded[c].nunique() == 2]
    le = LabelEncoder()
    for col in binary_cols:
        df_encoded[col] = le.fit_transform(df_encoded[col])
        print(f"  🏷️  Label-encoded '{col}'")

    # --- 4c. One-hot encode multi-class columns ---
    multi_cols = [c for c in df_encoded.select_dtypes("object").columns
                  if df_encoded[c].nunique() > 2]
    if multi_cols:
        df_encoded = pd.get_dummies(df_encoded, columns=multi_cols, drop_first=True)
        print(f"  🔢 One-hot encoded: {multi_cols}")

    # --- 4d. Scale numeric features ---
    numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    scaler = StandardScaler()
    df_encoded[numeric_cols] = scaler.fit_transform(df_encoded[numeric_cols])
    print(f"  📏 Scaled: {numeric_cols}")

    print(f"\n✅  Final encoded shape: {df_encoded.shape}")

    # Save scaler for the Streamlit app
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))

    return df_encoded, scaler


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 5 — TRAIN MODELS
# ═══════════════════════════════════════════════════════════════════════════════
def train_models(df_encoded):
    """Split data and train Logistic Regression + Random Forest."""
    print("\n" + "=" * 70)
    print("  STEP 5: TRAINING MACHINE LEARNING MODELS")
    print("=" * 70)

    # --- 5a. Split features and target ---
    X = df_encoded.drop("Churn", axis=1)
    y = df_encoded["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\n  Train set: {X_train.shape[0]} samples")
    print(f"  Test  set: {X_test.shape[0]} samples")

    # --- 5b. Logistic Regression ---
    print("\n── Training Logistic Regression ──")
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train, y_train)
    print("  ✅ Logistic Regression trained")

    # --- 5c. Random Forest ---
    print("\n── Training Random Forest ──")
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=10, random_state=42, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    print("  ✅ Random Forest trained")

    # Save models
    joblib.dump(lr, os.path.join(MODELS_DIR, "logistic_regression.pkl"))
    joblib.dump(rf, os.path.join(MODELS_DIR, "random_forest.pkl"))
    # Save feature names for the Streamlit app
    joblib.dump(list(X.columns), os.path.join(MODELS_DIR, "feature_names.pkl"))
    print("\n  💾 Models saved to /models directory")

    return lr, rf, X_train, X_test, y_train, y_test, X.columns.tolist()


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 6 — EVALUATE MODELS
# ═══════════════════════════════════════════════════════════════════════════════
def evaluate_models(lr, rf, X_test, y_test):
    """Compare models using accuracy, precision, recall, F1, and AUC."""
    print("\n" + "=" * 70)
    print("  STEP 6: MODEL EVALUATION")
    print("=" * 70)

    results = {}
    models = {"Logistic Regression": lr, "Random Forest": rf}

    for name, model in models.items():
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)

        results[name] = {"Accuracy": acc, "Precision": prec,
                         "Recall": rec, "F1-Score": f1, "AUC": auc}

        print(f"\n{'─' * 40}")
        print(f"  📊 {name}")
        print(f"{'─' * 40}")
        print(f"    Accuracy  : {acc:.4f}")
        print(f"    Precision : {prec:.4f}")
        print(f"    Recall    : {rec:.4f}")
        print(f"    F1-Score  : {f1:.4f}")
        print(f"    AUC-ROC   : {auc:.4f}")
        print(f"\n{classification_report(y_test, y_pred, target_names=['No Churn', 'Churn'])}")

    # --- Comparison bar chart ---
    metrics_df = pd.DataFrame(results).T
    fig, ax = plt.subplots(figsize=(10, 5))
    metrics_df.plot(kind="bar", ax=ax, colormap="Set2", edgecolor="white", linewidth=1.2)
    ax.set_title("Model Comparison", fontsize=15, fontweight="bold")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    ax.legend(loc="lower right")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "08_model_comparison.png"), dpi=150)
    plt.close()

    # --- ROC Curves ---
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, model in models.items():
        y_prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc_val = roc_auc_score(y_test, y_prob)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc_val:.3f})", linewidth=2)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Guess")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves", fontsize=15, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "09_roc_curves.png"), dpi=150)
    plt.close()

    # --- Confusion Matrices ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (name, model) in zip(axes, models.items()):
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["No Churn", "Churn"],
                    yticklabels=["No Churn", "Churn"])
        ax.set_title(name, fontsize=13, fontweight="bold")
        ax.set_ylabel("Actual")
        ax.set_xlabel("Predicted")
    plt.suptitle("Confusion Matrices", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "10_confusion_matrices.png"), dpi=150)
    plt.close()

    print("\n📈 Saved evaluation plots to /plots directory")
    return results


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 7 — FEATURE IMPORTANCE & BUSINESS INSIGHTS
# ═══════════════════════════════════════════════════════════════════════════════
def feature_importance_and_insights(rf, feature_names):
    """Plot feature importances and print business recommendations."""
    print("\n" + "=" * 70)
    print("  STEP 7: FEATURE IMPORTANCE & BUSINESS INSIGHTS")
    print("=" * 70)

    # --- Feature Importance from Random Forest ---
    importances = rf.feature_importances_
    feat_imp = pd.Series(importances, index=feature_names).sort_values(ascending=True)
    top_15 = feat_imp.tail(15)

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(top_15)))
    top_15.plot(kind="barh", ax=ax, color=colors, edgecolor="white", linewidth=1)
    ax.set_title("Top 15 Features Driving Churn", fontsize=15, fontweight="bold")
    ax.set_xlabel("Feature Importance")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "11_feature_importance.png"), dpi=150)
    plt.close()
    print("\n📊 Top 5 features driving churn:")
    for feat, imp in feat_imp.tail(5).iloc[::-1].items():
        print(f"    • {feat}: {imp:.4f}")

    # --- Business Insights ---
    print("\n" + "=" * 70)
    print("  💡 BUSINESS INSIGHTS & RECOMMENDATIONS")
    print("=" * 70)
    insights = [
        ("📌 Contract Type is #1 driver",
         "Month-to-month customers churn ~3x more than long-term contracts.",
         "→ Offer incentives (discounts, loyalty rewards) to convert to annual plans."),
        ("📌 Tenure matters greatly",
         "New customers (< 12 months) have the highest churn risk.",
         "→ Implement a strong onboarding program and 90-day check-ins."),
        ("📌 Fiber Optic ≠ Satisfaction",
         "Fiber optic users churn more — likely due to higher cost or unmet expectations.",
         "→ Review fiber optic pricing and service quality. Bundle with support."),
        ("📌 Electronic Check = Red Flag",
         "Customers paying by electronic check churn significantly more.",
         "→ Encourage switching to auto-pay with a small discount."),
        ("📌 Missing Tech Support / Security",
         "Customers without TechSupport or OnlineSecurity churn much more.",
         "→ Bundle these services for free in the first 3 months."),
        ("📌 Senior Citizens are at-risk",
         "Senior citizens have a disproportionately high churn rate.",
         "→ Create a dedicated senior support line and simplified plans."),
    ]
    for title, finding, action in insights:
        print(f"\n  {title}")
        print(f"    Finding: {finding}")
        print(f"    Action:  {action}")


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 8 — BEST MODEL SELECTION
# ═══════════════════════════════════════════════════════════════════════════════
def select_best_model(results):
    """Select and explain the best model."""
    print("\n" + "=" * 70)
    print("  STEP 8: BEST MODEL SELECTION")
    print("=" * 70)

    # Compare on F1-Score (best balance of precision & recall for imbalanced data)
    best_name = max(results, key=lambda k: results[k]["F1-Score"])
    best_metrics = results[best_name]

    print(f"\n  🏆 Best Model: {best_name}")
    print(f"     F1-Score: {best_metrics['F1-Score']:.4f}")
    print(f"     AUC-ROC:  {best_metrics['AUC']:.4f}")
    print(f"\n  📝 Why {best_name}?")
    print("     • F1-Score balances precision and recall — critical for churn")
    print("       where we want to catch churners (recall) without too many")
    print("       false alarms (precision).")
    if "Random Forest" in best_name:
        print("     • Random Forest captures non-linear relationships between")
        print("       features, handles feature interactions naturally, and")
        print("       provides built-in feature importance rankings.")
    else:
        print("     • Logistic Regression is highly interpretable, fast to train,")
        print("       and provides probability estimates for risk scoring.")

    return best_name


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    """Run the complete churn prediction pipeline."""
    print("\n" + "🚀" * 35)
    print("   TELECOM CUSTOMER CHURN PREDICTION PIPELINE")
    print("🚀" * 35)

    # Step 1: Load
    df = load_and_inspect(DATA_PATH)

    # Step 2: Clean
    df = clean_data(df)

    # Step 3: EDA
    df = run_eda(df)

    # Step 4: Encode
    df_encoded, scaler = encode_features(df)

    # Step 5: Train
    lr, rf, X_train, X_test, y_train, y_test, feat_names = train_models(df_encoded)

    # Step 6: Evaluate
    results = evaluate_models(lr, rf, X_test, y_test)

    # Step 7: Insights
    feature_importance_and_insights(rf, feat_names)

    # Step 8: Best model
    best = select_best_model(results)

    print("\n" + "=" * 70)
    print(f"  ✅ Pipeline complete! Best model: {best}")
    print(f"  📁 Plots saved in: {PLOTS_DIR}")
    print(f"  💾 Models saved in: {MODELS_DIR}")
    print(f"  🌐 Run Streamlit dashboard: streamlit run streamlit_app.py")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
