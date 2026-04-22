# 📊 Telecom Customer Churn Prediction

An end-to-end Data Science project that predicts customer churn for a telecom company using machine learning, with clear business insights and an interactive Streamlit dashboard.

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
python -m pip install -r requirements.txt

# 2. Generate the dataset
python -X utf8 generate_dataset.py

# 3. Run the full analysis pipeline
python -X utf8 churn_analysis.py

# 4. Launch the Streamlit dashboard
streamlit run streamlit_app.py
```

---

## 📁 Project Structure

```
churn-prediction/
├── generate_dataset.py     # Generates realistic synthetic telecom churn data
├── churn_analysis.py       # Full ML pipeline (clean → EDA → train → evaluate)
├── streamlit_app.py        # Interactive prediction dashboard
├── requirements.txt        # Python dependencies
├── README.md
├── data/
│   └── telco_churn.csv     # Generated dataset (7,043 customers)
├── plots/                  # 11 EDA and evaluation visualizations
│   ├── 01_churn_distribution.png
│   ├── 02_churn_by_contract.png
│   ├── ...
│   └── 11_feature_importance.png
└── models/                 # Trained model artifacts
    ├── logistic_regression.pkl
    ├── random_forest.pkl
    ├── scaler.pkl
    └── feature_names.pkl
```

---

## 📋 Pipeline Steps

| Step | Description |
|------|-------------|
| **1. Load & Inspect** | Load CSV, check shape, types, missing values |
| **2. Data Cleaning** | Remove duplicates, fix types, handle nulls |
| **3. EDA** | 7 visualizations with churn insights |
| **4. Feature Engineering** | Label + one-hot encoding, scaling |
| **5. Model Training** | Logistic Regression & Random Forest |
| **6. Evaluation** | Accuracy, Precision, Recall, F1, AUC-ROC |
| **7. Feature Importance** | Top churn drivers identified |
| **8. Model Selection** | Best model chosen with rationale |

---

## 💡 Key Business Insights

1. **Month-to-month contracts** are the #1 churn driver (~3× higher churn)
2. **New customers** (< 12 months tenure) are most at risk
3. **Fiber optic** users churn despite paying more — satisfaction gap
4. **Electronic check** payers have significantly higher churn
5. **No Tech Support / Online Security** = high churn risk
6. **Senior citizens** churn at disproportionately high rates

---

## 🛠️ Tech Stack

- **Python** (Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn)
- **Streamlit** for the interactive dashboard
- **Joblib** for model serialization
