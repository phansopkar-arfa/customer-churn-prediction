"""
=============================================================================
  TELECOM CUSTOMER CHURN DATASET GENERATOR
=============================================================================
  Generates a realistic synthetic telecom dataset modeled after the
  IBM Telco Customer Churn dataset. Includes demographics, account info,
  subscribed services, and churn status.

  Run this script FIRST to create `data/telco_churn.csv`.
=============================================================================
"""

import numpy as np
import pandas as pd
import os

# ── Set random seed for reproducibility ──────────────────────────────────────
np.random.seed(42)

# ── Configuration ────────────────────────────────────────────────────────────
NUM_CUSTOMERS = 7043  # Same size as the real IBM Telco dataset


def generate_dataset():
    """Generate a realistic telecom customer churn dataset."""

    print("🔧  Generating synthetic Telco Customer Churn dataset...")

    # ── 1. Customer IDs ──────────────────────────────────────────────────────
    customer_ids = [f"{i:04d}-{''.join(np.random.choice(list('ABCDEFGHIJKLMNOPQRSTUVWXYZ'), 5))}"
                    for i in range(1, NUM_CUSTOMERS + 1)]

    # ── 2. Demographics ─────────────────────────────────────────────────────
    gender = np.random.choice(["Male", "Female"], NUM_CUSTOMERS)
    senior_citizen = np.random.choice([0, 1], NUM_CUSTOMERS, p=[0.84, 0.16])
    partner = np.random.choice(["Yes", "No"], NUM_CUSTOMERS, p=[0.48, 0.52])
    dependents = np.random.choice(["Yes", "No"], NUM_CUSTOMERS, p=[0.30, 0.70])

    # ── 3. Account Information ───────────────────────────────────────────────
    # Tenure: months with the company (1–72)
    tenure = np.random.choice(range(0, 73), NUM_CUSTOMERS)

    # Contract type affects churn heavily
    contract = np.random.choice(
        ["Month-to-month", "One year", "Two year"],
        NUM_CUSTOMERS, p=[0.55, 0.21, 0.24]
    )

    paperless_billing = np.random.choice(["Yes", "No"], NUM_CUSTOMERS, p=[0.59, 0.41])

    payment_method = np.random.choice(
        ["Electronic check", "Mailed check", "Bank transfer (automatic)",
         "Credit card (automatic)"],
        NUM_CUSTOMERS, p=[0.34, 0.23, 0.22, 0.21]
    )

    # ── 4. Services ──────────────────────────────────────────────────────────
    phone_service = np.random.choice(["Yes", "No"], NUM_CUSTOMERS, p=[0.90, 0.10])
    multiple_lines = np.where(
        phone_service == "No", "No phone service",
        np.random.choice(["Yes", "No"], NUM_CUSTOMERS, p=[0.42, 0.58])
    )

    internet_service = np.random.choice(
        ["DSL", "Fiber optic", "No"],
        NUM_CUSTOMERS, p=[0.34, 0.44, 0.22]
    )

    # Services that depend on having internet
    internet_dependent_services = {}
    for service_name in ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                         "TechSupport", "StreamingTV", "StreamingMovies"]:
        values = np.where(
            internet_service == "No", "No internet service",
            np.random.choice(["Yes", "No"], NUM_CUSTOMERS, p=[0.35, 0.65])
        )
        internet_dependent_services[service_name] = values

    # ── 5. Monthly Charges ───────────────────────────────────────────────────
    # Base charge depends on services
    monthly_charges = np.round(np.where(
        internet_service == "Fiber optic",
        np.random.normal(80, 15, NUM_CUSTOMERS),
        np.where(
            internet_service == "DSL",
            np.random.normal(55, 12, NUM_CUSTOMERS),
            np.random.normal(25, 5, NUM_CUSTOMERS)
        )
    ), 2)
    monthly_charges = np.clip(monthly_charges, 18.25, 118.75)

    # ── 6. Total Charges = tenure × monthly (with some noise) ────────────────
    total_charges = np.round(tenure * monthly_charges + np.random.normal(0, 20, NUM_CUSTOMERS), 2)
    total_charges = np.clip(total_charges, 0, None)

    # ── 7. Churn Label (realistic probability model) ─────────────────────────
    # Higher churn for: month-to-month, short tenure, fiber optic,
    #                   electronic check, no tech support, senior citizens
    churn_prob = np.full(NUM_CUSTOMERS, 0.15)  # base churn rate ~26.5%

    churn_prob += np.where(contract == "Month-to-month", 0.20, -0.10)
    churn_prob += np.where(tenure < 12, 0.12, np.where(tenure > 48, -0.10, 0.0))
    churn_prob += np.where(internet_service == "Fiber optic", 0.08, -0.03)
    churn_prob += np.where(payment_method == "Electronic check", 0.06, -0.02)
    churn_prob += np.where(internet_dependent_services["TechSupport"] == "No", 0.04, -0.02)
    churn_prob += np.where(internet_dependent_services["OnlineSecurity"] == "No", 0.04, -0.02)
    churn_prob += np.where(senior_citizen == 1, 0.05, 0.0)
    churn_prob += np.where(monthly_charges > 70, 0.05, -0.02)
    churn_prob += np.where(dependents == "No", 0.03, -0.02)

    churn_prob = np.clip(churn_prob, 0.02, 0.95)
    churn = np.where(np.random.random(NUM_CUSTOMERS) < churn_prob, "Yes", "No")

    # ── 8. Assemble the DataFrame ────────────────────────────────────────────
    df = pd.DataFrame({
        "customerID": customer_ids,
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": internet_dependent_services["OnlineSecurity"],
        "OnlineBackup": internet_dependent_services["OnlineBackup"],
        "DeviceProtection": internet_dependent_services["DeviceProtection"],
        "TechSupport": internet_dependent_services["TechSupport"],
        "StreamingTV": internet_dependent_services["StreamingTV"],
        "StreamingMovies": internet_dependent_services["StreamingMovies"],
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        "Churn": churn,
    })

    # ── 9. Inject realistic imperfections ────────────────────────────────────
    # a) Convert some TotalCharges to strings with blanks (mimics real dataset)
    blank_indices = df[df["tenure"] == 0].index[:11]
    df.loc[blank_indices, "TotalCharges"] = " "

    # b) Add ~30 duplicate rows
    dup_indices = np.random.choice(df.index, 30, replace=False)
    df = pd.concat([df, df.loc[dup_indices]], ignore_index=True)

    # c) Inject ~50 missing values in random columns
    for col in ["OnlineSecurity", "TechSupport", "StreamingTV", "MonthlyCharges"]:
        missing_idx = np.random.choice(df.index, 12, replace=False)
        df.loc[missing_idx, col] = np.nan

    # ── 10. Save to CSV ─────────────────────────────────────────────────────
    output_path = os.path.join(os.path.dirname(__file__), "data", "telco_churn.csv")
    df.to_csv(output_path, index=False)
    print(f"✅  Dataset saved to {output_path}")
    print(f"    Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"    Churn rate: {(df['Churn'] == 'Yes').mean():.1%}")

    return df


if __name__ == "__main__":
    generate_dataset()
