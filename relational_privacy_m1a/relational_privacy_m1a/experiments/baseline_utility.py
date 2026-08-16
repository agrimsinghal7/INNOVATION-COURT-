import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src.config import N_FAMILIES, N_SNPS, SEED
from src.data_generation import generate_population


def main():

    print("=" * 70)
    print("STEP 10 — BASELINE AI UTILITY")
    print("=" * 70)

    # ---------------------------------------------------------
    # 1. Generate the same synthetic population
    # ---------------------------------------------------------

    population = generate_population(
        n_families=N_FAMILIES,
        n_snps=N_SNPS,
        seed=SEED,
    )

    df = population.people

    print(f"Families: {N_FAMILIES}")
    print(f"SNP-like features: {N_SNPS}")
    print(f"Population rows: {len(df)}")

    # ---------------------------------------------------------
    # 2. Select SNP features
    # ---------------------------------------------------------

    snp_columns = [
        column
        for column in df.columns
        if column.startswith("SNP_")
    ]

    X = df[snp_columns].to_numpy(dtype=float)

    y = df["sensitive_trait"].to_numpy()

    # ---------------------------------------------------------
    # 3. Split by family
    #
    # IMPORTANT:
    # People from the same family must not appear in both
    # training and testing sets.
    # ---------------------------------------------------------

    family_ids = df["family_id"].to_numpy()

    unique_families = np.unique(family_ids)

    train_families, test_families = train_test_split(
        unique_families,
        test_size=0.30,
        random_state=SEED,
        stratify=df.groupby("family_id")[
            "sensitive_trait"
        ].first().to_numpy(),
    )

    train_mask = np.isin(
        family_ids,
        train_families,
    )

    test_mask = np.isin(
        family_ids,
        test_families,
    )

    X_train = X[train_mask]
    X_test = X[test_mask]

    y_train = y[train_mask]
    y_test = y[test_mask]

    # ---------------------------------------------------------
    # 4. Train legitimate AI
    # ---------------------------------------------------------

    model = RandomForestClassifier(
        n_estimators=400,
        min_samples_leaf=3,
        random_state=SEED,
        class_weight="balanced",
        n_jobs=-1,
    )

    model.fit(
        X_train,
        y_train,
    )

    # ---------------------------------------------------------
    # 5. Evaluate legitimate AI
    # ---------------------------------------------------------

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    auc = roc_auc_score(
        y_test,
        probabilities,
    )

    print()
    print("=" * 70)
    print("BASELINE UTILITY RESULT")
    print("=" * 70)

    print(
        f"Legitimate AI ROC-AUC : {auc:.4f}"
    )

    print()
    print(
        "This value represents the utility of the "
        "legitimate AI before privacy intervention."
    )


if __name__ == "__main__":
    main()