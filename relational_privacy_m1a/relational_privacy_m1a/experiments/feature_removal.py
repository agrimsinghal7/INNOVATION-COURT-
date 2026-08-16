import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src.config import N_FAMILIES, N_SNPS, SEED
from src.data_generation import generate_population
from src.attack_dataset import (
    build_related_attack_dataset,
)


# How many of the most attack-relevant SNPs we will remove.
REMOVAL_LEVELS = [0, 1, 2, 3, 5, 10]


def get_top_attack_snps():

    importance_path = "results/feature_importance.csv"

    importance_df = pd.read_csv(
        importance_path
    )

    # Convert:
    # SNP_008_mean
    # SNP_008_min
    # SNP_008_max
    #
    # into:
    # SNP_008

    importance_df["snp"] = (
        importance_df["feature"]
        .str.extract(r"(SNP_\d+)")
        [0]
    )

    # Combine the importance of mean/std/min/max
    # for the same underlying SNP.
    snp_importance = (
        importance_df
        .groupby("snp")["importance"]
        .sum()
        .sort_values(ascending=False)
    )

    return snp_importance


def evaluate_legitimate_utility(
    df,
    snp_columns,
):

    X = df[snp_columns].to_numpy(
        dtype=float
    )

    y = df["sensitive_trait"].to_numpy()

    family_ids = df["family_id"].to_numpy()

    unique_families = np.unique(
        family_ids
    )

    # Split families, not individual people.
    train_families, test_families = (
        train_test_split(
            unique_families,
            test_size=0.30,
            random_state=SEED,
            stratify=(
                df.groupby("family_id")[
                    "sensitive_trait"
                ].first().to_numpy()
            ),
        )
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

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    return roc_auc_score(
        y_test,
        probabilities,
    )


def evaluate_privacy_attack(
    df,
):

    X, y, family_ids = (
        build_related_attack_dataset(df)
    )

    unique_families = np.unique(
        family_ids
    )

    train_families, test_families = (
        train_test_split(
            unique_families,
            test_size=0.30,
            random_state=SEED,
            stratify=y,
        )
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

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    return roc_auc_score(
        y_test,
        probabilities,
    )


def main():

    print("=" * 70)
    print("STEP 11 — PRIVACY / UTILITY FEATURE REMOVAL")
    print("=" * 70)

    # ---------------------------------------------------------
    # 1. Load the previously generated attack importance
    # ---------------------------------------------------------

    attack_importance = (
        get_top_attack_snps()
    )

    top_snps = list(
        attack_importance.index
    )

    print("\nTop attack-relevant SNPs:")

    for rank, snp in enumerate(
        top_snps[:10],
        start=1,
    ):
        print(
            f"{rank:2d}. {snp}"
        )

    # ---------------------------------------------------------
    # 2. Generate synthetic population
    # ---------------------------------------------------------

    population = generate_population(
        n_families=N_FAMILIES,
        n_snps=N_SNPS,
        seed=SEED,
    )

    original_df = population.people.copy()

    all_snp_columns = [
        column
        for column in original_df.columns
        if column.startswith("SNP_")
    ]

    results = []

    # ---------------------------------------------------------
    # 3. Test different removal levels
    # ---------------------------------------------------------

    for number_to_remove in REMOVAL_LEVELS:

        snps_to_remove = set(
            top_snps[:number_to_remove]
        )

        remaining_snps = [
            column
            for column in all_snp_columns
            if column not in snps_to_remove
        ]

        protected_df = original_df[
            [
                "family_id",
                "person_type",
                "is_target",
                "sensitive_trait",
            ]
            + remaining_snps
        ].copy()

        # Privacy attack after removal
        privacy_auc = (
            evaluate_privacy_attack(
                protected_df
            )
        )

        # Legitimate AI utility after removal
        utility_auc = (
            evaluate_legitimate_utility(
                protected_df,
                remaining_snps,
            )
        )

        results.append(
            {
                "snps_removed": number_to_remove,
                "privacy_attack_auc": privacy_auc,
                "legitimate_utility_auc": utility_auc,
            }
        )

        print()
        print(
            f"Removed SNPs: {number_to_remove}"
        )
        print(
            f"Privacy attack AUC : "
            f"{privacy_auc:.4f}"
        )
        print(
            f"Legitimate utility : "
            f"{utility_auc:.4f}"
        )

    # ---------------------------------------------------------
    # 4. Save results
    # ---------------------------------------------------------

    results_df = pd.DataFrame(
        results
    )

    results_df.to_csv(
        "results/feature_removal_results.csv",
        index=False,
    )

    print()
    print("=" * 70)
    print("FEATURE REMOVAL RESULTS")
    print("=" * 70)

    print(
        results_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print()
    print(
        "Saved:"
        " results/feature_removal_results.csv"
    )


if __name__ == "__main__":
    main()