import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src.config import N_FAMILIES, N_SNPS
from src.data_generation import generate_population
from src.attack_dataset import build_related_attack_dataset


SEEDS = [42, 43, 44, 45, 46]

REMOVAL_LEVELS = [0, 1, 2, 3, 5, 10]


def get_attack_relevant_snps(df, seed):

    X, y, family_ids = build_related_attack_dataset(df)

    unique_families = np.unique(family_ids)

    train_families, test_families = train_test_split(
        unique_families,
        test_size=0.30,
        random_state=seed,
        stratify=y,
    )

    train_mask = np.isin(family_ids, train_families)

    X_train = X[train_mask]
    y_train = y[train_mask]

    model = RandomForestClassifier(
        n_estimators=400,
        min_samples_leaf=3,
        random_state=seed,
        class_weight="balanced",
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    # The attack dataset contains:
    # mean, std, min, max for every SNP.
    importance = model.feature_importances_

    feature_names = []

    for statistic in ["mean", "std", "min", "max"]:
        for i in range(1, N_SNPS + 1):
            feature_names.append(
                f"SNP_{i:03d}_{statistic}"
            )

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importance,
    })

    importance_df["snp"] = (
        importance_df["feature"]
        .str.extract(r"(SNP_\d+)")[0]
    )

    snp_importance = (
        importance_df
        .groupby("snp")["importance"]
        .sum()
        .sort_values(ascending=False)
    )

    return list(snp_importance.index)


def evaluate_privacy_attack(df, seed):

    X, y, family_ids = build_related_attack_dataset(df)

    unique_families = np.unique(family_ids)

    train_families, test_families = train_test_split(
        unique_families,
        test_size=0.30,
        random_state=seed,
        stratify=y,
    )

    train_mask = np.isin(
        family_ids,
        train_families,
    )

    test_mask = np.isin(
        family_ids,
        test_families,
    )

    model = RandomForestClassifier(
        n_estimators=400,
        min_samples_leaf=3,
        random_state=seed,
        class_weight="balanced",
        n_jobs=-1,
    )

    model.fit(
        X[train_mask],
        y[train_mask],
    )

    probabilities = model.predict_proba(
        X[test_mask]
    )[:, 1]

    return roc_auc_score(
        y[test_mask],
        probabilities,
    )


def evaluate_legitimate_utility(df, snp_columns, seed):

    X = df[snp_columns].to_numpy(dtype=float)

    y = df["sensitive_trait"].to_numpy()

    family_ids = df["family_id"].to_numpy()

    unique_families = np.unique(family_ids)

    train_families, test_families = train_test_split(
        unique_families,
        test_size=0.30,
        random_state=seed,
        stratify=(
            df.groupby("family_id")[
                "sensitive_trait"
            ].first().to_numpy()
        ),
    )

    train_mask = np.isin(
        family_ids,
        train_families,
    )

    test_mask = np.isin(
        family_ids,
        test_families,
    )

    model = RandomForestClassifier(
        n_estimators=400,
        min_samples_leaf=3,
        random_state=seed,
        class_weight="balanced",
        n_jobs=-1,
    )

    model.fit(
        X[train_mask],
        y[train_mask],
    )

    probabilities = model.predict_proba(
        X[test_mask]
    )[:, 1]

    return roc_auc_score(
        y[test_mask],
        probabilities,
    )


def main():

    print("=" * 70)
    print("STEP 12 — ROBUST PRIVACY / UTILITY EVALUATION")
    print("=" * 70)

    all_results = []

    for seed in SEEDS:

        print()
        print("-" * 70)
        print(f"SEED {seed}")
        print("-" * 70)

        # -----------------------------------------------------
        # Generate a fresh population for this seed.
        # -----------------------------------------------------

        population = generate_population(
            n_families=N_FAMILIES,
            n_snps=N_SNPS,
            seed=seed,
        )

        original_df = population.people.copy()

        all_snp_columns = [
            column
            for column in original_df.columns
            if column.startswith("SNP_")
        ]

        # -----------------------------------------------------
        # Find attack-relevant SNPs for THIS seed.
        # -----------------------------------------------------

        top_snps = get_attack_relevant_snps(
            original_df,
            seed,
        )

        print(
            "Top 5 attack-relevant SNPs:",
            ", ".join(top_snps[:5]),
        )

        # -----------------------------------------------------
        # Test each removal level.
        # -----------------------------------------------------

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

            privacy_auc = evaluate_privacy_attack(
                protected_df,
                seed,
            )

            utility_auc = evaluate_legitimate_utility(
                protected_df,
                remaining_snps,
                seed,
            )

            all_results.append({
                "seed": seed,
                "snps_removed": number_to_remove,
                "privacy_attack_auc": privacy_auc,
                "legitimate_utility_auc": utility_auc,
            })

            print(
                f"Removed {number_to_remove:2d} | "
                f"Privacy AUC: {privacy_auc:.4f} | "
                f"Utility AUC: {utility_auc:.4f}"
            )

    # ---------------------------------------------------------
    # Save all individual experiments.
    # ---------------------------------------------------------

    results_df = pd.DataFrame(all_results)

    results_df.to_csv(
        "results/robust_feature_removal.csv",
        index=False,
    )

    # ---------------------------------------------------------
    # Calculate averages and standard deviations.
    # ---------------------------------------------------------

    summary_df = (
        results_df
        .groupby("snps_removed")
        .agg(
            privacy_attack_auc_mean=(
                "privacy_attack_auc",
                "mean",
            ),
            privacy_attack_auc_std=(
                "privacy_attack_auc",
                "std",
            ),
            legitimate_utility_auc_mean=(
                "legitimate_utility_auc",
                "mean",
            ),
            legitimate_utility_auc_std=(
                "legitimate_utility_auc",
                "std",
            ),
        )
        .reset_index()
    )

    summary_df.to_csv(
        "results/robust_feature_removal_summary.csv",
        index=False,
    )

    # ---------------------------------------------------------
    # Print final summary.
    # ---------------------------------------------------------

    print()
    print("=" * 70)
    print("ROBUSTNESS SUMMARY")
    print("=" * 70)

    print(
        summary_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print()
    print("Saved:")
    print("results/robust_feature_removal.csv")
    print("results/robust_feature_removal_summary.csv")


if __name__ == "__main__":
    main()