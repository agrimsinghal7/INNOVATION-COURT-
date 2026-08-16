import json
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src.config import N_FAMILIES, N_SNPS, SEED
from src.data_generation import generate_population
from src.attack_dataset import build_related_attack_dataset


DECISION_FILE = "results/privacy_decision.json"
VERIFICATION_FILE = "results/intervention_verification.json"


def get_attack_relevant_snps(df, seed):

    X, y, family_ids = build_related_attack_dataset(df)

    unique_families = np.unique(family_ids)

    train_families, _ = train_test_split(
        unique_families,
        test_size=0.30,
        random_state=seed,
        stratify=y,
    )

    train_mask = np.isin(
        family_ids,
        train_families,
    )

    model = RandomForestClassifier(
        n_estimators=400,
        min_samples_leaf=3,
        random_state=seed,
        class_weight="balanced",
        n_jobs=1,
    )

    model.fit(
        X[train_mask],
        y[train_mask],
    )

    feature_names = []

    for statistic in ["mean", "std", "min", "max"]:
        for i in range(1, N_SNPS + 1):
            feature_names.append(
                f"SNP_{i:03d}_{statistic}"
            )

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": model.feature_importances_,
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
        n_jobs=1,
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


def evaluate_legitimate_utility(
    df,
    snp_columns,
    seed,
):

    X = df[snp_columns].to_numpy(
        dtype=float
    )

    y = df["sensitive_trait"].to_numpy()

    family_ids = df["family_id"].to_numpy()

    unique_families = np.unique(
        family_ids
    )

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
        n_jobs=1,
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
    print("STEP 14 — VERIFY INTERVENTION")
    print("=" * 70)

    # ---------------------------------------------------------
    # 1. Read the automatic decision
    # ---------------------------------------------------------

    with open(
        DECISION_FILE,
        "r",
        encoding="utf-8",
    ) as file:
        decision = json.load(file)

    minimum_utility = float(
        decision["minimum_required_utility"]
    )

    snps_to_remove_count = int(
        decision["snps_to_remove"]
    )

    print()
    print(
        f"Automatic decision: "
        f"remove {snps_to_remove_count} SNPs"
    )

    print(
        f"Required utility: "
        f"{minimum_utility:.4f}"
    )

    # ---------------------------------------------------------
    # 2. Generate the same synthetic population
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

    # ---------------------------------------------------------
    # 3. Identify the exact SNPs selected for intervention
    # ---------------------------------------------------------

    ranked_snps = get_attack_relevant_snps(
        original_df,
        SEED,
    )

    selected_snps = ranked_snps[
        :snps_to_remove_count
    ]

    remaining_snps = [
        column
        for column in all_snp_columns
        if column not in selected_snps
    ]

    print()
    print("ACTUAL INTERVENTION")
    print("-" * 70)

    for snp in selected_snps:
        print(f"Removing: {snp}")

    # ---------------------------------------------------------
    # 4. Measure BEFORE intervention
    # ---------------------------------------------------------

    baseline_privacy = evaluate_privacy_attack(
        original_df,
        SEED,
    )

    baseline_utility = evaluate_legitimate_utility(
        original_df,
        all_snp_columns,
        SEED,
    )

    # ---------------------------------------------------------
    # 5. ACT — actually remove the selected SNPs
    # ---------------------------------------------------------

    protected_df = original_df[
        [
            "family_id",
            "person_type",
            "is_target",
            "sensitive_trait",
        ]
        + remaining_snps
    ].copy()

    # ---------------------------------------------------------
    # 6. VERIFY AFTER intervention
    # ---------------------------------------------------------

    protected_privacy = evaluate_privacy_attack(
        protected_df,
        SEED,
    )

    protected_utility = evaluate_legitimate_utility(
        protected_df,
        remaining_snps,
        SEED,
    )

    privacy_improvement = (
        baseline_privacy
        - protected_privacy
    )

    utility_loss = (
        baseline_utility
        - protected_utility
    )

    utility_requirement_passed = (
        protected_utility
        >= minimum_utility
    )

    privacy_improved = (
        protected_privacy
        < baseline_privacy
    )

    verification_passed = (
        privacy_improved
        and utility_requirement_passed
    )

    # ---------------------------------------------------------
    # 7. Print verification
    # ---------------------------------------------------------

    print()
    print("=" * 70)
    print("VERIFICATION RESULT")
    print("=" * 70)

    print()
    print("BEFORE INTERVENTION")
    print(
        f"Privacy attack AUC : "
        f"{baseline_privacy:.4f}"
    )
    print(
        f"Legitimate utility : "
        f"{baseline_utility:.4f}"
    )

    print()
    print("AFTER INTERVENTION")
    print(
        f"Privacy attack AUC : "
        f"{protected_privacy:.4f}"
    )
    print(
        f"Legitimate utility : "
        f"{protected_utility:.4f}"
    )

    print()
    print("CHANGES")
    print(
        f"Privacy improvement : "
        f"{privacy_improvement:+.4f}"
    )
    print(
        f"Utility loss        : "
        f"{utility_loss:+.4f}"
    )

    print()
    print(
        f"Privacy improved    : "
        f"{'YES' if privacy_improved else 'NO'}"
    )

    print(
        f"Utility requirement : "
        f"{'PASSED' if utility_requirement_passed else 'FAILED'}"
    )

    print()
    print("=" * 70)

    if verification_passed:
        print("FINAL VERIFICATION: PASSED")
    else:
        print("FINAL VERIFICATION: FAILED")

    print("=" * 70)

    # ---------------------------------------------------------
    # 8. Save machine-readable verification report
    # ---------------------------------------------------------

    verification = {
        "decision": decision,
        "selected_snps": selected_snps,
        "baseline_privacy_attack_auc": round(
            baseline_privacy,
            4,
        ),
        "protected_privacy_attack_auc": round(
            protected_privacy,
            4,
        ),
        "baseline_legitimate_utility_auc": round(
            baseline_utility,
            4,
        ),
        "protected_legitimate_utility_auc": round(
            protected_utility,
            4,
        ),
        "privacy_improvement": round(
            privacy_improvement,
            4,
        ),
        "utility_loss": round(
            utility_loss,
            4,
        ),
        "privacy_improved": privacy_improved,
        "utility_requirement_passed":
            utility_requirement_passed,
        "verification_passed":
            verification_passed,
    }

    with open(
        VERIFICATION_FILE,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            verification,
            file,
            indent=4,
        )

    print()
    print(
        f"Verification saved to: "
        f"{VERIFICATION_FILE}"
    )


if __name__ == "__main__":
    main()