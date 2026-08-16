import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from src.config import N_FAMILIES, N_SNPS, SEED
from src.data_generation import generate_population
from src.attack_dataset import build_related_attack_dataset


def main():

    print("=" * 70)
    print("STEP 9 — FEATURE IMPORTANCE")
    print("=" * 70)

    # Generate the same synthetic population
    population = generate_population(
        n_families=N_FAMILIES,
        n_snps=N_SNPS,
        seed=SEED,
    )

    df = population.people

    # Build the related-family attack dataset
    X, y, family_ids = build_related_attack_dataset(df)

    # Split by family
    unique_families = np.unique(family_ids)

    train_families, test_families = train_test_split(
        unique_families,
        test_size=0.30,
        random_state=SEED,
        stratify=y,
    )

    train_mask = np.isin(family_ids, train_families)
    test_mask = np.isin(family_ids, test_families)

    X_train = X[train_mask]
    X_test = X[test_mask]

    y_train = y[train_mask]
    y_test = y[test_mask]

    # Train attacker
    model = RandomForestClassifier(
        n_estimators=400,
        min_samples_leaf=3,
        random_state=SEED,
        class_weight="balanced",
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    # IMPORTANT:
    # Our attack dataset contains four statistics
    # for every SNP:
    #
    # mean
    # std
    # min
    # max
    #
    # Therefore total features = N_SNPS * 4.

    feature_names = []

    for statistic in ["mean", "std", "min", "max"]:
        for i in range(1, N_SNPS + 1):
            feature_names.append(
                f"SNP_{i:03d}_{statistic}"
            )

    importance = model.feature_importances_

    results = pd.DataFrame({
        "feature": feature_names,
        "importance": importance,
    })

    results = results.sort_values(
        "importance",
        ascending=False,
    )

    print("\nTop 15 features used by attacker:\n")

    print(
        results.head(15).to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    results.to_csv(
        "results/feature_importance.csv",
        index=False,
    )

    print("\n")
    print("Saved:")
    print("results/feature_importance.csv")


if __name__ == "__main__":
    main()