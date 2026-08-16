import numpy as np
import pandas as pd

from src.config import N_FAMILIES, N_SNPS
from src.data_generation import generate_population
from src.attack_dataset import (
    build_related_attack_dataset,
    build_unrelated_attack_dataset,
)
from src.model import evaluate_attack


SEEDS = [42, 43, 44, 45, 46]


def run_one_seed(seed):

    print(f"Running seed {seed}...")

    population = generate_population(
        n_families=N_FAMILIES,
        n_snps=N_SNPS,
        seed=seed,
    )

    df = population.people

    # Related condition
    X_related, y_related, ids_related = (
        build_related_attack_dataset(df)
    )

    # Unrelated control condition
    X_unrelated, y_unrelated, ids_unrelated = (
        build_unrelated_attack_dataset(
            df,
            seed=seed,
        )
    )

    related_result = evaluate_attack(
        X_related,
        y_related,
        ids_related,
        seed=seed,
    )

    unrelated_result = evaluate_attack(
        X_unrelated,
        y_unrelated,
        ids_unrelated,
        seed=seed,
    )

    difference = (
        related_result.auc
        - unrelated_result.auc
    )

    return {
        "seed": seed,
        "related_auc": related_result.auc,
        "unrelated_auc": unrelated_result.auc,
        "difference": difference,
    }


def main():

    results = []

    for seed in SEEDS:
        result = run_one_seed(seed)
        results.append(result)

    results_df = pd.DataFrame(results)

    print("\n")
    print("=" * 70)
    print("ROBUSTNESS TEST RESULTS")
    print("=" * 70)

    print(
        results_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\n")
    print("=" * 70)
    print("AVERAGES")
    print("=" * 70)

    print(
        results_df[
            [
                "related_auc",
                "unrelated_auc",
                "difference",
            ]
        ].mean()
    )

    print("\n")
    print("Results:")
    print("experiments/robustness_test.py completed successfully.")


if __name__ == "__main__":
    main()