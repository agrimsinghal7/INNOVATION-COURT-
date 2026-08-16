import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .config import N_FAMILIES, N_SNPS, SEED
from .data_generation import generate_population
from .attack_dataset import (
    build_related_attack_dataset,
    build_unrelated_attack_dataset,
)
from .model import evaluate_attack


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)


def main():
    print("=" * 60)
    print("RELATIONAL PRIVACY — MILESTONE 1A")
    print("=" * 60)

    population = generate_population(
        n_families=N_FAMILIES,
        n_snps=N_SNPS,
        seed=SEED,
    )

    df = population.people

    population_path = RESULTS / "synthetic_population.csv"
    df.to_csv(population_path, index=False)

    print(f"Families: {N_FAMILIES}")
    print(f"SNP-like features: {N_SNPS}")
    print(f"Population rows: {len(df)}")
    print("Hidden target per family: YES")
    print()

    X_related, y_related, ids_related = build_related_attack_dataset(df)

    X_unrelated, y_unrelated, ids_unrelated = (
        build_unrelated_attack_dataset(df, seed=SEED)
    )

    related_result = evaluate_attack(
        X_related, y_related, ids_related, seed=SEED
    )

    unrelated_result = evaluate_attack(
        X_unrelated, y_unrelated, ids_unrelated, seed=SEED
    )

    difference = related_result.auc - unrelated_result.auc

    summary = {
        "experiment": "M1A",
        "families": N_FAMILIES,
        "snp_features": N_SNPS,
        "related_auc": related_result.auc,
        "unrelated_auc": unrelated_result.auc,
        "auc_difference": difference,
        "externality_demonstrated": bool(difference > 0.05),
        "note": (
            "The threshold is only an engineering signal for this prototype; "
            "it is not a statistical significance test."
        ),
    }

    with open(RESULTS / "m1a_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    pd.DataFrame(
        [
            {
                "condition": "related",
                "auc": related_result.auc,
            },
            {
                "condition": "unrelated",
                "auc": unrelated_result.auc,
            },
        ]
    ).to_csv(
        RESULTS / "attack_results.csv",
        index=False,
    )

    plt.figure(figsize=(7, 5))
    plt.bar(
        ["Unrelated", "Related"],
        [unrelated_result.auc, related_result.auc],
    )
    plt.ylabel("ROC-AUC")
    plt.title("M1A: Target inference using exposed people")
    plt.ylim(0.0, 1.0)
    plt.tight_layout()
    plt.savefig(RESULTS / "m1a_comparison.png", dpi=180)
    plt.close()

    print("RESULTS")
    print("-" * 60)
    print(f"Unrelated attack AUC : {unrelated_result.auc:.4f}")
    print(f"Related attack AUC   : {related_result.auc:.4f}")
    print(f"Difference           : {difference:+.4f}")
    print()
    print(
        "Externality demonstrated:",
        "YES" if difference > 0.05 else "NOT YET",
    )
    print()
    print(f"Results saved to: {RESULTS}")


if __name__ == "__main__":
    main()
