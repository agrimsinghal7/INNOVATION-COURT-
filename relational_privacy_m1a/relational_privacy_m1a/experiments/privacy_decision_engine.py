import json
import pandas as pd


SUMMARY_FILE = "results/robust_feature_removal_summary.csv"
DECISION_FILE = "results/privacy_decision.json"

# The application tells our system how much legitimate
# AI utility it must preserve.
MINIMUM_UTILITY = 0.80


def choose_intervention(results, minimum_utility):

    # Keep only interventions that preserve the required utility.
    valid = results[
        results["legitimate_utility_auc_mean"]
        >= minimum_utility
    ].copy()

    if valid.empty:
        return None

    # Among valid interventions:
    # 1. Choose the lowest privacy attack AUC.
    # 2. If tied, choose fewer removed SNPs.
    valid = valid.sort_values(
        by=[
            "privacy_attack_auc_mean",
            "snps_removed",
        ],
        ascending=[
            True,
            True,
        ],
    )

    return valid.iloc[0]


def main():

    print("=" * 70)
    print("STEP 13 — PRIVACY DECISION ENGINE")
    print("=" * 70)

    results = pd.read_csv(
        SUMMARY_FILE
    )

    decision = choose_intervention(
        results,
        MINIMUM_UTILITY,
    )

    print()
    print(
        f"Required minimum utility: "
        f"{MINIMUM_UTILITY:.2f}"
    )

    if decision is None:

        print()
        print("NO SAFE INTERVENTION FOUND")
        print(
            "No tested intervention preserves "
            "the required AI utility."
        )

        return

    snps_removed = int(
        decision["snps_removed"]
    )

    privacy_auc = float(
        decision["privacy_attack_auc_mean"]
    )

    privacy_std = float(
        decision["privacy_attack_auc_std"]
    )

    utility_auc = float(
        decision["legitimate_utility_auc_mean"]
    )

    utility_std = float(
        decision["legitimate_utility_auc_std"]
    )

    # ---------------------------------------------------------
    # The actual decision / action.
    # ---------------------------------------------------------

    action = {
        "minimum_required_utility": MINIMUM_UTILITY,
        "action": "REMOVE_ATTACK_RELEVANT_SNPS",
        "snps_to_remove": snps_removed,
        "expected_privacy_attack_auc": round(
            privacy_auc,
            4,
        ),
        "privacy_attack_auc_std": round(
            privacy_std,
            4,
        ),
        "expected_legitimate_utility_auc": round(
            utility_auc,
            4,
        ),
        "legitimate_utility_auc_std": round(
            utility_std,
            4,
        ),
        "decision_reason":
            "Selected the strongest tested privacy intervention "
            "that preserves the required legitimate AI utility.",
    }

    print()
    print("=" * 70)
    print("AUTOMATIC DECISION")
    print("=" * 70)

    print(
        f"Action                  : "
        f"{action['action']}"
    )

    print(
        f"SNPs to remove          : "
        f"{action['snps_to_remove']}"
    )

    print(
        f"Expected privacy AUC    : "
        f"{action['expected_privacy_attack_auc']:.4f}"
    )

    print(
        f"Expected utility AUC    : "
        f"{action['expected_legitimate_utility_auc']:.4f}"
    )

    print()
    print(
        "Decision:"
    )

    print(
        f"REMOVE {snps_removed} "
        f"ATTACK-RELEVANT SNPs"
    )

    # ---------------------------------------------------------
    # Save machine-readable decision.
    # ---------------------------------------------------------

    with open(
        DECISION_FILE,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            action,
            file,
            indent=4,
        )

    print()
    print(
        f"Decision saved to: "
        f"{DECISION_FILE}"
    )


if __name__ == "__main__":
    main()