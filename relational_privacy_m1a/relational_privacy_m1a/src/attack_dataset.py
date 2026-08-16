import numpy as np
import pandas as pd


def get_snp_columns(df: pd.DataFrame) -> list[str]:
    return sorted(
        [c for c in df.columns if c.startswith("SNP_")]
    )


def summarize_people(
    people: pd.DataFrame,
    snp_columns: list[str],
) -> np.ndarray:
    """
    Convert a set of exposed people into fixed-size attacker features.

    We intentionally do NOT expose:
    - person IDs
    - family IDs
    - target row
    - relationship labels

    The attacker only sees aggregate statistics of the exposed records.
    """
    values = people[snp_columns].to_numpy(dtype=float)

    return np.concatenate(
        [
            values.mean(axis=0),
            values.std(axis=0),
            values.min(axis=0),
            values.max(axis=0),
        ]
    )


def build_related_attack_dataset(df: pd.DataFrame):
    """For each family, expose the target's four relatives."""
    snp_columns = get_snp_columns(df)

    X = []
    y = []
    family_ids = []

    for family_id, family in df.groupby("family_id", sort=True):
        target = family[family["is_target"]].iloc[0]

        relatives = family[~family["is_target"]]

        X.append(summarize_people(relatives, snp_columns))
        y.append(int(target["sensitive_trait"]))
        family_ids.append(int(family_id))

    return np.asarray(X), np.asarray(y), np.asarray(family_ids)


def build_unrelated_attack_dataset(
    df: pd.DataFrame,
    seed: int = 42,
):
    """
    For each target family, expose four people randomly sampled
    from OTHER families.

    The number of exposed records is exactly the same as in the
    related condition.
    """
    rng = np.random.default_rng(seed)
    snp_columns = get_snp_columns(df)

    targets = (
        df[df["is_target"]]
        .sort_values("family_id")
        .reset_index(drop=True)
    )

    non_targets = df[~df["is_target"]].copy()

    X = []
    y = []
    family_ids = []

    for _, target in targets.iterrows():
        target_family = int(target["family_id"])

        candidates = non_targets[
            non_targets["family_id"] != target_family
        ]

        # One row per exposed person; four unrelated people.
        sampled_indices = rng.choice(
            candidates.index.to_numpy(),
            size=4,
            replace=False,
        )

        unrelated = candidates.loc[sampled_indices]

        X.append(summarize_people(unrelated, snp_columns))
        y.append(int(target["sensitive_trait"]))
        family_ids.append(target_family)

    return np.asarray(X), np.asarray(y), np.asarray(family_ids)
