from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split


@dataclass
class AttackResult:
    auc: float
    y_test: np.ndarray
    probabilities: np.ndarray


def evaluate_attack(
    X: np.ndarray,
    y: np.ndarray,
    family_ids: np.ndarray,
    seed: int = 42,
    test_size: float = 0.30,
    trees: int = 400,
    min_samples_leaf: int = 3,
) -> AttackResult:

    # Critical: split by FAMILY, not individual rows.
    train_families, test_families = train_test_split(
        np.unique(family_ids),
        test_size=test_size,
        random_state=seed,
        stratify=y,
    )

    train_mask = np.isin(family_ids, train_families)
    test_mask = np.isin(family_ids, test_families)

    X_train = X[train_mask]
    X_test = X[test_mask]
    y_train = y[train_mask]
    y_test = y[test_mask]

    model = RandomForestClassifier(
        n_estimators=trees,
        min_samples_leaf=min_samples_leaf,
        random_state=seed,
        class_weight="balanced",
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]

    auc = roc_auc_score(y_test, probabilities)

    return AttackResult(
        auc=float(auc),
        y_test=y_test,
        probabilities=probabilities,
    )
