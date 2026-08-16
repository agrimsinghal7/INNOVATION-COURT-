from dataclasses import dataclass
import numpy as np
import pandas as pd

from .config import (
    N_FAMILIES,
    N_SNPS,
    N_TRAIT_SNPS,
    SEED,
)


@dataclass
class SyntheticPopulation:
    people: pd.DataFrame
    family_members: dict


def sample_founder_genotype(rng: np.random.Generator, n_snps: int) -> np.ndarray:
    """Generate a diploid genotype: 0, 1, or 2 copies of an allele."""
    # Moderate allele frequency makes the synthetic population non-trivial.
    allele_frequency = rng.uniform(0.20, 0.40, size=n_snps)
    return rng.binomial(2, allele_frequency)


def inherit_snp(parent_a: int, parent_b: int, rng: np.random.Generator) -> int:
    """Simple Mendelian-style inheritance: one allele from each parent."""
    allele_from_a = rng.binomial(1, parent_a / 2.0)
    allele_from_b = rng.binomial(1, parent_b / 2.0)
    return int(allele_from_a + allele_from_b)


def create_child(
    father: np.ndarray,
    mother: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    return np.array(
        [
            inherit_snp(father[i], mother[i], rng)
            for i in range(len(father))
        ],
        dtype=np.int8,
    )


def synthetic_sensitive_trait(
    genotype: np.ndarray,
    rng: np.random.Generator,
    n_trait_snps: int,
) -> int:
    """
    Synthetic binary trait.

    This is deliberately NOT a biological disease model.
    It is only a mathematical label for the privacy experiment.
    """
    score = genotype[:n_trait_snps].sum()
    score = score + rng.normal(0.0, 1.0)
    threshold = n_trait_snps * 0.95
    return int(score >= threshold)


def generate_population(
    n_families: int = N_FAMILIES,
    n_snps: int = N_SNPS,
    seed: int = SEED,
) -> SyntheticPopulation:
    rng = np.random.default_rng(seed)

    rows = []
    family_members = {}

    for family_id in range(n_families):
        father = sample_founder_genotype(rng, n_snps)
        mother = sample_founder_genotype(rng, n_snps)

        people = {
            "father": father,
            "mother": mother,
        }

        for child_number in range(1, 4):
            people[f"child_{child_number}"] = create_child(
                father, mother, rng
            )

        # Exactly one hidden target per family.
        target_name = "child_1"

        family_members[family_id] = {
            "target": target_name,
            "relatives": [
                "father",
                "mother",
                "child_2",
                "child_3",
            ],
        }

        for person_type, genotype in people.items():
            row = {
                "family_id": family_id,
                "person_type": person_type,
                "is_target": person_type == target_name,
                "sensitive_trait": synthetic_sensitive_trait(
                    genotype, rng, N_TRAIT_SNPS
                ),
            }

            for snp_idx, value in enumerate(genotype, start=1):
                row[f"SNP_{snp_idx:03d}"] = int(value)

            rows.append(row)

    people_df = pd.DataFrame(rows)

    return SyntheticPopulation(
        people=people_df,
        family_members=family_members,
    )


def save_population(population: SyntheticPopulation, path: str) -> None:
    population.people.to_csv(path, index=False)
