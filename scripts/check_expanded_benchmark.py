"""Gate benchmark scoring on complete manifests and within-cohort pair review."""
import pandas as pd

from src.v2.expanded_experiment import ART, cross_group_candidates, read_features, review_gate


def main():
    development, benchmark = (
        pd.read_csv(ART / f"{scope}_manifest.csv", dtype={"group": str})
        for scope in ("development", "test")
    )
    for cohort in (development, benchmark):
        if cohort.sample_id.duplicated().any() or cohort.raw_sha256.duplicated().any():
            raise ValueError("Duplicate sample identity or original capture within a cohort")
    for field in ("sample_id", "group", "raw_sha256"):
        if set(development[field]) & set(benchmark[field]):
            raise ValueError(f"Shared {field} crosses development and benchmark")
    test = read_features(ART / "test_features.csv")
    review_gate(ART, "benchmark_internal", cross_group_candidates(test))
    print("Complete cohort identities, exact-source checks and within-benchmark pair review passed.")


if __name__ == "__main__":
    main()
