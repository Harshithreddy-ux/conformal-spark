"""Leakage, coverage, nesting, and calib_pool size tests for splits (T1.4)."""
from __future__ import annotations

import importlib.util
from collections import defaultdict
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("make_splits", ROOT / "scripts" / "make_splits.py")
make_splits = importlib.util.module_from_spec(_spec)
assert _spec and _spec.loader
_spec.loader.exec_module(make_splits)


def _synthetic_queries() -> dict[str, list[dict[str, object]]]:
    """Synthetic fixture queries solely for unit testing split invariants (is_fixture=true)."""
    out: dict[str, list[dict[str, object]]] = {"tpch": []}
    for t in range(1, 23):  # 22 templates
        for sf in (1, 10):
            for v in range(5):
                out["tpch"].append(
                    {
                        "dataset": "tpch",
                        "sf": sf,
                        "query_id": f"q{t}",
                        "variant": v,
                        "template_id": str(t),
                        "split_group": f"tpch:{t}",
                        "query_uid": f"tpch-sf{sf}-q{t}-v{v}",
                        "is_fixture": True,
                    }
                )
    return out


def test_no_leakage_full_coverage_and_nested_k() -> None:
    rows = make_splits.build_splits(_synthetic_queries(), seed=2026, n_folds=5, val_fraction=0.15, reps=5, max_k=20)
    test_appearances: dict[str, int] = defaultdict(int)

    for f in range(5):
        fold_rows = [r for r in rows if r["fold"] == f]
        roles_by_group: dict[str, set[str]] = defaultdict(set)
        for r in fold_rows:
            roles_by_group[str(r["split_group"])].add(str(r["role"]))

        for g, roles in roles_by_group.items():
            assert len(roles) == 1, f"Fold {f} leakage: {g} appears in {roles}"
            if roles == {"test"}:
                test_appearances[g] += 1

        # Verify K=5 ⊂ K=10 ⊂ K=20 for each rep
        for rep in range(5):
            rep_calib = [r for r in fold_rows if r["role"] == "calib_pool" and r["calib_rep"] == rep]
            assert len(rep_calib) >= 20
            ranked = {int(r["calib_rank"]): str(r["query_uid"]) for r in rep_calib if r["calib_rank"] != ""}
            assert len(ranked) == 20
            assert set(range(1, 21)) == set(ranked.keys())
            k5 = {ranked[i] for i in range(1, 6)}
            k10 = {ranked[i] for i in range(1, 11)}
            k20 = {ranked[i] for i in range(1, 21)}
            assert k5 < k10 < k20

    # Every template is in test exactly once across the 5 folds
    assert len(test_appearances) == 22
    assert all(c == 1 for c in test_appearances.values())


def test_fails_loudly_when_calib_pool_too_small() -> None:
    tiny = {"job": []}
    for t in range(1, 11):  # 10 templates -> ~2 per fold (<20 queries)
        tiny["job"].append(
            {
                "dataset": "job",
                "sf": 50,
                "query_id": f"{t}a",
                "variant": 0,
                "template_id": str(t),
                "split_group": f"job:{t}",
                "query_uid": f"job-sf50-{t}a-v0",
                "is_fixture": True,
            }
        )
    with pytest.raises(RuntimeError, match="calib_pool"):
        make_splits.build_splits(tiny, seed=2026, n_folds=5, val_fraction=0.15, reps=5, max_k=20)
