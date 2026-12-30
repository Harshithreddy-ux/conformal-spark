"""Unit tests for hint injection and plan parsing/normalization (T1.5)."""
from __future__ import annotations

from bd04.plan_extractor.candidates import inject_join_hint
from bd04.plan_extractor.parse import (
    build_resources_dict,
    compute_normalized_plan_string,
    normalize_node_text,
    plan_id_from_nodes,
)
from bd04.common import config


def test_inject_join_hint_merge() -> None:
    sql = "SELECT a.id, b.val FROM orders a JOIN lineitem b ON a.o_orderkey = b.l_orderkey"
    hinted = inject_join_hint(sql, "MERGE")
    assert "/*+ MERGE(a, b) */" in hinted or "/*+ MERGE(a,b) */" in hinted


def test_inject_join_hint_none_is_noop() -> None:
    sql = "SELECT * FROM orders"
    assert inject_join_hint(sql, None) == sql


def test_normalize_node_text_strips_expr_and_plan_ids() -> None:
    raw = "SortMergeJoin [o_orderkey#123], [l_orderkey#456], Inner  plan_id=78"
    assert normalize_node_text(raw) == "SortMergeJoin [o_orderkey], [l_orderkey], Inner"


def test_normalize_node_text_stabilizes_filter_ellipsis_across_expr_id_widths() -> None:
    a = "FileScan parquet orders DataFilters: [isnotnull(o_orderdate#9), isnotnull(o_..., Format: Parquet"
    b = "FileScan parquet orders DataFilters: [isnotnull(o_orderdate#1023), isnotnull..., Format: Parquet"
    assert normalize_node_text(a) == normalize_node_text(b)


def test_plan_id_deterministic_and_sensitive_to_operator() -> None:
    nodes_a = [
        {"idx": 0, "op": "FileScan", "text": "FileScan orders", "children": []},
        {"idx": 1, "op": "FileScan", "text": "FileScan lineitem", "children": []},
        {"idx": 2, "op": "SortMergeJoin", "text": "SortMergeJoin", "children": [0, 1]},
    ]
    nodes_b = [
        {"idx": 0, "op": "FileScan", "text": "FileScan orders", "children": []},
        {"idx": 1, "op": "FileScan", "text": "FileScan lineitem", "children": []},
        {"idx": 2, "op": "BroadcastHashJoin", "text": "BroadcastHashJoin", "children": [0, 1]},
    ]
    assert plan_id_from_nodes(nodes_a) == plan_id_from_nodes(nodes_a)
    assert plan_id_from_nodes(nodes_a) != plan_id_from_nodes(nodes_b)
    norm = compute_normalized_plan_string(nodes_a)
    assert norm.startswith("0|SortMergeJoin\n1|FileScan orders\n1|FileScan lineitem")


def test_build_resources_dict_matches_features_order() -> None:
    hw_cfg = config.load("configs/hw_source.yaml")
    feat_cfg = config.load("configs/features.yaml")
    res = build_resources_dict(hw_cfg, "S1", data_size_gb=1.0)
    assert list(res.keys()) == feat_cfg["res_order"]
    assert res["storage_is_nvme"] == 1.0
    assert res["total_cores"] == 8.0


def test_parse_jvm_plan_toggles_and_restores_cbo() -> None:
    """Ensure parse_jvm_plan enables cbo only during stats reads and restores prior state."""
    from bd04.plan_extractor.parse import parse_jvm_plan

    state = {"cbo": "false", "invalidations": 0}

    class _FakeSQLConf:
        def getConfString(self, key: str) -> str:
            assert key == "spark.sql.cbo.enabled"
            return state["cbo"]

        def setConfString(self, key: str, val: str) -> None:
            assert key == "spark.sql.cbo.enabled"
            state["cbo"] = val

    class _FakeJVM:
        class org:
            class apache:
                class spark:
                    class sql:
                        class internal:
                            class SQLConf:
                                @staticmethod
                                def get():
                                    return _FakeSQLConf()

    class _FakeOpt:
        def __init__(self, val):
            self._val = val

        def isDefined(self) -> bool:
            return self._val is not None

        def get(self):
            return self._val

    class _FakeStats:
        def __init__(self, cbo_on: bool):
            self._cbo_on = cbo_on

        def sizeInBytes(self):
            return 1024

        def rowCount(self):
            return _FakeOpt(100 if self._cbo_on else None)

    class _FakeLogical:
        def invalidateStatsCache(self) -> None:
            state["invalidations"] += 1

        def stats(self):
            return _FakeStats(state["cbo"] == "true")

    class _FakeSeq:
        def __init__(self, items):
            self._items = items

        def iterator(self):
            class _It:
                def __init__(self, items):
                    self._items = list(items)
                    self._i = 0

                def hasNext(self) -> bool:
                    return self._i < len(self._items)

                def next(self):
                    v = self._items[self._i]
                    self._i += 1
                    return v

            return _It(self._items)

    class _FakePlan:
        def nodeName(self) -> str:
            return "FileScan parquet"

        def simpleString(self, _n: int) -> str:
            return "FileScan parquet tpch_sf1.orders"

        def children(self):
            return _FakeSeq([])

        def subqueries(self):
            return _FakeSeq([])

        def logicalLink(self):
            return _FakeOpt(_FakeLogical())

    nodes = parse_jvm_plan(_FakePlan(), use_pre_exec=True, jvm=_FakeJVM())
    assert nodes[0]["est_rows"] == 100.0
    assert nodes[0]["est_bytes"] == 1024.0
    assert state["cbo"] == "false"
    assert state["invalidations"] == 2  # once before reading under CBO, once after restoring


def test_generate_candidates_prefers_fewer_missing_est_rows(monkeypatch) -> None:
    """When two hintsets yield the same plan_id, keep the node stats with fewer missing est_rows."""
    from bd04.plan_extractor import candidates as cand_mod

    calls = {"i": 0}

    def _fake_parse(_df, use_pre_exec=True):
        calls["i"] += 1
        est_r = -1.0 if calls["i"] == 1 else 500.0
        return "sameplan0001", [
            {"idx": 0, "op": "FileScan", "text": "FileScan orders", "children": [], "est_rows": est_r, "est_bytes": 1000.0, "tables": ["orders"]}
        ]

    class _FakeSess:
        class conf:
            @staticmethod
            def set(_k, _v):
                pass

        def sql(self, _s):
            return object()

    class _FakeSpark:
        def newSession(self):
            return _FakeSess()

    monkeypatch.setattr(cand_mod, "parse_spark_dataframe", _fake_parse)
    hintsets_cfg = {
        "common": {},
        "hintsets": {
            "H0_default": {"conf": {}, "hint": None},
            "H5_cbo_order": {"conf": {"spark.sql.cbo.enabled": "true"}, "hint": None},
        },
    }
    recs, primary_hs, _ = cand_mod.generate_candidates_for_query(
        _FakeSpark(),
        sql="SELECT * FROM orders",
        hintsets_cfg=hintsets_cfg,
        query_uid="tpch-sf1-q1-v0",
        dataset="tpch",
        sf=1,
        query_id="q1",
        template_id="1",
        variant=0,
        hw_id="source",
        alloc_id="S1",
        resources={"num_executors": 2.0},
    )
    assert len(recs) == 1
    assert recs[0]["is_default"] is True
    assert recs[0]["hintset_aliases"] == ["H0_default", "H5_cbo_order"]
    assert recs[0]["nodes"][0]["est_rows"] == 500.0
    assert primary_hs["sameplan0001"] == "H0_default"
