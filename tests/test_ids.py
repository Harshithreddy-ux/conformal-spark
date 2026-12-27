"""Tests for deterministic ID helpers."""
from __future__ import annotations

import pytest

from bd04.common import ids


def test_make_query_uid() -> None:
    assert ids.make_query_uid("tpch", 1, "q3", 0) == "tpch-sf1-q3-v0"
    assert ids.make_query_uid("tpcds", 10, "q14a", 1) == "tpcds-sf10-q14a-v1"
    assert ids.make_query_uid("job", 50, "17a", 0) == "job-sf50-17a-v0"


def test_make_query_uid_rejects_bad_dataset() -> None:
    with pytest.raises(ValueError):
        ids.make_query_uid("ssb", 1, "q1", 0)


def test_parse_template_id() -> None:
    assert ids.parse_template_id("tpch", "q3") == "3"
    assert ids.parse_template_id("tpcds", "q14a") == "14"
    assert ids.parse_template_id("tpcds", "q14b") == "14"
    assert ids.parse_template_id("job", "17a") == "17"
    assert ids.parse_template_id("job", "33c") == "33"


def test_make_split_group() -> None:
    assert ids.make_split_group("tpch", "3") == "tpch:3"
    assert ids.make_split_group("tpcds", "14") == "tpcds:14"
    assert ids.make_split_group("job", "17") == "job:17"


def test_make_plan_id_is_12_hex_and_deterministic() -> None:
    pid1 = ids.make_plan_id("0|Project\n1|Filter\n")
    pid2 = ids.make_plan_id("0|Project\n1|Filter\n")
    pid3 = ids.make_plan_id("0|Project\n1|Scan\n")
    assert pid1 == pid2
    assert pid1 != pid3
    assert len(pid1) == 12
    assert all(c in "0123456789abcdef" for c in pid1)


def test_make_run_key_unique_and_deterministic() -> None:
    k1 = ids.make_run_key("tpch-sf1-q3-v0", "abcdef012345", "source", "S1", 0)
    k2 = ids.make_run_key("tpch-sf1-q3-v0", "abcdef012345", "source", "S1", 0)
    k3 = ids.make_run_key("tpch-sf1-q3-v0", "abcdef012345", "source", "S1", 1)
    assert k1 == k2
    assert k1 != k3
    assert len(k1) == 40
