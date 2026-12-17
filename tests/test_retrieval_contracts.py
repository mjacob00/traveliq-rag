"""Tests for dependency-neutral shared retrieval contracts."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from typing import Any

import pytest

from src.retrieval_contracts import RetrievalFilter, finite_number, freeze, normalize_filter, thaw


def test_filter_is_frozen_and_thaw_restores_backend_json_shape() -> None:
	source = {"$and": [{"strategy": "recursive"}, {"category": {"$in": ["safety", "wildlife"]}}]}
	filter_value = RetrievalFilter(source)
	source["category"] = "changed"
	assert thaw(filter_value.where) == {
		"$and": [{"strategy": "recursive"}, {"category": {"$in": ["safety", "wildlife"]}}]
	}
	with pytest.raises(TypeError):
		filter_value.where["strategy"] = "fixed"  # type: ignore[index]
	with pytest.raises(FrozenInstanceError):
		filter_value.where = None  # type: ignore[misc]


def test_section_filters_normalize_json_encoding() -> None:
	assert thaw(normalize_filter({"section_path": '[ "Safety", "Wildlife" ]'})) == {
		"section_path": '["Safety","Wildlife"]'
	}


@pytest.mark.parametrize("where", [
	{}, {"chunk_id": "id"}, {"chunking_strategy": "recursive"},
	{"$not": {"category": "safety"}}, {"category": {"$contains": "safe"}},
	{"$and": []}, {"category": {"$in": []}},
	{"section_path": ["Safety"]}, {"section_path": "not-json"},
	{"title": {"$gt": "A"}},
	{"chunk_index": "1"}, {"category": 1}, {"category": {"$in": ["safety", 1]}},
])
def test_invalid_or_backend_incompatible_filter_is_rejected(where: Any) -> None:
	with pytest.raises(ValueError):
		normalize_filter(where)


def test_none_filter_and_recursive_freezing() -> None:
	assert normalize_filter(None) is None
	value = freeze({"nested": [{"x": 1}]})
	with pytest.raises(TypeError):
		value["nested"][0]["x"] = 2


def test_numeric_comparisons_are_limited_to_numeric_metadata() -> None:
	assert thaw(normalize_filter({"chunk_index": {"$gte": 2}})) == {"chunk_index": {"$gte": 2}}
	with pytest.raises(ValueError):
		normalize_filter({"title": {"$gte": 2}})


@pytest.mark.parametrize("where", [
	{1: "safety"}, {"$and": "bad"}, {"$or": [{}]}, {"$eq": "safety"},
	{"category": {"$eq": "safety", "$ne": "wildlife"}},
	{"category": {"$regex": "safe"}}, {"category": {"$eq": {"nested": 1}}},
	{"category": {"$in": ["safety", {"nested": 1}]}},
	{"section_path": "{}"}, {"section_path": '["ok", 1]'},
	{"section_paths": '["not", "paths"]'},
	{"chunk_index": float("nan")},
])
def test_malformed_filter_forms_are_rejected(where: Any) -> None:
	with pytest.raises(ValueError):
		normalize_filter(where)


@pytest.mark.parametrize("value", [True, float("nan"), float("inf"), "1"])
def test_finite_number_rejects_non_numeric_or_non_finite_values(value: Any) -> None:
	with pytest.raises(ValueError):
		finite_number(value, "weight")


def test_finite_number_supports_minimum_validation() -> None:
	assert finite_number(1, "weight", minimum=0) == 1.0
	with pytest.raises(ValueError, match="at least"):
		finite_number(-1, "weight", minimum=0)