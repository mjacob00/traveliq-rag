from __future__ import annotations

import hashlib
import json
from pathlib import Path

from src.validate_corpus import (
    calculate_metrics,
    detect_internal_repeated_text,
    estimate_token_count,
    validate_corpus,
)


def make_document(document_id: str, text: str) -> dict[str, object]:
    """Create a valid processed-document fixture."""

    return {
        "document_id": document_id,
        "title": f"Title {document_id}",
        "source_url": f"https://example.com/{document_id}",
        "category": "test",
        "retrieval_timestamp": "2026-12-14T20:03:13Z",
        "content_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "text": text,
    }


def write_registry(path: Path, document_ids: list[str]) -> None:
    """Write a source-registry fixture."""

    entries = [
        {
            "id": document_id,
            "title": document_id,
            "url": f"https://example.com/{document_id}",
            "category": "test",
        }
        for document_id in document_ids
    ]
    path.write_text(json.dumps(entries), encoding="utf-8")


def test_calculate_metrics_and_token_estimate() -> None:
    text = "Yellowstone is a national park."  

    metrics = calculate_metrics(text)

    assert metrics["character_count"] == len(text)
    assert metrics["word_count"] == 5
    assert metrics["estimated_token_count"] == estimate_token_count(text)


def test_valid_corpus_returns_no_critical_failures(tmp_path: Path) -> None:
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir()
    report_path = tmp_path / "corpus_report.json"
    registry_path = tmp_path / "sources.json"

    text = "Yellowstone article " * 20
    (processed_dir / "one.json").write_text(
        json.dumps(make_document("one", text)), encoding="utf-8"
    )
    write_registry(registry_path, ["one"])

    report = validate_corpus(processed_dir, registry_path, report_path)

    assert report["critical_failures"] is False
    assert report["summary"]["processed_document_count"] == 1
    assert report["documents"][0]["actual_content_hash"] == hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert report_path.is_file()


def test_missing_required_fields_hash_mismatch_and_short_document(tmp_path: Path) -> None:
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir()
    report_path = tmp_path / "corpus_report.json"
    registry_path = tmp_path / "sources.json"

    bad_document = make_document("bad", "Too short")
    bad_document.pop("category")
    bad_document["content_hash"] = "wrong"
    (processed_dir / "bad.json").write_text(json.dumps(bad_document), encoding="utf-8")
    write_registry(registry_path, ["bad"])

    report = validate_corpus(processed_dir, registry_path, report_path)

    codes = {issue["code"] for issue in report["issues"]}
    assert "missing_required_fields" in codes
    assert "content_hash_mismatch" in codes
    assert "suspiciously_short_document" in codes
    assert report["critical_failures"] is True


def test_duplicate_document_id_and_duplicate_content(tmp_path: Path) -> None:
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir()
    report_path = tmp_path / "corpus_report.json"
    registry_path = tmp_path / "sources.json"

    text = "Shared article content " * 20
    (processed_dir / "one.json").write_text(
        json.dumps(make_document("shared", text)), encoding="utf-8"
    )
    (processed_dir / "two.json").write_text(
        json.dumps(make_document("shared", text)), encoding="utf-8"
    )
    write_registry(registry_path, ["shared"])

    report = validate_corpus(processed_dir, registry_path, report_path)

    codes = {issue["code"] for issue in report["issues"]}
    assert "duplicate_document_id" in codes
    assert "duplicate_content_hash" in codes
    assert report["critical_failures"] is True


def test_registry_missing_document_is_critical(tmp_path: Path) -> None:
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir()
    report_path = tmp_path / "corpus_report.json"
    registry_path = tmp_path / "sources.json"

    text = "Enough Yellowstone content " * 20
    (processed_dir / "one.json").write_text(
        json.dumps(make_document("one", text)), encoding="utf-8"
    )
    write_registry(registry_path, ["one", "missing-document"])

    report = validate_corpus(processed_dir, registry_path, report_path)

    assert report["missing_from_registry"] == ["missing-document"]
    assert report["critical_failures"] is True


def test_boilerplate_and_error_messages_are_warnings(tmp_path: Path) -> None:
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir()
    report_path = tmp_path / "corpus_report.json"
    registry_path = tmp_path / "sources.json"

    text = "Page not found. Skip to main content. Navigation menu unavailable."
    (processed_dir / "error.json").write_text(
        json.dumps(make_document("error", text)), encoding="utf-8"
    )
    write_registry(registry_path, ["error"])

    report = validate_corpus(processed_dir, registry_path, report_path)

    codes = {issue["code"] for issue in report["issues"]}
    assert "potential_boilerplate" in codes
    assert report["critical_failures"] is False


def test_internal_duplication_warning(tmp_path: Path) -> None:
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir()
    report_path = tmp_path / "corpus_report.json"
    registry_path = tmp_path / "sources.json"

    text = "Yellowstone is a national park. " * 10
    (processed_dir / "one.json").write_text(
        json.dumps(make_document("one", text)), encoding="utf-8"
    )
    write_registry(registry_path, ["one"])

    report = validate_corpus(processed_dir, registry_path, report_path)

    assert report["critical_failures"] is False
    assert report["summary"]["processed_document_count"] == 1
    assert report["documents"][0]["actual_content_hash"] == hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert report["documents"][0]["warnings"] is not None
    assert "internal_duplication" in {issue["code"] for issue in report["issues"]}
    assert report_path.is_file()


def test_internal_repeated_text_detection_uses_long_exact_blocks() -> None:
    repeated = (
        "Commercial tour groups are prohibited from conducting tour activities in or "
        "from entering areas that could be considered residential in nature to include "
        "administrative areas, service areas, employee housing areas, and campgrounds."
    )

    text = f"## General park usage\n\n{repeated}\n\n{repeated}"
    repetitions = detect_internal_repeated_text(text)

    assert len(repetitions) == 1
    assert repetitions[0]["occurrence_count"] == 2
    assert "Groups" not in repetitions[0]["sample"]


def test_internal_duplicate_detection_ignores_headings_and_short_repetition() -> None:
    text = "## Safety\n\n- Check weather.\n\n## Safety\n\n- Check weather."

    assert detect_internal_repeated_text(text) == []


def test_internal_repetition_is_a_warning_in_corpus_report(tmp_path: Path) -> None:
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir()
    report_path = tmp_path / "corpus_report.json"
    registry_path = tmp_path / "sources.json"

    repeated = "The National Park Service requires visitors to follow posted rules and restrictions." * 3
    text = f"## Policies\n\n{repeated}\n\n## General usage\n\n{repeated}"
    (processed_dir / "one.json").write_text(
        json.dumps(make_document("one", text)), encoding="utf-8"
    )
    write_registry(registry_path, ["one"])

    report = validate_corpus(processed_dir, registry_path, report_path)

    assert "internal_duplication" in {issue["code"] for issue in report["issues"]}
    assert report["critical_failures"] is False
    assert report["documents"][0]["internal_repeated_text"]
    assert report["documents"][0]["warnings"] is not None
