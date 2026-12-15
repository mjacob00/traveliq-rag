"""Validate the processed TravelIQ document corpus.

This module checks ingestion output and source-registry coverage without
performing chunking, embedding, vector storage, or model inference.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REQUIRED_FIELDS = (
    "document_id",
    "title",
    "source_url",
    "category",
    "retrieval_timestamp",
    "content_hash",
    "text",
)

SUSPICIOUSLY_SHORT_CHARACTERS = 200

BOILERPLATE_PATTERNS = (
    "skip to main content",
    "site index",
    "stay connected",
    "navigation menu",
    "breadcrumb",
    "cookie policy",
    "accept cookies",
)

ERROR_MESSAGE_PATTERNS = (
    "404",
    "403 forbidden",
    "page not found",
    "access denied",
    "internal server error",
    "page unavailable",
    "javascript required",
    "enable javascript",
)


def utc_timestamp() -> str:
    """Return an ISO-8601 UTC timestamp."""

    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _issue(
    severity: str,
    code: str,
    message: str,
    *,
    document_id: str | None = None,
) -> dict[str, Any]:
    """Create a normalized validation issue."""

    result: dict[str, Any] = {
        "severity": severity,
        "code": code,
        "message": message,
    }
    if document_id is not None:
        result["document_id"] = document_id
    return result


def _word_count(text: str) -> int:
    """Count whitespace-delimited words containing at least one alphanumeric character."""

    return len(re.findall(r"(?u)\b[\w'-]+\b", text))


def estimate_token_count(text: str) -> int:
    """Estimate tokens using the conventional four-character approximation."""

    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def calculate_metrics(text: str) -> dict[str, int]:
    """Calculate character, word, and estimated-token counts."""

    return {
        "character_count": len(text),
        "word_count": _word_count(text),
        "estimated_token_count": estimate_token_count(text),
    }


def load_registry(registry_path: Path | str) -> tuple[list[str], list[dict[str, Any]]]:
    """Load source document IDs and malformed registry entries from JSON."""

    path = Path(registry_path)
    if not path.is_file():
        raise FileNotFoundError(f"Source registry not found: {path}")

    with path.open("r", encoding="utf-8") as registry_file:
        data = json.load(registry_file)

    entries: Any
    if isinstance(data, list):
        entries = data
    elif isinstance(data, dict):
        entries = data.get("sources", data.get("documents", []))
    else:
        raise ValueError("Source registry must contain a list or an object")

    if not isinstance(entries, list):
        raise ValueError("Source registry sources/documents value must be a list")

    ids: list[str] = []
    invalid_entries: list[dict[str, Any]] = []
    for index, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict):
            invalid_entries.append({"index": index, "entry": entry})
            continue

        document_id = entry.get("id", entry.get("document_id", entry.get("documentId")))
        if isinstance(document_id, str) and document_id.strip():
            ids.append(document_id.strip())
        else:
            invalid_entries.append({"index": index, "entry": entry})

    return ids, invalid_entries


def detect_internal_repeated_text(text: str) -> list[dict[str, Any]]:
    """Detect repeated long paragraphs or Markdown list blocks within one document.

    The detector is deliberately conservative: headings and short regulatory
    phrases are ignored, exact normalized text is required, and only blocks of
    at least 120 characters are reported. It does not declare source repetition
    invalid because identical regulatory language may legitimately appear more
    than once.
    """

    candidates: list[str] = []
    for block in re.split(r"\n\s*\n", text):
        normalized = re.sub(r"\s+", " ", block).strip()
        if normalized:
            candidates.append(normalized)

    for line in text.splitlines():
        normalized = re.sub(r"\s+", " ", line).strip()
        if normalized.startswith("- "):
            normalized = normalized[2:].strip()
            if normalized:
                candidates.append(normalized)

    counts: dict[str, int] = {}
    for candidate in candidates:
        if len(candidate) < 120:
            continue
        if candidate.startswith("#"):
            continue
        counts[candidate] = counts.get(candidate, 0) + 1

    # If a document is entirely a repeated short sentence, report it only as a
    # special flattened-prose case. Ordinary regulatory sentences are not
    # warnings merely because similar wording appears in multiple clauses.
    normalized_text = re.sub(r"\s+", " ", text).strip()
    sentence_parts = re.findall(r"[^.!?]+[.!?]", normalized_text)
    if not any(count > 1 for count in counts.values()) and sentence_parts:
        normalized_sentences = [re.sub(r"\s+", " ", part).strip() for part in sentence_parts]
        if normalized_sentences:
            unique = set(normalized_sentences)
            if len(unique) == 1:
                sentence = normalized_sentences[0]
                occurrence_count = len(normalized_sentences)
                remainder = normalized_text
                for _ in range(occurrence_count):
                    remainder = remainder.replace(sentence, "", 1)
                if occurrence_count >= 5 and len(sentence) >= 30 and not remainder.strip():
                    counts[sentence] = occurrence_count

    return [
        {
            "occurrence_count": count,
            "character_count": len(candidate),
            "sample": candidate[:240],
        }
        for candidate, count in sorted(counts.items(), key=lambda item: item[1], reverse=True)
        if count > 1
    ]


def _detect_boilerplate(text: str) -> list[str]:
    """Detect common HTML boilerplate, navigation, and error indicators."""

    lower_text = text.lower()
    matches: list[str] = []

    if re.search(r"<\/?(?:html|head|body|nav|header|footer|script|style)\b", lower_text):
        matches.append("html_markup")

    for pattern in BOILERPLATE_PATTERNS:
        if pattern in lower_text:
            matches.append(pattern)

    for pattern in ERROR_MESSAGE_PATTERNS:
        if re.search(rf"(?<![a-z]){re.escape(pattern)}(?![a-z])", lower_text):
            matches.append(pattern)

    return sorted(set(matches))


def _read_processed_documents(processed_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Read processed JSON files, retaining parse failures as validation issues."""

    documents: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []

    for path in sorted(processed_dir.glob("*.json")):
        try:
            with path.open("r", encoding="utf-8") as document_file:
                document = json.load(document_file)
        except json.JSONDecodeError as exc:
            issues.append(
                _issue(
                    "critical",
                    "invalid_json",
                    f"Could not parse {path.name}: {exc.msg} (line {exc.lineno})",
                )
            )
            continue
        except OSError as exc:
            issues.append(
                _issue("critical", "file_read_error", f"Could not read {path.name}: {exc}")
            )
            continue

        if not isinstance(document, dict):
            issues.append(
                _issue("critical", "invalid_document", f"{path.name} does not contain a JSON object")
            )
            continue

        document["_source_file"] = path.name
        documents.append(document)

    return documents, issues


def validate_corpus(
    processed_dir: Path | str = Path("data/processed"),
    registry_path: Path | str = Path("data/sources.json"),
    report_path: Path | str = Path("data/corpus_report.json"),
) -> dict[str, Any]:
    """Validate processed documents and write a machine-readable JSON report."""

    processed_dir = Path(processed_dir)
    registry_path = Path(registry_path)
    report_path = Path(report_path)

    issues: list[dict[str, Any]] = []
    documents: list[dict[str, Any]] = []

    if not processed_dir.is_dir():
        issues.append(
            _issue("critical", "processed_directory_missing", f"Directory not found: {processed_dir}")
        )
    else:
        documents, read_issues = _read_processed_documents(processed_dir)
        issues.extend(read_issues)

    document_results: list[dict[str, Any]] = []
    seen_ids: dict[str, str] = {}
    hash_to_files: dict[str, list[str]] = {}

    for document in documents:
        source_file = str(document["_source_file"])
        document_id_value = document.get("document_id")
        document_id = document_id_value if isinstance(document_id_value, str) else ""
        display_id = document_id or source_file

        missing_fields = [field for field in REQUIRED_FIELDS if field not in document]
        empty_fields = [
            field
            for field in REQUIRED_FIELDS
            if field in document and (document[field] is None or document[field] == "")
        ]

        if missing_fields:
            issues.append(
                _issue(
                    "critical",
                    "missing_required_fields",
                    f"Missing required fields: {', '.join(missing_fields)}",
                    document_id=display_id,
                )
            )
        if empty_fields:
            issues.append(
                _issue(
                    "critical",
                    "empty_required_fields",
                    f"Empty required fields: {', '.join(empty_fields)}",
                    document_id=display_id,
                )
            )

        if document_id:
            if document_id in seen_ids:
                issues.append(
                    _issue(
                        "critical",
                        "duplicate_document_id",
                        f"Document ID also appears in {seen_ids[document_id]}",
                        document_id=document_id,
                    )
                )
            else:
                seen_ids[document_id] = source_file

        text_value = document.get("text")
        text = text_value if isinstance(text_value, str) else ""
        metrics = calculate_metrics(text)

        if not text:
            issues.append(
                _issue("critical", "empty_document", "Document text is empty", document_id=display_id)
            )
        elif len(text) < SUSPICIOUSLY_SHORT_CHARACTERS:
            issues.append(
                _issue(
                    "warning",
                    "suspiciously_short_document",
                    f"Document contains only {len(text)} characters",
                    document_id=display_id,
                )
            )

        actual_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        stored_hash = document.get("content_hash")
        if not isinstance(stored_hash, str) or not stored_hash:
            issues.append(
                _issue("critical", "missing_content_hash", "Stored content_hash is missing", document_id=display_id)
            )
        elif stored_hash.lower() != actual_hash:
            issues.append(
                _issue(
                    "critical",
                    "content_hash_mismatch",
                    f"Stored hash {stored_hash} does not match actual hash {actual_hash}",
                    document_id=display_id,
                )
            )

        hash_to_files.setdefault(actual_hash, []).append(source_file)

        document_warnings: list[dict[str, Any]] = []

        boilerplate = _detect_boilerplate(text)
        if boilerplate:
            issues.append(
                _issue(
                    "warning",
                    "potential_boilerplate",
                    f"Potential boilerplate/navigation/error content detected: {', '.join(boilerplate)}",
                    document_id=display_id,
                )
            )

        internal_repetitions = detect_internal_repeated_text(text)
        if internal_repetitions:
            for repetition in internal_repetitions:
                warning = _issue(
                    "warning",
                    "internal_duplication",
                    f"Repeated {repetition['character_count']}-character text block occurs "
                    f"{repetition['occurrence_count']} times. Sample: {repetition['sample']}",
                    document_id=display_id,
                )
                issues.append(warning)
                document_warnings.append(warning)

        document_results.append(
            {
                "document_id": document_id or None,
                "source_file": source_file,
                "title": document.get("title"),
                **metrics,
                "stored_content_hash": stored_hash,
                "actual_content_hash": actual_hash,
                "boilerplate_matches": boilerplate,
                "internal_repeated_text": internal_repetitions,
                "warnings": document_warnings,
            }
        )

    for actual_hash, files in hash_to_files.items():
        if len(files) > 1:
            issues.append(
                _issue(
                    "warning",
                    "duplicate_content_hash",
                    f"Duplicate content hash {actual_hash} appears in: {', '.join(files)}",
                )
            )

    registry_ids: list[str] = []
    try:
        registry_ids, invalid_registry_entries = load_registry(registry_path)
        if invalid_registry_entries:
            issues.append(
                _issue(
                    "critical",
                    "invalid_registry_entries",
                    f"{len(invalid_registry_entries)} source registry entries have no valid document ID",
                )
            )
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        invalid_registry_entries = []
        issues.append(
            _issue("critical", "source_registry_error", f"Could not load source registry: {exc}")
        )

    processed_ids = set(seen_ids)
    missing_ids = sorted(set(registry_ids) - processed_ids)
    unregistered_ids = sorted(processed_ids - set(registry_ids))

    for document_id in missing_ids:
        issues.append(
            _issue(
                "critical",
                "missing_processed_document",
                "Source registry document is absent from processed corpus",
                document_id=document_id,
            )
        )

    for document_id in unregistered_ids:
        issues.append(
            _issue(
                "warning",
                "unregistered_document",
                "Processed document is not present in the source registry",
                document_id=document_id,
            )
        )

    critical_count = sum(issue["severity"] == "critical" for issue in issues)
    warning_count = sum(issue["severity"] == "warning" for issue in issues)

    report: dict[str, Any] = {
        "generated_at": utc_timestamp(),
        "processed_directory": str(processed_dir),
        "registry_path": str(registry_path),
        "summary": {
            "processed_document_count": len(documents),
            "source_registry_count": len(registry_ids),
            "critical_failure_count": critical_count,
            "warning_count": warning_count,
            "missing_document_count": len(missing_ids),
            "unregistered_document_count": len(unregistered_ids),
        },
        "missing_from_registry": missing_ids,
        "unregistered_documents": unregistered_ids,
        "documents": document_results,
        "issues": issues,
        "critical_failures": critical_count > 0,
    }

    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as report_file:
        json.dump(report, report_file, ensure_ascii=False, indent=2)

    return report


def print_validation_summary(report: dict[str, Any]) -> None:
    """Print a readable validation summary and issue list."""

    summary = report["summary"]
    print("\nTravelIQ Corpus Validation Summary")
    print("=================================")
    print(f"Processed documents: {summary['processed_document_count']}")
    print(f"Registry documents: {summary['source_registry_count']}")
    print(f"Missing documents: {summary['missing_document_count']}")
    print(f"Unregistered documents: {summary['unregistered_document_count']}")
    print(f"Critical failures: {summary['critical_failure_count']}")
    print(f"Warnings: {summary['warning_count']}")

    for document in report["documents"]:
        print(
            f"- {document['document_id'] or document['source_file']}: "
            f"{document['character_count']} chars, "
            f"{document['word_count']} words, "
            f"~{document['estimated_token_count']} tokens"
        )

    for issue in report["issues"]:
        label = issue["severity"].upper()
        document_id = issue.get("document_id")
        prefix = f" [{document_id}]" if document_id else ""
        print(f"[{label}] {issue['code']}{prefix}: {issue['message']}")


def main() -> int:
    """Run corpus validation and return a process exit code."""

    report = validate_corpus()
    print_validation_summary(report)
    print(f"Report written to: data/corpus_report.json")
    return 1 if report["critical_failures"] else 0


if __name__ == "__main__":
    sys.exit(main())
