from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src import ingestion


class FakeResponse:
    """Minimal mock response that behaves like a successful requests response."""

    def __init__(self, text: str, status_code: int = 200) -> None:
        self.text = text
        self.status_code = status_code
        self.encoding = "utf-8"

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            response = requests.Response()
            response.status_code = self.status_code
            raise requests.HTTPError(f"HTTP {self.status_code}", response=response)


class FakeSession:
    """Mock session that returns or raises a configured sequence of results."""

    def __init__(self, outcomes: list[Any]) -> None:
        self.outcomes = outcomes
        self.calls: list[tuple[str, tuple[int, int]]] = []

    def get(self, url: str, *, timeout: tuple[int, int]) -> FakeResponse:
        self.calls.append((url, timeout))
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def close(self) -> None:
        """Match the requests.Session lifecycle API."""


def write_sources(path: Path, source_ids: list[str]) -> None:
    entries = [
        {
            "id": source_id,
            "title": f"Title {source_id}",
            "url": f"https://example.test/{source_id}",
            "category": "test",
        }
        for source_id in source_ids
    ]
    path.write_text(json.dumps(entries), encoding="utf-8")


def valid_html() -> str:
    paragraph = (
        "Yellowstone National Park provides important visitor information about "
        "seasonal conditions, safety, and planning. "
    )
    return f"<html><body><main><h1>Test Article</h1><p>{paragraph * 8}</p></main></body></html>"


def test_retry_session_configures_transient_retries_and_retry_after() -> None:
    session = ingestion.create_retry_session()
    adapter = session.get_adapter("https://example.test")

    assert isinstance(adapter, HTTPAdapter)
    retry = adapter.max_retries
    assert isinstance(retry, Retry)
    assert retry.total == 3
    assert retry.connect == 3
    assert retry.read == 3
    assert retry.status == 3
    assert retry.status_forcelist == (429, 500, 502, 503, 504)
    assert retry.respect_retry_after_header is True
    assert retry.backoff_factor == 1.0
    assert 401 not in retry.status_forcelist
    assert 403 not in retry.status_forcelist
    assert 404 not in retry.status_forcelist
    session.close()


def test_ingestion_records_timeout_failure_and_uses_split_timeouts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = tmp_path / "sources.json"
    write_sources(config_path, ["one"])
    session = FakeSession([requests.ReadTimeout("read timed out")])
    monkeypatch.setattr(ingestion, "create_retry_session", lambda: session)
    manifest_path = tmp_path / "failed_sources.json"

    summary = ingestion.ingest_documents(
        config_path=config_path,
        raw_dir=tmp_path / "raw",
        processed_dir=tmp_path / "processed",
        failure_manifest_path=manifest_path,
        delay_seconds=0,
    )

    assert summary["successes"] == 0
    assert summary["failures"] == 1
    assert session.calls == [("https://example.test/one", (10, 30))]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    failed = manifest["failed_sources"][0]
    assert failed["document_id"] == "one"
    assert failed["url"] == "https://example.test/one"
    assert failed["timestamp"]
    assert "read timed out" in failed["error"]


def test_retry_failed_processes_only_manifest_documents_and_clears_recovered_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = tmp_path / "sources.json"
    write_sources(config_path, ["one", "two"])
    manifest_path = tmp_path / "failed_sources.json"
    manifest_path.write_text(
        json.dumps(
            {
                "failed_sources": [
                    {
                        "document_id": "two",
                        "url": "https://example.test/two",
                        "timestamp": "2026-12-14T20:00:00Z",
                        "error": "Read timed out",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    session = FakeSession([FakeResponse(valid_html())])
    monkeypatch.setattr(ingestion, "create_retry_session", lambda: session)

    summary = ingestion.ingest_documents(
        config_path=config_path,
        raw_dir=tmp_path / "raw",
        processed_dir=tmp_path / "processed",
        failure_manifest_path=manifest_path,
        retry_failed=True,
        delay_seconds=0,
    )

    assert summary["successes"] == 1
    assert summary["failures"] == 0
    assert summary["attempted"] == 1
    assert session.calls == [("https://example.test/two", (10, 30))]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["failed_sources"] == []
    processed = json.loads((tmp_path / "processed" / "two.json").read_text(encoding="utf-8"))
    assert processed["document_id"] == "two"
    assert processed["title"] == "Title two"


def test_http_404_is_recorded_without_manual_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = tmp_path / "sources.json"
    write_sources(config_path, ["missing"])
    session = FakeSession([FakeResponse("not found", status_code=404)])
    monkeypatch.setattr(ingestion, "create_retry_session", lambda: session)

    summary = ingestion.ingest_documents(
        config_path=config_path,
        raw_dir=tmp_path / "raw",
        processed_dir=tmp_path / "processed",
        failure_manifest_path=tmp_path / "failed_sources.json",
        delay_seconds=0,
    )

    assert summary["failures"] == 1
    assert len(session.calls) == 1


def test_cli_retry_failed_argument(monkeypatch: pytest.MonkeyPatch) -> None:
    requested_modes: list[tuple[bool, bool]] = []

    def fake_ingest_documents(*, retry_failed: bool, reprocess_local: bool) -> dict[str, Any]:
        requested_modes.append((retry_failed, reprocess_local))
        return {"successes": 0, "failures": 0, "results": []}

    monkeypatch.setattr(ingestion, "ingest_documents", fake_ingest_documents)
    monkeypatch.setattr(ingestion, "print_ingestion_summary", lambda summary: None)

    exit_code = ingestion.main(["--retry-failed"])

    assert exit_code == 0
    assert requested_modes == [(True, False)]


def test_cli_reprocess_local_argument(monkeypatch: pytest.MonkeyPatch) -> None:
    requested_modes: list[tuple[bool, bool]] = []

    def fake_ingest_documents(*, retry_failed: bool, reprocess_local: bool) -> dict[str, Any]:
        requested_modes.append((retry_failed, reprocess_local))
        return {"successes": 0, "failures": 0, "results": []}

    monkeypatch.setattr(ingestion, "ingest_documents", fake_ingest_documents)
    monkeypatch.setattr(ingestion, "print_ingestion_summary", lambda summary: None)

    exit_code = ingestion.main(["--reprocess-local"])

    assert exit_code == 0
    assert requested_modes == [(False, True)]


def test_extract_article_excludes_nps_footer_and_preserves_article() -> None:
    html = """
    <html><body>
      <div id="main" role="main">
        <h1 class="page-title">Winter Safety</h1>
        <p>Winter in Yellowstone requires careful preparation and wildlife awareness.</p>
        <h2>What to Wear</h2>
        <ul><li>Wear insulated boots.</li></ul>
      </div>
      <div id="ParkFooter">
        <h2>Park footer</h2><h3>Tools</h3><p>Site Index</p><h3>Stay Connected</h3>
      </div>
    </body></html>
    """

    title, text = ingestion.extract_article(html)

    assert title == "Winter Safety"
    assert "careful preparation" in text
    assert "Wear insulated boots" in text
    assert "Site Index" not in text
    assert "Stay Connected" not in text
    assert "Park footer" not in text


def test_reprocess_local_preserves_metadata_and_recalculates_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = tmp_path / "sources.json"
    write_sources(config_path, ["one"])
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    raw_dir.mkdir()
    processed_dir.mkdir()
    raw_dir.joinpath("one.html").write_text(
        "<html><body><div id='main'><h1>Test Article</h1>"
        "<p>" + ("Yellowstone safety and travel guidance. " * 12) + "</p>"
        "</div><div id='ParkFooter'><h3>Stay Connected</h3><p>Site Index</p></div></body></html>",
        encoding="utf-8",
    )

    processed_path = processed_dir / "one.json"
    processed_path.write_text(
        json.dumps(
            {
                "document_id": "one",
                "title": "Preserved Title",
                "source_url": "https://example.test/original",
                "category": "preserved",
                "retrieval_timestamp": "2026-12-14T20:00:00Z",
                "content_hash": "old-hash",
                "text": "old text",
            }
        ),
        encoding="utf-8",
    )

    def unexpected_session() -> Any:
        raise AssertionError("Network session should not be created in local reprocessing")

    monkeypatch.setattr(ingestion, "create_retry_session", unexpected_session)

    summary = ingestion.ingest_documents(
        config_path=config_path,
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        failure_manifest_path=tmp_path / "failed_sources.json",
        reprocess_local=True,
    )

    assert summary["successes"] == 1
    record = json.loads(processed_path.read_text(encoding="utf-8"))
    assert record["title"] == "Preserved Title"
    assert record["source_url"] == "https://example.test/original"
    assert record["category"] == "preserved"
    assert record["retrieval_timestamp"] == "2026-12-14T20:00:00Z"
    assert record["content_hash"] != "old-hash"
    assert record["content_hash"] == __import__("hashlib").sha256(record["text"].encode("utf-8")).hexdigest()
    assert "Stay Connected" not in record["text"]
    assert "Site Index" not in record["text"]


def test_nested_article_div_section_and_list_are_extracted_once() -> None:
    html = """
    <html><body><article id="main">
      <section><h2>Rules</h2><div><p>Each meaningful paragraph is emitted once.</p>
        <ul>
          <li>Commercial tour fee
            <ul>
              <li>Road-based tours are limited.</li>
              <li>Groups are prohibited from conducting tour activities in restricted areas.</li>
            </ul>
          </li>
        </ul>
      </div></section>
    </article></body></html>
    """

    _, text = ingestion.extract_article(html)

    assert text.count("Commercial tour fee") == 1
    assert text.count("Road-based tours are limited") == 1
    assert text.count("Groups are prohibited from conducting tour activities") == 1
    assert "## Rules" in text
    assert "- Commercial tour fee" in text
    assert "- Road-based tours are limited" in text


def test_heading_list_and_table_preservation() -> None:
    html = """
    <html><body><main>
      <h1>Policies</h1><h2>Overview</h2><h3>Details</h3>
      <p>Policy paragraph.</p>
      <ol><li>First rule</li><li>Second rule</li></ol>
      <table><tr><th>Name</th><th>Limit</th></tr>
        <tr><td>Vehicle</td><td>40 feet</td></tr></table>
    </main></body></html>
    """

    _, text = ingestion.extract_article(html)

    assert "# Policies" in text
    assert "## Overview" in text
    assert "### Details" in text
    assert "- First rule" in text
    assert "- Second rule" in text
    assert "| Name | Limit |" in text
    assert "| Vehicle | 40 feet |" in text


def test_legitimate_repeated_source_paragraph_is_preserved() -> None:
    html = """
    <html><body><main><h1>Repeated Notices</h1>
      <p>Carry bear spray and store food properly in Yellowstone backcountry areas.</p>
      <p>Carry bear spray and store food properly in Yellowstone backcountry areas.</p>
    </main></body></html>
    """

    _, text = ingestion.extract_article(html)

    assert text.count("Carry bear spray") == 2
