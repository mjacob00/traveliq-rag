"""Offline HTML document ingestion for the TravelIQ project.

This module downloads configured public HTML documents, extracts useful article
content, and writes raw and processed artifacts. It deliberately does not perform
chunking, embedding, vector storage, or LLM processing.
"""

from __future__ import annotations

import hashlib
import argparse
import json
import logging
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from bs4 import BeautifulSoup, NavigableString, Tag
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


LOGGER = logging.getLogger(__name__)

CONNECT_TIMEOUT_SECONDS = 10
READ_TIMEOUT_SECONDS = 30
REQUEST_TIMEOUT = (CONNECT_TIMEOUT_SECONDS, READ_TIMEOUT_SECONDS)
# Backwards-compatible alias; requests now receives the separate timeout pair.
REQUEST_TIMEOUT_SECONDS = READ_TIMEOUT_SECONDS
MAX_RETRIES = 3
RETRYABLE_STATUS_CODES = (429, 500, 502, 503, 504)
REQUEST_DELAY_SECONDS = 1.0
MIN_CONTENT_LENGTH = 200
DEFAULT_FAILURE_MANIFEST = Path("data/failed_sources.json")


@dataclass(frozen=True)
class SourceDocument:
    """Configuration for one document to ingest."""

    document_id: str
    title: str
    source_url: str
    category: str


@dataclass(frozen=True)
class IngestionResult:
    """Result for one configured source."""

    document_id: str
    success: bool
    error: str | None = None


def _utc_timestamp() -> str:
    """Return an ISO-8601 UTC timestamp with a trailing Z."""

    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _safe_filename(value: str) -> str:
    """Convert an identifier or title into a safe, readable filename stem."""

    value = re.sub(r"[^a-zA-Z0-9_-]+", "-", value.strip().lower())
    value = re.sub(r"-+", "-", value).strip("-")
    return value or "document"


def _first_value(entry: dict[str, Any], *keys: str) -> Any:
    """Return the first present, non-empty value from a mapping."""

    for key in keys:
        if key in entry and entry[key] not in (None, ""):
            return entry[key]
    return None


def load_source_config(config_path: Path | str) -> list[SourceDocument]:
    """Load and validate source document configurations from a JSON file.

    A top-level list is preferred. For convenience, a top-level object containing
    ``sources`` or ``documents`` is also supported.
    """

    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Source configuration not found: {path}")

    with path.open("r", encoding="utf-8") as config_file:
        data = json.load(config_file)

    entries: Any
    if isinstance(data, list):
        entries = data
    elif isinstance(data, dict):
        entries = data.get("sources", data.get("documents", []))
    else:
        raise ValueError("Source configuration must contain a list or an object")

    if not isinstance(entries, list):
        raise ValueError("The sources/documents value must be a list")

    documents: list[SourceDocument] = []
    for index, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict):
            LOGGER.warning("Skipping source entry %d: expected a JSON object", index)
            continue

        source_url = _first_value(entry, "url", "source_url", "sourceUrl")
        if not isinstance(source_url, str) or not source_url.strip():
            LOGGER.warning("Skipping source entry %d: missing URL", index)
            continue

        title_value = _first_value(entry, "title", "name")
        title = title_value.strip() if isinstance(title_value, str) else ""

        id_value = _first_value(entry, "id", "document_id", "documentId")
        document_id = id_value.strip() if isinstance(id_value, str) and id_value.strip() else ""
        if not document_id:
            document_id = _safe_filename(title or source_url)

        category_value = _first_value(entry, "category", "document_category")
        category = category_value.strip() if isinstance(category_value, str) else "uncategorized"

        documents.append(
            SourceDocument(
                document_id=_safe_filename(document_id),
                title=title or "Untitled document",
                source_url=source_url.strip(),
                category=category,
            )
        )

    return documents


def _remove_noise(soup: BeautifulSoup) -> None:
    """Remove non-content elements while retaining article heading elements."""

    for element in soup.select(
        "script, style, noscript, nav, footer, aside, form, iframe, svg, "
        "header, [role='navigation'], [role='banner'], [role='contentinfo'], "
        "#ParkFooter, #GlobalFooter, #LocalNav, #UtilityNav, #GlobalNav, "
        ".ParkFooter, .GlobalFooter, .skip-links, .usa-banner, .GlobalHeader, "
        ".nps-park-header, .GlobalNav, .usaGlobalNav, "
        ".navigation, .nav, .menu, .breadcrumb, .sidebar, .advertisement, .ad"
    ):
        element.decompose()


def _find_main_content(soup: BeautifulSoup) -> Tag:
    """Find the article container, preferring NPS main and column content."""

    selectors = (
        "#main .ColumnMain",
        "#main",
        "article",
        "main",
        "[role='main']",
        ".article-content",
        "#article-content",
        ".main-content",
        "#main-content",
        ".post-content",
    )
    for selector in selectors:
        element = soup.select_one(selector)
        if isinstance(element, Tag):
            return element

    if isinstance(soup.body, Tag):
        return soup.body
    return soup


def extract_article(html: str) -> tuple[str, str]:
    """Extract article content once in DOM document order.

    Container nodes are traversed structurally instead of calling ``get_text``
    on every ancestor and descendant. In particular, a list item is emitted only
    from its direct text and inline children; nested lists are traversed as
    separate nodes. This prevents an ancestor ``<li>`` from repeating its
    descendants and preserves legitimate repeated text in the source.
    """

    soup = BeautifulSoup(html, "html.parser")

    title_tag = soup.find("h1")
    title = title_tag.get_text(" ", strip=True) if isinstance(title_tag, Tag) else ""

    if not title:
        title_tag = soup.find("title")
        title = title_tag.get_text(" ", strip=True) if isinstance(title_tag, Tag) else ""

    _remove_noise(soup)
    content_root = _find_main_content(soup)

    def clean_text(value: str) -> str:
        return re.sub(r"\s+", " ", value).strip()

    def direct_li_text(element: Tag) -> str:
        """Read an LI's direct text and inline children, excluding nested blocks."""
        pieces: list[str] = []
        for child in element.children:
            if isinstance(child, NavigableString):
                pieces.append(str(child))
            elif isinstance(child, Tag):
                if child.name in {"ul", "ol", "table", "div", "section", "article", "p", "li"}:
                    continue
                if child.name == "br":
                    pieces.append(" ")
                else:
                    pieces.append(child.get_text(" ", strip=True))
        return clean_text(" ".join(pieces))

    def table_text(table: Tag) -> list[str]:
        rows: list[str] = []
        for row in table.find_all("tr", recursive=True):
            cells: list[str] = []
            for cell in row.find_all(["th", "td"], recursive=False):
                text = clean_text(cell.get_text(" ", strip=True))
                if text:
                    cells.append(text)
            if cells:
                rows.append("| " + " | ".join(cells) + " |")
        return rows

    parts: list[str] = []

    def walk(node: Tag) -> None:
        if node.name in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            text = clean_text(node.get_text(" ", strip=True))
            if len(text) >= 2:
                level = int(node.name[1])
                parts.append(f"\n{'#' * level} {text}\n")
            return

        if node.name == "p":
            text = clean_text(node.get_text(" ", strip=True))
            if len(text) >= 2:
                parts.append(text)
            return

        if node.name == "li":
            text = direct_li_text(node)
            if len(text) >= 2:
                parts.append(f"- {text}")
            for nested in node.find_all(["ul", "ol", "table"], recursive=False):
                walk(nested)
            return

        if node.name == "table":
            parts.extend(table_text(node))
            return

        if node.name in {"ul", "ol"}:
            for child in node.children:
                if isinstance(child, Tag) and child.name == "li":
                    walk(child)
            return

        for child in node.children:
            if isinstance(child, NavigableString):
                text = clean_text(str(child))
                if text:
                    parts.append(text)
            elif isinstance(child, Tag):
                walk(child)

    walk(content_root)

    extracted = "\n\n".join(parts)
    extracted = re.sub(r"\n{3,}", "\n\n", extracted).strip()
    return title or "Untitled document", extracted


def create_retry_session() -> requests.Session:
    """Create a connection-reusing session with bounded transient retries."""

    retry = Retry(
        total=MAX_RETRIES,
        connect=MAX_RETRIES,
        read=MAX_RETRIES,
        status=MAX_RETRIES,
        backoff_factor=1.0,
        status_forcelist=RETRYABLE_STATUS_CODES,
        allowed_methods=frozenset({"GET"}),
        respect_retry_after_header=True,
        raise_on_status=True,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session = requests.Session()
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


def download_html(
    session: requests.Session,
    url: str,
    timeout: tuple[int, int] = REQUEST_TIMEOUT,
) -> str:
    """Download HTML with separate connection/read timeouts and HTTP checks."""

    response = session.get(url, timeout=timeout)
    response.raise_for_status()
    response.encoding = response.encoding or "utf-8"
    return response.text


def write_processed_document(
    output_path: Path,
    *,
    document_id: str,
    title: str,
    source_url: str,
    category: str,
    retrieval_timestamp: str,
    content_hash: str,
    text: str,
) -> None:
    """Write one extracted document and its metadata as JSON."""

    record = {
        "document_id": document_id,
        "title": title,
        "source_url": source_url,
        "category": category,
        "retrieval_timestamp": retrieval_timestamp,
        "content_hash": content_hash,
        "text": text,
    }
    with output_path.open("w", encoding="utf-8") as output_file:
        json.dump(record, output_file, ensure_ascii=False, indent=2)


def load_failure_manifest(manifest_path: Path | str) -> dict[str, dict[str, str]]:
    """Load failed source records keyed by document ID.

    Missing manifests are treated as empty. Malformed manifests are logged and
    treated as empty so a normal ingestion run can still proceed.
    """

    path = Path(manifest_path)
    if not path.is_file():
        return {}

    try:
        with path.open("r", encoding="utf-8") as manifest_file:
            data = json.load(manifest_file)
    except (OSError, json.JSONDecodeError) as exc:
        LOGGER.error("Unable to read failure manifest %s: %s", path, exc)
        return {}

    entries = data.get("failed_sources", []) if isinstance(data, dict) else data
    if not isinstance(entries, list):
        LOGGER.error("Failure manifest %s must contain a list of failed sources", path)
        return {}

    failures: dict[str, dict[str, str]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        document_id = entry.get("document_id")
        if isinstance(document_id, str) and document_id:
            failures[document_id] = {
                "document_id": document_id,
                "url": str(entry.get("url", "")),
                "timestamp": str(entry.get("timestamp", "")),
                "error": str(entry.get("error", "Unknown previous failure")),
            }
    return failures


def save_failure_manifest(
    manifest_path: Path | str,
    failures: dict[str, dict[str, str]],
) -> None:
    """Persist current failed source IDs, URLs, timestamps, and reasons."""

    path = Path(manifest_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "updated_at": _utc_timestamp(),
        "failed_sources": list(failures.values()),
    }
    with path.open("w", encoding="utf-8") as manifest_file:
        json.dump(payload, manifest_file, ensure_ascii=False, indent=2)


def ingest_documents(
    config_path: Path | str = Path("data/sources.json"),
    raw_dir: Path | str = Path("data/raw"),
    processed_dir: Path | str = Path("data/processed"),
    *,
    delay_seconds: float = REQUEST_DELAY_SECONDS,
    failure_manifest_path: Path | str = DEFAULT_FAILURE_MANIFEST,
    retry_failed: bool = False,
    reprocess_local: bool = False,
) -> dict[str, Any]:
    """Ingest configured documents or reprocess existing local raw HTML."""

    config_path = Path(config_path)
    raw_dir = Path(raw_dir)
    processed_dir = Path(processed_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    try:
        sources = load_source_config(config_path)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        LOGGER.error("Unable to load source configuration %s: %s", config_path, exc)
        return {
            "successes": 0,
            "failures": 1,
            "results": [IngestionResult("configuration", False, str(exc))],
        }

    failure_manifest_path = Path(failure_manifest_path)
    failures_by_id = load_failure_manifest(failure_manifest_path)
    if retry_failed:
        failed_ids = set(failures_by_id)
        sources = [source for source in sources if source.document_id in failed_ids]
        configured_ids = {source.document_id for source in sources}
        for document_id in sorted(failed_ids - configured_ids):
            LOGGER.warning("Failed source %s is not present in the source registry", document_id)

    results: list[IngestionResult] = []
    session = None if reprocess_local else create_retry_session()

    for index, source in enumerate(sources):
        LOGGER.info("Processing document %s (%s)", source.document_id, source.source_url)

        try:
            raw_path = raw_dir / f"{source.document_id}.html"

            if reprocess_local:
                if not raw_path.is_file():
                    raise FileNotFoundError(f"Raw HTML file not found: {raw_path}")
                html = raw_path.read_text(encoding="utf-8")
            else:
                if session is None:
                    raise RuntimeError("HTTP session was not initialized")
                html = download_html(session, source.source_url)
                raw_path.write_text(html, encoding="utf-8")

            extracted_title, extracted_text = extract_article(html)
            if not extracted_text or len(extracted_text) < MIN_CONTENT_LENGTH:
                raise ValueError(
                    f"Extracted content is empty or suspiciously short "
                    f"({len(extracted_text)} characters)"
                )

            content_hash = hashlib.sha256(extracted_text.encode("utf-8")).hexdigest()
            processed_path = processed_dir / f"{source.document_id}.json"

            if reprocess_local and processed_path.is_file():
                with processed_path.open("r", encoding="utf-8") as processed_file:
                    existing_record = json.load(processed_file)
                if not isinstance(existing_record, dict):
                    raise ValueError("Existing processed document is not a JSON object")

                existing_record["text"] = extracted_text
                existing_record["content_hash"] = content_hash
                # Preserve title, URL, category, retrieval timestamp, and all other metadata.
                with processed_path.open("w", encoding="utf-8") as processed_file:
                    json.dump(existing_record, processed_file, ensure_ascii=False, indent=2)
            else:
                title = source.title if source.title != "Untitled document" else extracted_title
                retrieval_timestamp = _utc_timestamp()
                write_processed_document(
                    processed_path,
                    document_id=source.document_id,
                    title=title,
                    source_url=source.source_url,
                    category=source.category,
                    retrieval_timestamp=retrieval_timestamp,
                    content_hash=content_hash,
                    text=extracted_text,
                )

            LOGGER.info("Ingested %s -> %s", source.document_id, processed_path)
            results.append(IngestionResult(source.document_id, True))
            failures_by_id.pop(source.document_id, None)

        except (requests.RequestException, OSError, UnicodeError, ValueError, json.JSONDecodeError) as exc:
            if isinstance(exc, requests.HTTPError):
                message = f"HTTP error: {exc}"
            elif isinstance(exc, requests.RequestException):
                message = f"Request error: {exc}"
            else:
                message = str(exc)
            LOGGER.error("Failed to ingest %s: %s", source.document_id, message)
            results.append(IngestionResult(source.document_id, False, message))
            failures_by_id[source.document_id] = {
                "document_id": source.document_id,
                "url": source.source_url,
                "timestamp": _utc_timestamp(),
                "error": message,
            }

        if not reprocess_local and index < len(sources) - 1 and delay_seconds > 0:
            time.sleep(delay_seconds)

    if session is not None:
        session.close()
    successes = sum(result.success for result in results)
    failures = len(results) - successes
    save_failure_manifest(failure_manifest_path, failures_by_id)
    return {
        "successes": successes,
        "failures": failures,
        "attempted": len(results),
        "results": results,
    }


def print_ingestion_summary(summary: dict[str, Any]) -> None:
    """Print a concise, human-readable ingestion summary."""

    print("\nIngestion summary")
    print("=================")
    print(f"Successes: {summary['successes']}")
    print(f"Failures: {summary['failures']}")

    for result in summary["results"]:
        status = "SUCCESS" if result.success else "FAILURE"
        detail = f" - {result.error}" if result.error else ""
        print(f"[{status}] {result.document_id}{detail}")


def main(argv: list[str] | None = None) -> int:
    """Run network ingestion or reprocess existing local raw HTML."""

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Ingest configured TravelIQ HTML sources")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--retry-failed",
        action="store_true",
        help="process only document IDs recorded in data/failed_sources.json",
    )
    mode.add_argument(
        "--reprocess-local",
        action="store_true",
        help="reprocess existing data/raw HTML files without downloading",
    )
    args = parser.parse_args(argv)
    summary = ingest_documents(
        retry_failed=args.retry_failed,
        reprocess_local=args.reprocess_local,
    )
    print_ingestion_summary(summary)
    return 1 if summary["failures"] else 0


if __name__ == "__main__":
    sys.exit(main())
