import json
import os
import re
import xml.etree.ElementTree as ET
from html import unescape
from typing import Any, Dict, Optional
from urllib.parse import quote, urlparse

import requests


SEMANTIC_SCHOLAR_API = "https://api.semanticscholar.org/graph/v1"
ARXIV_API = "http://export.arxiv.org/api/query"
DEFAULT_FIELDS = "title,corpusId,url,year,externalIds"
REQUEST_HEADERS = {
    "User-Agent": "ResearchAgentInputResolver/1.0"
}

ARXIV_ID_PATTERN = re.compile(
    r"(?i)(?:arxiv:)?("
    r"(?:\d{4}\.\d{4,5}(?:v\d+)?)"
    r"|"
    r"(?:[a-z\-]+(?:\.[A-Z]{2})?/\d{7}(?:v\d+)?)"
    r")"
)
DOI_PATTERN = re.compile(r"(?i)(10\.\d{4,9}/[-._;()/:A-Z0-9]+)")


class PaperResolutionError(RuntimeError):
    pass


def _get_json(url: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    response = requests.get(
        url,
        params=params or {},
        headers=REQUEST_HEADERS,
        timeout=30,
    )
    response.raise_for_status()
    return response.json()


def _get_text(url: str) -> tuple[str, str]:
    response = requests.get(url, headers=REQUEST_HEADERS, timeout=30)
    response.raise_for_status()
    return response.text, response.headers.get("Content-Type", "")


def _clean_identifier(value: str) -> str:
    return value.strip().strip().strip(",.;)")


def normalize_acl_url(url: str) -> str:
    if "aclanthology.org" not in url:
        return url

    parsed = urlparse(url)
    path = parsed.path
    if path.endswith(".pdf"):
        path = path[:-4]

    return f"{parsed.scheme}://{parsed.netloc}{path}"


def build_arxiv_abs_url(arxiv_id: str) -> str:
    return f"https://arxiv.org/abs/{arxiv_id}"


def extract_arxiv_id(value: str) -> Optional[str]:
    match = ARXIV_ID_PATTERN.search(value.strip())
    if not match:
        return None

    identifier = _clean_identifier(match.group(1))
    return re.sub(r"v\d+$", "", identifier, flags=re.IGNORECASE)


def extract_doi(value: str) -> Optional[str]:
    match = DOI_PATTERN.search(value)
    if not match:
        return None

    return _clean_identifier(match.group(1))


def fetch_arxiv_metadata(arxiv_id: str) -> Optional[Dict[str, Any]]:
    response = requests.get(
        ARXIV_API,
        params={"id_list": arxiv_id},
        headers=REQUEST_HEADERS,
        timeout=30,
    )
    response.raise_for_status()

    root = ET.fromstring(response.text)
    namespace = {
        "atom": "http://www.w3.org/2005/Atom",
        "arxiv": "http://arxiv.org/schemas/atom",
    }
    entry = root.find("atom:entry", namespace)
    if entry is None:
        return None

    title = entry.findtext("atom:title", default="", namespaces=namespace)
    abstract = entry.findtext("atom:summary", default="", namespaces=namespace)
    published = entry.findtext("atom:published", default="", namespaces=namespace)
    doi = entry.findtext("arxiv:doi", default="", namespaces=namespace)
    year = int(published[:4]) if published[:4].isdigit() else None

    title = re.sub(r"\s+", " ", title).strip() or None
    abstract = re.sub(r"\s+", " ", abstract).strip() or None
    doi = doi.strip() or None

    if not title:
        return None

    return {
        "corpusId": None,
        "title": title,
        "abstract": abstract,
        "url": build_arxiv_abs_url(arxiv_id),
        "year": year,
        "externalIds": {"ArXiv": arxiv_id, **({"DOI": doi} if doi else {})},
    }


def extract_meta_content(html: str, key: str) -> Optional[str]:
    patterns = [
        rf'<meta[^>]+name=["\']{re.escape(key)}["\'][^>]+content=["\'](.*?)["\']',
        rf'<meta[^>]+property=["\']{re.escape(key)}["\'][^>]+content=["\'](.*?)["\']',
        rf'<meta[^>]+content=["\'](.*?)["\'][^>]+name=["\']{re.escape(key)}["\']',
        rf'<meta[^>]+content=["\'](.*?)["\'][^>]+property=["\']{re.escape(key)}["\']',
    ]
    for pattern in patterns:
        match = re.search(pattern, html, flags=re.IGNORECASE | re.DOTALL)
        if match:
            return unescape(match.group(1).strip())
    return None


def extract_title_from_html(html: str) -> Optional[str]:
    for key in ("citation_title", "dc.title", "og:title", "twitter:title"):
        title = extract_meta_content(html, key)
        if title:
            return title

    match = re.search(r"<title>(.*?)</title>", html, flags=re.IGNORECASE | re.DOTALL)
    if match:
        return unescape(match.group(1).strip())
    return None


def extract_abstract_from_html(html: str) -> Optional[str]:
    for key in ("citation_abstract", "description", "og:description", "twitter:description"):
        abstract = extract_meta_content(html, key)
        if abstract:
            return abstract
    return None


def fetch_url_metadata(url: str) -> Dict[str, Optional[str]]:
    normalized_url = normalize_acl_url(url)
    html, content_type = _get_text(normalized_url)

    if "pdf" in content_type.lower():
        raise PaperResolutionError(
            "The URL points to a PDF without easy metadata extraction. "
            "Use the paper landing page URL or an arXiv ID."
        )

    title = extract_title_from_html(html)
    abstract = extract_abstract_from_html(html)
    doi = (
        extract_meta_content(html, "citation_doi")
        or extract_meta_content(html, "dc.identifier")
        or extract_doi(html)
    )
    arxiv_id = (
        extract_meta_content(html, "citation_arxiv_id")
        or extract_arxiv_id(html)
    )

    return {
        "url": normalized_url,
        "title": title,
        "abstract": abstract,
        "doi": doi,
        "arxiv_id": arxiv_id,
    }


def resolve_by_direct_identifier(prefix: str, identifier: str) -> Dict[str, Any]:
    encoded_id = quote(f"{prefix}:{identifier}", safe="")
    url = f"{SEMANTIC_SCHOLAR_API}/paper/{encoded_id}"
    paper = _get_json(url, params={"fields": DEFAULT_FIELDS})
    if not paper.get("corpusId"):
        raise PaperResolutionError(f"Semantic Scholar did not return a corpusId for {prefix}:{identifier}")
    return paper


def try_resolve_by_direct_identifier(prefix: str, identifier: str) -> Optional[Dict[str, Any]]:
    try:
        return resolve_by_direct_identifier(prefix, identifier)
    except (requests.HTTPError, PaperResolutionError):
        return None


def search_by_title(title: str) -> Dict[str, Any]:
    match_url = f"{SEMANTIC_SCHOLAR_API}/paper/search/match"
    params = {"query": title, "fields": DEFAULT_FIELDS}

    try:
        paper = _get_json(match_url, params=params)
        if paper.get("corpusId"):
            return paper
    except requests.HTTPError:
        pass

    search_url = f"{SEMANTIC_SCHOLAR_API}/paper/search"
    search_result = _get_json(search_url, params={**params, "limit": 10})
    data = search_result.get("data") or []
    if not data:
        raise PaperResolutionError(f"No Semantic Scholar results found for title: {title}")

    normalized_query = title.strip().lower()
    exact_match = next(
        (paper for paper in data if (paper.get("title") or "").strip().lower() == normalized_query),
        None,
    )
    return exact_match or data[0]


def resolve_paper_input(user_input: str) -> Dict[str, Any]:
    value = user_input.strip()
    if not value:
        raise PaperResolutionError("Input is empty.")

    if value.lower().startswith(("http://", "https://")):
        arxiv_id = extract_arxiv_id(value)
        if arxiv_id:
            paper = try_resolve_by_direct_identifier("ARXIV", arxiv_id)
            if paper:
                return paper
            paper = fetch_arxiv_metadata(arxiv_id)
            if paper:
                return paper

        doi = extract_doi(value)
        if doi:
            paper = try_resolve_by_direct_identifier("DOI", doi)
            if paper:
                return paper

        metadata = fetch_url_metadata(value)

        if metadata.get("arxiv_id"):
            paper = try_resolve_by_direct_identifier("ARXIV", metadata["arxiv_id"])
            if paper:
                return paper

        if metadata.get("doi"):
            paper = try_resolve_by_direct_identifier("DOI", metadata["doi"])
            if paper:
                return paper

        if metadata.get("title"):
            return {
                "corpusId": None,
                "title": metadata["title"],
                "abstract": metadata.get("abstract"),
                "url": metadata.get("url"),
                "year": None,
                "externalIds": {"DOI": metadata["doi"]} if metadata.get("doi") else None,
            }

        raise PaperResolutionError(
            "Could not extract an arXiv ID, DOI, or title from the provided URL."
        )

    arxiv_id = extract_arxiv_id(value)
    if arxiv_id:
        paper = try_resolve_by_direct_identifier("ARXIV", arxiv_id)
        if paper:
            return paper
        paper = fetch_arxiv_metadata(arxiv_id)
        if paper:
            return paper
        raise PaperResolutionError(f"Could not resolve arXiv:{arxiv_id} via Semantic Scholar or arXiv API.")

    doi = extract_doi(value)
    if doi:
        return resolve_by_direct_identifier("DOI", doi)

    return search_by_title(value)


def build_research_agent_record(paper: Dict[str, Any], source_input: str) -> Dict[str, Any]:
    record = {
        "title": paper.get("title"),
        "abstract": paper.get("abstract"),
        "year": paper.get("year"),
        "url": paper.get("url"),
        "externalids": paper.get("externalIds"),
        "source_input": source_input,
    }
    if paper.get("corpusId") is not None:
        record["corpusid"] = paper["corpusId"]
    return record


def write_research_agent_input(output_path: str, record: Dict[str, Any]) -> None:
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as outfile:
        outfile.write(json.dumps(record, ensure_ascii=False) + "\n")
