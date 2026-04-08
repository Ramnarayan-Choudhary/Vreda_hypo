import os
import re
import time
from collections import Counter
from itertools import chain

import requests
import torch
from sentence_transformers.util import cos_sim


SEMANTIC_SCHOLAR_API_KEY = os.getenv('SEMANTIC_SCHOLAR_API_KEY')
SEMANTIC_SCHOLAR_HEADERS = (
    {'x-api-key': SEMANTIC_SCHOLAR_API_KEY}
    if SEMANTIC_SCHOLAR_API_KEY else
    {}
)

STOPWORDS = {
    'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from', 'how',
    'in', 'into', 'is', 'it', 'its', 'of', 'on', 'or', 'that', 'the', 'their',
    'this', 'to', 'using', 'with',
}


def _merge_headers(headers):
    merged = dict(SEMANTIC_SCHOLAR_HEADERS)
    merged.update(headers or {})
    return merged


def _copy_default(return_type):
    if isinstance(return_type, list):
        return list(return_type)
    if isinstance(return_type, dict):
        return dict(return_type)
    return return_type


def _should_retry(response: requests.Response) -> bool:
    return response.status_code == 429 or 500 <= response.status_code < 600


def get_request(url, headers, params, timeout=60, return_type=[], max_retries: int = 3):
    for attempt in range(max_retries + 1):
        try:
            response = requests.get(
                url,
                headers=_merge_headers(headers),
                params=params,
                timeout=timeout,
            )
            if _should_retry(response) and attempt < max_retries:
                time.sleep(2 ** attempt)
                continue
            response.raise_for_status()
            return response.json()
        except Exception:
            if attempt == max_retries:
                return _copy_default(return_type)
    return _copy_default(return_type)


def post_request(url, headers, params, json, timeout=60, return_type=[], max_retries: int = 3):
    for attempt in range(max_retries + 1):
        try:
            response = requests.post(
                url,
                headers=_merge_headers(headers),
                params=params,
                json=json,
                timeout=timeout,
            )
            if _should_retry(response) and attempt < max_retries:
                time.sleep(2 ** attempt)
                continue
            response.raise_for_status()
            return response.json()
        except Exception:
            if attempt == max_retries:
                return _copy_default(return_type)
    return _copy_default(return_type)


def batched(items: list, batch_size: int):
    return [items[i:i + batch_size] for i in range(0, len(items), batch_size)]


def flatten_list(items: list):
    return list(chain.from_iterable(items)) if items and items[0] is not None else []


def dedupe_papers(papers: list):
    seen = set()
    results = []
    for paper in papers:
        if not isinstance(paper, dict):
            continue
        key = (
            paper.get('paperId')
            or paper.get('corpusId')
            or (paper.get('title') or '').strip().lower()
        )
        if not key or key in seen:
            continue
        seen.add(key)
        results.append(paper)
    return results


def get_papers(
    ids: list,
    fields: list = ['corpusId', 'paperId', 'title', 'abstract', 'year', 'publicationDate', 'referenceCount', 'citationCount', 'externalIds', 'embedding.specter_v2'],
    batch_size: int = 100,
):
    response = [
        post_request(
            'https://api.semanticscholar.org/graph/v1/paper/batch',
            headers={},
            params={'fields': ','.join(fields)},
            json={'ids': ids_batched},
        )
        for ids_batched in batched(ids, batch_size)
    ]
    return flatten_list(response)


def filter_papers(
    papers: list,
    categories: list = ['title', 'abstract', 'embedding'],
):
    return [
        paper for paper in papers
        if isinstance(paper, dict)
        and all(paper.get(category) is not None for category in categories)
    ]


def get_relevant_references(
    paper: dict,
    fields: list = ['paperId', 'corpusId', 'isInfluential', 'title', 'abstract', 'year', 'publicationDate'],
    batch_size: int = 1000,
    top_k: int = 10,
):
    references = [
        get_request(
            f'https://api.semanticscholar.org/graph/v1/paper/{paper["paperId"]}/references',
            headers={},
            params={'fields': ','.join(fields), 'offset': index * batch_size, 'limit': batch_size},
            return_type={'data': []},
        ).get('data', [])
        for index in range(0, paper['referenceCount'] // batch_size + 1)
    ]

    references = [
        reference for reference in flatten_list(references)
        if all(reference['citedPaper'][category] is not None for category in ['paperId', 'title', 'abstract'])
    ]

    reference2embedding = get_paper2embedding([reference['citedPaper']['paperId'] for reference in references])
    similar_reference_indices = (
        torch.topk(
            cos_sim(
                paper['embedding']['vector'],
                list(reference2embedding.values()),
            ),
            k=min(top_k, len(reference2embedding)),
        ).indices[0].tolist()
        if len(reference2embedding) > 0 else []
    )
    similar_reference_ids = [list(reference2embedding.keys())[index] for index in similar_reference_indices]

    return [
        reference['citedPaper'] for reference in references
        if reference['citedPaper']['paperId'] in similar_reference_ids
    ]


def get_direct_references(
    paper: dict,
    fields: list = ['paperId', 'corpusId', 'title', 'abstract', 'year', 'publicationDate'],
    batch_size: int = 1000,
    top_k: int = 10,
):
    if not paper.get('paperId') or not paper.get('referenceCount'):
        return []

    references = [
        get_request(
            f'https://api.semanticscholar.org/graph/v1/paper/{paper["paperId"]}/references',
            headers={},
            params={'fields': ','.join(fields), 'offset': index * batch_size, 'limit': batch_size},
            return_type={'data': []},
        ).get('data', [])
        for index in range(0, paper['referenceCount'] // batch_size + 1)
    ]

    references = [
        reference.get('citedPaper')
        for reference in flatten_list(references)
        if isinstance(reference, dict)
        and isinstance(reference.get('citedPaper'), dict)
        and reference['citedPaper'].get('title') is not None
        and reference['citedPaper'].get('abstract') is not None
    ]
    return references[:top_k]


def build_related_query(title: str, abstract: str | None = None, max_terms: int = 14):
    text = ' '.join(filter(None, [title, abstract or '']))
    tokens = re.findall(r"[A-Za-z][A-Za-z0-9\-]{3,}", text.lower())
    keywords = []
    for token in tokens:
        if token in STOPWORDS or token in keywords:
            continue
        keywords.append(token)
        if len(keywords) >= max_terms:
            break
    return ' '.join(keywords) if keywords else title


def search_papers(
    query: str,
    fields: list = ['paperId', 'corpusId', 'title', 'abstract', 'year', 'publicationDate', 'citationCount'],
    limit: int = 10,
    year: str | None = None,
):
    params = {'query': query, 'fields': ','.join(fields), 'limit': limit}
    if year:
        params['year'] = year
    response = get_request(
        'https://api.semanticscholar.org/graph/v1/paper/search',
        headers={},
        params=params,
        return_type={'data': []},
    )
    return response.get('data', []) if isinstance(response, dict) else []


def get_recommended_papers(
    paper_id: str,
    fields: list = ['paperId', 'corpusId', 'title', 'abstract', 'year', 'publicationDate', 'citationCount'],
    top_k: int = 10,
):
    response = post_request(
        'https://api.semanticscholar.org/recommendations/v1/papers',
        headers={},
        params={'fields': ','.join(fields), 'limit': top_k},
        json={'positivePaperIds': [paper_id], 'negativePaperIds': []},
        return_type={'recommendedPapers': []},
    )
    papers = response.get('recommendedPapers', []) if isinstance(response, dict) else []
    return [
        paper for paper in papers
        if isinstance(paper, dict)
        and paper.get('title') is not None
        and paper.get('abstract') is not None
        and paper.get('paperId') != paper_id
    ]


def _title_phrase(title: str, max_words: int = 8):
    words = [word for word in re.findall(r"[A-Za-z0-9\-]+", title) if word]
    return ' '.join(words[:max_words])


def search_related_papers(
    paper: dict,
    top_k: int = 10,
):
    title = (paper.get('title') or '').strip()
    if not title:
        return []

    query_candidates = [
        f"\"{title}\"",
        build_related_query(title, paper.get('abstract')),
    ]
    short_title = _title_phrase(title)
    if short_title and short_title not in query_candidates:
        query_candidates.append(short_title)

    candidates = []
    for query in query_candidates:
        candidates.extend(
            search_papers(
                query,
                limit=max(top_k * 2, 10),
            )
        )
        if len(candidates) >= top_k * 3:
            break

    target_title = title.lower()
    results = []
    for candidate in dedupe_papers(candidates):
        if not isinstance(candidate, dict):
            continue
        if candidate.get('title') is None or candidate.get('abstract') is None:
            continue
        if (candidate.get('title') or '').strip().lower() == target_title:
            continue
        results.append(candidate)
        if len(results) >= top_k:
            break
    return results


def get_related_papers(paper: dict, top_k: int = 10):
    candidates = []

    if paper.get('paperId'):
        candidates.extend(get_recommended_papers(paper['paperId'], top_k=top_k))

    if paper.get('paperId') and paper.get('referenceCount'):
        if paper.get('embedding') is not None:
            candidates.extend(get_relevant_references(paper, top_k=top_k))
        candidates.extend(get_direct_references(paper, top_k=top_k))

    candidates.extend(search_related_papers(paper, top_k=top_k))
    return dedupe_papers(candidates)[:top_k]


def extract_text_entities(papers: list, top_k: int = 20):
    counter = Counter()
    for paper in papers:
        if not isinstance(paper, dict):
            continue
        for field, weight in (('title', 3), ('abstract', 1)):
            text = paper.get(field)
            if not text:
                continue
            tokens = re.findall(r"[A-Za-z][A-Za-z0-9\-]{3,}", text.lower())
            for token in tokens:
                if token in STOPWORDS:
                    continue
                counter[token] += weight

    return [token for token, _ in counter.most_common(top_k)]


def get_paper2embedding(ids: list):
    return {
        paper['paperId']: paper['embedding']['vector']
        for paper in get_papers(ids, fields=['paperId', 'embedding.specter_v2'])
        if (
            isinstance(paper, dict)
            and paper.get('paperId') is not None
            and paper.get('embedding') is not None
        )
    }
