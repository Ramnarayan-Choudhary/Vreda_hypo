import argparse
import os
from tqdm import tqdm

from utils import data_io, s2
from knowledge.store import KnowledgeStore
from models.gemini import GeminiClient
from pipelines.research_pipeline import ResearchPipeline


def load_env_file(file_path: str = '.env') -> None:
    if not os.path.exists(file_path):
        return

    with open(file_path, 'r', encoding='utf-8') as env_file:
        for raw_line in env_file:
            line = raw_line.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue

            key, value = line.split('=', 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")

            if key and key not in os.environ:
                os.environ[key] = value


def parse_model_names(model_name: str) -> tuple[str, list[str]]:
    models = [model.strip() for model in model_name.split(',') if model.strip()]
    if not models:
        return 'gemini-2.5-flash', []
    return models[0], models[1:]


def fetch_resources(paper: dict, knowledge_store: KnowledgeStore):
    references = s2.get_related_papers(paper)

    paper_ids = [
        paper_id for paper_id in (
            [paper.get('corpusId')] + [reference.get('corpusId') for reference in references]
        )
        if paper_id is not None
    ]
    entities = knowledge_store.get_relevant_entities(paper_ids)
    if len(entities) < 10:
        fallback_entities = s2.extract_text_entities([paper, *references], top_k=20)
        entities = list(dict.fromkeys([*entities, *fallback_entities]))[:30]
    return references, entities


def resolve_papers(input_records: list):
    fetched_papers = {}
    fetch_ids = []
    for record in input_records:
        if record.get('corpusid') is not None:
            fetch_ids.append(f'CorpusId:{record["corpusid"]}')
            continue

        external_ids = record.get('externalids') or {}
        if external_ids.get('ArXiv'):
            fetch_ids.append(f'ArXiv:{external_ids["ArXiv"]}')
        elif external_ids.get('DOI'):
            fetch_ids.append(f'DOI:{external_ids["DOI"]}')

    if fetch_ids:
        fetched = s2.get_papers(fetch_ids)
        for paper in fetched:
            if not isinstance(paper, dict):
                continue
            if paper.get('corpusId') is not None:
                fetched_papers[paper.get('corpusId')] = paper
            external_ids = paper.get('externalIds') or {}
            if external_ids.get('ArXiv'):
                fetched_papers[f'ArXiv:{external_ids["ArXiv"]}'] = paper
            if external_ids.get('DOI'):
                fetched_papers[f'DOI:{external_ids["DOI"]}'] = paper

    papers = []
    for record in input_records:
        external_ids = record.get('externalids') or {}
        fetched_paper = None
        if record.get('corpusid') in fetched_papers:
            fetched_paper = fetched_papers[record.get('corpusid')]
        elif external_ids.get('ArXiv') and f'ArXiv:{external_ids["ArXiv"]}' in fetched_papers:
            fetched_paper = fetched_papers[f'ArXiv:{external_ids["ArXiv"]}']
        elif external_ids.get('DOI') and f'DOI:{external_ids["DOI"]}' in fetched_papers:
            fetched_paper = fetched_papers[f'DOI:{external_ids["DOI"]}']

        if fetched_paper is not None:
            merged = dict(fetched_paper)
            if record.get('corpusid') is not None and merged.get('corpusId') is None:
                merged['corpusId'] = record.get('corpusid')
            if record.get('title') and not merged.get('title'):
                merged['title'] = record.get('title')
            if record.get('abstract') and not merged.get('abstract'):
                merged['abstract'] = record.get('abstract')
            if record.get('year') and not merged.get('year'):
                merged['year'] = record.get('year')
            if record.get('externalids') and not merged.get('externalIds'):
                merged['externalIds'] = record.get('externalids')
            papers.append(merged)
        elif record.get('title') and record.get('abstract'):
            papers.append(
                {
                    'corpusId': record.get('corpusid'),
                    'title': record.get('title'),
                    'abstract': record.get('abstract'),
                    'year': record.get('year'),
                    'url': record.get('url'),
                    'externalIds': record.get('externalids'),
                    'paperId': None,
                    'referenceCount': 0,
                    'embedding': None,
                }
            )
    return papers


def run(
    input_records: list,
    knowledge_store: KnowledgeStore,
    api_client: GeminiClient,
    results_path: str = './results/ideas.jsonl',
):
    papers = s2.filter_papers(resolve_papers(input_records), categories=['title', 'abstract'])

    results = []

    for paper in tqdm(papers):
        context = {'paper': {key: paper.get(key) for key in ('title', 'abstract')}}
        
        references, entities = fetch_resources(paper, knowledge_store)
        context.update(references=references, entities=entities)

        research_pipeline = ResearchPipeline(api_client=api_client)
        context = research_pipeline.run(context)

        results.append(context)
        data_io.save_result(results_path, context)

    return results


if __name__ == "__main__":
    argparser = argparse.ArgumentParser()
    argparser.add_argument('--data-path', '-d', default='./data/papers.jsonl')
    argparser.add_argument('--knowledge-path', '-k', default='./data/knowledge.jsonl')
    argparser.add_argument('--model-name', '-m', default='gemini-2.5-flash')
    argparser.add_argument('--results-path', '-r', default='./results/ideas.jsonl')
    args = argparser.parse_args()

    load_env_file()

    input_records = data_io.load_input_records(args.data_path)
    knowledge_store = KnowledgeStore(args.knowledge_path)
    primary_model, fallback_models = parse_model_names(args.model_name)

    api_client = GeminiClient(model=primary_model, fallback_models=fallback_models)

    results = run(input_records, knowledge_store, api_client, results_path=args.results_path)
