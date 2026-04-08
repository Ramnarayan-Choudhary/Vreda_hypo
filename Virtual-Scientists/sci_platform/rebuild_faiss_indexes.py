import argparse
import os
import sys
from pathlib import Path

import faiss
import numpy as np
from tqdm import tqdm

CURRENT_DIR = Path(__file__).resolve().parent
AGENTSCOPE_SRC = CURRENT_DIR.parent / "agentscope-main" / "src"
if str(AGENTSCOPE_SRC) not in sys.path:
    sys.path.append(str(AGENTSCOPE_SRC))

import agentscope
from agentscope.manager import ASManager, ModelManager

from utils.scientist_utils import read_txt_files_as_dict


def parse_args():
    parser = argparse.ArgumentParser(
        description="Rebuild VirSci FAISS indexes with the configured embedding model.",
    )
    parser.add_argument(
        "--model-config-path",
        default=str(CURRENT_DIR / "configs" / "model_configs.json"),
    )
    parser.add_argument(
        "--embedding-model-config",
        default="gemini_embedding",
    )
    parser.add_argument("--google-api-key")
    parser.add_argument("--papers-dir", required=True)
    parser.add_argument("--future-papers-dir", required=True)
    parser.add_argument("--paper-index-out", required=True)
    parser.add_argument("--future-paper-index-out", required=True)
    return parser.parse_args()


def embed_papers(model, papers, output_path):
    first_text = papers[0].get("abstract") or papers[0].get("title") or ""
    first_embedding = np.asarray(model(first_text).embedding, dtype="float32")
    index = faiss.IndexFlatL2(first_embedding.shape[0])
    index.add(np.asarray([first_embedding], dtype="float32"))

    for paper in tqdm(papers[1:], desc=f"Embedding -> {output_path.name}"):
        text = paper.get("abstract") or paper.get("title") or ""
        embedding = np.asarray(model(text).embedding, dtype="float32")
        index.add(np.asarray([embedding], dtype="float32"))

    faiss.write_index(index, str(output_path))
    print(
        f"Saved {output_path} with dim={index.d} ntotal={index.ntotal}",
    )


def main():
    args = parse_args()
    if args.google_api_key:
        os.environ["GOOGLE_API_KEY"] = args.google_api_key

    ASManager.get_instance().model.clear_model_configs()
    agentscope.init(model_configs=args.model_config_path)
    embedding_model = ModelManager.get_instance().get_model_by_config_name(
        args.embedding_model_config,
    )

    papers = read_txt_files_as_dict(args.papers_dir)
    future_papers = read_txt_files_as_dict(args.future_papers_dir)

    paper_index_out = Path(args.paper_index_out).expanduser().resolve()
    future_index_out = Path(args.future_paper_index_out).expanduser().resolve()
    paper_index_out.parent.mkdir(parents=True, exist_ok=True)
    future_index_out.parent.mkdir(parents=True, exist_ok=True)

    embed_papers(embedding_model, papers, paper_index_out)
    embed_papers(embedding_model, future_papers, future_index_out)


if __name__ == "__main__":
    main()
