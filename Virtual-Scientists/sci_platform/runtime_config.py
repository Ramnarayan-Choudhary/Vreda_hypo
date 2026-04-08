import os
from pathlib import Path


CURRENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = CURRENT_DIR.parent
DEFAULT_MODEL_CONFIG_PATH = CURRENT_DIR / "configs" / "model_configs.json"


def add_shared_platform_args(parser):
    parser.add_argument(
        "--model-config-path",
        default=str(DEFAULT_MODEL_CONFIG_PATH),
        help="Path to the AgentScope model config JSON file.",
    )
    parser.add_argument(
        "--data-dir",
        default=os.environ.get("VIRSCI_DATA_DIR"),
        help="Root directory containing papers, papers_future, books, adjacency.txt, and FAISS index files.",
    )
    parser.add_argument(
        "--papers-dir",
        help="Directory containing historical paper .txt files.",
    )
    parser.add_argument(
        "--future-papers-dir",
        help="Directory containing future paper .txt files.",
    )
    parser.add_argument(
        "--authors-dir",
        help="Directory containing author_*.txt files.",
    )
    parser.add_argument(
        "--adjacency-path",
        help="Path to adjacency.txt, or a directory containing it.",
    )
    parser.add_argument(
        "--paper-index-path",
        help="Path to faiss_index.index.",
    )
    parser.add_argument(
        "--future-paper-index-path",
        help="Path to faiss_index_future.index.",
    )
    parser.add_argument(
        "--agent-model-config",
        default=os.environ.get("VIRSCI_AGENT_MODEL", "gemini_flash"),
        help="Model config name for scientist agents.",
    )
    parser.add_argument(
        "--review-model-config",
        default=os.environ.get("VIRSCI_REVIEW_MODEL", "gemini_flash"),
        help="Model config name for reviewer agents.",
    )
    parser.add_argument(
        "--embedding-model-config",
        default=os.environ.get("VIRSCI_EMBED_MODEL", "gemini_embedding"),
        help="Embedding model config name used for RAG and FAISS queries.",
    )
    parser.add_argument(
        "--retrieval-backend",
        default=os.environ.get("VIRSCI_RETRIEVAL_BACKEND", "keyword"),
        choices=["keyword", "faiss"],
        help="Paper retrieval backend. Use `keyword` to avoid rebuilding FAISS indexes for Gemini.",
    )
    parser.add_argument(
        "--paper-search-backend",
        default=os.environ.get("VIRSCI_PAPER_SEARCH_BACKEND", "local"),
        choices=["local", "semantic_scholar"],
        help="Where idea-stage reference papers come from. `semantic_scholar` searches the internet each run.",
    )
    parser.add_argument(
        "--seed-topic",
        help="Optional user-provided topic or idea hint. When set, the simulator skips autonomous topic selection and starts from this topic.",
    )
    parser.add_argument(
        "--google-api-key",
        help="Optional Gemini API key. If omitted, GOOGLE_API_KEY is used.",
    )
    parser.add_argument(
        "--semantic-scholar-api-key",
        help="Optional Semantic Scholar API key. If omitted, S2_API_KEY is used.",
    )
    parser.add_argument(
        "--agent-num",
        type=int,
        default=1,
        help="How many scientist nodes to activate from the adjacency graph.",
    )
    parser.add_argument(
        "--review-num",
        type=int,
        default=2,
        help="Number of reviewer agents.",
    )
    parser.add_argument(
        "--skip-check",
        action="store_true",
        help="Skip novelty checking and go directly to abstract generation.",
    )
    parser.add_argument(
        "--use-faiss-gpu",
        action="store_true",
        help="Attempt to move FAISS indexes to GPU when available.",
    )
    parser.add_argument(
        "--enable-knowledge-bank",
        action="store_true",
        help="Build the author knowledge-bank index for RAG. This is disabled by default for local Gemini runs.",
    )
    return parser


def apply_runtime_env(args):
    if getattr(args, "google_api_key", None):
        os.environ["GOOGLE_API_KEY"] = args.google_api_key
    if getattr(args, "semantic_scholar_api_key", None):
        os.environ["S2_API_KEY"] = args.semantic_scholar_api_key


def _path_or_default(explicit_value, data_dir, filename):
    if explicit_value:
        return explicit_value
    if data_dir:
        return str(Path(data_dir).expanduser().resolve() / filename)
    return None


def build_platform_kwargs(args):
    apply_runtime_env(args)
    return {
        "model_configuration": args.model_config_path,
        "data_dir": args.data_dir,
        "paper_folder_path": _path_or_default(args.papers_dir, args.data_dir, "papers"),
        "future_paper_folder_path": _path_or_default(
            args.future_papers_dir,
            args.data_dir,
            "papers_future",
        ),
        "author_info_dir": _path_or_default(args.authors_dir, args.data_dir, "books"),
        "adjacency_matrix_path": _path_or_default(
            args.adjacency_path,
            args.data_dir,
            "adjacency.txt",
        ),
        "paper_index_path": _path_or_default(
            args.paper_index_path,
            args.data_dir,
            "faiss_index.index",
        ),
        "future_paper_index_path": _path_or_default(
            args.future_paper_index_path,
            args.data_dir,
            "faiss_index_future.index",
        ),
        "agent_num": args.agent_num,
        "agent_model_config_name": args.agent_model_config,
        "review_model_config_name": args.review_model_config,
        "embedding_model_config_name": args.embedding_model_config,
        "retrieval_backend": args.retrieval_backend,
        "paper_search_backend": args.paper_search_backend,
        "review_num": args.review_num,
        "skip_check": args.skip_check,
        "use_faiss_gpu": args.use_faiss_gpu,
        "use_knowledge_bank": args.enable_knowledge_bank,
        "seed_topic": args.seed_topic,
    }
