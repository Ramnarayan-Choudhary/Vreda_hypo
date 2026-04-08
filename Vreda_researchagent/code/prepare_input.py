import argparse
import json

from utils.paper_input import (
    PaperResolutionError,
    build_research_agent_record,
    resolve_paper_input,
    write_research_agent_input,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Resolve an arXiv ID, paper URL, DOI, or title into a "
            "ResearchAgent-compatible JSONL seed file."
        )
    )
    parser.add_argument(
        "--input",
        "-i",
        required=True,
        help="arXiv ID, paper URL, DOI, or exact/near-exact paper title",
    )
    parser.add_argument(
        "--output",
        "-o",
        default="./tmp/resolved_input.jsonl",
        help="Where to write the one-line JSONL file for ResearchAgent",
    )
    args = parser.parse_args()

    try:
        paper = resolve_paper_input(args.input)
        record = build_research_agent_record(paper, args.input)
        write_research_agent_input(args.output, record)
    except PaperResolutionError as exc:
        parser.exit(status=1, message=f"Resolution error: {exc}\n")
    except Exception as exc:
        parser.exit(status=1, message=f"Unexpected error: {exc}\n")

    print("Resolved paper:")
    print(json.dumps(paper, indent=2, ensure_ascii=False))
    print(f"\nWrote ResearchAgent input to: {args.output}")
    print("\nRun the agent with:")
    print(
        "python code/main.py "
        f"--data-path {args.output} "
        "--knowledge-path ./data/knowledge.jsonl "
        "--model-name gemini-2.5-flash,gemini-2.5-flash-lite"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
