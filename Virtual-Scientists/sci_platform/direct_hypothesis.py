import argparse
import json
import os
import sys
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent
AGENTSCOPE_SRC = CURRENT_DIR.parent / "agentscope-main" / "src"
if str(AGENTSCOPE_SRC) not in sys.path:
    sys.path.append(str(AGENTSCOPE_SRC))

import agentscope
from agentscope.manager import ASManager, ModelManager
from agentscope.message import Msg


SYSTEM_PROMPT = """You are a scientific hypothesis generator.

Your job is to take:
1. a user-provided seed idea
2. one or more user-provided reference papers

and generate forward-looking, testable research hypotheses that extend, combine, challenge, or operationalize the idea.

Requirements:
- Stay grounded in the supplied idea and papers.
- Do not merely summarize the references.
- Prefer concrete, falsifiable hypotheses over vague directions.
- Point out what is genuinely new relative to the references.
- Propose experiments that could validate or falsify each hypothesis.
- Be realistic about risks, confounders, and feasibility.
"""


USER_PROMPT_TEMPLATE = """Generate {hypothesis_count} forward hypotheses around the user's seed idea.

Seed Idea:
{idea}

Reference Papers:
{papers}

Return valid JSON only in this shape:
{{
  "seed_idea": "...",
  "hypotheses": [
    {{
      "title": "...",
      "hypothesis": "...",
      "why_it_follows": "...",
      "novelty_relative_to_references": "...",
      "key_mechanism_or_claim": "...",
      "test_plan": [
        "...",
        "..."
      ],
      "expected_signal": "...",
      "main_risk_or_confounder": "...",
      "feasibility": "low|medium|high"
    }}
  ]
}}
"""


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate forward hypotheses from a user idea and reference paper(s).",
    )
    parser.add_argument(
        "--model-config-path",
        default=str(CURRENT_DIR / "configs" / "model_configs.json"),
        help="Path to the AgentScope model config JSON file.",
    )
    parser.add_argument(
        "--model-config-name",
        default=os.environ.get("VIRSCI_AGENT_MODEL", "gemini_flash"),
        help="Model config name to use for generation.",
    )
    parser.add_argument(
        "--google-api-key",
        help="Optional Gemini API key. If omitted, GOOGLE_API_KEY is used.",
    )
    parser.add_argument(
        "--idea-text",
        help="Seed idea as raw text.",
    )
    parser.add_argument(
        "--idea-file",
        help="Path to a text file containing the seed idea.",
    )
    parser.add_argument(
        "--paper-file",
        action="append",
        default=[],
        help="Path to a text file containing a reference paper. Can be repeated.",
    )
    parser.add_argument(
        "--paper-text",
        action="append",
        default=[],
        help="Raw reference paper text. Can be repeated.",
    )
    parser.add_argument(
        "--hypothesis-count",
        type=int,
        default=3,
        help="How many hypotheses to generate.",
    )
    parser.add_argument(
        "--output",
        help="Optional path to save the JSON result.",
    )
    return parser.parse_args()


def read_optional_text(text_value, file_path, label):
    if text_value:
        return text_value.strip()
    if file_path:
        return Path(file_path).expanduser().read_text().strip()
    raise ValueError(f"Provide either --{label}-text or --{label}-file.")


def read_papers(paper_files, paper_texts):
    paper_blocks = []

    for index, file_path in enumerate(paper_files, start=1):
        text = Path(file_path).expanduser().read_text().strip()
        if text:
            paper_blocks.append(
                {
                    "source": str(Path(file_path).expanduser().resolve()),
                    "content": text,
                },
            )

    base_index = len(paper_blocks)
    for offset, text in enumerate(paper_texts, start=1):
        if text and text.strip():
            paper_blocks.append(
                {
                    "source": f"inline_paper_{base_index + offset}",
                    "content": text.strip(),
                },
            )

    if not paper_blocks:
        raise ValueError("Provide at least one --paper-file or --paper-text.")

    return paper_blocks


def format_papers_for_prompt(papers):
    sections = []
    for index, paper in enumerate(papers, start=1):
        sections.append(
            f"Paper {index}\n"
            f"Source: {paper['source']}\n"
            f"Content:\n{paper['content']}"
        )
    return "\n\n".join(sections)


def build_prompt(idea, papers, hypothesis_count):
    return USER_PROMPT_TEMPLATE.format(
        hypothesis_count=hypothesis_count,
        idea=idea,
        papers=format_papers_for_prompt(papers),
    )


def extract_json_from_response(response_text):
    response_text = response_text.strip()
    start = response_text.find("{")
    end = response_text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("Model response did not contain a JSON object.")
    return response_text[start : end + 1]


def main():
    args = parse_args()

    if args.google_api_key:
        os.environ["GOOGLE_API_KEY"] = args.google_api_key

    idea = read_optional_text(args.idea_text, args.idea_file, "idea")
    papers = read_papers(args.paper_file, args.paper_text)

    ASManager.get_instance().model.clear_model_configs()
    agentscope.init(model_configs=str(Path(args.model_config_path).expanduser().resolve()))
    model = ModelManager.get_instance().get_model_by_config_name(args.model_config_name)

    prompt = model.format(
        Msg(name="system", role="system", content=SYSTEM_PROMPT),
        Msg(
            name="user",
            role="user",
            content=build_prompt(idea, papers, args.hypothesis_count),
        ),
    )
    response = model(prompt).text
    parsed = json.loads(extract_json_from_response(response))

    output_text = json.dumps(parsed, indent=2)
    if args.output:
        output_path = Path(args.output).expanduser()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(output_text)

    print(output_text)


if __name__ == "__main__":
    main()
