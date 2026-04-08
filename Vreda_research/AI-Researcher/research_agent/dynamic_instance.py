"""
Dynamic Instance Generator — replaces hardcoded CATEGORY/INSTANCE_ID.

Given the user's research idea (prompt) and references (paper list),
this module:
1. Uses GPT-4o to extract paper titles + usages from free-form reference text
2. Uses GPT-4o to detect the research domain and generate a dynamic metaprompt
   (TASK, DATASET, BASELINE, COMPARISON, EVALUATION, REF)
3. Returns structures that are drop-in replacements for:
   - load_instance() → EvalMetadata
   - importlib.import_module(metaprompt) → data_module object
"""

import os
import json
import re
from datetime import datetime
from typing import List, Dict
from litellm import completion

_MODEL = lambda: os.getenv("COMPLETION_MODEL", "gpt-4o-2024-11-20")


def _llm(system: str, user: str, json_mode: bool = False) -> str:
    kwargs = dict(
        model=_MODEL(),
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0.3,
        max_tokens=4000,
    )
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    resp = completion(**kwargs)
    return resp.choices[0].message.content.strip()


def extract_papers_from_references(reference_text: str) -> List[Dict]:
    """
    Parse free-form reference text into structured [{reference, usage}] list.
    Works whether the user wrote numbered lists, bullet points, or plain text.
    """
    if not reference_text or not reference_text.strip():
        return []

    system = """You are a research paper parser. Extract all paper references from the user text.
Return a JSON object with key "papers" containing a list of objects, each with:
- "reference": the paper title (string)
- "usage": how it is used or a short description of its relevance (string)

If usage is not explicitly stated, write a brief inference from context.
Return ONLY valid JSON, no markdown."""

    raw = _llm(system, reference_text, json_mode=True)
    try:
        data = json.loads(raw)
        papers = data.get("papers", [])
        # Normalize keys
        result = []
        for p in papers:
            title = p.get("reference") or p.get("title") or p.get("name") or ""
            usage = p.get("usage") or p.get("description") or "Referenced as related work."
            if title.strip():
                result.append({"reference": title.strip(), "usage": usage.strip()})
        return result
    except Exception as e:
        print(f"[DynamicInstance] Paper extraction parse error: {e}")
        # Fallback: try to extract quoted/numbered titles manually
        titles = re.findall(r'Title:\s*([^;|\n]+)', reference_text, re.IGNORECASE)
        return [{"reference": t.strip(), "usage": "Referenced as related work."} for t in titles if t.strip()]


def _detect_domain_and_generate_metaprompt(research_idea: str, reference_text: str) -> Dict:
    """
    Use LLM to detect research domain and generate all metaprompt fields dynamically.
    Returns a dict with keys: TASK, DATASET, BASELINE, COMPARISON, EVALUATION, REF
    """
    system = """You are an expert ML researcher. Given a research idea and references, generate a
research metaprompt for an autonomous coding agent.

Return a JSON object with these exact keys:
- "domain": one-word label (e.g. "gnn", "vq", "diffusion", "recommendation", "reasoning", "transformer", "rl", "cv", "nlp", "general")
- "TASK": 1-3 sentence description of what ML task the agent should implement and train
- "DATASET": Which datasets to use and HOW to load them (include code snippets if relevant). Be specific about dataset names, sizes, and loading code using standard libraries (torch_geometric, torchvision, huggingface datasets, sklearn, etc.)
- "BASELINE": List of SOTA baseline models to compare against, with brief descriptions
- "COMPARISON": A LaTeX table showing expected performance ranges for baselines on the chosen datasets (make it realistic)
- "EVALUATION": Exact evaluation protocol — metrics, train/val/test split procedure, how to report results
- "REF": Any additional dataset/evaluation reference notes for the agent

CRITICAL CONSTRAINTS — the coding environment is a restricted Docker container:

DEPENDENCY RULES (most important):
- NEVER suggest git clone for any standard library or framework.
- Use pip install for ALL standard packages. Known pip-installable packages by domain:
  * GNN / graph:      pip install torch-geometric  (includes GCNConv, GATConv, Planetoid, TUDataset, OGB)
  * RL (no MuJoCo):   pip install gymnasium stable-baselines3  (CartPole, LunarLander — no MuJoCo needed)
  * VQ / generative:  pip install vector-quantize-pytorch diffusers
  * Recommendation:   pip install torch-geometric  (includes LightGCN)
  * Diffusion/flow:   pip install diffusers  (DDPM, DDIM, Flow Matching)
  * NLP:              pip install transformers datasets  (HuggingFace)
  * Utilities:        pip install scikit-learn scipy networkx wandb tqdm matplotlib
- Only suggest git clone for the ONE official reference implementation of the novel paper being studied,
  and only if it is NOT available on PyPI. The prepare agent will verify the URL before cloning.

DATASET CONSTRAINTS:
- For RL tasks: DO NOT use d4rl, MuJoCo, dm_control, or any library requiring a MuJoCo license.
  Instead, use gymnasium (CartPole-v1, LunarLander-v2, MountainCar-v0) and generate offline datasets
  programmatically via rollouts from a behavioral policy. This is the ONLY supported offline RL setup.
- For graph tasks: use PyG (torch_geometric) datasets only (Planetoid, TUDataset, OGB).
- For vision: use torchvision datasets (CIFAR-10, MNIST, STL-10).
- For NLP: use HuggingFace datasets with small-to-medium corpora.
- Never suggest proprietary datasets or ones requiring external credentials.

EPOCH / COMPUTE CONSTRAINTS (local machine, no GPU):
- Keep default epochs small for quick end-to-end validation: 10-20 epochs max.
- The user will increase epochs when running on GPU later.
- Prioritize correctness of the full pipeline over result quality.

Be concrete and actionable. The coding agent will use this to select datasets and implement training.
Return ONLY valid JSON."""

    user = f"""Research Idea:
{research_idea[:3000]}

Reference Papers:
{reference_text[:2000]}"""

    raw = _llm(system, user, json_mode=True)
    try:
        data = json.loads(raw)
        # Ensure all required keys exist
        required = ["TASK", "DATASET", "BASELINE", "COMPARISON", "EVALUATION", "REF", "domain"]
        for k in required:
            if k not in data:
                data[k] = f"[Auto-generated {k} — see research idea for details]"
        return data
    except Exception as e:
        print(f"[DynamicInstance] Metaprompt generation error: {e}")
        return {
            "domain": "general",
            "TASK": research_idea[:500],
            "DATASET": "Use a standard benchmark dataset appropriate for the task (e.g., CIFAR-10 for vision, Cora for graphs, Penn Treebank for NLP). Load using torchvision, torch_geometric, or HuggingFace datasets.",
            "BASELINE": "Compare against standard SOTA baselines for the task domain.",
            "COMPARISON": "Benchmark against published results in the referenced papers.",
            "EVALUATION": "Use standard evaluation metrics (accuracy, F1, AUROC as appropriate). Report mean ± std over 3 random seeds.",
            "REF": "Refer to the referenced papers for evaluation details.",
        }


class DynamicDataModule:
    """Drop-in replacement for importlib.import_module(metaprompt)"""
    def __init__(self, meta: Dict):
        self.TASK = meta.get("TASK", "")
        self.DATASET = meta.get("DATASET", "")
        self.BASELINE = meta.get("BASELINE", "")
        self.COMPARISON = meta.get("COMPARISON", "")
        self.EVALUATION = meta.get("EVALUATION", "")
        self.REF = meta.get("REF", "")
        self.domain = meta.get("domain", "general")


class DynamicEvalMetadata:
    """Drop-in replacement for EvalMetadata from load_instance()"""
    def __init__(self, source_papers: List[Dict], task_instructions: str):
        self.source_papers = source_papers
        self.task_instructions = task_instructions
        self.date = datetime.now().strftime("%Y-%m-%d")
        self.date_limit = self.date

    def model_dump(self) -> Dict:
        return {
            "source_papers": self.source_papers,
            "task_instructions": self.task_instructions,
            "date": self.date,
            "date_limit": self.date_limit,
        }


def build_dynamic_instance(research_idea: str, reference_text: str) -> tuple:
    """
    Main entry point. Given free-form user input, returns:
    (metadata_dict, data_module, domain)

    metadata_dict — same shape as EvalMetadata.model_dump()
    data_module   — DynamicDataModule with TASK/DATASET/BASELINE etc.
    domain        — detected domain string (e.g. "gnn")
    """
    print("[DynamicInstance] Extracting papers from references...")
    source_papers = extract_papers_from_references(reference_text)
    print(f"[DynamicInstance] Found {len(source_papers)} papers: {[p['reference'][:40] for p in source_papers]}")

    print("[DynamicInstance] Detecting domain and generating metaprompt...")
    meta = _detect_domain_and_generate_metaprompt(research_idea, reference_text)
    domain = meta.get("domain", "general")
    print(f"[DynamicInstance] Detected domain: {domain}")

    task_instructions = research_idea.strip()

    metadata = DynamicEvalMetadata(
        source_papers=source_papers,
        task_instructions=task_instructions,
    ).model_dump()

    data_module = DynamicDataModule(meta)

    return metadata, data_module, domain
