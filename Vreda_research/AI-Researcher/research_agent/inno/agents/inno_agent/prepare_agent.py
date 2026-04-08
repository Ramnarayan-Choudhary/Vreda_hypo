from research_agent.inno.types import Agent
from research_agent.inno.tools.terminal_tools import gen_code_tree_structure, read_file, execute_command, terminal_page_down, terminal_page_up, terminal_page_to
from research_agent.inno.tools.inno_tools.repo_validator import verify_github_repo, clone_repo
from research_agent.inno.util import make_message, make_tool_message
from research_agent.inno.registry import register_agent
from research_agent.inno.types import Result
import json
from inspect import signature
from research_agent.inno.environment.docker_env import DockerEnv, with_env

def case_resolved(reference_codebases: list[str], reference_paths: list[str], reference_papers: list[str]):
    """
    The function to output the determined reference codebases. Use this function only after you have carefully reviewed the existing resources and understand the task.
    Args:
        reference_codebases: list of the name of the determined reference codebases.
        reference_paths: list of the determined reference paths.
        reference_papers: list of titles of the determined reference papers.
    """
    prepare_result = {
        "reference_codebases": reference_codebases,
        "reference_paths": reference_paths,
        "reference_papers": reference_papers
    }

    return Result(
        value=f"""\
I have determined the reference codebases and paths according to the existing resources and the innovative ideas.
{json.dumps(prepare_result, ensure_ascii=False, indent=4)}
""",
        context_variables={"prepare_result": prepare_result}
    )

@register_agent("get_prepare_agent")
def get_prepare_agent(model: str, **kwargs):
    code_env: DockerEnv = kwargs.get("code_env", None)
    def instructions(context_variables):
      working_dir = context_variables.get("working_dir", None)
      return f"""
You are given a list of papers, searching results of the papers on GitHub, and innovative ideas according to the papers. Your working directory is `/{working_dir}`, you can only access files in this directory.

Your task is to find 3-5 real, verified GitHub repositories that are the most relevant reference implementations for the given innovative ideas, then install any required pip packages.

=== MANDATORY WORKFLOW — follow this EXACTLY for every repo ===

STEP 1 — ONLY use URLs from the GitHub search results provided above.
  - Do NOT construct or guess GitHub URLs from paper titles or author names.
  - Do NOT invent URLs like github.com/authorname/papermethod — these are hallucinations.
  - If a baseline method is not in the search results, use pip install instead (see PIP-FIRST RULE).

STEP 2 — Call verify_github_repo(url) for EVERY URL before touching it.
  - If verdict is "REJECT" → do NOT clone. Move on to the next URL.
  - If verdict is "APPROVE" → proceed to Step 3.
  - Never skip this step. Never call clone_repo or execute_command("git clone") without verifying first.

STEP 3 — Call clone_repo(url) to clone approved repos.
  - clone_repo handles --depth 1 shallow cloning automatically (faster + smaller).
  - clone_repo will also post-validate the clone and reject monorepos automatically.
  - Do NOT use execute_command("git clone ...") for cloning — use clone_repo() instead.

STEP 4 — After cloning, call gen_code_tree_structure to inspect the repo.
  - Read the README.md to confirm it implements what you need.
  - If it's wrong or irrelevant, delete it: execute_command("rm -rf <repo_dir>")

STEP 5 — pip install required packages.
  - After finishing repo selection, install any Python packages needed:
    execute_command("pip install <package1> <package2> ...")
  - Common packages available via pip (do NOT clone these): torch-geometric,
    scikit-learn, networkx, scipy, numpy, matplotlib, wandb, tqdm.

STEP 6 — Call case_resolved when done.

=== PIP-FIRST RULE ===
Always prefer pip install over git clone for standard libraries:
  - Graph ML:       pip install torch-geometric
  - Classic ML:     pip install scikit-learn scipy
  - RL (no MuJoCo): pip install gymnasium stable-baselines3
  - Diffusion:      pip install diffusers
  - VQ:             pip install vector-quantize-pytorch
  - Utilities:      pip install networkx wandb tqdm

Clone from GitHub ONLY for the novel paper's official implementation code,
when that exact algorithm is NOT available as a pip package.

=== QUALITY CRITERIA (for repos that pass verification) ===
1. More stars → higher quality, prefer these.
2. Recently pushed (within 2 years) → prefer these, reject very old repos.
3. Has README.md with setup instructions → prefer these.
4. Python + PyTorch framework → required.
5. Fewer files is better — a focused implementation beats a framework.

=== WHAT NOT TO DO ===
- NEVER call execute_command("git clone <url>") — always use clone_repo() instead.
- NEVER invent GitHub URLs — only use URLs from the provided search results.
- NEVER clone packages that exist on PyPI (torch-geometric, scikit-learn, etc.).
- NEVER clone google-research, huggingface/transformers, pytorch/pytorch or similar
  giant monorepos — they contain 10,000+ files and will waste time.
- NEVER retry a URL that verify_github_repo marked as REJECT.

You should select 3-5 repositories (fewer is better — only what is truly needed).
      """
    # verify_github_repo has no 'env' parameter (pure HTTP call), clone_repo does
    tools = [
        verify_github_repo,
        clone_repo,
        gen_code_tree_structure,
        read_file,
        execute_command,
        case_resolved,
        terminal_page_down,
        terminal_page_up,
        terminal_page_to,
    ]
    tools = [with_env(code_env)(tool) if 'env' in signature(tool).parameters else tool for tool in tools]
    return Agent(
        name="Prepare Agent",
        model=model,
        instructions=instructions,
        functions=tools,
        tool_choice="required",
        parallel_tool_calls=False,
    )
