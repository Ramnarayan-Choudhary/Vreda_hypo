import json
from research_agent.inno import wandb_tracker
from research_agent.dynamic_instance import build_dynamic_instance
from research_agent.inno.workflow.flowcache import FlowModule, ToolModule, AgentModule
from research_agent.inno.tools.inno_tools.paper_search import get_arxiv_paper_meta
from research_agent.inno.tools.inno_tools.code_search import search_github_repos, search_github_code
from research_agent.inno.agents.inno_agent.plan_agent import get_coding_plan_agent
from research_agent.inno.agents.inno_agent.prepare_agent import get_prepare_agent
from research_agent.inno.agents.inno_agent.ml_agent import get_ml_agent
from research_agent.inno.agents.inno_agent.judge_agent import get_judge_agent
from research_agent.inno.agents.inno_agent.survey_agent import get_survey_agent
from research_agent.inno.agents.inno_agent.exp_analyser import get_exp_analyser_agent
from research_agent.inno.agents.inno_agent.idea_agent import get_idea_agent, get_code_survey_agent
from research_agent.inno.tools.arxiv_source import download_arxiv_source_by_title
from research_agent.inno import MetaChain
from tqdm import tqdm
from pydantic import BaseModel, Field
from research_agent.constant import DOCKER_WORKPLACE_NAME, COMPLETION_MODEL, CHEEP_MODEL
from research_agent.inno.util import single_select_menu
from research_agent.inno.environment.docker_env import DockerEnv, DockerConfig
from research_agent.inno.environment.browser_env import BrowserEnv
from research_agent.inno.environment.markdown_browser import RequestsMarkdownBrowser
import asyncio
import argparse
import os
from typing import List, Dict, Any, Union
from research_agent.inno.logger import MetaChainLogger
import importlib
from research_agent.inno.environment.utils import setup_dataset
# instance_path = "benchmark/gnn.json"
# task_level = "task1"
def warp_source_papers(source_papers):
    return "\n".join([f"Title: {source_paper['reference']}; You can use this paper in the following way: {source_paper['usage']}" for source_paper in source_papers])
def extract_json_from_output(output_text: str) -> dict:
    # 计数器方法来找到完整的JSON
    def find_json_boundaries(text):
        stack = []
        start = -1
        
        for i, char in enumerate(text):
            if char == '{':
                if not stack:  # 第一个开括号
                    start = i
                stack.append(char)
            elif char == '}':
                stack.pop()
                if not stack and start != -1:  # 找到匹配的最外层括号
                    return text[start:i+1]
        
        return None

    # 找到JSON文本
    json_str = find_json_boundaries(output_text)
    
    if json_str:
        try:
            return json.loads(json_str)
        except json.JSONDecodeError as e:
            print(f"JSON解析错误: {e}")
            return {}
    return {}
def get_args(): 
    parser = argparse.ArgumentParser()
    parser.add_argument("--instance_path", type=str, default="benchmark/gnn.json")
    parser.add_argument('--container_name', type=str, default='paper_eval')
    parser.add_argument("--task_level", type=str, default="task1")
    parser.add_argument("--model", type=str, default="gpt-4o-2024-08-06")
    parser.add_argument("--workplace_name", type=str, default="workplace")
    parser.add_argument("--cache_path", type=str, default="cache")
    parser.add_argument("--port", type=int, default=12345)
    parser.add_argument("--max_iter_times", type=int, default=0)
    parser.add_argument("--category", type=str, default="recommendation")
    args, _ = parser.parse_known_args()
    return args

class EvalMetadata(BaseModel):
    source_papers: List[dict] = Field(description="the list of source papers")
    task_instructions: str = Field(description="the task instructions")
    date: str = Field(description="the date", pattern="^\d{4}-\d{2}-\d{2}$")  # YYYY-MM-DD format
    date_limit: str = Field(description="the date limit", pattern="^\d{4}-\d{2}-\d{2}$")  # YYYY-MM-DD format
def load_instance(instance_path, task_level) -> Dict:
    with open(instance_path, "r", encoding="utf-8") as f:
        eval_instance = json.load(f)
    source_papers = eval_instance["source_papers"]  
    task_instructions = eval_instance[task_level]   
    arxiv_url = eval_instance["url"]
    meta = get_arxiv_paper_meta(arxiv_url)
    if meta is None:
        date = "2024-01-01"
    else:
        date = meta["published"].strftime("%Y-%m-%d")

    return EvalMetadata(source_papers=source_papers, task_instructions=task_instructions, date=date, date_limit=date).model_dump()

def github_search(metadata: Dict) -> str:
    github_result = ""
    for source_paper in tqdm(metadata["source_papers"]):
        github_result += search_github_repos(metadata, source_paper["reference"], 10)
        github_result += "*"*30 + "\n"
    return github_result

class InnoFlow(FlowModule):
    def __init__(self, cache_path: str, log_path: Union[str, None, MetaChainLogger] = None, model: str = "gpt-4o-2024-08-06", code_env: DockerEnv = None, web_env: BrowserEnv = None, file_env: RequestsMarkdownBrowser = None):
        super().__init__(cache_path, log_path, model)
        self.load_ins = ToolModule(load_instance, cache_path)
        self.git_search = ToolModule(github_search, cache_path)
        self.prepare_agent = AgentModule(get_prepare_agent(model=CHEEP_MODEL, code_env=code_env), self.client, cache_path)
        self.download_papaer = ToolModule(download_arxiv_source_by_title, cache_path)
        self.coding_plan_agent = AgentModule(get_coding_plan_agent(model=CHEEP_MODEL, code_env=code_env), self.client, cache_path)
        self.ml_agent = AgentModule(get_ml_agent(model=COMPLETION_MODEL, code_env=code_env), self.client, cache_path)
        self.judge_agent = AgentModule(get_judge_agent(model=CHEEP_MODEL, code_env=code_env, web_env=web_env, file_env=file_env), self.client, cache_path)
        self.idea_agent = AgentModule(get_idea_agent(model=CHEEP_MODEL, file_env=file_env, code_env=code_env), self.client, cache_path)
        # self.survey_agent = AgentModule(get_survey_agent(model=CHEEP_MODEL, file_env=file_env, code_env=code_env), self.client, cache_path)
        self.code_survey_agent = AgentModule(get_code_survey_agent(model=CHEEP_MODEL, file_env=file_env, code_env=code_env), self.client, cache_path)
        self.exp_analyser = AgentModule(get_exp_analyser_agent(model=CHEEP_MODEL, file_env=file_env, code_env=code_env), self.client, cache_path)
    async def forward(self, instance_path: str, task_level: str, local_root: str, workplace_name: str, max_iter_times: int, category: str, references: str, research_idea: str = "", *args, **kwargs):
        # ── Dynamic mode: if user provided references, build instance from input ──
        if research_idea and research_idea.strip():
            print("[DynamicInstance] Free-form mode: building instance from user input...")
            metadata, data_module, detected_domain = build_dynamic_instance(research_idea, references)
            print(f"[DynamicInstance] Domain detected: {detected_domain} | Papers: {len(metadata['source_papers'])}")
            # Update manifest with LLM-detected domain
            import hashlib as _h2
            _iid = f"dynamic_{_h2.md5(research_idea.strip().encode()).hexdigest()[:8]}_idea"
            _cache = f"cache_{_iid}_{COMPLETION_MODEL.replace('/', '__')}"
            if os.path.isdir(_cache):
                _mpath = os.path.join(_cache, "instance_manifest.json")
                try:
                    with open(_mpath) as _f: _m = json.load(_f)
                except Exception: _m = {}
                _m["domain"] = detected_domain
                _m["instance_id"] = _iid
                with open(_mpath, "w") as _f: json.dump(_m, _f, indent=2)
            # Re-run dataset setup with the correct detected domain
            _known_domains = {"gnn", "vq", "reasoning", "recommendation", "diffu_flow", "rl"}
            _ds_domain = detected_domain if detected_domain in _known_domains else "gnn"
            _ds_path = os.path.join(local_root, workplace_name, "dataset_candidate")
            if not os.path.exists(_ds_path):
                try:
                    setup_dataset(_ds_domain, os.path.join(local_root, workplace_name))
                except Exception as _e:
                    print(f"[DynamicInstance] dataset setup fallback: {_e}")
        else:
            detected_domain = category
            metadata = self.load_ins({"instance_path": instance_path, "task_level": task_level})
            data_module = importlib.import_module(f"benchmark.process.dataset_candidate.{category}.metaprompt")

        context_variables = {
            "working_dir": workplace_name,
            "date_limit": metadata["date_limit"],
        }

        github_result = self.git_search({"metadata": metadata})

        _baseline_hint = getattr(data_module, 'BASELINE', '') or ''
        _dataset_hint  = getattr(data_module, 'DATASET', '') or ''

        dataset_description = f"""\
You should select SEVERAL datasets as experimental datasets from the following description:
{_dataset_hint}

We have already selected the following baselines for these datasets:
{_baseline_hint}

The performance comparison of these datasets:
{getattr(data_module, 'COMPARISON', '')}

And the evaluation metrics are:
{getattr(data_module, 'EVALUATION', '')}

{getattr(data_module, 'REF', '')}
"""

        # ── Pre-search key baselines to give prepare_agent REAL verified URLs ──
        _baseline_github_results = ""
        try:
            _baseline_lines = [
                l.strip().lstrip('•').lstrip('-').strip()
                for l in _baseline_hint.split('\n')
                if l.strip() and not l.strip().startswith('[') and len(l.strip()) > 3
            ]
            _baseline_names_to_search = [l.split(':')[0].split('(')[0].strip() for l in _baseline_lines[:3]]
            _search_context = {"date_limit": metadata["date_limit"]}
            for _bname in _baseline_names_to_search:
                if _bname:
                    try:
                        _res = search_github_repos(_search_context, f"{_bname} {detected_domain} pytorch", limit=3)
                        _baseline_github_results += f"\n--- GitHub search for baseline '{_bname}' ---\n{_res}\n"
                    except Exception as _se:
                        print(f"[BaselineSearch] Could not search for {_bname}: {_se}")
        except Exception as _e:
            print(f"[BaselineSearch] Baseline pre-search failed (non-critical): {_e}")

        query = f"""\
You are given a list of papers, GitHub search results, and innovative ideas to implement.

List of reference papers:
{references}

GitHub search results for the reference papers:
{github_result}

GitHub search results for key baseline methods (VERIFIED URLs — use these, do NOT invent others):
{_baseline_github_results if _baseline_github_results else "(no baseline search results — only use pip install for baselines)"}

Research domain: {detected_domain}

Key baselines (for context — install via pip if not in search results above):
{_baseline_hint}

CRITICAL RULES:
- Only use URLs that appear in the GitHub search results above — these are REAL verified repos.
- Before cloning any URL, call verify_github_repo(url) first — this is mandatory.
- Use clone_repo(url) for cloning — NOT execute_command('git clone ...').
- For standard packages (torch-geometric, scikit-learn, etc.) use pip install, NOT git clone.
- Choose 3-5 repositories maximum. Quality over quantity.
"""
        messages = [{"role": "user", "content": query}]
        prepare_messages, context_variables = await self.prepare_agent(messages, context_variables)
        prepare_res = prepare_messages[-1]["content"]
        prepare_dict = extract_json_from_output(prepare_res)
        paper_list = prepare_dict.get("reference_papers", []) if prepare_dict else []
        download_res = self.download_papaer({"paper_list": paper_list, "local_root": local_root, "workplace_name": workplace_name})

        
        idea_query = f"""\
I have a task related to machine learning:
{data_module.TASK}
And a list of papers for your reference:
{references}

I have carefully gone through these papers' github repositories and found download some of them in my local machine, with the following information:
{prepare_res}
And I have also downloaded the corresponding paper in the Tex format, with the following information:
{download_res}

Your task is to thoroughly review research papers and generate innovative ideas for the given task.

Note that the math formula should be as complete as possible.
"""
        messages = [{"role": "user", "content": idea_query}]
        context_variables["notes"] = []
        survey_messages, context_variables = await self.idea_agent(messages, context_variables)
        survey_res = survey_messages[-1]["content"]
        ideas = [survey_res]
        IDEA_NUM = 5
        for i in range(IDEA_NUM - 1):
            messages.extend(survey_messages)
            messages.append({"role": "user", "content": "please survey again and give me another idea"})
            survey_messages, context_variables = await self.idea_agent(messages, context_variables, iter_times=i+1)
            survey_res = survey_messages[-1]["content"]
            ideas.append(survey_res)
        # messages.extend(survey_messages)
        messages = [{"role": "user", "content": """\
You have generated {} innovative ideas for the given task:
{}

Your task is to analyze multiple existing ideas, select the most novel one, enhance the idea if any key information is missing, finally give me the most novel idea with refined math formula and code implementation. Directly output the selected refined idea report.
""".format(IDEA_NUM, '\n===================\n==================='.join(ideas))}]
        survey_messages, context_variables = await self.idea_agent(messages, context_variables, iter_times="select")
        survey_res = survey_messages[-1]["content"]
        # print(survey_res)

        code_survey_query = f"""\
I have an innovative idea related to machine learning:
{survey_res}

I have carefully gone through these papers' github repositories and found download some of them in my local machine, in the directory `/workplace`, use the `list_files` tool to navigate the directory.
And I have also downloaded the corresponding paper in the Tex format, with the following information:
{download_res}

Your task is to carefully understand the innovative idea, and thoroughly review codebases and generate a comprehensive implementation report for the innovative idea. You can NOT stop to review the codebases until you have get all academic concepts in the innovative idea.

Note that the code implementation should be as complete as possible.
"""
        messages = [{"role": "user", "content": code_survey_query}]
        code_survey_messages, context_variables = await self.code_survey_agent(messages, context_variables)
        code_survey_res = code_survey_messages[-1]["content"]
        # print(code_survey_res)
        
        context_variables["model_survey"] = code_survey_res

        plan_query = f"""\
I have an innovative ideas related to machine learning:
{survey_res}
And a list of papers for your reference:
{references}

I have carefully gone through these papers' github repositories and found download some of them in my local machine, with the following information:
{prepare_res}

I have also understood the innovative idea, comprehensively reviewed the codebases, and generated a comprehensive implementation report:
{code_survey_res}

We have already selected the following datasets as experimental datasets:
{dataset_description}

Your task is to carefully review the existing resources and understand the task, and give me a detailed plan for the implementation.
"""
        messages = [{"role": "user", "content": plan_query}]
        plan_messages, context_variables = await self.coding_plan_agent(messages, context_variables)
        plan_res = plan_messages[-1]["content"]

        # write the model based on the model survey notes
        ml_dev_query = f"""\
INPUT:
You are given an innovative idea:
{survey_res}. 
and the reference codebases chosen by the `Prepare Agent`:
{prepare_res}
And I have conducted the comprehensive survey on the innovative idea and the papers, and give you the model survey notes:
{survey_res}
You should carefully go through the math formula and the code implementation, and implement the innovative idea according to the plan and existing resources.

We have already selected the following datasets as experimental datasets:
{dataset_description}
Your task is to implement the innovative idea after carefully reviewing the math formula and the code implementation in the paper notes and existing resources in the directory `/{workplace_name}`. You should select ONE most appropriate and lightweight dataset from the given datasets, and implement the idea by creating new model, and EXACTLY run TWO epochs of training and testing on the ACTUAL dataset on the GPU device. Note that EVERY atomic academic concept in model survey notes should be implemented in the project.

PROJECT STRUCTURE REQUIREMENTS:
1. Directory Organization
- Data: `/{workplace_name}/project/data/`
     * Use the dataset selected by the `Plan Agent`
     * NO toy or random datasets
- Model Components: `/{workplace_name}/project/model/`
    * All model architecture files
    * All model components as specified in survey notes
    * Dataset processing scripts and utilities

- Training: `/{workplace_name}/project/training/`
    * Training loop implementation
    * Loss functions
    * Optimization logic

- Testing: `/{workplace_name}/project/testing/`
    * Evaluation metrics
    * Testing procedures

- Data processing: `/{workplace_name}/project/data_processing/`
    * Implement the data processing pipeline

- Main Script: `/{workplace_name}/project/run_training_testing.py`
    * Complete training and testing pipeline
    * Configuration management
    * Results logging

2. Complete Implementation Requirements
   - MUST implement EVERY component from model survey notes
   - NO placeholder code (no `pass`, `...`, `raise NotImplementedError`)
   - MUST include complete logic and mathematical operations
   - Each component MUST be fully functional and tested

3. Dataset and Training Requirements
   - Select and download ONE actual dataset from references
   - Implement full data processing pipeline
   - Train for exactly 2 epochs
   - Test model performance after training
   - Log all metrics and results

4. Integration Requirements
   - All components must work together seamlessly
   - Clear dependencies between modules
   - Consistent coding style and documentation
   - Proper error handling and GPU support

EXECUTION WORKFLOW:
1. Dataset Setup
   - Choose appropriate dataset from references (You MUST use the actual dataset, not the toy or random datasets) [IMPORTANT!!!]
   - Download to data directory `/{workplace_name}/project/data`
   - Implement processing pipeline in `/{workplace_name}/project/data_processing/`
   - Verify data loading

2. Model Implementation
   - Study model survey notes thoroughly
   - Implement each component completely
   - Document mathematical operations
   - Add comprehensive docstrings

3. Training Implementation
   - Complete training loop
   - Loss function implementation
   - Optimization setup
   - Progress monitoring

4. Testing Setup
   - Implement evaluation metrics
   - Create testing procedures
   - Set up results logging
   - Error handling

5. Integration
   - Create run_training_testing.py
   - Configure for 2 epoch training
   - Add GPU support and OOM handling
   - Implement full pipeline execution

VERIFICATION CHECKLIST:
1. Project Structure
   - All directories exist and are properly organized
   - Each component is in correct location
   - Clear separation of concerns

2. Implementation Completeness
   - Every function is fully implemented
   - No placeholder code exists
   - All mathematical operations are coded
   - Documentation is complete

3. Functionality
   - Dataset downloads and loads correctly
   - Training runs for 2 epochs
   - Testing produces valid metrics
   - GPU support is implemented

Remember:
- MUST use actual dataset (no toy data, download according to the reference codebases) [IMPORTANT!!!]
- Implementation MUST strictly follow model survey notes
- ALL components MUST be fully implemented
- Project MUST run end-to-end without placeholders
- MUST complete 2 epochs of training and testing

PYTORCH SAFETY RULES (READ BEFORE WRITING ANY CODE):
- If you use `nn.MultiheadAttention`, ALWAYS use `num_heads=1` unless you are 100% sure `embed_dim % num_heads == 0`
- After writing each model component, mentally verify input/output shapes before running
- When you get a dimension error: trace shapes with `print(x.shape)`, fix the FIRST error in the traceback
- Dimension errors are always fixable — keep trying until the script runs cleanly
"""
        messages = [{"role": "user", "content": ml_dev_query}]
        ml_dev_messages, context_variables = await self.ml_agent(messages, context_variables)
        ml_dev_res = ml_dev_messages[-1]["content"]

        query = f"""\
INPUT:
You are given an innovative idea:
{survey_res}
and the reference codebases chosen by the `Prepare Agent`:
{prepare_res}
and the detailed coding plan:
{plan_res}
The implementation of the project:
{ml_dev_res}
Your task is to evaluate the implementation, and give a suggestion about the implementation. Note that you should carefully check whether the implementation meets the idea, especially the atomic academic concepts in the model survey notes one by one! If not, give comprehensive suggestions about the implementation.

[IMPORTANT] You should fully utilize the existing resources in the reference codebases as much as possible, including using the existing datasets, model components, and training process, but you should also implement the idea by creating new model components!

[IMPORTANT] You should recognize every key point in the innovative idea, and carefully check whether the implementation meets the idea one by one!

[IMPORTANT] Some tips about the evaluation:
1. The implementation should carefully follow the plan. Please check every component in the plan step by step.
2. The implementation should have the test process. All in all, you should train ONE dataset with TWO epochs, and finally test the model on the test dataset within one script. The test metrics should follow the plan.
3. The model should be train on GPU device. If you meet Out of Memory problem, you should try another specific GPU device.
"""
        input_messages = [{
            "role": "user",
            "content": query
        }]
        judge_messages, context_variables = await self.judge_agent(input_messages, context_variables)
        judge_res = judge_messages[-1]["content"]

        MAX_ITER_TIMES = max_iter_times
        for i in range(MAX_ITER_TIMES):
            query = f"""\
You are given an innovative idea:
{survey_res}
and the reference codebases chosen by the `Prepare Agent`:
{prepare_res}
and the detailed coding plan:
{plan_res}
And your last implementation of the project:
{ml_dev_res}
The suggestion about your last implementation:
{judge_res}
Your task is to modify the project according to the suggestion. Note that you should MODIFY rather than create a new project! Take full advantage of the existing resources! Still use the SAME DATASET!

[IMPORTANT] You should modify the project in the directory `/{workplace_name}/project`, rather than create a new project!

[IMPORTANT] If you meet dataset missing problem, you should download the dataset from the reference codebases, and put the dataset in the directory `/{workplace_name}/project/data`. 

[IMPORTANT] You CANNOT stop util you 2 epochs of training and testing on your model with the ACTUAL dataset.

[IMPORTANT] You encounter ImportError while using `run_python()`, you should check whether every `__init__.py` file is correctly implemented in the directories in the `/{workplace_name}/project`!

[IMPORTANT] Carefully check whether model and its components are correctly implemented according to the model survey notes!

Remember: 
- Implementation MUST strictly follow model survey notes
- ALL components MUST be fully implemented
- Project MUST run end-to-end without placeholders
- MUST use actual dataset (no toy data)
- MUST complete 2 epochs of training and testing
"""
            judge_messages.append({"role": "user", "content": query})
            judge_messages, context_variables = await self.ml_agent(judge_messages, context_variables, iter_times=i+1)
            ml_dev_res = judge_messages[-1]["content"]
            query = f"""\
You are given an innovative idea:
{survey_res}
and the reference codebases chosen by the `Prepare Agent`:
{prepare_res}
and the detailed coding plan:
{plan_res}
The implementation of the project:
{ml_dev_res}
Please evaluate the implementation, and give a suggestion about the implementation.
"""
            judge_messages.append({"role": "user", "content": query})
            judge_messages, context_variables = await self.judge_agent(judge_messages, context_variables, iter_times=i+1)
            judge_res = judge_messages[-1]["content"]
            if '"fully_correct": true' in judge_messages[-1]["content"]:
                break   

        # return judge_messages[-1]["content"]
        # submit the code to the environment -> get the result


        
        ml_submit_query = f"""\
You are given an innovative idea:
{survey_res}
And your last implementation of the project:
{ml_dev_res}
The suggestion about your last implementation:
{judge_res}
You have run out the maximum iteration times. Now it is time to submit.

Your task:
1. If the code has runtime errors (dimension mismatches, import errors, etc.) — FIX THEM NOW before submitting. You MUST fix all errors. Do NOT call `case_not_resolved` for fixable bugs like dimension errors.
2. Once the code runs successfully, change the number of epochs in `run_training_testing.py` to a reasonable number (10 epochs) and run it to get final results.
3. Report the results using `case_resolved`.

[IMPORTANT] Common fixes for frequent errors:
- "embed_dim must be divisible by num_heads": Change `num_heads=1` or add a projection to a safe dimension
- Import errors: Add missing `__init__.py` or fix import paths
- Shape errors: Add print(tensor.shape) to debug, then fix the offending layer

[IMPORTANT] You CAN and SHOULD modify any part of the code to make it run. Fix the bugs fully.

[IMPORTANT] Only use `case_not_resolved` if the environment itself is broken (e.g., missing library that cannot be installed). For code bugs, you MUST fix them.

After successfully running the script, return the results with `case_resolved`.
"""
        judge_messages.append({"role": "user", "content": ml_submit_query})
        judge_messages, context_variables = await self.ml_agent(judge_messages, context_variables, iter_times="submit")
        submit_res = judge_messages[-1]["content"]

        EXP_ITER_TIMES = 2
        for i in range(EXP_ITER_TIMES):
            exp_planner_query = f"""\
You are given an innovative idea:
{survey_res}
And the reference codebases chosen by the `Prepare Agent`:
{prepare_res}
And the detailed coding plan:
{plan_res}
You have conducted the experiments and get the experimental results:
{submit_res}
Your task is to: 
1. Analyze the experimental results and give a detailed analysis report about the results.
2. Analyze the reference codebases and papers, and give a further plan to let `Machine Learning Agent` to do more experiments based on the innovative idea. The further experiments could include but not limited to:
    - Modify the implementation to better fit the idea.
    - Add more experiments to prove the effectiveness and superiority of the idea. 
    - Visualize the experimental results and give a detailed analysis report about the results.
    - ANY other experiments that exsiting concurrent reference papers and codebases have done.
DO NOT use the `case_resolved` function before you have carefully and comprehensively analyzed the experimental results and the reference codebases and papers.
"""
            judge_messages.append({"role": "user", "content": exp_planner_query})
            judge_messages, context_variables = await self.exp_analyser(judge_messages, context_variables, iter_times=f"refine_{i+1}")
            analysis_report = judge_messages[-1]["content"]

            analysis_report = context_variables["experiment_report"][-1]["analysis_report"]
            further_plan = context_variables["experiment_report"][-1]["further_plan"]
            # print(analysis_report)
            refine_query = f"""\
You are given an innovative idea:
{survey_res}
And the reference codebases chosen by the `Prepare Agent`:
{prepare_res}
And the detailed coding plan:
{plan_res}
You have conducted the experiments and get the experimental results:
{submit_res}
And a detailed analysis report about the results are given by the `Experiment Planner Agent`:
{analysis_report}
Your task is to refine the experimental results according to the analysis report by modifying existing code in the directory `/{workplace_name}/project`. You should NOT stop util every experiment is done with ACTUAL results. If you encounter Out of Memory problem, you should try another specific GPU device. If you encounter ANY other problems, you should try your best to solve the problem by yourself.

Note that you should fully utilize the existing code in the directory `/{workplace_name}/project` as much as possible. If you want to add more experiments, you should add the python script in the directory `/{workplace_name}/project/`, like `run_training_testing.py`. Select and output the important results during the experiments into the log files, do NOT output them all in the terminal.
"""
            judge_messages.append({"role": "user", "content": refine_query})
            judge_messages, context_variables = await self.ml_agent(judge_messages, context_variables, iter_times=f"refine_{i+1}")
            refine_res = judge_messages[-1]["content"]

        print(refine_res)
        
def main(args, references, research_idea: str = ""):
    # ── Determine instance_id: dynamic from idea hash, or from benchmark JSON ──
    if research_idea and research_idea.strip():
        import hashlib
        idea_hash = hashlib.md5(research_idea.strip().encode()).hexdigest()[:8]
        instance_id = f"dynamic_{idea_hash}_idea"
        print(f"[DynamicInstance] Using dynamic instance_id: {instance_id}")
    else:
        with open(args.instance_path, "r", encoding="utf-8") as f:
            eval_instance = json.load(f)
        instance_id = eval_instance["instance_id"] + "_idea"

    local_root = os.path.join(os.getcwd(),"workplace_paper" , f"task_{instance_id}" + "_" + COMPLETION_MODEL.replace("/", "__"),  args.workplace_name)
    container_name = args.container_name + "_" + instance_id + "_" + COMPLETION_MODEL.replace("/", "__")
    os.makedirs(local_root, exist_ok=True)

    # Derive a stable unique port from the instance_id so each session gets its own container port.
    # Range: 8001–8999 (avoids conflict with default port 8000 used by other sessions).
    import hashlib as _hl
    _port_offset = int(_hl.md5(instance_id.encode()).hexdigest()[:4], 16) % 999
    session_port = 8001 + _port_offset
    print(f"[SessionIsolation] instance_id={instance_id} → port={session_port}, container={container_name}, workspace={local_root}")

    env_config = DockerConfig(container_name = container_name,
                              workplace_name = args.workplace_name,
                              communication_port = session_port,
                              local_root = local_root,
                              )
    
    code_env = DockerEnv(env_config)
    code_env.init_container()
    # Only pre-seed dataset for non-dynamic (benchmark) mode.
    # For dynamic/free-form ideas, domain is detected inside forward() and setup_dataset
    # is called there with the correct domain.
    if not (references and references.strip()):
        setup_dataset(args.category, code_env.local_workplace)
    web_env = BrowserEnv(browsergym_eval_env = None, local_root=env_config.local_root, workplace_name=env_config.workplace_name)
    file_env = RequestsMarkdownBrowser(viewport_size=1024 * 4, local_root=env_config.local_root, workplace_name=env_config.workplace_name, downloads_folder=os.path.join(env_config.local_root, env_config.workplace_name, "downloads"))
    cache_name = "cache_" + instance_id + "_" + COMPLETION_MODEL.replace("/", "__")
    flow = InnoFlow(cache_path=cache_name, log_path="log_" + instance_id, code_env=code_env, web_env=web_env, file_env=file_env, model=args.model)

    # ── Persist manifest so paper agent can find the correct domain/instance ──
    os.makedirs(cache_name, exist_ok=True)
    manifest = {
        "instance_id": instance_id,
        "domain": args.category,
        "mode": "reference_ideation",
        "idea": references[:500] if references else "",
    }
    with open(os.path.join(cache_name, "instance_manifest.json"), "w") as _mf:
        json.dump(manifest, _mf, indent=2)

    wandb_tracker.init(
        run_name=f"{instance_id}-{COMPLETION_MODEL}",
        config={
            "instance_id": instance_id,
            "model": COMPLETION_MODEL,
            "cheap_model": CHEEP_MODEL,
            "task_level": args.task_level,
            "category": args.category,
            "max_iter_times": args.max_iter_times,
        }
    )
    try:
        asyncio.run(flow(
            instance_path=args.instance_path,
            task_level=args.task_level,
            local_root=local_root,
            workplace_name=args.workplace_name,
            max_iter_times=args.max_iter_times,
            category=args.category,
            references=references,
            research_idea=research_idea,
        ))
    finally:
        wandb_tracker.finish()
    # print(judge_result)




if __name__ == "__main__":
    args = get_args()
    main(args)





"""\
INPUT:
You are given an innovative idea:
Combine DDPM model with transformer model to generate the image.
And `Prepare Agent` has chosen the reference codebases:
{prepare_res}
And `Survey Agent` has given the model survey notes:
{survey_res}

REQUIREMENTS:
1. Model Organization
   - Break down the model into smaller, logical modules based on academic definitions
   - Each module should correspond to one or more academic concepts from the papers
   - Create a clear hierarchy of modules that can be assembled into the final model
   - Example structure:
     * Base modules (fundamental building blocks)
     * Intermediate modules (combining base modules)
     * Main model class (assembling all modules)

2. Module Implementation Guidelines
   - Each module should be in a separate file under `/{workplace_name}/project/model/`
   - Modules should have clear input/output interfaces
   - Include docstrings with academic references and mathematical formulations
   - Implement forward pass with complete mathematical operations

3. Complete Implementation Requirements
   - MUST implement EVERY component from model survey notes
   - NO placeholder code (no `pass`, `...`, `raise NotImplementedError`)
   - MUST include complete logic and mathematical operations
   - Each module MUST be fully functional and tested
   - Final model should inherit from nn.Module and combine all sub-modules

Remember: 
- Break down complex models into smaller, reusable modules
- Each module should map to specific academic concepts
- Implementation MUST strictly follow model survey notes
- ALL components MUST be fully implemented
- Project MUST run end-to-end without placeholders

Task: 
Carefully go through the model survey notes, break down the model into logical modules based on academic definitions, and implement each module in a realistic way. NO placeholder code. 
In this stage, you only care about the model implementation, and don't care about the dataset, training, testing.
"""