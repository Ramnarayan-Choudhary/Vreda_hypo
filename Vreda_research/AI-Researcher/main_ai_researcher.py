import numpy as np
import argparse
import os
import asyncio
import global_state
from dotenv import load_dotenv




def init_ai_researcher():
    a = 1

def get_args_research():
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
    # parse_known_args ignores Gradio/uvicorn flags injected into sys.argv
    args, _ = parser.parse_known_args()
    return args

def get_args_paper():
    parser = argparse.ArgumentParser()
    parser.add_argument("--research_field", type=str, default="vq")
    parser.add_argument("--instance_id", type=str, default="rotation_vq")
    args, _ = parser.parse_known_args()
    return args

def main_ai_researcher(input, reference, mode):
    # if main_autoagent.mode is None:
    #     main_autoagent.mode = mode
        
    # if main_autoagent.mode != mode:
    #     model = COMPLETION_MODEL
    #     main_autoagent.mode = mode
    #     global_state.INIT_FLAG = False
    load_dotenv()
    category = os.getenv("CATEGORY", "gnn")
    instance_id = os.getenv("INSTANCE_ID", "dynamic_instance")
    task_level = os.getenv("TASK_LEVEL", "task2")
    container_name = os.getenv("CONTAINER_NAME", "paper_eval")
    workplace_name = os.getenv("WORKPLACE_NAME", "workplace")
    cache_path = os.getenv("CACHE_PATH", "cache")
    port = int(os.getenv("PORT", "8000"))
    max_iter_times = int(os.getenv("MAX_ITER_TIMES", "3"))

    
    match mode:
        case 'Detailed Idea Description':
            # global INIT_FLAG
            if global_state.INIT_FLAG is False:
                global_state.INIT_FLAG = True
                current_file_path = os.path.realpath(__file__)
                current_dir = os.path.dirname(current_file_path)
                sub_dir = os.path.join(current_dir, "research_agent")
                os.chdir(sub_dir)

                from research_agent.constant import COMPLETION_MODEL
                from research_agent import run_infer_idea, run_infer_plan

                args = get_args_research()
                # category="vq"
                # instance_id="rotation_vq"
                args.instance_path = f"../benchmark/final/{category}/{instance_id}.json"
                args.task_level = task_level
                args.model = COMPLETION_MODEL
                args.container_name = container_name
                args.workplace_name = workplace_name
                args.cache_path = cache_path
                args.port = port
                args.max_iter_times = max_iter_times
                args.category = category

                run_infer_plan.main(args, input, reference, research_idea=input)
                global_state.INIT_FLAG = False
        case 'Reference-Based Ideation':
            # clear_screen()
            if global_state.INIT_FLAG is False:
                global_state.INIT_FLAG = True
                current_file_path = os.path.realpath(__file__)
                current_dir = os.path.dirname(current_file_path)
                sub_dir = os.path.join(current_dir, "research_agent")
                os.chdir(sub_dir)

                from research_agent.constant import COMPLETION_MODEL
                from research_agent import run_infer_idea, run_infer_plan
                from research_agent.constant import COMPLETION_MODEL
                args = get_args_research()
                # category="vq"
                # instance_id="one_layer_vq"
                # args.instance_path = f"../benchmark/final/{category}/{instance_id}.json"
                # args.container_name = "paper_eval"
                # args.task_level = "task1"
                # args.model = COMPLETION_MODEL
                # args.workplace_name = "workplace"
                # args.cache_path = "cache"
                # args.port = 12356
                # args.max_iter_times = 0


                args.instance_path = f"../benchmark/final/{category}/{instance_id}.json"
                args.container_name = container_name
                args.task_level = task_level
                args.model = COMPLETION_MODEL
                args.workplace_name = workplace_name
                args.cache_path = cache_path
                args.port = port
                args.max_iter_times = max_iter_times
                args.category = category

                run_infer_idea.main(args, reference, research_idea=input)
                global_state.INIT_FLAG = False
        case 'Paper Generation Agent' | 'Idea → Full Paper (Auto)':
            if global_state.INIT_FLAG is False:
                global_state.INIT_FLAG = True

                import hashlib, glob, json as _json
                from dotenv import dotenv_values

                current_file_path = os.path.realpath(__file__)
                current_dir = os.path.dirname(current_file_path)

                # ── If Full Pipeline: run research directly (bypass INIT_FLAG) ──
                if mode == 'Idea → Full Paper (Auto)':
                    print("[FullPipeline] Starting research phase (Detailed Idea Description)...")
                    # Temporarily unlock so research agent can run
                    global_state.INIT_FLAG = False
                    _saved_cwd = os.getcwd()
                    try:
                        main_ai_researcher(input, reference, 'Detailed Idea Description')
                    finally:
                        global_state.INIT_FLAG = True   # re-lock for paper phase
                        os.chdir(current_dir)            # restore cwd — research changes it
                    print("[FullPipeline] Research phase complete. Starting paper generation...")

                os.chdir(current_dir)
                from research_agent.constant import COMPLETION_MODEL as _CM

                # Re-apply .env so GPTClient can read OPENAI_API_KEY after chdir
                env_path = os.path.join(current_dir, ".env")
                env_vals = dotenv_values(env_path)
                for k, v in env_vals.items():
                    if v is not None:
                        os.environ[k] = v

                from paper_agent import writing

                idea_text = input.strip() if input and input.strip() else ""
                ra_dir = os.path.join(current_dir, "research_agent")
                model_slug = _CM.replace("/", "__")

                # ── Step 1: Find instance_id from idea hash (check both suffixes) ──
                derived_instance_id = None
                matched_cache_dir = None

                if idea_text:
                    h = hashlib.md5(idea_text.encode()).hexdigest()[:8]
                    for suffix in ["", "_idea"]:
                        candidate = f"dynamic_{h}{suffix}"
                        cache_matches = glob.glob(os.path.join(ra_dir, f"cache_{candidate}*"))
                        staging = os.path.join(current_dir, "paper_agent", "*", candidate)
                        if cache_matches or glob.glob(staging):
                            derived_instance_id = candidate
                            matched_cache_dir = cache_matches[0] if cache_matches else None
                            print(f"[PaperAgent] Matched instance_id: {candidate}")
                            break

                # ── Step 2: Fallback — most recent cache ──
                if derived_instance_id is None:
                    ra_caches = sorted(
                        glob.glob(os.path.join(ra_dir, "cache_dynamic_*")),
                        key=os.path.getmtime, reverse=True
                    )
                    if ra_caches:
                        matched_cache_dir = ra_caches[0]
                        cache_base = os.path.basename(ra_caches[0])[len("cache_"):]
                        derived_instance_id = cache_base.replace(f"_{model_slug}", "")
                        print(f"[PaperAgent] Auto-selected most recent run: {derived_instance_id}")

                if derived_instance_id is None:
                    derived_instance_id = instance_id
                    print(f"[PaperAgent] Using env INSTANCE_ID: {derived_instance_id}")

                # ── Step 3: Read domain from manifest (auto-detected by research agent) ──
                research_field = category  # default fallback
                if matched_cache_dir and os.path.isdir(matched_cache_dir):
                    mpath = os.path.join(matched_cache_dir, "instance_manifest.json")
                    if os.path.exists(mpath):
                        try:
                            with open(mpath) as _f:
                                _manifest = _json.load(_f)
                            research_field = _manifest.get("domain", category)
                            print(f"[PaperAgent] Domain from manifest: {research_field}")
                        except Exception as e:
                            print(f"[PaperAgent] Could not read manifest: {e}")

                # ── Step 4: Create staging dir with symlinks ──
                staging_dir = os.path.join(current_dir, "paper_agent", research_field, derived_instance_id)
                os.makedirs(staging_dir, exist_ok=True)
                existing_entries = os.listdir(staging_dir)

                if not any(e.startswith("cache_") for e in existing_entries):
                    # Link cache from research_agent/
                    cache_matches = glob.glob(os.path.join(ra_dir, f"cache_{derived_instance_id}*"))
                    for m in cache_matches:
                        if os.path.isdir(m):
                            dst = os.path.join(staging_dir, os.path.basename(m))
                            if not os.path.exists(dst):
                                os.symlink(m, dst)
                                print(f"[PaperAgent] Linked cache: {os.path.basename(m)}")
                            break

                if "workplace" not in existing_entries:
                    wp_matches = glob.glob(os.path.join(ra_dir, "workplace_paper", f"task_{derived_instance_id}*", "workplace", "workplace"))
                    if wp_matches:
                        wp_dst = os.path.join(staging_dir, "workplace")
                        if not os.path.exists(wp_dst):
                            os.symlink(wp_matches[0], wp_dst)
                            print(f"[PaperAgent] Linked workplace")

                # ── Step 5: Create benchmark JSON stub if missing ──
                bm_dir = os.path.join(current_dir, "benchmark", "final", research_field)
                bm_path = os.path.join(bm_dir, f"{derived_instance_id}.json")
                if not os.path.exists(bm_path):
                    os.makedirs(bm_dir, exist_ok=True)
                    bm_data = [{
                        "target": derived_instance_id,
                        "instance_id": derived_instance_id,
                        "authors": ["AI-Researcher"],
                        "year": 2025,
                        "url": "",
                        "task1": idea_text[:2000] if idea_text else "Research idea submitted via UI.",
                        "task2": "",
                        "source_papers": []
                    }]
                    with open(bm_path, "w") as _f:
                        _json.dump(bm_data, _f, indent=2)
                    print(f"[PaperAgent] Created benchmark stub: {bm_path}")

                print(f"[PaperAgent] Writing paper for field={research_field}, instance={derived_instance_id}")
                asyncio.run(writing.writing(research_field, derived_instance_id))
                global_state.INIT_FLAG = False
