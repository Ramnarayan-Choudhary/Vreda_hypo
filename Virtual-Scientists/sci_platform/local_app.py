import argparse
import json
import traceback
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from flask import Flask, render_template_string, request

from runtime_config import add_shared_platform_args, build_platform_kwargs
from sci_platform import Platform


TEMPLATE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>VirSci Local Runner</title>
  <style>
    :root {
      --bg: #f4f0e8;
      --card: #fffaf2;
      --ink: #1f2933;
      --accent: #b34a2f;
      --line: #d8c7af;
    }
    body {
      margin: 0;
      font-family: Georgia, "Times New Roman", serif;
      background: radial-gradient(circle at top, #fff6e8, var(--bg) 55%);
      color: var(--ink);
    }
    main {
      max-width: 1000px;
      margin: 0 auto;
      padding: 32px 20px 60px;
    }
    .card {
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: 18px;
      padding: 20px;
      box-shadow: 0 10px 30px rgba(91, 67, 46, 0.08);
      margin-bottom: 20px;
    }
    h1, h2 {
      margin-top: 0;
    }
    form {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 12px;
    }
    label {
      display: flex;
      flex-direction: column;
      gap: 6px;
      font-size: 14px;
    }
    input {
      border: 1px solid var(--line);
      border-radius: 10px;
      padding: 10px 12px;
      font: inherit;
      background: #fff;
    }
    textarea {
      border: 1px solid var(--line);
      border-radius: 10px;
      padding: 10px 12px;
      font: inherit;
      background: #fff;
      min-height: 110px;
      resize: vertical;
    }
    .full {
      grid-column: 1 / -1;
    }
    button {
      border: none;
      border-radius: 999px;
      padding: 12px 18px;
      font: inherit;
      font-weight: 700;
      background: var(--accent);
      color: #fff;
      cursor: pointer;
      width: fit-content;
    }
    button[disabled] {
      opacity: 0.65;
      cursor: wait;
    }
    pre {
      white-space: pre-wrap;
      word-break: break-word;
      background: #f8f2e8;
      border-radius: 12px;
      padding: 14px;
      overflow: auto;
    }
  </style>
</head>
<body>
  <main>
    <section class="card">
      <h1>VirSci Local Runner</h1>
      <p>Run one local hypothesis-generation pass with Gemini-backed agents and inspect the saved output.</p>
      <form method="post" id="run-form">
        <label>Runs
          <input name="runs" type="number" min="1" value="{{ defaults.runs }}">
        </label>
        <label>Team Limit
          <input name="team_limit" type="number" min="1" value="{{ defaults.team_limit }}">
        </label>
        <label>Discuss Iterations
          <input name="max_discuss_iteration" type="number" min="1" value="{{ defaults.max_discuss_iteration }}">
        </label>
        <label>Max Team Members
          <input name="max_team_member" type="number" min="1" value="{{ defaults.max_team_member }}">
        </label>
        <label>Epochs
          <input name="epochs" type="number" min="1" value="{{ defaults.epochs }}">
        </label>
        <label>Agent Count
          <input name="agent_num" type="number" min="1" value="{{ defaults.agent_num }}">
        </label>
        <label>Scientist Model
          <input name="agent_model_config" value="{{ defaults.agent_model_config }}">
        </label>
        <label>Reviewer Model
          <input name="review_model_config" value="{{ defaults.review_model_config }}">
        </label>
        <label>Embedding Model
          <input name="embedding_model_config" value="{{ defaults.embedding_model_config }}">
        </label>
        <label>Paper Search
          <input name="paper_search_backend" value="{{ defaults.paper_search_backend }}">
        </label>
        <label class="full">Google API Key
          <input name="google_api_key" type="password" placeholder="Optional if GOOGLE_API_KEY is already exported">
        </label>
        <label class="full">Initial Topic / Idea Hint
          <textarea name="seed_topic" placeholder="Describe your starting idea, problem, or hypothesis direction.">{{ defaults.seed_topic or "" }}</textarea>
        </label>
        <div class="full">
          <button type="submit" id="run-button">Run Generation</button>
        </div>
      </form>
    </section>

    {% if result %}
    <section class="card">
      <h2>Run Result</h2>
      <pre>{{ result }}</pre>
    </section>
    {% endif %}
  </main>
  <script>
    const form = document.getElementById("run-form");
    const button = document.getElementById("run-button");
    if (form && button) {
      form.addEventListener("submit", () => {
        button.disabled = true;
        button.textContent = "Running...";
      });
    }
  </script>
</body>
</html>
"""


def parse_args():
    parser = argparse.ArgumentParser(description="Run the VirSci localhost app.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--team_limit", type=int, default=1)
    parser.add_argument("--max_discuss_iteration", type=int, default=2)
    parser.add_argument("--max_team_member", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=6)
    add_shared_platform_args(parser)
    return parser.parse_args()


def make_run_namespace(base_args, form):
    values = vars(base_args).copy()
    values.update(
        {
            "runs": int(form.get("runs", base_args.runs)),
            "team_limit": int(form.get("team_limit", base_args.team_limit)),
            "max_discuss_iteration": int(
                form.get("max_discuss_iteration", base_args.max_discuss_iteration),
            ),
            "max_team_member": int(
                form.get("max_team_member", base_args.max_team_member),
            ),
            "epochs": int(form.get("epochs", base_args.epochs)),
            "agent_num": int(form.get("agent_num", base_args.agent_num)),
            "agent_model_config": form.get(
                "agent_model_config",
                base_args.agent_model_config,
            ),
            "review_model_config": form.get(
                "review_model_config",
                base_args.review_model_config,
            ),
            "embedding_model_config": form.get(
                "embedding_model_config",
                base_args.embedding_model_config,
            ),
            "paper_search_backend": form.get(
                "paper_search_backend",
                base_args.paper_search_backend,
            ),
            "google_api_key": form.get("google_api_key")
            or base_args.google_api_key,
            "seed_topic": form.get("seed_topic") or base_args.seed_topic,
        },
    )
    return SimpleNamespace(**values)


def create_app(base_args):
    app = Flask(__name__)

    @app.route("/", methods=["GET", "POST"])
    def index():
        result = None
        if request.method == "POST":
            run_args = make_run_namespace(base_args, request.form)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            run_root = Path("local_runs") / timestamp
            info_dir = run_root / "team_info"
            log_dir = run_root / "team_log"
            info_dir.mkdir(parents=True, exist_ok=True)
            log_dir.mkdir(parents=True, exist_ok=True)

            try:
                platform = Platform(
                    **build_platform_kwargs(run_args),
                    team_limit=run_args.team_limit,
                    group_max_discuss_iteration=run_args.max_discuss_iteration,
                    max_teammember=run_args.max_team_member - 1,
                    log_dir=str(log_dir),
                    info_dir=str(info_dir),
                )
                platform.running(run_args.epochs)

                outputs = []
                for file_path in sorted(info_dir.glob("*.json")):
                    outputs.append(
                        {
                            "file": str(file_path),
                            "content": json.loads(file_path.read_text()),
                        },
                    )

                logs = {}
                for file_path in sorted(log_dir.glob("*.log")):
                    logs[str(file_path)] = file_path.read_text()[-5000:]

                result = json.dumps(
                    {
                        "run_dir": str(run_root.resolve()),
                        "team_outputs": outputs,
                        "logs_tail": logs,
                    },
                    indent=2,
                )
            except Exception:
                result = traceback.format_exc()

        return render_template_string(
            TEMPLATE,
            defaults=base_args,
            result=result,
        )

    return app


if __name__ == "__main__":
    args = parse_args()
    app = create_app(args)
    app.run(host=args.host, port=args.port, debug=args.debug)
