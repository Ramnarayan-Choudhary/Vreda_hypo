# IRIS — Future Roadmap
### V1 Limitations · V2 Architecture · V3 Vision

> Written from a senior product + engineering perspective.  
> Every item here is grounded in the actual V1 codebase — not theoretical.

---

## Reading This Document

| Tag | Meaning |
|-----|---------|
| 🔴 **CRITICAL** | Breaks correctness or blocks multi-user use |
| 🟠 **HIGH** | Degrades quality noticeably, should fix before scaling |
| 🟡 **MEDIUM** | Reduces reliability or performance |
| 🟢 **LOW** | Polish, nice-to-have |
| 📍 Code Location | Exact file + line so you can find it instantly |

---

## Part 1 — V1 Limitations (What's Broken Right Now)

---

### L-01 🔴 Single Global State — Zero Multi-User Support

**What it is:**  
Every session lives in Python global variables inside `app.py`. One user, one idea, one MCTS tree — for the entire server process. Two users hitting the backend simultaneously will corrupt each other's sessions silently.

```python
# app.py lines 91–147 — EVERYTHING is global
knowledge_chunks = []
current_root = None
current_node = None
main_idea = "Generating Research Idea..."
exploration_in_progress = False
```

**What breaks:** User A pastes an arXiv paper, User B pastes a different paper half a second later — `current_root` gets overwritten by User B. User A sees User B's results with no error message.

**Why it wasn't caught:** V1 was designed as a solo-use research tool. Fine for demos, fatal for any real deployment.

---

### L-02 🔴 No Persistence — Restart Kills Everything

**What it is:**  
The MCTS tree, all generated hypotheses, all chat history, all loaded papers — all exist only in RAM. Flask restart = everything gone. No checkpointing. No recovery.

```python
# node.py lines 262–274 — save_to_file() exists but is never called
def save_to_file(self, filepath: str) -> None:
    """Save tree to a JSON file."""  # Dead code in production
```

**What breaks:** Any crash, Heroku dyno recycle, or `Ctrl+C` during a long `retrieve_and_refine` wipes a 45-minute session.

---

### L-03 🔴 MCTS Algorithm is Partially Broken

**What it is:**  
The MCTS implementation in `tree.py` has three specific correctness bugs:

**Bug A — Reward scale inconsistency:**  
Some paths assign reward on a 1–10 scale, others on 0–1. The UCB formula assumes normalized values, so nodes with 1–10 scores have artificially inflated exploitation scores.

```python
# app.py line 244: assigns 1–10
first_idea_state.reward = review_data["average_score"]

# app.py line 263: assigns 0–1
new_state.reward = review_data.get("average_score", 0.0) / 10
```

**Bug B — UCT selection calls methods that don't exist:**

```python
# tree.py line 115
node.get_valid_actions()    # ← method doesn't exist on MCTSNode
node.is_terminal(max_depth) # ← method doesn't exist on MCTSNode
node.explored_actions       # ← attribute doesn't exist on MCTSNode
```

The actual step endpoint bypasses `_select()` entirely and uses a manual fallback — which is why the system works at all. But the core MCTS selection phase is dead code.

**Bug C — Action selection is pseudo-random, not UCT:**  
In practice, the step endpoint picks the MCTS action (generate/retrieve/refresh) from a weighted random list, not from UCT scores on action nodes. The "MCTS" label is technically misleading for action selection.

---

### L-04 🟠 Prompts Are Domain-Agnostic

**What it is:**  
Every LLM call uses the same generic prompts regardless of what paper or domain you loaded.

```python
# prompts.py line 4 — used for ALL domains
IDEATION_SYSTEM_PROMPT = """You are an expert scientific research ideation assistant.
Your goal is to help researchers generate and refine creative, novel research ideas."""
```

**What breaks:** Submit a neuroscience paper → get a computer science hypothesis. Submit a chemistry paper → get an NLP idea. The LLM has no domain grounding beyond what's in the paper text, which gets truncated to 8000 characters anyway.

**The review is even worse:** `ReviewAgent` has zero access to the source paper. It scores "novelty" based on whether the idea *sounds* novel — not whether it's novel *relative to what the paper already did*.

```python
# review.py line 123 — paper_context never passed in
prompt = UNIFIED_REVIEW_PROMPT.format(research_idea=idea)
# ↑ No paper. No domain. No baseline. Purely generic LLM judgment.
```

---

### L-05 🟠 JSON Parsing is Fragile — 5 Fallback Methods

**What it is:**  
When the LLM returns a hypothesis, `ideation.py` tries to parse it with 5 different strategies in sequence. Each one fails in a different edge case and silently falls through to the next. When all fail, it returns raw text — which shows as garbage in the UI.

```python
# ideation.py lines 193–389
# Method 1: Direct JSON parse
# Method 2: Code block regex
# Method 3: Field regex (COMMENTED OUT — abandoned)
# Method 4: String search by field name
# Method 5: Markdown section extraction
# Fallback: Return raw string (shows as mess in UI)
```

**Root cause:** The LLM is not constrained to return structured JSON. It sometimes outputs markdown, sometimes plain text, sometimes malformed JSON with unescaped quotes. 5 parsers is a symptom — the fix is structured output mode.

---

### L-06 🟠 Paper Context is Brutally Truncated

**What it is:**  
Papers are cut to 8000 characters unconditionally — roughly the abstract + first two paragraphs of a typical CS paper.

```python
# app.py line 588–592
max_paper_chars = 8000
truncated_paper = paper_text[:max_paper_chars]
```

**What breaks:** The methodology, experiments, results, and limitations of the paper — which are the most valuable parts for forward hypothesis generation — are completely invisible to the LLM. Ideas generated are grounded only in the abstract, making them superficial.

---

### L-07 🟡 Review Scores Don't Improve Reliably Across Iterations

**What it is:**  
The 5 review scores often stay flat across multiple generate/refine cycles (e.g., novelty stuck at 8.0 whether the idea is good or bad). Two causes:

1. **No calibration:** The LLM has no anchor — "8/10 novelty" means nothing without a reference point.
2. **No inter-rater reliability:** The same idea reviewed twice gets different scores. The ReviewAgent is not deterministic.
3. **Temperature not set to 0:** `review.py` uses default temperature, introducing randomness into scoring.

---

### L-08 🟡 Retrieved Knowledge Doesn't Flow Cleanly into Refinement

**What it is:**  
`retrieve_and_refine` fetches real papers via ScholarQA (which works well) but the content is passed to the IdeationAgent as a raw dict, which it doesn't know how to use.

```python
# app.py line 1360
improvement_response = mcts.ideation_agent.execute_action(
    "retrieve_and_refine",
    {
        "retrieved_content": search_results,  # ← dict with sections, scores, etc.
    }
)

# ideation.py line 498–500
if "retrieved_content" in state:
    retrieved_content = state.get("retrieved_content", "")
# ↑ Assigns a dict to a string variable. Breaks formatting.
```

**Result:** Retrieved papers are there but the LLM prompt receives a Python dict repr instead of formatted text. The refinement is better than no retrieval, but not as good as it should be.

---

### L-09 🟡 No Request Timeout or Backpressure

**What it is:**  
`retrieve_and_refine` can take 60–120 seconds. If the user clicks Retrieve twice, two ScholarQA pipelines start in parallel, each making 20+ Semantic Scholar API calls. The `exploration_in_progress` flag blocks `/api/step` but not `/api/improve_idea_with_knowledge` or other endpoints.

There is no global request queue, no timeout handling on the Flask side, and no way to cancel an in-flight operation.

---

### L-10 🟡 No Semantic Scholar API Key Means Rate Limits

**What it is:**  
Without a Semantic Scholar API key, requests are rate-limited to 1 request per second with frequent 429s. The retry logic in `utils.py` waits 2s, 4s, 8s — but if you're doing 20+ calls per `retrieve_and_refine` run, you'll hit the limit on every session.

---

### L-11 🟢 Equal Weights Across All Dimensions — No Domain Sense

For an exploratory AI paper, novelty should outweigh feasibility. For a clinical trial proposal, feasibility matters more than novelty. V1 hardcodes `0.2` for everything with no way to change it per session.

---

### L-12 🟢 Sessions Tab Shows Raw JSON in Version Previews

The history sidebar shows the first 60 characters of idea text. If the idea starts with `[ { "experiment_plan":` (raw JSON that slipped through parsing), the preview is meaningless.

---

## Part 2 — V2 Architecture (What to Build Next)

Priority order: fix correctness first, then quality, then features.

---

### V2-01 — Session-Scoped State (Fixes L-01, L-02)

**What to build:**  
Replace all Python globals with a per-session state object stored in Redis (for speed) with PostgreSQL persistence (for durability).

```
Request arrives with session_id header
        ↓
SessionManager.load(session_id) → MCTSSession object
        ↓
All operations on MCTSSession (no globals)
        ↓
SessionManager.save(session_id, session) → Redis + Postgres
```

**Schema (PostgreSQL):**
```sql
sessions         (id, user_id, created_at, updated_at, paper_url, paper_title)
idea_versions    (id, session_id, version_num, content, scores, avg_score, action, created_at)
mcts_snapshots   (id, session_id, tree_json, created_at)  -- checkpoint every N steps
chat_messages    (id, session_id, role, content, created_at)
knowledge_chunks (id, session_id, full_text, abstract, source, file_type)
```

**Outcome:** Multi-user, persistent, recoverable. Sessions survive backend restarts. Users can resume from yesterday.

---

### V2-02 — Fix MCTS Correctness (Fixes L-03)

**Three specific fixes:**

**Fix A — Normalize all rewards to [0, 1]:**
```python
# Single place in SessionState where reward is set
def set_reward_from_review(self, review_data: dict):
    raw = review_data.get("average_score", 5.0)
    self.reward = raw / 10.0  # Always 0–1
```

**Fix B — Replace broken `_select()` with working UCT:**
```python
def uct_score(node, parent_visits, C=1.414):
    if node.visits == 0:
        return float('inf')  # Unvisited nodes always explored first
    exploitation = node.value  # Already 0–1
    exploration = C * math.sqrt(math.log(parent_visits) / node.visits)
    return exploitation + exploration
```

**Fix C — Action selection via UCT on action nodes (true MCTS):**  
Instead of random action selection, create child nodes per action and use UCT to pick which action to try next — letting MCTS learn that `retrieve_and_refine` consistently outscores `refresh_idea` for certain research domains.

---

### V2-03 — Structured LLM Output (Fixes L-05)

**What to build:**  
Replace all prompt-and-parse approaches with Gemini/OpenAI structured output mode. Every LLM call returns a validated Pydantic object — no parsing needed.

```python
from pydantic import BaseModel

class HypothesisOutput(BaseModel):
    title: str
    proposed_method: str
    experiment_plan: str

class ReviewOutput(BaseModel):
    novelty: float       # 1–10
    clarity: float
    feasibility: float
    effectiveness: float
    impact: float
    novelty_feedback: str
    clarity_feedback: str
    feasibility_feedback: str
    effectiveness_feedback: str
    impact_feedback: str

# LLM call — guaranteed structure, no parsing
response = litellm.completion(
    model="gemini/gemini-2.5-flash",
    messages=messages,
    response_format=HypothesisOutput
)
idea = HypothesisOutput.model_validate_json(response.choices[0].message.content)
```

**Outcome:** Eliminates all 5 parsing methods. No more raw JSON appearing in the UI. 100% reliable extraction.

---

### V2-04 — Paper-Aware Review (Fixes L-04, L-07)

**What to build:**  
Pass the paper abstract and key findings directly into `ReviewAgent.unified_review()`. The LLM then scores novelty *relative to what the paper already did*, not in the abstract.

```python
# New signature
def unified_review(self, idea: str, paper_context: str = "", domain: str = "") -> ReviewOutput:
    prompt = UNIFIED_REVIEW_PROMPT.format(
        research_idea=idea,
        paper_context=paper_context,    # ← the paper abstract
        domain=domain,                  # ← "NLP", "CV", "Biology", etc.
        novelty_anchor="The source paper already contributes: ..."
    )
```

**New review prompt structure:**
```
You are reviewing a research hypothesis that extends the following paper:

SOURCE PAPER:
{paper_context}

HYPOTHESIS TO REVIEW:
{research_idea}

Score novelty relative to what the SOURCE PAPER already does.
A score of 10 means the hypothesis is completely beyond the paper's scope.
A score of 1 means the hypothesis just repeats what the paper already did.
```

**Outcome:** Scores now mean something. Novelty is relative to the actual paper, not generic LLM knowledge.

---

### V2-05 — Smart Paper Chunking (Fixes L-06)

**What to build:**  
Instead of `paper_text[:8000]`, extract semantic sections from the paper and route them to the right prompts.

```
Paper loaded
    ↓
Section extractor:
    abstract     → always included in review prompts
    introduction → included in generate_from_paper
    related_work → included in retrieve_and_refine context
    methodology  → included in review (feasibility check)
    results      → included in review (effectiveness check)
    limitations  → included in generate_from_paper (forward hypothesis seeds)
    conclusion   → included in generate_from_paper (gap identification)
```

**For arXiv papers:**  
The metadata API returns the abstract. For the full text, use `ar5iv.org/html/{id}` which serves structured HTML — parse sections with BeautifulSoup instead of downloading PDFs.

---

### V2-06 — Domain Detection + Adaptive Prompts (Fixes L-04)

**What to build:**  
Detect the research domain from the paper's arXiv category and inject domain-specific instructions into every prompt.

```python
DOMAIN_PROMPT_EXTENSIONS = {
    "cs.CL": "Focus on language models, datasets (SuperGLUE, BIG-Bench), metrics (BLEU, ROUGE, BERTScore).",
    "cs.CV": "Focus on vision transformers, datasets (ImageNet, COCO), metrics (mAP, FID).",
    "cs.LG": "Focus on generalization, optimization, datasets (UCI, OpenML), theory.",
    "q-bio": "Focus on biological plausibility, reproducibility, ethics, wet-lab feasibility.",
}

def get_domain_extension(categories: list[str]) -> str:
    for cat in categories:
        prefix = cat.split(".")[0] + "." + cat.split(".")[1]
        if prefix in DOMAIN_PROMPT_EXTENSIONS:
            return DOMAIN_PROMPT_EXTENSIONS[prefix]
    return ""
```

**Domain-specific review weights:**
```python
DOMAIN_WEIGHTS = {
    "cs.CL": {"novelty": 0.30, "feasibility": 0.15, "impact": 0.25, "clarity": 0.15, "effectiveness": 0.15},
    "cs.CV": {"novelty": 0.25, "feasibility": 0.20, "impact": 0.25, "clarity": 0.15, "effectiveness": 0.15},
    "q-bio": {"novelty": 0.20, "feasibility": 0.35, "impact": 0.20, "clarity": 0.10, "effectiveness": 0.15},
}
```

---

### V2-07 — Chain-of-Thought Hypothesis Generation (Quality Upgrade)

**What to build:**  
Replace single-shot generation with a guided chain-of-thought process. Force the LLM to reason before generating.

```
Step 1 — Gap Analysis (separate LLM call):
"What are the 3 most significant limitations or open questions in this paper?"

Step 2 — Hypothesis Seeds (separate LLM call):
"Given these gaps: {gaps}, what are 3 possible research directions?"

Step 3 — Hypothesis Development (existing generate_from_paper):
"Develop hypothesis #{best_seed} into a full research proposal."

Step 4 — Self-Critique (new):
"Does this hypothesis go beyond the source paper? If not, make it more novel."
```

**Why it works:** Each step forces the LLM into a narrower task. The final output is grounded in actual paper gaps rather than generic topic continuation.

---

### V2-08 — Async Architecture with Job Queue (Fixes L-09)

**What to build:**  
Move all slow operations (ScholarQA retrieval, MCTS exploration) to a background job queue. The frontend polls for results instead of holding open an HTTP connection.

```
POST /api/step { action: "retrieve_and_refine" }
    ↓
Returns immediately: { job_id: "abc123", status: "queued" }
    ↓
Background worker (Celery/RQ):
    - Runs ScholarQA (~60-120s)
    - Updates job status to "running" → "complete"
    ↓
Frontend polls GET /api/job/abc123
    ↓
Returns: { status: "complete", idea: "...", review_scores: {...} }
```

**Benefits:**
- No HTTP timeouts on long retrievals
- Multiple MCTS jobs can queue up
- Users can navigate away and come back
- Cancelable jobs

---

### V2-09 — Idea Export (User Value)

**What to build:**  
Export any hypothesis version as a formatted document.

| Format | Content | Use Case |
|--------|---------|----------|
| **Markdown** | Title + Method + Plan + Scores | GitHub / Notion |
| **LaTeX** | IEEE/NeurIPS template with sections | Paper writing |
| **PDF** | Formatted research brief | Sharing with advisor |
| **JSON** | Full metadata + scores + history | Integration with other tools |

**API:** `GET /api/export/{session_id}/{version_id}?format=latex`

---

### V2-10 — Score History Chart

**What to build:**  
A line chart in the right sidebar showing score progression across all versions. Each dimension as a separate colored line.

```
Score
10 ┤                           ●─── impact
 9 ┤              ●─────────●
 8 ┤    ●───●                   ●── novelty
 7 ┤●                      ●
 6 ┤                            ●── feasibility
   └────────────────────────────────
   v1    v2    v3    v4    v5
```

**Why it matters:** Shows the user whether MCTS is actually improving the idea over time, and which dimensions are being improved by which actions.

---

## Part 3 — V3 Vision (6–12 months)

These are architectural leaps, not incremental fixes.

---

### V3-01 — Multi-Paper Cross-Reference Synthesis

**The problem IRIS should solve:**  
Real research hypotheses emerge from the intersection of multiple papers. "If paper A proposes method X and paper B shows X fails on task Y, the hypothesis is: modify X to handle Y."

**What to build:**
```
User loads 3–5 papers
        ↓
PaperGraph: nodes=papers, edges=conceptual connections (shared methods, conflicting results)
        ↓
SynthesisAgent: "Given these papers together, what is the most promising research gap?"
        ↓
Hypothesis is grounded in the INTERSECTION of papers, not a single one
```

---

### V3-02 — Learned MCTS Policy

**The problem:**  
V1 MCTS picks actions semi-randomly. Over thousands of sessions, we know which actions (generate/retrieve/refine) improve which dimensions for which domains.

**What to build:**  
Train a lightweight policy network on session data:

```
Input:  (current_scores, depth, domain, has_paper, iterations_since_improvement)
Output: probability distribution over (generate, retrieve, review_and_refine, refresh)
```

After 1000+ sessions, MCTS stops being random and becomes domain-aware. "For NLP papers at depth 3 with low novelty, retrieve_and_refine has historically improved novelty by 1.2 points."

---

### V3-03 — Hypothesis Validation Pipeline

**The gap between IRIS V1 and real research:**  
IRIS generates hypotheses. It does not check if they're actually testable, computationally feasible, or novel against the literature.

**What to build:**
```
Generated Hypothesis
        ↓
[1] Literature Novelty Check
    → Semantic Scholar: "has this hypothesis already been published?"
    → If yes: highlight prior work, suggest differentiation
        ↓
[2] Feasibility Validator
    → Check: are the proposed datasets publicly available?
    → Check: does the proposed model architecture exist?
    → Check: are the proposed metrics standard in the domain?
        ↓
[3] Experiment Planner
    → Generate pseudocode for the core experiment
    → Estimate compute cost (GPU hours)
    → List specific implementation steps
        ↓
[4] Falsifiability Check
    → "What result would prove this hypothesis wrong?"
    → Ensures the hypothesis is scientifically testable
```

---

### V3-04 — Integration with VREDA Code Executor

**The full vision:**  
IRIS generates the hypothesis → VREDA's Coder Room writes the experiment code → Executor runs it in E2B sandbox → results come back → IRIS refines the hypothesis based on actual experimental results.

```
IRIS (hypothesis) → VREDA Coder (code) → E2B Sandbox (run) → IRIS (refine)
                                    ↑
                         Score now = real experiment result
                         not LLM judgment
```

This closes the loop between ideation and execution — the core VREDA vision.

---

### V3-05 — Collaborative Sessions

**What to build:**  
Multiple researchers in the same MCTS session simultaneously. Each researcher can branch the tree independently and merge the best paths.

```
Researcher A explores "apply method to domain X"
Researcher B explores "improve method efficiency"
        ↓
Both branches scored
        ↓
Merge: highest-scoring nodes from both branches form hybrid hypothesis
```

---

## Part 4 — Priority Matrix for Next 90 Days

```
                     IMPACT
                High        Low
           ┌────────────┬───────────┐
      Easy │  V2-03     │  V2-09   │
           │  (struct.  │  (export)│
 EFFORT    │   output)  │          │
           ├────────────┼───────────┤
      Hard │  V2-01     │  V2-07   │
           │  (sessions)│  (CoT    │
           │  V2-02     │  prompts)│
           │  (MCTS fix)│          │
           └────────────┴───────────┘
```

**Sprint 1 (Week 1–2): Fix correctness**
- V2-03: Structured LLM output (eliminates parsing bugs)
- V2-02: Fix MCTS reward normalization
- V2-04: Pass paper context into ReviewAgent

**Sprint 2 (Week 3–4): Persistence**
- V2-01: PostgreSQL session storage
- V2-10: Score history chart (frontend, no backend needed)

**Sprint 3 (Week 5–6): Quality**
- V2-05: Smart paper chunking
- V2-06: Domain detection + adaptive prompts
- V2-07: Chain-of-thought generation

**Sprint 4 (Week 7–8): Scale**
- V2-08: Async job queue
- V2-09: Export (Markdown + JSON first)

---

## Part 5 — The One Metric That Matters

Before V2 ships, define what "better" means:

> **"Does the generated hypothesis score higher on novelty AND feasibility simultaneously after 5 MCTS steps than after 1 step, averaged across 50 diverse arXiv papers?"**

V1 cannot answer this because:
1. Scores are not calibrated (same idea, different score each run)
2. No session persistence (can't replay the same session)
3. No A/B mechanism (can't compare V1 vs V2 generation)

**The first engineering task of V2 should be building an evaluation harness** — not adding features. Without measurement, improvement is invisible.

---

## Summary

| What V1 is | What V2 should be |
|------------|------------------|
| Single-user RAM-only prototype | Multi-user persistent system |
| Random MCTS action selection | UCT-guided action selection |
| Generic domain-agnostic prompts | Domain-aware paper-grounded prompts |
| 5-fallback JSON parsing | Structured output, no parsing |
| Paper truncated to 8000 chars | Section-aware extraction |
| Scores don't reflect the paper | Scores relative to source paper |
| Ideas lost on restart | Full session history in database |
| Manual click-by-click workflow | Async jobs, background exploration |
| One paper at a time | Multi-paper cross-synthesis |
| Hypothesis generation only | Generation → Validation → Execution |
