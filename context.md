# OpenEnv Hackathon — Full Context Document

> **Purpose**: This document provides a complete, self-contained briefing for any LLM or developer building a submission for the Antigravity Hackathon's OpenEnv challenge. It covers the problem statement, all requirements, evaluation criteria, disqualification rules, infrastructure constraints, logging format, and the validation script's expectations in detail.

---

## 1. What You Are Building

You must build a **complete, real-world OpenEnv-compliant RL environment** that:

- Simulates a task **humans actually perform** (not games or toy tasks).
- Exposes a standard API (`step()` / `reset()` / `state()`) that an AI agent can learn from.
- Includes **three progressively harder tasks** with programmatic graders.
- Ships as a **containerized Hugging Face Space** (Docker-based).
- Comes with a working **inference script** (`inference.py`) that runs a baseline agent and produces reproducible scores.

---

## 2. Real-World Task Constraint

The environment must simulate something from the real world. Acceptable domains include (but are not limited to):

| ✅ Valid | ❌ Invalid |
|---|---|
| Email triage | Chess / board games |
| Code review | Grid-world navigation |
| Data cleaning | CartPole / toy physics |
| Meeting scheduling | Atari-style games |
| Customer support routing | Simulated toy economies |
| Content moderation | Abstract puzzle solving |

The key test: **"Would a company actually want an AI agent trained on this?"**

---

## 3. OpenEnv Specification

### 3.1 Pydantic Models (Typed)

All three core models must be defined using **Pydantic**:

```python
from pydantic import BaseModel

class Observation(BaseModel):
    # Fields describing what the agent can see at each step
    ...

class Action(BaseModel):
    # Fields describing what the agent can do at each step
    ...

class Reward(BaseModel):
    value: float       # Must be in range [0.0, 1.0] for graders
    reason: str        # Human-readable explanation
```

### 3.2 Required API Methods

Your environment class must implement:

| Method | Signature | Returns |
|--------|-----------|---------|
| `reset()` | `async def reset() -> StepResult` | Initial observation, clean state |
| `step(action)` | `async def step(action: Action) -> StepResult` | Observation + reward + done + info |
| `state()` | `async def state() -> dict` | Full current environment state |

`StepResult` must contain at minimum:
- `observation: Observation`
- `reward: float`
- `done: bool`
- `info: dict` (can be empty, but must exist)

### 3.3 `openenv.yaml`

Must be present at the repo root. Minimum structure:

```yaml
name: your-environment-name
version: "1.0.0"
description: "One-line description of your environment."
tasks:
  - name: task_easy
    description: "Easy task description"
    difficulty: easy
  - name: task_medium
    description: "Medium task description"
    difficulty: medium
  - name: task_hard
    description: "Hard task description"
    difficulty: hard
tags:
  - openenv
  - real-world
  - <your-domain>
```

This file is parsed by `openenv validate`. Missing fields will cause the validation gate to fail.

### 3.4 FastAPI Server

The environment must run as a **FastAPI** app exposing HTTP endpoints:

```
POST /reset         → triggers env.reset(), returns initial observation
POST /step          → accepts action JSON body, returns step result
GET  /state         → returns current state dict
```

The server must:
- Bind to **port 7860** (required for Hugging Face Spaces)
- Start cleanly with `uvicorn app:app --host 0.0.0.0 --port 7860`
- Return HTTP 200 for `/reset` when pinged (used in validator Step 1)

---

## 4. Tasks and Graders

### 4.1 Requirements

- **Minimum 3 tasks**: easy → medium → hard
- Each task must have a **programmatic grader** (no human-in-the-loop)
- Graders must return a **float score in [0.0, 1.0]**
- Graders must be **deterministic and reproducible** — given the same actions, the same score must result every time
- The hard task must **genuinely challenge frontier models** (not trivially solvable with a single correct answer)

### 4.2 Grader Design Principles

| Principle | Explanation |
|-----------|-------------|
| Partial credit | Grader should reward partial progress, not just binary success |
| Clear criteria | The success/failure condition must be unambiguous |
| No fixed score | Grader must NOT always return the same value (disqualification condition) |
| Difficulty progression | Easy should be solvable by a basic agent; hard should challenge GPT-4-class models |

### 4.3 Example Task Structure

```python
class Task:
    name: str
    description: str
    difficulty: Literal["easy", "medium", "hard"]
    
    def grade(self, trajectory: List[Action], final_state: dict) -> float:
        # Returns score in [0.0, 1.0]
        ...
```

---

## 5. Reward Function Design

The reward function must provide **dense signal** (not just sparse end-of-episode rewards):

| Property | Requirement |
|----------|-------------|
| Range | Any real-valued range is fine, but normalize for graders |
| Partial progress | Reward incremental steps toward completion |
| Penalty | Penalize undesirable actions (infinite loops, destructive operations, off-task behavior) |
| Non-trivial | Must produce **varying values** across different action sequences |

### Example Reward Shaping

```python
def compute_reward(self, action: Action, prev_state: dict, new_state: dict) -> float:
    reward = 0.0
    
    # Partial progress signals
    if new_state["items_processed"] > prev_state["items_processed"]:
        reward += 0.1 * (new_state["items_processed"] - prev_state["items_processed"])
    
    # Penalties
    if action.type == "no_op" and self.consecutive_no_ops > 3:
        reward -= 0.05
    
    # Completion bonus
    if new_state["task_complete"]:
        reward += 1.0
    
    return reward
```

---

## 6. Inference Script (`inference.py`)

### 6.1 Location and Naming

- **Must be named `inference.py`**
- **Must be in the root directory of the project**
- Must be runnable standalone: `python inference.py`

### 6.2 Required Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `API_BASE_URL` | LLM API endpoint | `https://router.huggingface.co/v1` |
| `MODEL_NAME` | Model identifier | `Qwen/Qwen2.5-72B-Instruct` |
| `HF_TOKEN` | Hugging Face / API key | None (must be set) |
| `LOCAL_IMAGE_NAME` | Docker image name (if using `from_docker_image()`) | None |

> ⚠️ All LLM calls **must use the OpenAI client** (`from openai import OpenAI`) pointed at `API_BASE_URL`. Do NOT use `anthropic`, `transformers`, or any other library for inference.

### 6.3 Mandatory stdout Logging Format

This format is **parsed by the evaluation system**. Any deviation causes incorrect scoring.

#### Line Types

```
[START] task=<task_name> env=<benchmark_name> model=<model_name>
[STEP]  step=<n> action=<action_str> reward=<0.00> done=<true|false> error=<msg|null>
[END]   success=<true|false> steps=<n> score=<0.000> rewards=<r1,r2,...,rn>
```

#### Rules

- Exactly **one `[START]`** line at episode begin
- Exactly **one `[STEP]`** line per step, immediately after `env.step()` returns
- Exactly **one `[END]`** line after `env.close()` — always emitted, even on exception
- `reward` and all values in `rewards` formatted to **2 decimal places** (`:.2f`)
- `score` formatted to **3 decimal places** (`:.3f`)
- `done` and `success` are **lowercase booleans**: `true` or `false`
- `error` is the raw error string, or **`null`** if no error
- **All fields on a single line** — no embedded newlines

#### Example Output

```
[START] task=email-triage env=email-env model=Qwen/Qwen2.5-72B-Instruct
[STEP] step=1 action=classify(urgent) reward=0.10 done=false error=null
[STEP] step=2 action=route(support_queue) reward=0.25 done=false error=null
[STEP] step=3 action=summarize(brief) reward=0.65 done=true error=null
[END] success=true steps=3 score=0.333 rewards=0.10,0.25,0.65
```

### 6.4 Logging Helper Functions

Implement these exact helpers:

```python
def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)

def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    done_val = str(done).lower()
    print(f"[STEP] step={step} action={action} reward={reward:.2f} done={done_val} error={error_val}", flush=True)

def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}", flush=True)
```

---

## 7. Docker and Deployment

### 7.1 Dockerfile Requirements

- Must exist at **repo root** OR `server/Dockerfile`
- Must build successfully with: `docker build .`
- Must start the FastAPI server on port 7860

#### Minimum Dockerfile Template

```dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 7860

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
```

### 7.2 Hugging Face Space Requirements

- Must be tagged with `openenv` in the Space metadata
- Must respond to `POST /reset` with HTTP 200
- Space URL must be live and publicly accessible at submission time

#### `README.md` (HF Space header)

```yaml
---
title: Your Environment Name
emoji: 🤖
colorFrom: blue
colorTo: green
sdk: docker
pinned: false
tags:
  - openenv
---
```

---

## 8. Infrastructure Constraints

| Constraint | Limit |
|------------|-------|
| CPU | 2 vCPUs |
| Memory | 8 GB RAM |
| Inference runtime | < 20 minutes total |
| Max steps per episode | Recommend ≤ 15 (keep fast) |

Design your environment and inference script to **run comfortably within these limits**. Avoid heavy ML models loaded into the environment itself; the environment should be a lightweight simulator.

---

## 9. Validation Script — What It Checks

Run before submitting:

```bash
./validate-submission.sh <YOUR_HF_SPACE_URL> [repo_dir]
```

### Step 1: HF Space Ping

```bash
curl -X POST <ping_url>/reset -H "Content-Type: application/json" -d '{}'
```

- Must return **HTTP 200**
- Failure here is a **hard stop** — fix before continuing

### Step 2: Docker Build

```bash
docker build <repo_dir>
```

- Must complete within **600 seconds**
- Looks for Dockerfile in repo root or `server/`
- Any build error = hard stop

### Step 3: OpenEnv Validate

```bash
openenv validate
```

- Run from repo root
- Validates `openenv.yaml`, typed models, API endpoint compliance
- Install: `pip install openenv-core`

**All 3 checks must pass** before the submission is considered valid.

---

## 10. Evaluation Criteria (Scoring Rubric)

| Criterion | Weight | Description |
|-----------|--------|-------------|
| Real-world utility | 30% | Does it model a genuine task? Would it actually be used? |
| Task & grader quality | 25% | Well-defined tasks? Accurate graders? Meaningful difficulty range? |
| Environment design | 20% | Clean state management, sensible action/obs spaces, good reward shaping |
| Code quality & spec compliance | 15% | Passes `openenv validate`, Docker works, clean typed code |
| Creativity & novelty | 10% | Novel domain, clever reward design, original mechanics |

### Detailed Score Bands

**Real-world utility (30 pts)**
- 0–5: Toy/artificial problem
- 6–15: Valid domain, shallow modeling
- 16–25: Good modeling, useful for evaluation
- 26–30: Fills a real gap, immediate community value

**Task & grader quality (25 pts)**
- 3+ tasks with difficulty range? ✓
- Graders produce 0.0–1.0 scores? ✓
- Graders deterministic and reproducible? ✓
- Hard task challenges frontier models? ✓

---

## 11. Evaluation Phases

### Phase 1: Automated Validation (Pass/Fail Gate)

All of the following must pass:

- [ ] HF Space deploys and `/reset` returns 200
- [ ] OpenEnv spec compliance (`openenv validate` passes)
- [ ] Dockerfile builds
- [ ] Baseline script (`inference.py`) runs without error and produces scores
- [ ] 3+ tasks with graders, all scoring in [0.0, 1.0]

### Phase 2: Agentic Evaluation (Scored)

- Baseline agent re-run by judges
- Standard Open LLM agent (e.g., Nemotron 3 Super) run against all environments
- Score variance check (graders must not always return the same value)

### Phase 3: Human Review (Top Submissions)

- Reviewed by Meta and Hugging Face engineers
- Assessed for real-world utility, creativity, and exploit resistance

---

## 12. Disqualification Conditions

| Condition | Result |
|-----------|--------|
| Environment does not deploy or respond | Disqualified |
| Plagiarized or trivially modified existing environment | Disqualified |
| Graders that always return the same score | Disqualified |
| No `inference.py` baseline script | Disqualified |
| `inference.py` not in repo root | Disqualified |
| LLM calls not using OpenAI client | Disqualified |

---

## 13. README Requirements

The project README must contain all of the following sections:

1. **Environment Description** — What real-world task does it simulate? Why is it useful?
2. **Action Space** — What actions can the agent take? (typed definitions)
3. **Observation Space** — What does the agent see? (typed definitions)
4. **Task Descriptions** — Each task's objective, expected difficulty, and grader logic
5. **Setup Instructions** — How to install, configure, and run locally
6. **Baseline Scores** — The scores produced by `inference.py` on all 3 tasks

---

## 14. Quick Checklist Before Submission

```
[ ] openenv.yaml present and valid
[ ] Pydantic models for Observation, Action, Reward
[ ] step() / reset() / state() implemented
[ ] FastAPI server on port 7860
[ ] Dockerfile builds cleanly
[ ] inference.py in repo root
[ ] inference.py uses OpenAI client with API_BASE_URL / MODEL_NAME / HF_TOKEN
[ ] [START] / [STEP] / [END] logging format exactly correct
[ ] 3 tasks: easy, medium, hard
[ ] All graders return float in [0.0, 1.0]
[ ] Graders are deterministic
[ ] Reward function provides partial credit (not just binary)
[ ] HF Space live and /reset returns 200
[ ] README has all 6 required sections
[ ] validate-submission.sh passes all 3 checks
[ ] Total inference runtime < 20 minutes on 2 vCPU / 8 GB RAM
```

---

*Generated for the Antigravity Hackathon — OpenEnv track. Use this document as the single source of truth when prompting an LLM to build or review a submission.*