# GenomIQ Migration Guide — Real-World Research Platform Upgrade

> **Goal**: Transform the current GenomIQ codebase to match the new specification for a fully real-world-oriented bioinformatics research platform with expanded domains, dataset flexibility, structured research objectives, and a professional interactive output dashboard.

---

## Current State vs. Target State (Gap Analysis)

| Feature | Current State | Target State |
|---------|--------------|--------------|
| Research Domains | 3 (gene_expression, drug_target, protein_fold) | 6 (Genomics, Disease Genomics, Drug Target, Gene Regulatory Networks, Epigenomics, Synthetic Biology) |
| Dataset Source | Synthetic only (generated per episode) | Synthetic + Preloaded real-world + Custom CSV upload |
| Research Objective | Hardcoded per task (single/cluster/interaction) | User-selectable (5 objective types) |
| Experimental Constraints | Fixed in `config.yaml` | User-configurable noise, cost tiers, time limits |
| Prior Knowledge | Oracle hints only (random) | User-provided seed genes, known associations, literature hints |
| Knowledge Graph | Counter only (`kg_nodes` integer) | Visual node-edge graph with relationship strengths |
| Hypothesis Tracker | Single text string | Timeline with confidence evolution history |
| Action Log | Raw text trace | Structured "lab notebook" with per-step reasoning |
| Final Output | JSON metrics + Markdown report | Structured card with genes, confidence, efficiency, reasoning summary |

---

## Phase 1: Expand Research Domains

### Step 1.1 — Add new domain definitions to `env/tasks.py`

**File**: `genomiq/env/tasks.py`

Currently has 5 tasks across 3 domains. Add tasks for the 3 new domains.

```python
# ── NEW TASKS TO ADD ──

DISEASE_GENOMICS_EASY = Task(
    name="cancer_gene_panel",
    description="Identify 1 driver mutation from a 30-gene cancer panel.",
    difficulty="easy",
    max_steps=30,
    gene_count=30,
    conditions=2,
    domain="disease_genomics",
    hidden_pattern="single",
    target_score=0.75,
)

DISEASE_GENOMICS_MED = Task(
    name="rare_disease_cluster",
    description="Find 3 co-dysregulated genes in a rare disease expression profile.",
    difficulty="medium",
    max_steps=50,
    gene_count=60,
    conditions=4,
    domain="disease_genomics",
    hidden_pattern="cluster",
    target_score=0.60,
)

DISEASE_GENOMICS_HARD = Task(
    name="polygenic_interaction",
    description="Discover a multi-gene interaction driving a complex disease phenotype.",
    difficulty="hard",
    max_steps=80,
    gene_count=120,
    conditions=6,
    domain="disease_genomics",
    hidden_pattern="interaction",
    target_score=0.45,
)

GENE_REGULATORY_EASY = Task(
    name="single_tf_binding",
    description="Identify 1 transcription factor regulating a target gene set.",
    difficulty="easy",
    max_steps=30,
    gene_count=25,
    conditions=2,
    domain="gene_regulatory",
    hidden_pattern="single",
    target_score=0.80,
)

GENE_REGULATORY_MED = Task(
    name="regulatory_cascade",
    description="Map a 3-gene regulatory cascade from expression data.",
    difficulty="medium",
    max_steps=50,
    gene_count=50,
    conditions=3,
    domain="gene_regulatory",
    hidden_pattern="cluster",
    target_score=0.65,
)

GENE_REGULATORY_HARD = Task(
    name="feedback_loop",
    description="Discover a feedback loop between 2 regulatory genes.",
    difficulty="hard",
    max_steps=80,
    gene_count=100,
    conditions=5,
    domain="gene_regulatory",
    hidden_pattern="interaction",
    target_score=0.50,
)

EPIGENOMICS_EASY = Task(
    name="methylation_marker",
    description="Find 1 differentially methylated gene from a CpG panel.",
    difficulty="easy",
    max_steps=30,
    gene_count=20,
    conditions=2,
    domain="epigenomics",
    hidden_pattern="single",
    target_score=0.80,
)

EPIGENOMICS_MED = Task(
    name="chromatin_cluster",
    description="Identify 3 genes with correlated chromatin accessibility changes.",
    difficulty="medium",
    max_steps=50,
    gene_count=50,
    conditions=3,
    domain="epigenomics",
    hidden_pattern="cluster",
    target_score=0.65,
)

EPIGENOMICS_HARD = Task(
    name="epigenetic_interaction",
    description="Discover a gene pair with synergistic epigenetic modification effects.",
    difficulty="hard",
    max_steps=80,
    gene_count=100,
    conditions=5,
    domain="epigenomics",
    hidden_pattern="interaction",
    target_score=0.50,
)

SYNBIO_EASY = Task(
    name="promoter_strength",
    description="Identify the strongest promoter in a synthetic gene circuit.",
    difficulty="easy",
    max_steps=30,
    gene_count=20,
    conditions=1,
    domain="synthetic_biology",
    hidden_pattern="single",
    target_score=0.80,
)

SYNBIO_MED = Task(
    name="circuit_module",
    description="Find 3 interacting components in a synthetic gene circuit.",
    difficulty="medium",
    max_steps=50,
    gene_count=40,
    conditions=3,
    domain="synthetic_biology",
    hidden_pattern="cluster",
    target_score=0.65,
)

SYNBIO_HARD = Task(
    name="pathway_crosstalk",
    description="Discover cross-talk interactions between 2 synthetic pathways.",
    difficulty="hard",
    max_steps=80,
    gene_count=80,
    conditions=5,
    domain="synthetic_biology",
    hidden_pattern="interaction",
    target_score=0.50,
)
```

Then update the `TASKS` dict and the `DIFFICULTY_MAP` in `environment.py` to include all new domain→task mappings.

---

### Step 1.2 — Add domain-specific pattern embedding to `env/environment.py`

**File**: `genomiq/env/environment.py` → `_build_expression_matrix()` (line ~130)

Add new embedding methods for each domain:

```python
# In _build_expression_matrix(), add elif branches:
elif self.domain == "disease_genomics":
    self._embed_disease_genomics_pattern(gc, nc)
elif self.domain == "gene_regulatory":
    self._embed_regulatory_pattern(gc, nc)
elif self.domain == "epigenomics":
    self._embed_epigenomics_pattern(gc, nc)
elif self.domain == "synthetic_biology":
    self._embed_synbio_pattern(gc, nc)
```

Each method follows the same structure as existing `_embed_gene_expression_pattern()` but uses domain-appropriate signal characteristics (e.g., methylation levels for epigenomics, binding affinities for regulatory networks).

---

### Step 1.3 — Update the domain dropdown in `gradio_app.py`

**File**: `genomiq/gradio_app.py` → `domain_dd` (line ~519)

```python
# BEFORE:
domain_dd = gr.Dropdown(
    ["gene_expression", "drug_target", "protein_fold"],
    value="gene_expression", label="Research Domain"
)

# AFTER:
domain_dd = gr.Dropdown(
    [
        "gene_expression",
        "disease_genomics",
        "drug_target",
        "gene_regulatory",
        "epigenomics",
        "synthetic_biology",
    ],
    value="gene_expression",
    label="Research Domain",
    info="Select the biological domain for your discovery simulation"
)
```

---

## Phase 2: Dataset Selection (Synthetic / Preloaded / Upload)

### Step 2.1 — Add a dataset source selector to the Gradio UI

**File**: `genomiq/gradio_app.py` → inside `Tab("Run Experiment")`

Add after the `domain_dd` dropdown:

```python
dataset_dd = gr.Dropdown(
    ["Synthetic (Generated)", "Cancer Gene Expression (Preloaded)", "Custom Upload (CSV)"],
    value="Synthetic (Generated)",
    label="Dataset Source"
)
upload_csv = gr.File(
    label="Upload Gene Expression Matrix (CSV)",
    file_types=[".csv"],
    visible=False  # shown only when "Custom Upload" is selected
)

# Toggle visibility based on dataset selection
dataset_dd.change(
    fn=lambda x: gr.update(visible=(x == "Custom Upload (CSV)")),
    inputs=[dataset_dd],
    outputs=[upload_csv],
)
```

---

### Step 2.2 — Create a preloaded dataset loader

**File**: New file → `genomiq/env/datasets.py`

```python
"""
GenomIQ — Dataset loaders for real-world gene expression data.
"""
import numpy as np
import pandas as pd
from pathlib import Path

PRELOADED_DIR = Path(__file__).parent.parent / "datasets"

def load_synthetic(gene_count: int, conditions: int, rng) -> np.ndarray:
    """Generate a synthetic log-normal expression matrix."""
    return rng.lognormal(mean=3.0, sigma=1.0, size=(gene_count, conditions))

def load_preloaded(name: str) -> tuple[np.ndarray, list[str]]:
    """Load a preloaded real-world dataset."""
    path = PRELOADED_DIR / f"{name}.csv"
    df = pd.read_csv(path, index_col=0)
    gene_names = df.index.tolist()
    matrix = df.values.astype(float)
    return matrix, gene_names

def load_custom_csv(file_path: str) -> tuple[np.ndarray, list[str]]:
    """Load a user-uploaded CSV gene expression matrix."""
    df = pd.read_csv(file_path, index_col=0)
    gene_names = df.index.tolist()
    matrix = df.values.astype(float)
    return matrix, gene_names
```

---

### Step 2.3 — Wire dataset loading into the environment

**File**: `genomiq/env/environment.py` → `_build_expression_matrix()`

Modify to accept a `dataset_source` parameter:

```python
def _build_expression_matrix(self) -> None:
    source = self.config.get("dataset", {}).get("source", "synthetic")

    if source == "synthetic":
        gc = self.task.gene_count
        nc = self.task.conditions
        self.gene_names = get_gene_names(gc, self.rng)
        self.expression_matrix = self.rng.lognormal(mean=3.0, sigma=1.0, size=(gc, nc))
        # ... embed hidden pattern as before

    elif source == "preloaded":
        from env.datasets import load_preloaded
        name = self.config["dataset"]["name"]
        self.expression_matrix, self.gene_names = load_preloaded(name)
        # ... embed hidden pattern on top of real data

    elif source == "custom":
        from env.datasets import load_custom_csv
        path = self.config["dataset"]["path"]
        self.expression_matrix, self.gene_names = load_custom_csv(path)
        # ... embed hidden pattern on top of uploaded data
```

---

### Step 2.4 — Create sample preloaded datasets

**Directory**: `genomiq/datasets/`

Create 2-3 sample CSV files:

```
datasets/
├── cancer_gene_expression.csv    # ~50 genes × 4 conditions
├── rare_disease_panel.csv        # ~30 genes × 3 conditions
└── README.md                     # Data sources and citations
```

Each CSV should have gene names as the index and condition labels as columns.

---

## Phase 3: Research Objective Selection

### Step 3.1 — Add objective selector to the Gradio UI

**File**: `genomiq/gradio_app.py` → inside `Tab("Run Experiment")`

```python
objective_dd = gr.Dropdown(
    [
        "Identify Key Regulator Genes",
        "Detect Co-expression Clusters",
        "Find Gene-Gene Interaction Effects",
        "Predict Disease-Associated Genes",
        "Identify Potential Drug Targets",
    ],
    value="Identify Key Regulator Genes",
    label="Research Objective",
    info="Defines the agent's discovery goal"
)
```

---

### Step 3.2 — Map objectives to hidden patterns and grader logic

**File**: `genomiq/env/environment.py`

Create a mapping from user-facing objectives to internal task parameters:

```python
OBJECTIVE_MAP = {
    "Identify Key Regulator Genes":       {"hidden_pattern": "single",      "target_n": 1},
    "Detect Co-expression Clusters":      {"hidden_pattern": "cluster",     "target_n": 3},
    "Find Gene-Gene Interaction Effects": {"hidden_pattern": "interaction", "target_n": 2},
    "Predict Disease-Associated Genes":   {"hidden_pattern": "cluster",     "target_n": 3},
    "Identify Potential Drug Targets":    {"hidden_pattern": "single",      "target_n": 1},
}
```

Override the task's `hidden_pattern` at runtime based on the user's selection.

---

### Step 3.3 — Pass objective through `config.yaml`

**File**: `genomiq/config.yaml`

Add a new `objective` field under `scenario`:

```yaml
scenario:
  domain: gene_expression
  objective: "Identify Key Regulator Genes"   # NEW
  difficulty: medium
  max_steps: 50
  num_episodes: 10
  seed: 42
```

Update `save_config()` in `gradio_app.py` to include this field.

---

## Phase 4: Experimental Constraints (Noise, Cost, Time)

### Step 4.1 — Add constraint controls to the Gradio UI

**File**: `genomiq/gradio_app.py` → inside the `Accordion("Reward Hyperparameters")`

Rename the accordion to **"Experimental Constraints"** and add:

```python
with gr.Accordion("Experimental Constraints", open=False):
    noise_level_sl = gr.Slider(0.1, 5.0, value=2.0, step=0.1,
        label="Data Noise Level (σ)",
        info="Higher = noisier microarray readings")
    cost_tier_dd = gr.Dropdown(
        ["Low Fidelity (Cheap)", "High Fidelity (Expensive)", "Mixed"],
        value="Mixed", label="Experiment Cost Tier")
    time_limit_sl = gr.Slider(0, 300, value=0, step=10,
        label="Time Constraint (seconds, 0 = unlimited)")

    # Keep existing reward sliders below
    disc_bonus_sl = gr.Slider(...)
    step_pen_sl = gr.Slider(...)
    exp_pen_sl = gr.Slider(...)
    ref_bonus_sl = gr.Slider(...)
```

---

### Step 4.2 — Wire noise level into the environment

**File**: `genomiq/env/environment.py`

Currently noise is hardcoded:
- Line ~216: `noise = self.rng.normal(0, 2.0)` (microarray)
- Line ~254: `noise = self.rng.normal(0, 0.3)` (qPCR)

Change to use config:

```python
# In __init__:
self.noise_sigma = self.config.get("constraints", {}).get("noise_level", 2.0)

# In Action 0 (microarray, line ~216):
noise = self.rng.normal(0, self.noise_sigma)

# In Action 1 (qPCR, line ~254):
noise = self.rng.normal(0, self.noise_sigma * 0.15)  # qPCR is always more precise
```

---

### Step 4.3 — Add cost tier logic

**File**: `genomiq/env/environment.py`

Adjust reward shaping based on cost tier:

```python
cost_tier = self.config.get("constraints", {}).get("cost_tier", "mixed")

if cost_tier == "low_fidelity":
    scan_cost = -0.05   # cheap scans
    qpcr_cost = -0.5    # qPCR still costs more
elif cost_tier == "high_fidelity":
    scan_cost = -0.3    # everything costs more
    qpcr_cost = -1.0
else:  # mixed
    scan_cost = -0.1
    qpcr_cost = -0.5
```

---

### Step 4.4 — Pass constraints through config

**File**: `genomiq/config.yaml`

```yaml
constraints:                  # NEW SECTION
  noise_level: 2.0
  cost_tier: mixed
  time_limit: 0
```

Update `save_config()` in `gradio_app.py` to include these fields.

---

## Phase 5: Prior Knowledge Input

### Step 5.1 — Add prior knowledge controls to the Gradio UI

**File**: `genomiq/gradio_app.py` → new accordion in `Tab("Run Experiment")`

```python
with gr.Accordion("Prior Knowledge (Optional)", open=False):
    seed_genes_tb = gr.Textbox(
        label="Seed Genes (comma-separated)",
        placeholder="e.g. TP53, BRCA1, MYC",
        info="Known genes to bias the agent's initial search")
    known_assoc_tb = gr.Textbox(
        label="Known Gene Associations",
        placeholder="e.g. TP53-MDM2, BRCA1-RAD51",
        info="Known gene-gene relationships")
    lit_hints_tb = gr.Textbox(
        label="Literature Hints",
        placeholder="e.g. TP53 shows elevated expression in cancer samples",
        info="Free-text hints to inject into the literature oracle")
```

---

### Step 5.2 — Inject prior knowledge into the environment

**File**: `genomiq/env/environment.py` → `_reset_state()` and `__init__()`

```python
# In __init__ or _reset_state():
prior = self.config.get("prior_knowledge", {})
self.hinted_genes = prior.get("seed_genes", [])  # Pre-populate
self.known_associations = prior.get("associations", [])
self.user_literature_hints = prior.get("literature_hints", [])
```

Then modify `_generate_literature_hint()` to prioritize user-provided hints before oracle/deterministic hints:

```python
def _generate_literature_hint(self) -> str:
    # Priority 1: user-provided hints (use first, then remove)
    if self.user_literature_hints:
        return self.user_literature_hints.pop(0)
    # Priority 2: LLM or deterministic (existing logic)
    ...
```

---

### Step 5.3 — Pass prior knowledge through config

**File**: `genomiq/config.yaml`

```yaml
prior_knowledge:              # NEW SECTION
  seed_genes: []
  associations: []
  literature_hints: []
```

Update `save_config()` in `gradio_app.py` to parse the text inputs and save them.

---

## Phase 6: Interactive Output Dashboard Upgrades

### Step 6.1 — Research Progress Panel (Real-Time)

**File**: `genomiq/gradio_app.py` → `Tab("Run Experiment")`

Replace the `last_obs_json` component with a proper progress panel:

```python
with gr.Column(scale=2):
    trace_box = gr.Textbox(...)  # keep existing

    with gr.Row():
        step_display = gr.Number(label="Current Step", interactive=False)
        budget_display = gr.Number(label="Budget Remaining", interactive=False)
        conf_display = gr.Number(label="Hypothesis Confidence", interactive=False)
        exp_display = gr.Number(label="Experiments Done", interactive=False)
```

Update `run_simulation()` generator to yield these values alongside the trace.

---

### Step 6.2 — Knowledge Graph Visualization

**File**: New utility → `genomiq/utils/knowledge_graph.py`

```python
"""Build interactive knowledge graph using Plotly network diagram."""
import plotly.graph_objects as go
import networkx as nx

def build_knowledge_graph(episodes: list[dict]) -> go.Figure:
    G = nx.Graph()
    for ep in episodes:
        for act in ep.get("action_history", []):
            gene = act.get("gene_tested", "")
            if gene and gene != "—":
                # Add gene node
                G.add_node(gene, type="gene")
                # Add edges between co-tested genes
                ...
    # Convert to Plotly scatter plot with nodes and edges
    ...
```

Add a new Plotly graph component in the **Discoveries** or **Analytics** tab:

```python
kg_plot = gr.Plot(label="Knowledge Graph Visualization", show_label=True)
```

---

### Step 6.3 — Hypothesis Tracker (Timeline)

**File**: `genomiq/env/environment.py`

Add a `hypothesis_history` list to track confidence over time:

```python
# In _reset_state():
self.hypothesis_history = [{"step": 0, "confidence": 0.1, "hypothesis": "No hypothesis formed yet."}]

# After every confidence change (Action 1, 2):
self.hypothesis_history.append({
    "step": self.step_count,
    "confidence": self.hypothesis_confidence,
    "hypothesis": self.current_hypothesis,
})
```

Then in `gradio_app.py`, render via `utils/chart_builder.py`:

```python
def build_hypothesis_timeline(episode: dict) -> go.Figure:
    """Timeline chart showing hypothesis evolution across steps."""
    ...
```

---

### Step 6.4 — Scientific Action Log (Lab Notebook)

**File**: `genomiq/gradio_app.py` → `Tab("Episode Audit")`

Enhance the existing `ep_action_df` DataFrame with richer columns:

```python
rows.append({
    "Step": act.get("step", 0),
    "Action": ACTION_LABELS[act.get("action", 0)],
    "Gene Tested": gene,
    "Signal Strength": act.get("signal", "—"),
    "Confidence Before": act.get("conf_before", "—"),
    "Confidence After": act.get("confidence", "—"),
    "Improved Hypothesis": "Yes" if improved else "No",
    "Reward": round(act.get("reward", 0), 2),
    "Reasoning": build_action_notes(...),
})
```

---

### Step 6.5 — Final Discovery Output Card

**File**: `genomiq/utils/report_generator.py`

Add a new function for a structured final output card:

```python
def generate_final_discovery_card(data: dict) -> str:
    """Generate the HTML card shown after a simulation completes."""
    metrics = data.get("metrics", {})
    episodes = data.get("episodes", [])

    # Aggregate discovered genes across all episodes
    all_confirmed = []
    for ep in episodes:
        if ep.get("success"):
            sub = set(ep.get("submitted_candidates", []))
            truth = set(ep.get("true_targets", []))
            all_confirmed.extend(sub & truth)

    return f"""
    <div class="final-discovery-card">
        <h3>Discovery Summary</h3>
        <div class="metrics-row">
            <div>Identified Genes: {', '.join(set(all_confirmed))}</div>
            <div>Confidence Score: {metrics.get('avg_confidence', 0):.2f}</div>
            <div>Efficiency Score: {1 - metrics.get('avg_steps', 50)/50:.2f}</div>
        </div>
        <div class="reasoning">
            <h4>Reasoning Summary</h4>
            <p>{_build_reasoning_summary(episodes)}</p>
        </div>
    </div>
    """
```

---

## Phase 7: Persist Expanded Data in `results/latest_run.json`

### Step 7.1 — Expand the JSON output schema

**File**: `genomiq/runner.py` → where results are saved

Add these new fields to the persisted JSON:

```json
{
  "run_metadata": {
    "timestamp": "...",
    "domain": "disease_genomics",
    "objective": "Predict Disease-Associated Genes",
    "dataset_source": "preloaded",
    "dataset_name": "cancer_gene_expression",
    "noise_level": 2.0,
    "cost_tier": "mixed",
    "prior_knowledge": {
      "seed_genes": ["TP53", "BRCA1"],
      "associations": ["TP53-MDM2"]
    }
  },
  "episodes": [
    {
      "hypothesis_history": [
        {"step": 0, "confidence": 0.1, "hypothesis": "..."},
        {"step": 5, "confidence": 0.35, "hypothesis": "..."}
      ],
      "knowledge_graph": {
        "nodes": ["TP53", "BRCA1", "MDM2"],
        "edges": [{"source": "TP53", "target": "MDM2", "weight": 0.8}]
      }
    }
  ]
}
```

---

## Phase 8: Update `openenv.yaml` and `inference.py`

### Step 8.1 — Expand `openenv.yaml` task list

**File**: `genomiq/openenv.yaml`

Add entries for all new tasks (keep original 3 for backward compat):

```yaml
tasks:
  # Core tasks (original)
  - name: single_regulator
    description: "Find 1 master gene controlling expression in a 20-gene matrix."
    difficulty: easy
  - name: coexpression_cluster
    description: "Identify 3 co-regulated genes across a 50-gene, 3-condition dataset."
    difficulty: medium
  - name: interaction_effect
    description: "Discover a gene pair whose combined activity drives a hidden phenotype."
    difficulty: hard
  # Disease Genomics
  - name: cancer_gene_panel
    description: "Identify 1 driver mutation from a 30-gene cancer panel."
    difficulty: easy
  # ... add remaining new tasks
```

---

### Step 8.2 — Update `inference.py` to handle new tasks

**File**: `genomiq/inference.py` → `main()`

```python
# BEFORE:
tasks = ["single_regulator", "coexpression_cluster", "interaction_effect"]

# AFTER — run the 3 mandated + optionally new ones:
tasks = ["single_regulator", "coexpression_cluster", "interaction_effect"]
# Additional tasks can be selected via env var:
extra = os.getenv("EXTRA_TASKS", "")
if extra:
    tasks.extend(extra.split(","))
```

---

## Phase 9: Update OpenEnv Server Endpoints

### Step 9.1 — Extend `/reset` to accept new parameters

**File**: `genomiq/server/app.py`

```python
class ResetRequest(BaseModel):
    task_name: str | None = None
    domain: str | None = None
    objective: str | None = None
    dataset_source: str | None = None
    noise_level: float | None = None
    seed_genes: list[str] | None = None
```

---

## Implementation Priority Order

| Priority | Phase | Effort | Impact |
|----------|-------|--------|--------|
| 1 | Phase 1 (Domains) | Medium | High — unlocks 6 research areas |
| 2 | Phase 3 (Objectives) | Low | High — maps to real researcher workflows |
| 3 | Phase 6.5 (Final Card) | Low | High — professional output presentation |
| 4 | Phase 4 (Constraints) | Low | Medium — adds realism to simulations |
| 5 | Phase 5 (Prior Knowledge) | Medium | Medium — simulates real research context |
| 6 | Phase 2 (Datasets) | Medium | High — enables real-world data usage |
| 7 | Phase 6.2 (Knowledge Graph) | High | High — visual network exploration |
| 8 | Phase 6.3 (Hypothesis Timeline) | Low | Medium — confidence evolution tracking |
| 9 | Phase 7 (JSON Schema) | Low | Low — data persistence upgrade |
| 10 | Phase 8-9 (OpenEnv Updates) | Low | Low — compliance maintenance |

---

## Files Changed Summary

| File | Changes |
|------|---------|
| `env/tasks.py` | +12 new task definitions, update TASKS dict |
| `env/environment.py` | +4 embedding methods, noise/cost config, prior knowledge injection, hypothesis history tracking |
| `env/models.py` | Add `signal_strength`, `hypothesis_history` fields to Observation |
| `env/datasets.py` | **NEW FILE** — Dataset loading utilities |
| `gradio_app.py` | New dropdowns (domain, dataset, objective), constraint sliders, prior knowledge inputs, progress panel, knowledge graph plot |
| `utils/knowledge_graph.py` | **NEW FILE** — Network graph visualization |
| `utils/chart_builder.py` | Add `build_hypothesis_timeline()` function |
| `utils/report_generator.py` | Add `generate_final_discovery_card()` function |
| `config.yaml` | Add `objective`, `constraints`, `prior_knowledge`, `dataset` sections |
| `openenv.yaml` | Add new task entries |
| `inference.py` | Handle expanded task list |
| `server/app.py` | Extend `ResetRequest` schema |
| `runner.py` | Persist expanded JSON schema |
| `datasets/` | **NEW DIRECTORY** — Preloaded CSV datasets |

---

## Testing Checklist

After implementing each phase, verify:

- [ ] `python runner.py` completes without errors
- [ ] `python gradio_app.py` launches and all tabs render
- [ ] New domain dropdowns populate correctly
- [ ] Synthetic dataset generation works for all 6 domains
- [ ] CSV upload loads and integrates with the environment
- [ ] Prior knowledge seed genes appear in the agent's initial hint pool
- [ ] Noise level slider affects microarray scan precision
- [ ] Knowledge graph visualization renders with nodes and edges
- [ ] Hypothesis timeline chart shows confidence evolution
- [ ] Final discovery card displays genes, confidence, efficiency, and reasoning
- [ ] `openenv validate` still passes
- [ ] `python inference.py` runs the 3 core tasks without error
- [ ] `results/latest_run.json` contains all new fields
