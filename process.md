# Project Progress: GenomIQ — Scientific Discovery RL Platform

This document provides a detailed overview of the current state of the **GenomIQ** project, encompassing the high-fidelity Gradio dashboard, the OpenEnv-compliant RL environment, and detailed technical telemetry.

## 1. Core Architecture
GenomIQ is built as a modular scientific simulation environment exposed via both a professional GUI and a standardized RL API.

- **FastAPI Environment Server (`genomiq/server/app.py`)**:
    - **Status**: Fully Operational.
    - **Port**: `7860` (Hugging Face Spaces compatible).
    - **Endpoints**:
        - `POST /reset`: Resets the environment state and can switch between tasks.
        - `POST /step`: Executes an action (Scan, qPCR, Refine, Literature, etc.).
        - `GET /state`: Returns full internal environment telemetry.
        - `GET /health` & `GET /tasks`: System monitoring and task metadata.
- **RL Environment Logic (`genomiq/env/`)**:
    - Includes `GenomIQEnv` core class with asynchronous support.
    - **Protocol Actions**:
        - **Action 0 (Microarray Scan)**: Low-cost, noisy data acquisition.
        - **Action 1 (qPCR Validation)**: High-cost, precise validation of a specific candidate.
        - **Action 2 (Refine Hypothesis)**: Computational analysis of collected data to update confidence.
        - **Action 3 (Literature Oracle)**: Reveals context-sensitive hints or known regulators.
        - **Action 5 (Submit Discovery)**: Finalizes the episode and calculates the discovery score.

## 2. Telemetry & Data Structures

### Sample Batch Result (`results/latest_run.json`)
The system persists every simulation batch in a structured JSON format used for dashboard analytics and forensic auditing.

```json
{
  "run_metadata": {
    "timestamp": "2026-04-03T13:12:20.412205",
    "domain": "gene_expression",
    "difficulty": "medium",
    "agent_type": "greedy",
    "num_episodes": 10
  },
  "metrics": {
    "success_rate": 0.7,
    "avg_score": 0.649,
    "total_successes": 7
  },
  "episodes": [
    {
      "episode": 1,
      "reward": 42.5,
      "steps": 15,
      "score": 0.696,
      "success": true,
      "true_targets": ["TP53", "PIK3CA", "ABL1"],
      "submitted_candidates": ["TP53", "PIK3CA", "MAPK3"],
      "action_history": [
        { "step": 1, "action": 3, "reward": 1.4, "confidence": 0.1 },
        { "step": 13, "action": 1, "reward": 2.9, "confidence": 0.58 }
      ]
    }
  ]
}
```

### Kernel Trace Logs (`logs/genomiq.log`)
The underlying environment produces a professional research-grade log buffer with detailed step-by-step logic.

```text
2026-04-02 11:46:04,599 - GenomIQEnv - INFO - ENV RESET | Episode #1
2026-04-02 11:46:04,606 - GenomIQEnv - INFO -   Hidden pattern: CLUSTER → ['TP53', 'PIK3CA', 'ABL1']
2026-04-02 11:46:04,607 - GenomIQEnv - INFO -   STEP 1 | read_literature (oracle) → "Literature suggests TP53 shows elevated expression..."
2026-04-02 11:46:04,607 - GenomIQEnv - INFO -   STEP 2 | run_experiment_A (microarray scan) → gene=TP53, measured=26.07, hit=True
2026-04-02 11:46:04,607 - GenomIQEnv - INFO -   STEP 13 | run_experiment_B (qPCR validation) → gene=TP53, hit=True, conf 0.43→0.58
2026-04-02 11:46:04,608 - GenomIQEnv - INFO -   STEP 15 | submit_discovery → ✅ SUCCESS! Score=0.696
```

## 3. High-Fidelity Gradio Dashboard (`genomiq/gradio_app.py`)
The dashboard is a clinical-grade research workbench designed for professional researchers to monitor AI discovery agents.

### Key Tabs:
1.  **Run Experiment**: Real-time streaming of environment traces with professional markers (`[SUCCESS]`, `[HIT]`, etc.).
2.  **Discoveries**: Visual "Discovery Cards" showing discovery credit, steps to find, and confidence levels.
3.  **Analytics**: 6 Plotly charts (Precision Tracking, Reward Curve, Confidence Trajectory, Resource Allocation, Action Distribution, Temporal Heatmap).
4.  **Episode Audit**: Forensic viewer for historical data with action-by-action notes.
5.  **Laboratory Report**: Automated Markdown generation and text export functionality.

## 4. OpenEnv & Spec Compliance
- **Metadata**: `genomiq/openenv.yaml` defines 3 tasks with clear difficulty scaling.
- **Mandatory Logging Format**: `genomiq/inference.py` implements the exact required output for the hackathon validator:
  ```text
  [START] task=single_regulator env=genomiq model=Qwen/Qwen2.5-72B-Instruct
  [STEP]  step=1 action=read_literature reward=1.40 done=false error=null
  [STEP]  step=15 action=submit_discovery reward=19.90 done=true error=null
  [END]   success=true steps=15 score=0.696 rewards=1.40,1.40,...,19.90
  ```

## 5. Current File Structure
```text
dna_scaler copy/
├── genomiq/
│   ├── env/                # Environment logic & models
│   ├── server/             # FastAPI App (Port 7860)
│   ├── utils/              # Chart & Report utilities
│   ├── results/            # Run data persistence (JSON)
│   ├── logs/               # Kernel logs (TXT)
│   ├── gradio_app.py       # Main GUI Dashboard
│   ├── inference.py        # Baseline agent script (OpenEnv)
│   ├── openenv.yaml        # Hackathon metadata
│   ├── Dockerfile          # Container config
│   ├── pyproject.toml      # Dependency management
│   └── config.yaml         # App defaults
├── context.md              # Hackathon requirements
└── process.md              # [THIS FILE] Project status
```
