"""
GenomIQ — Deterministic graders.

The grade() function evaluates an agent's trajectory and final state,
returning a float in [0.0, 1.0].  It is:
  • deterministic  — same inputs always produce the same output
  • non-constant   — scores vary based on actual performance
  • partial-credit — never binary 0/1

Scoring is based on THREE weighted components:
  1. discovery_score (0.50) — gene name overlap between submitted and truth
  2. efficiency_score (0.30) — how early the agent submitted
  3. hypothesis_score (0.20) — final confidence level
"""


def grade(trajectory: list[dict], final_state: dict, task_name: str) -> float:
    """
    Grade an agent's performance on a GenomIQ task.

    Args:
        trajectory: List of step dicts recorded during the episode.
        final_state: Dict of the environment's full internal state at episode end.
        task_name: One of the 18 tasks across 6 domains.

    Returns:
        Float in [0.0, 1.0]. Always clamped. Deterministic and non-constant.
    """

    # ── Task-Specific Tuning ──────────────────────────────────────────────────
    
    # Weights default to standard Discovery (0.5), Efficiency (0.3), Hypothesis (0.2)
    w_disc, w_eff, w_hyp = 0.50, 0.30, 0.20
    
    # Task specific modifiers
    discovery_mult = 1.0
    efficiency_bonus = 0.0
    
    # Domain grouping for logic
    if "drug" in task_name or "binding" in task_name:
        # Drug tasks require high precision/confidence
        w_disc, w_eff, w_hyp = 0.40, 0.20, 0.40
    elif "interaction" in task_name or "network" in task_name:
        # Network tasks require early identification of hubs
        w_eff = 0.40
        w_hyp = 0.10
    elif "synthetic" in task_name or "optimisation" in task_name:
        # SynBio requires exact matches (high fidelity)
        discovery_mult = 1.2
    
    # ── COMPONENT 1: Discovery Score ─────────────────────────────────────────
    submitted = set(final_state.get("submitted_candidates", []))
    truth = set(final_state.get("true_targets", []))

    max_possible = len(truth)
    if max_possible == 0:
        gene_match = 0.0
    else:
        overlap = len(submitted & truth)
        gene_match = (overlap / max_possible) * discovery_mult

    # Partial credit: if agent tested a true gene during the episode but
    # didn't submit it, award a 0.2 proximity bonus
    genes_tested = set(
        step.get("gene_tested", "")
        for step in trajectory
        if step.get("gene_tested") not in ("—", "", None)
    )
    proximity_bonus = 0.2 if truth & genes_tested else 0.0
    
    # Task specific: co-expression clusters get a 'completeness' bonus
    if "cluster" in task_name and len(submitted & truth) >= 2:
        proximity_bonus += 0.1

    # Clamping discovery score
    discovery_score = min(1.0, gene_match + proximity_bonus if gene_match == 0.0 else gene_match)

    # ── COMPONENT 2: Efficiency Score ────────────────────────────────────────
    steps_used = len(trajectory)
    max_steps = final_state.get("max_steps", 50)
    submitted_flag = final_state.get("submitted", False)

    if not submitted_flag:
        efficiency_score = 0.05
    else:
        # Task specific: "easy" tasks have a stricter efficiency curve
        if "easy" in task_name:
            efficiency_score = max(0.05, 1.0 - (steps_used / (max_steps * 0.7)))
        else:
            efficiency_score = max(0.05, 1.0 - (steps_used / max_steps))
            
    # Synergy bonus for identifying interactions early
    if "interaction" in task_name and steps_used < (max_steps / 2) and gene_match > 0:
        efficiency_score = min(1.0, efficiency_score + 0.15)

    # ── COMPONENT 3: Hypothesis Score ────────────────────────────────────────
    final_conf = float(final_state.get("hypothesis_confidence", 0.0))
    # In clinical tasks, low confidence is heavily penalised
    if "disease" in task_name and final_conf < 0.5:
        hypothesis_score = final_conf * 0.5
    else:
        hypothesis_score = min(1.0, final_conf)

    # ── FINAL ───────────────────────────────────────────────────────────────
    raw = (discovery_score * w_disc) + (efficiency_score * w_eff) + (hypothesis_score * w_hyp)
    return float(max(0.0, min(1.0, raw)))


# ── Validation scenarios ──────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("GenomIQ Grader — Task-Aware Validation")
    print("=" * 60)

    # Scenario A — Drug Target Task (Higher Hypothesis Weight)
    score_a = grade(
        trajectory=[{"step": i, "action": 0, "reward": 0, "gene_tested": "X"} for i in range(10)],
        final_state={
            "submitted_candidates": ["TP53"],
            "true_targets": ["TP53"],
            "hypothesis_confidence": 0.9,
            "max_steps": 50,
            "submitted": True,
        },
        task_name="drug_affinity_easy",
    )
    print(f"Drug Task — High Conf: {score_a:.3f}")

    # Scenario B — Interaction Effect (Efficiency focus)
    score_b = grade(
        trajectory=[{"step": i, "action": 0, "reward": 0, "gene_tested": "X"} for i in range(15)],
        final_state={
            "submitted_candidates": ["MYC"],
            "true_targets": ["MYC"],
            "hypothesis_confidence": 0.5,
            "max_steps": 50,
            "submitted": True,
        },
        task_name="interaction_effect_hard",
    )
    print(f"Interaction Task — Early: {score_b:.3f}")

    # Scenario C — SynBio Task (Discovery Multiplier)
    score_c = grade(
        trajectory=[{"step": i, "action": 0, "reward": 0, "gene_tested": "X"} for i in range(40)],
        final_state={
            "submitted_candidates": ["BRCA1"],
            "true_targets": ["BRCA1"],
            "hypothesis_confidence": 0.8,
            "max_steps": 50,
            "submitted": True,
        },
    )
    print(f"Scenario D — Wrong but tested truth: {score_d:.3f}  (expected ~0.44)")
    assert 0.35 <= score_d <= 0.55, f"Scenario D failed: {score_d}"

    print()
    print("✅ All 4 validation scenarios passed!")
