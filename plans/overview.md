# Sentric Labs: tau2-bench-verified AI Reliability Demo

## What This Demo Proves

1. We can evaluate a model on a standard tool-calling benchmark
2. We find issues in the benchmark's verifier that nobody else catches (adversarial probing + process-outcome decoupling)
3. We substantially improve the model using GRPO with process-grounded rewards
4. We produce a professional report documenting everything

## Key Decisions (Research-Backed)

### Why NOT SFT

ToolRL (2504.13958) Table 1 shows SFT **catastrophically degrades** tool-calling models:

| Model | Method | BFCL | Bamboogle |
|-------|--------|------|-----------|
| Qwen2.5-7B base | — | 41.97% | 69.6% |
| Qwen2.5-7B + SFT (400 ex) | SFT | 34.08% (-7.9pp) | 28.8% (-40.8pp) |
| Qwen2.5-7B + **GRPO Cold Start** | RL | **58.38% (+16.4pp)** | **72.0% (+2.4pp)** |

Previous attempt: 4 failed SFT runs, $62 burned. Student learned teacher's verbose style, lost tool-calling competence. This plan uses **GRPO exclusively**.

### Why Qwen3-8B

AgentScaler (2509.13311) verified performance:

| Model | tau-bench Retail | tau-bench Airline |
|-------|-----------------|------------------|
| Qwen3-8B base | 45.2% | 25.0% |
| AgentScaler-8B (trained) | 50.4% | 42.0% |

Fits on 1 A100 ($2.10/hr). Fallback: Qwen3-14B if baseline < 15%.

### Why Offline GRPO

Decouples collection and training (no live rollout loop):
1. Collect N trajectories per task using current model
2. Score with verifier (binary 0/1)
3. Group by task, compute advantages: `A = (R - mean) / std`
4. Train with GRPO loss using importance ratio clipping
5. Iterate

### Expected Improvement

| Source | Method | Delta |
|--------|--------|-------|
| ToolRL (Qwen2.5-7B) | GRPO Cold Start | +16pp (BFCL) |
| AgentScaler (Qwen3-8B) | Two-phase masked SFT | +17pp (tau-bench airline) |
| AReaL-SEA (Qwen3-30B-A3B) | SFT + GRPO | +29pp (tau2-bench airline) |

Conservative: +10-15pp airline, +5-10pp retail. Optimistic (2+ iterations): +15-25pp airline.

### Novel Adversarial Contribution (Sentric's Differentiation)

**Process-Outcome Decoupling:** tau-bench checks if the database state is correct but NOT if the agent followed policy. We build agents that achieve correct state through policy-violating shortcuts, quantify the "specification gaming rate," then train with process-grounded rewards that prevent this. Nobody else does this.

## Phases

| Phase | File | Cost | Time | Dependencies |
|-------|------|------|------|-------------|
| 1 | [phase1-setup.md](phase1-setup.md) | $0 | ~2hr | None |
| 2 | [phase2-baseline.md](phase2-baseline.md) | $20-30 | ~4hr | Phase 1 |
| 3 | [phase3-verifier-audit.md](phase3-verifier-audit.md) | $5-10 | ~6-8hr | Phase 1, Phase 2 (for failure categorization) |
| 4 | [phase4-grpo-training.md](phase4-grpo-training.md) | $35-57 | ~8-12hr | Phase 1, Phase 3 (for process verifier) |
| 5 | [phase5-evaluation.md](phase5-evaluation.md) | $8-12 | ~3hr | Phase 4 |
| 6 | [phase6-report.md](phase6-report.md) | $0 | ~4-6hr | All phases |
| **Total** | | **$68-109** | | |

## Budget

$100-200 on Modal. Core phases cost ~$68-109. Leaves room for GRPO iteration 2 or Qwen3-14B fallback.

## Risk Mitigation

| Risk | Mitigation |
|------|------------|
| GRPO doesn't improve | ToolRL +16pp, AgentScaler +17pp — two independent papers, same finding |
| Qwen3-8B can't call tools | AgentScaler verified 25% airline, 45% retail. Not zero — trainable. |
| GRPO too complex | Custom loss (30 LOC) on base HF Trainer. Same pattern as previous DPO plan. |
| Budget overrun | GRPO iterations are $15-20 each, stop anytime |
| Noisy verifier reward | Audit (Phase 3) quantifies this BEFORE training. Process verifier reduces FP rate. |

## Repository Structure

```
sentric-wf/
  tau2-bench-verified/          # git clone
  inference/
    modal_serve.py              # vLLM on Modal
  eval/
    run_eval.py                 # Evaluation harness, uses sentric SDK
    side_by_side.py             # Trajectory comparison
  verifiers/
    adversarial_audit.py        # Adversarial probes
    process_violating_agent.py  # Specification gaming agents
    process_verifier.py         # Outcome + process verification
    failure_categorizer.py      # Causal failure categorization
  collection/
    collect_selfplay.py         # Self-play trajectory collection + logprobs
    compute_advantages.py       # Group-relative advantage computation
  training/
    modal_grpo.py               # Offline GRPO (base HF Trainer + custom loss)
  configs/
    airline_split.json
    retail_split.json
  data/                         # gitignored
  docs/
    report.md
    verifier_audit.md
  plans/                        # this directory
```

## SDK

`pip install sentric` from PyPI. Not copied from other projects.

## Critical Lessons from Previous Attempt

1. Never use TRL's `SFTTrainer` — double-templates. Use base HF Trainer.
2. Extract tool schemas from tau-bench, never hardcode.
3. Data split at TASK level, not trial level.
4. `max_steps >= 40` (20 cuts off 46% of successes).
5. System prompt must match between training and eval.
6. **Validate data BEFORE training** — test on 3 examples first.
7. Parallelize compute (Modal `.spawn()`).
