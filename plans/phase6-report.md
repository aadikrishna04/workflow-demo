# Phase 6: Report

**Cost:** $0  
**Time:** ~4-6 hours  
**Dependencies:** All previous phases  

File: `docs/report.md` -> PDF via `/make-pdf`

## Report Structure

### 1. Executive Summary (1 page)

- The problem: frontier models work but cost $15/1M tokens. Open models are 1500x cheaper but unreliable.
- What we did: audited evaluation, found N issues including specification gaming, trained with process-grounded RL, closed X% of the gap
- Key result: Qwen3-8B from A% to B% on airline, approaching frontier at 1/1500th the cost

### 2. Benchmark & Methodology (1 page)

- What tau-bench measures and why it matters
- Why Amazon AGI created a verified fork (summary of 70+ fixes)
- Our evaluation setup: model, user simulator, metrics

### 3. Verifier Audit Findings (2-3 pages) — CORE VALUE DEMO

- Do-nothing agent false positive rates (original vs verified)
- 4 standard probe results with examples
- Comparison: original vs verified vs Sentric process verifier
- "This is what we find before we start training"

### 4. Specification Gaming: The Hidden Danger of Outcome-Only Training (1-2 pages) — NOVEL FINDING

- Process-violating agents that pass the state verifier
- The specification gaming rate (X% of tasks gameable via policy-violating shortcuts)
- Why this matters: production agents must be process-compliant, not just outcome-correct
- How process-grounded GRPO addresses this
- Causal failure categorization: breakdown of WHERE and WHY agents fail

### 5. Baseline Performance (1 page)

- Qwen3-8B vs frontier models
- Cost/performance tradeoff visualization

### 6. Improvement Methodology (1-2 pages)

- Why SFT fails (cite ToolRL data showing catastrophic degradation)
- How GRPO works: reward-based learning, not imitation
- Process-grounded reward: outcome x process compliance
- Training details and hyperparameters

### 7. Results (2 pages)

- Five-way comparison table (base / outcome-GRPO / process-GRPO / Claude Sonnet / leaderboard)
- Pass^1 and pass^3 by domain on BOTH state verifier AND process verifier
- 3-5 side-by-side trajectory examples
- Specification gaming comparison: outcome-GRPO may game, process-GRPO doesn't
- Telecom as untrained control

### 8. Cost Analysis (0.5 page)

- Per-task cost: Claude Sonnet vs fine-tuned Qwen3-8B
- Training cost breakdown
- ROI for production deployment

### 9. Appendix

- Full task-level results table
- Training curves (W&B screenshots)
- All verifier audit probe details
- Reproducibility: git hashes, hyperparameters, commands to reproduce

## Verification Checkpoint

Report PDF reviewed. All numbers verified against raw data. Reproducibility section complete.
