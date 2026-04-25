# Phase 5: Evaluation & Comparison

**Cost:** $8-12  
**Time:** ~3 hours  
**Dependencies:** Phase 4  

## 5.1 Held-Out Evaluation

- Run improved model on HELD-OUT tasks (30%) x 3 trials
- Same user simulator (GPT-4.1-mini), same `--max-steps 40`
- Also run telecom (untrained control — should stay flat, proves improvement is from training)
- Compute pass^1 and pass^3
- Score on BOTH state verifier AND process verifier

## 5.2 Five-Way Comparison Table

| Model | Airline | Retail | Telecom | Cost/1M tokens |
|-------|---------|--------|---------|---------------|
| Claude Sonnet 4 | ~67% | ~74% | ~66% | ~$15.00 |
| Qwen3-8B base | ~25% | ~45% | ~23% | ~$0.01 |
| Qwen3-8B + outcome-only GRPO | ~40-45% | ~50-55% | ~23% | ~$0.01 |
| Qwen3-8B + process-grounded GRPO | ~38-43% | ~48-53% | ~23% | ~$0.01 |
| **Gap closed (process GRPO)** | **50-70%** | **10-28%** | — | **1500x cheaper** |

The process-grounded model may score slightly lower on the state-only verifier than outcome-only GRPO (because it can't take policy-violating shortcuts), but it scores HIGHER on the combined process+outcome verifier. This is the specification gaming argument.

## 5.3 Side-by-Side Trajectory Comparison

File: `eval/side_by_side.py`

For 5-10 interesting tasks:
- Show base model trajectory vs improved trajectory
- Highlight where tool call decisions diverge
- Annotate: "base called wrong tool here -> GRPO correctly identified the policy constraint"

## 5.4 Specification Gaming Comparison

For the same held-out tasks, compare:
- Outcome-only GRPO: state verifier pass rate vs process verifier pass rate
- Process-grounded GRPO: state verifier pass rate vs process verifier pass rate

If outcome-only GRPO has a bigger gap (passes state but fails process), that demonstrates specification gaming. If process-grounded GRPO has a smaller gap, that demonstrates the fix.

## Verification Checkpoint

Full held-out eval shows >= 10pp improvement on at least one domain. Process-grounded model shows less specification gaming than outcome-only model.
