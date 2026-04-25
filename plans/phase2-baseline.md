# Phase 2: Baseline Evaluation

**Cost:** $20-30  
**Time:** ~3-4 hours  
**Dependencies:** Phase 1  

## 2.1 Deploy Qwen3-8B on Modal

File: `inference/modal_serve.py`

- vLLM on A100-80GB
- `--max-model-len 16384 --tool-call-parser hermes --enable-lora --max-lora-rank 64`
- Multi-LoRA support from the start (for later adapter serving)

## 2.2 Run baseline on all domains

- **Airline:** all tasks x 3 trials
- **Retail:** all tasks x 3 trials
- **Telecom:** all tasks x 1 trial (baseline only, won't train on this)
- User simulator: `gpt-4.1-mini` (~$0.002/trajectory)
- `--max-steps 40` (lesson: 20 cut off 46% of successful trajectories)
- Parallelize with task-id sharding (5 concurrent processes)

## 2.3 Capture with sentric SDK

```python
from sentric import TrajectoryCollector, trace, score_episode

collector = TrajectoryCollector(
    task_id=task.id,
    domain="airline",
    model={"name": "Qwen3-8B", "version": "base", "provider": "local"},
)
# ... run agent, capture trajectory ...
collector.save_episode()
score_episode(path, reward=1.0 if passed else 0.0, success=passed, verifier="tau2_state")
```

## 2.4 Run Claude Sonnet 4 baseline (~$10-15)

We need the frontier comparison for the distillation narrative:
- Run Claude Sonnet 4 on the SAME held-out tasks
- This gives us: "Claude Sonnet costs $X and scores Y%. Our fine-tuned Qwen3-8B costs $X/1000 and scores Z%."

## Expected Results

| Domain | Expected pass^1 |
|--------|----------------|
| Airline | ~25-30% |
| Retail | ~41-45% |
| Telecom | ~23% |

## Cost Breakdown

- vLLM serving (2-3 hrs A100): ~$5-8
- User simulator API: ~$2-3
- Claude Sonnet baseline: ~$10-15

## Verification Checkpoint

Qwen3-8B baseline matches expected ranges (25-45% by domain). If < 15% on ALL domains, switch to Qwen3-14B.
