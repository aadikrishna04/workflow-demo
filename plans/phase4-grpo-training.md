# Phase 4: GRPO Training

**Cost:** $35-57  
**Time:** ~8-12 hours  
**Dependencies:** Phase 1, Phase 3 (process verifier for reward signal)  

## 4.1 Self-Play Trajectory Collection (~$15-20)

Run Qwen3-8B on TRAINING split tasks x 8 trials each:
- User simulator: GPT-4.1-mini
- Save logprobs at each generation step (needed for importance ratio in GRPO)
- **Airline:** ~35 train tasks x 8 = 280 episodes
- **Retail:** ~62 train tasks x 8 = 496 episodes
- Score each with BOTH state verifier AND process verifier
- Store in sentric format

## 4.2 Compute Advantages

```python
for task_id in training_tasks:
    trajectories = get_trajectories_for_task(task_id)
    rewards = [t.reward for t in trajectories]
    mean_r, std_r = np.mean(rewards), np.std(rewards)
    if std_r == 0:  # all succeed or all fail — no signal
        continue  # Dynamic filtering (from AReaL-SEA, 2601.22607)
    for t in trajectories:
        t.advantage = (t.reward - mean_r) / std_r
```

## 4.3 Process-Grounded GRPO Training (~$15-25)

File: `training/modal_grpo.py`

### NOVEL: Process-Grounded Reward

Standard GRPO uses binary outcome reward (state match). Process-grounded GRPO uses a **combined reward**:

```python
def process_grounded_reward(trajectory, expected_state, policy_rules):
    outcome = float(state_match(trajectory.final_state, expected_state))
    process = float(all([
        check_auth_before_access(trajectory),
        check_confirm_before_mutation(trajectory),
        check_policy_compliance(trajectory, policy_rules),
    ]))
    # Agents must get BOTH right — prevents specification gaming
    return outcome * (0.6 + 0.4 * process)  # Partial credit for outcome-only
```

Prevents the model from learning policy-violating shortcuts that game the state verifier.

**Research basis:** "RL with Noisy Rewards" (2510.00915) shows imperfect verifiers corrupt training. Our process verifier REDUCES the effective false positive rate.

### GRPO Loss

Custom loss with base HuggingFace Trainer (NOT TRL):

```python
def grpo_loss(logprobs_new, logprobs_old, advantages, epsilon=0.2):
    ratio = torch.exp(logprobs_new - logprobs_old)
    clipped = torch.clamp(ratio, 1 - epsilon, 1 + epsilon)
    loss = -torch.min(ratio * advantages, clipped * advantages).mean()
    return loss
```

### Hyperparameters (from ToolRL, 2504.13958)

```
Model: Qwen/Qwen3-8B (instruct)
LoRA: rank 32, alpha 64
  targets: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
LR: 1e-6 (10x lower than SFT — standard for RL)
Clip epsilon: 0.2
KL coefficient: 0 (ToolRL removes KL, better generalization)
Temperature: 1.0 (during collection)
Batch: 4 per device, grad accum 8 (effective 32)
Epochs: 3 per GRPO iteration
Max seq len: 4096
BF16, gradient checkpointing
Trainer: base HuggingFace Trainer with custom loss
Loss mask: only on assistant tool-call + response tokens
```

### Three-Way Comparison (the demo's punchline)

1. Qwen3-8B base -> baseline
2. Qwen3-8B + outcome-only GRPO -> improved but may specification-game
3. Qwen3-8B + process-grounded GRPO -> improved AND policy-compliant

If #2 passes state verifier more often but fails process verifier, while #3 passes both, that's the demo.

## 4.4 Pre-Training Validation (MANDATORY)

Before the expensive run:
1. Tokenize 3 examples, verify logprob shapes match
2. Compute GRPO loss on 1 batch — verify it's finite, non-zero, advantages have both signs
3. Run 1 training step on CPU — verify gradients are reasonable
4. **Only proceed when ALL checks pass**

## 4.5 GRPO Iteration 2 (if budget allows, ~$15-20)

- Deploy GRPO-trained checkpoint
- Collect new trajectories (improved model generates BETTER trajectories)
- Score, compute new advantages, train again
- Expected: success rate increases each iteration, providing more positive signal

## Cost Breakdown

| Step | Cost |
|------|------|
| Self-play collection (vLLM 4hr) | $8-12 |
| User sim API (776 trajectories) | $2-3 |
| GRPO training (A100 3hr) | $6-10 |
| Iteration 2 collection (4hr) | $8-12 |
| Iteration 2 training (3hr) | $6-10 |
| Debugging/validation | $5-10 |
| **Total** | **$35-57** |

## Verification Checkpoints

1. **After 4.4:** GRPO loss is finite, advantages have both positive and negative values, 1 training step doesn't crash
2. **After 4.3:** Quick eval on 5 held-out tasks — model still produces valid tool calls AND improvement >= 3pp on at least one metric
