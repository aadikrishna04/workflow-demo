# Phase 1: Environment Setup

**Cost:** $0  
**Time:** ~2 hours  
**Dependencies:** None  

## 1.1 Repository and dependencies

```bash
cd /Users/aadikrishna/Desktop/sentric-wf
git init
git clone https://github.com/amazon-agi/tau2-bench-verified.git
pip install -e tau2-bench-verified/
pip install sentric  # from PyPI
pip install transformers peft accelerate bitsandbytes wandb
```

## 1.2 Extract tool schemas

Extract real tool definitions from tau-bench — never hardcode tool names.

```python
from tau2.envs import build_environment

for domain in ["airline", "retail", "telecom"]:
    env = build_environment(domain)
    tools = env.get_tools()
    # Save to data/{domain}_tool_schemas.json
```

## 1.3 Task-level train/test split

- 70% train / 30% held-out, split at **TASK** level (not trial — trial-level causes leakage)
- Save to `configs/{domain}_split.json`
- Seed: `random.Random(42)`

## 1.4 End-to-end smoke test

```bash
tau2 run --domain airline --agent-llm gpt-4.1-mini --user-llm gpt-4.1-mini --num-tasks 2 --num-trials 1
```

Verify tau-bench runs, produces results, verifier scores correctly.

## Verification Checkpoint

`tau2 run --domain airline --num-tasks 2 --num-trials 1` works end-to-end. Tool schemas extracted. Split files created.
