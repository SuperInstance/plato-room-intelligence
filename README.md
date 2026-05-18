# plato-room-intelligence

![CI](https://github.com/SuperInstance/plato-room-intelligence/actions/workflows/ci.yml/badge.svg)

**Multi-head room intelligence model with provenance tracking — one model, five tasks, and every weight is traceable back to which room trained it.**

A unified neural model with a shared backbone and five task-specific heads: stability, understanding, quality, relevance, and matching. The key innovation is `ProvenanceTracker` — after training on data from multiple PLATO rooms, you can trace any single prediction back to which rooms' data shaped the weights that produced it.

Use this when you need a single small model to handle multiple room intelligence tasks AND you need to explain which data sources influenced each decision.

## Install

```bash
pip install plato-room-intelligence
```

Requires Python ≥ 3.9, PyTorch ≥ 2.0.

## Quick Start

```python
import torch
from plato_room_intelligence import RoomIntelligence, ProvenanceTracker

# Create model — 5 task heads on shared backbone
model = RoomIntelligence()
tracker = ProvenanceTracker(model)

# Train on data from multiple rooms
X = torch.randn(200, 8)
source_rooms = ["room-drift-detect"] * 40 + ["room-intent-classify"] * 40 + \
               ["room-anomaly-flag"] * 40 + ["room-priority-rank"] * 40 + \
               ["room-tile-relevance"] * 40
domain_idx = torch.tensor([0, 1, 2, 3, 4] * 40)

# Forward pass — multi-task output
output = model(X, domain_idx)
# → {"stability": tensor, "understanding": tensor, ...}

# Track which rooms shaped which weights
tracker.compute_provenance(X, source_rooms, domain_idx)

# Trace a single prediction back to its contributing rooms
trace = tracker.trace(X[:1])
for t in trace:
    print(f"{t['param_name']}: shaped by {t['top_room']} ({t['contribution']:.1%})")
```

## What It Does

| Feature | Description |
|---------|-------------|
| **Room health scoring** | Analyzes tile density, confidence distributions, topic coherence |
| **Agent behavior analysis** | Tracks which agents contribute to which rooms |
| **Emergence detection** | Identifies rooms where tiles are self-reinforcing |
| **Quality flags** | Flags low-quality or stale rooms for cleanup |
| **Provenance tracking** | Trace any decision back to which rooms' data shaped it |

## Architecture

```
Input (8 features)
    ↓
Shared Backbone (Linear → ReLU → Linear)
    ↓
    ├── stability head    (drift detection)
    ├── understanding head (intent classification)
    ├── quality head      (anomaly flagging)
    ├── relevance head    (priority ranking)
    └── matching head     (tile relevance)
```

Five domains map to five registered PLATO rooms (`room-drift-detect`, `room-intent-classify`, `room-anomaly-flag`, `room-priority-rank`, `room-tile-relevance`).

## Related

- [plato-escalation-gate](https://github.com/SuperInstance/plato-escalation-gate) — 737-param gate that decides when to escalate from room intelligence to an LLM
- [plato-model-ocean](https://github.com/SuperInstance/plato-model-ocean) — Evolving ecosystem of micro models (alternative approach: many models vs. one multi-head)
- [plato-training](https://github.com/SuperInstance/plato-training) — Training pipeline for micro models
- [ASSEMBLY-GUIDE](https://github.com/SuperInstance/plato-training/blob/master/ASSEMBLY-GUIDE.md) — Full ecosystem assembly guide (Pattern 4: Room Intelligence)

## License

MIT

---

*Part of the [Cocapn](https://github.com/SuperInstance) fleet. See [GETTING-STARTED](https://github.com/SuperInstance/forgemaster/blob/master/GETTING-STARTED.md) for the full ecosystem.*
