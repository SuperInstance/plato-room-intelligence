# plato-room-intelligence

Multi-head room intelligence model with provenance tracking for PLATO rooms.

A unified neural model that serves multiple PLATO room tasks through a shared
backbone and five task-specific heads, with full weight provenance tracking.

## Architecture

```
                    ┌─ head_stability    (2 classes)
                    ├─ head_understanding (4 classes)
Input (8) → Shared  ├─ head_quality      (2 classes)
             32→16  ├─ head_relevance     (3 classes)
                    └─ head_matching      (2 classes)
```

The shared backbone learns a unified representation across all rooms.
Each head specializes in its domain task.

## Provenance Tracking

Every weight in the shared backbone is traceable back to which PLATO rooms'
data shaped it during training. At runtime, any decision can be traced:

```python
trace = tracker.trace(input_tensor)
# → [{'param_name': '0.weight', 'top_room': 'room-drift-detect', 'contribution': 0.35}, ...]
```

## Rooms

| Room | Domain | Task | Classes |
|------|--------|------|---------|
| room-drift-detect | stability | Drift detection | 2 |
| room-intent-classify | understanding | Intent classification | 4 |
| room-anomaly-flag | quality | Anomaly flagging | 2 |
| room-priority-rank | relevance | Priority ranking | 3 |
| room-tile-relevance | matching | Tile relevance | 2 |

## Installation

```bash
pip install plato-room-intelligence
```

## Quick Start

```python
import torch
from plato_room_intelligence import RoomIntelligence, ProvenanceTracker

# Create model and tracker
model = RoomIntelligence()
tracker = ProvenanceTracker(model)

# Train the model with your data...
# After training, compute provenance
# tracker.compute_provenance(X, source_rooms, domain_indices)

# Runtime decision with traceability
test_input = torch.FloatTensor([[0.25, 0.7, 0.85, 3.0, 5.0, 0.6, 0.8, 0.3]])
out = model(test_input, domain_idx=0)  # stability head
pred = out.argmax(1).item()
conf = torch.softmax(out, 1).max().item()

# Trace which rooms shaped this decision
trace = tracker.trace(test_input)
for t in trace:
    print(f"  {t['param_name']} ← {t['top_room']} ({t['contribution']*100:.1f}%)")

print(f"Model: {model.total_params} params ({model.total_params*4} bytes)")
print(f"Shared backbone: {model.shared_params} params")
```

## License

MIT
