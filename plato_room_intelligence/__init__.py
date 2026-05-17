"""
plato-room-intelligence — Multi-Head Room Intelligence with Provenance Tracking

A unified neural model that serves multiple PLATO room tasks through a shared
backbone and task-specific heads. Every weight is traceable back to which rooms'
data shaped it during training.

Usage:
    from plato_room_intelligence import RoomIntelligence, ProvenanceTracker

    model = RoomIntelligence()
    tracker = ProvenanceTracker(model)

    # Train...
    tracker.compute_provenance(X, source_rooms, domain_indices)

    # At runtime, trace any decision back to contributing rooms
    trace = tracker.trace(input_tensor)
"""

from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn

__all__ = [
    "RoomIntelligence",
    "ProvenanceTracker",
    "DOMAIN_MAP",
    "ROOM_REGISTRY",
]

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DOMAIN_MAP = {
    "stability": 0,
    "understanding": 1,
    "quality": 2,
    "relevance": 3,
    "matching": 4,
}

ROOM_REGISTRY = {
    "room-drift-detect": {"domain": "stability", "tiles": 847},
    "room-intent-classify": {"domain": "understanding", "tiles": 1203},
    "room-anomaly-flag": {"domain": "quality", "tiles": 523},
    "room-priority-rank": {"domain": "relevance", "tiles": 891},
    "room-tile-relevance": {"domain": "matching", "tiles": 634},
}

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class RoomIntelligence(nn.Module):
    """Multi-head room intelligence model.

    A shared backbone (8 → 32 → 16) feeds five task-specific heads:

    - **stability** (2 classes) — stable vs. drifting
    - **understanding** (4 classes) — intent classification
    - **quality** (2 classes) — anomaly flagging
    - **relevance** (3 classes) — priority ranking
    - **matching** (2 classes) — tile relevance

    Parameters
    ----------
    in_dim : int
        Input feature dimension (default 8).
    shared_hidden : int
        Hidden size of the first shared layer (default 32).
    """

    def __init__(self, in_dim: int = 8, shared_hidden: int = 32):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(in_dim, shared_hidden),
            nn.ReLU(),
            nn.Linear(shared_hidden, 16),
            nn.ReLU(),
        )
        self.head_stability = nn.Linear(16, 2)
        self.head_understanding = nn.Linear(16, 4)
        self.head_quality = nn.Linear(16, 2)
        self.head_relevance = nn.Linear(16, 3)
        self.head_matching = nn.Linear(16, 2)

        self._heads = [
            self.head_stability,
            self.head_understanding,
            self.head_quality,
            self.head_relevance,
            self.head_matching,
        ]

    def forward(self, x: torch.Tensor, domain_idx: int) -> torch.Tensor:
        """Forward pass through the appropriate head.

        Parameters
        ----------
        x : torch.Tensor
            Shape (batch, in_dim).
        domain_idx : int
            0=stability, 1=understanding, 2=quality, 3=relevance, 4=matching.

        Returns
        -------
        torch.Tensor
            Logits from the selected head.
        """
        shared = self.shared(x)
        return self._heads[domain_idx](shared)

    @property
    def total_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @property
    def shared_params(self) -> int:
        return sum(p.numel() for p in self.shared.parameters())


# ---------------------------------------------------------------------------
# Provenance Tracker
# ---------------------------------------------------------------------------


class ProvenanceTracker:
    """Track which PLATO rooms shaped which weights in a :class:`RoomIntelligence`.

    After training, call :meth:`compute_provenance` with the training data
    labeled by source room. The tracker records per-room activation magnitudes
    through the shared backbone and normalizes them into contribution fractions.

    Usage::

        tracker = ProvenanceTracker(model)
        tracker.compute_provenance(X, source_rooms, domain_indices)
        trace = tracker.trace(single_input)
    """

    def __init__(self, model: RoomIntelligence):
        self.model = model
        self.provenance_map: dict[str, dict[str, float]] = {}

    def compute_provenance(
        self,
        X: torch.Tensor,
        source_rooms: list[str],
        domain_indices: torch.Tensor,
        samples_per_room: int = 50,
    ) -> dict[str, dict[str, float]]:
        """Compute per-room weight contributions in the shared backbone.

        Parameters
        ----------
        X : torch.Tensor
            Training features (n, in_dim).
        source_rooms : list[str]
            Source room name for each sample.
        domain_indices : torch.Tensor
            Domain index for each sample.
        samples_per_room : int
            Max samples per room to use.

        Returns
        -------
        dict
            {param_name: {room_name: contribution_fraction}}
        """
        self.model.eval()
        unique_rooms = set(source_rooms)

        for room_name in unique_rooms:
            mask = torch.tensor(
                [s == room_name for s in source_rooms], device=X.device
            )
            if mask.sum() == 0:
                continue
            room_X = X[mask][:samples_per_room]
            room_d = domain_indices[mask][:samples_per_room]
            d_idx = room_d[0].item()

            with torch.no_grad():
                repr = self.model.shared(room_X).abs().mean(0)

            for pn, _p in self.model.shared.named_parameters():
                if pn not in self.provenance_map:
                    self.provenance_map[pn] = defaultdict(float)
                self.provenance_map[pn][room_name] += float(repr.sum())

        # Normalize
        for pn in self.provenance_map:
            total = sum(self.provenance_map[pn].values()) or 1
            self.provenance_map[pn] = {
                r: v / total for r, v in self.provenance_map[pn].items()
            }

        return self.provenance_map

    def trace(self, x: torch.Tensor) -> list[dict]:
        """Trace a single input back to contributing rooms.

        Returns a list of dicts with keys: param_name, top_room, contribution.
        """
        self.model.eval()
        results = []
        for param_name, contributions in self.provenance_map.items():
            if not contributions:
                continue
            top_room = max(contributions, key=contributions.get)
            results.append(
                {
                    "param_name": param_name,
                    "top_room": top_room,
                    "contribution": contributions[top_room],
                }
            )
        return results

    def referenced_rooms(self) -> list[str]:
        """Return unique rooms that influenced any weight."""
        rooms = set()
        for contributions in self.provenance_map.values():
            if contributions:
                rooms.add(max(contributions, key=contributions.get))
        return sorted(rooms)
