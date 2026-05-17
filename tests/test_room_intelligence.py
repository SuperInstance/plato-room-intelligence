"""Tests for plato-room-intelligence."""
import pytest
import torch

from plato_room_intelligence import (
    RoomIntelligence,
    ProvenanceTracker,
    DOMAIN_MAP,
    ROOM_REGISTRY,
)


class TestRoomIntelligence:
    def test_forward_stability(self):
        model = RoomIntelligence()
        x = torch.randn(4, 8)
        out = model(x, 0)  # stability head
        assert out.shape == (4, 2)

    def test_forward_understanding(self):
        model = RoomIntelligence()
        x = torch.randn(4, 8)
        out = model(x, 1)  # understanding head
        assert out.shape == (4, 4)

    def test_forward_quality(self):
        model = RoomIntelligence()
        x = torch.randn(4, 8)
        out = model(x, 2)
        assert out.shape == (4, 2)

    def test_forward_relevance(self):
        model = RoomIntelligence()
        x = torch.randn(4, 8)
        out = model(x, 3)
        assert out.shape == (4, 3)

    def test_forward_matching(self):
        model = RoomIntelligence()
        x = torch.randn(4, 8)
        out = model(x, 4)
        assert out.shape == (4, 2)

    def test_param_counts(self):
        model = RoomIntelligence()
        assert model.total_params > 0
        assert model.shared_params > 0
        assert model.shared_params < model.total_params

    def test_custom_dims(self):
        model = RoomIntelligence(in_dim=16, shared_hidden=64)
        x = torch.randn(2, 16)
        out = model(x, 0)
        assert out.shape == (2, 2)


class TestProvenanceTracker:
    def _make_data(self):
        model = RoomIntelligence()
        X = torch.randn(100, 8)
        rooms = (
            ["room-drift-detect"] * 20
            + ["room-intent-classify"] * 20
            + ["room-anomaly-flag"] * 20
            + ["room-priority-rank"] * 20
            + ["room-tile-relevance"] * 20
        )
        domains = torch.LongTensor([0]*20 + [1]*20 + [2]*20 + [3]*20 + [4]*20)
        return model, X, rooms, domains

    def test_compute_provenance(self):
        model, X, rooms, domains = self._make_data()
        tracker = ProvenanceTracker(model)
        prov = tracker.compute_provenance(X, rooms, domains)
        assert len(prov) > 0
        for pn, contributions in prov.items():
            total = sum(contributions.values())
            assert abs(total - 1.0) < 0.01  # normalized

    def test_trace(self):
        model, X, rooms, domains = self._make_data()
        tracker = ProvenanceTracker(model)
        tracker.compute_provenance(X, rooms, domains)

        trace = tracker.trace(torch.randn(1, 8))
        assert len(trace) > 0
        for entry in trace:
            assert "param_name" in entry
            assert "top_room" in entry
            assert "contribution" in entry
            assert 0 <= entry["contribution"] <= 1

    def test_referenced_rooms(self):
        model, X, rooms, domains = self._make_data()
        tracker = ProvenanceTracker(model)
        tracker.compute_provenance(X, rooms, domains)

        ref = tracker.referenced_rooms()
        assert len(ref) > 0
        assert all(isinstance(r, str) for r in ref)


class TestConstants:
    def test_domain_map(self):
        assert len(DOMAIN_MAP) == 5
        assert set(DOMAIN_MAP.values()) == {0, 1, 2, 3, 4}

    def test_room_registry(self):
        assert len(ROOM_REGISTRY) == 5
        for room, info in ROOM_REGISTRY.items():
            assert "domain" in info
            assert info["domain"] in DOMAIN_MAP
            assert "tiles" in info
