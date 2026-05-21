"""Extended tests for plato_room_intelligence — ProvenanceTracker, edge cases."""

import pytest
import torch
from plato_room_intelligence import (
    RoomIntelligence, ProvenanceTracker, DOMAIN_MAP, ROOM_REGISTRY,
)


class TestRoomIntelligenceExtended:
    def test_forward_stability(self):
        model = RoomIntelligence()
        x = torch.randn(4, 8)
        out = model(x, domain_idx=0)
        assert out.shape == (4, 2)

    def test_forward_understanding(self):
        model = RoomIntelligence()
        x = torch.randn(4, 8)
        out = model(x, domain_idx=1)
        assert out.shape == (4, 4)

    def test_forward_quality(self):
        model = RoomIntelligence()
        out = model(torch.randn(4, 8), domain_idx=2)
        assert out.shape == (4, 2)

    def test_forward_relevance(self):
        model = RoomIntelligence()
        out = model(torch.randn(4, 8), domain_idx=3)
        assert out.shape == (4, 3)

    def test_forward_matching(self):
        model = RoomIntelligence()
        out = model(torch.randn(4, 8), domain_idx=4)
        assert out.shape == (4, 2)

    def test_total_params(self):
        model = RoomIntelligence()
        assert model.total_params > 0

    def test_shared_params(self):
        model = RoomIntelligence()
        sp = model.shared_params
        assert 0 < sp < model.total_params


class TestDomainMap:
    def test_all_domains(self):
        expected = {"stability", "understanding", "quality", "relevance", "matching"}
        assert set(DOMAIN_MAP.keys()) == expected

    def test_indices(self):
        for k, v in DOMAIN_MAP.items():
            assert 0 <= v < 5


class TestRoomRegistry:
    def test_all_rooms(self):
        for room_name, info in ROOM_REGISTRY.items():
            assert "domain" in info
            assert info["domain"] in DOMAIN_MAP

    def test_tiles_positive(self):
        for info in ROOM_REGISTRY.values():
            assert info["tiles"] > 0


class TestProvenanceTracker:
    def test_creation(self):
        model = RoomIntelligence()
        tracker = ProvenanceTracker(model)
        assert tracker is not None

    def test_trace(self):
        model = RoomIntelligence()
        tracker = ProvenanceTracker(model)
        x = torch.randn(4, 8)
        trace = tracker.trace(x)
        assert isinstance(trace, list)

    def test_referenced_rooms(self):
        model = RoomIntelligence()
        tracker = ProvenanceTracker(model)
        rooms = tracker.referenced_rooms()
        assert isinstance(rooms, list)
