from __future__ import annotations

import math

import torch

from scripts.run_e3_smoke import HookCollector, routing_metrics


def test_uniform_metrics_are_balanced() -> None:
    metrics = routing_metrics([1.0, 1.0, 1.0])
    assert metrics["expert_load_sum"] == 1.0
    assert math.isclose(metrics["routing_entropy_normalized"], 1.0)
    assert math.isclose(metrics["load_gini"], 0.0, abs_tol=1e-12)
    assert math.isclose(metrics["dominant_expert_share"], 1.0 / 3.0)


def test_one_hot_metrics_are_concentrated() -> None:
    metrics = routing_metrics([1.0, 0.0, 0.0])
    assert math.isclose(metrics["routing_entropy_normalized"], 0.0)
    assert math.isclose(metrics["load_gini"], 2.0 / 3.0)
    assert math.isclose(metrics["dominant_expert_share"], 1.0)


class C2fMoT(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.last_routing_snapshot = {}

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        self.last_routing_snapshot = {
            "num_experts": 3,
            "top_k": 2,
            "expert_usage": torch.tensor([0.2, 0.3, 0.5]),
            "aux_loss": 0.0,
        }
        return value + 1.0


def test_hook_is_non_invasive_and_removed() -> None:
    model = C2fMoT()
    collector = HookCollector("mot", "test/v0", "unit")
    registered = collector.register(model, "C2fMoT")
    original = torch.tensor([2.0])
    output = model(original)
    collector.remove()
    assert registered == [""]
    assert torch.equal(output, torch.tensor([3.0]))
    assert len(collector.records) == 1
    assert collector.handles == []
    assert len(model._forward_hooks) == 0

