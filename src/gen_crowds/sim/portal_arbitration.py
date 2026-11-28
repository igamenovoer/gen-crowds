"""Portal and bottleneck right-of-way arbitration interface and stub."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol, runtime_checkable

from .observation import Observation
from .types import MindDecision


@runtime_checkable
class PortalArbiter(Protocol):
    """Hook for resolving multi-agent priority and yielding at narrow portals."""

    def arbitrate(
        self,
        observations: Mapping[str, Observation],
        decisions: Mapping[str, MindDecision],
    ) -> Mapping[str, MindDecision]: ...


class PassthroughPortalArbiter:
    """Baseline stub arbiter that returns mind decisions unchanged."""

    def arbitrate(
        self,
        observations: Mapping[str, Observation],
        decisions: Mapping[str, MindDecision],
    ) -> Mapping[str, MindDecision]:
        del observations
        return dict(decisions)
