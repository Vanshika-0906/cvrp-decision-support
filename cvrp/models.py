from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class CVRPInstance:
    """Parsed standard CVRP instance."""

    name: str
    dimension: int
    capacity: int
    edge_weight_type: str
    depot_id: int
    node_ids: list[int]
    coords: dict[int, tuple[float, float]]
    demands: dict[int, int]
    id_to_idx: dict[int, int]
    idx_to_id: list[int]
    depot_idx: int

    @property
    def customer_ids(self) -> list[int]:
        """Return all non-depot node IDs in input order."""
        return [nid for nid in self.node_ids if nid != self.depot_id]

    @property
    def customer_indices(self) -> list[int]:
        """Return all non-depot 0-based indices."""
        return [i for i in range(self.dimension) if i != self.depot_idx]

    @property
    def total_demand(self) -> int:
        """Return sum of all customer demands."""
        return sum(self.demands[nid] for nid in self.customer_ids)


@dataclass(frozen=True)
class RouteStats:
    """Per-vehicle route metrics computed independently by the validator."""

    vehicle_id: int
    route_node_ids: list[int]
    customer_count: int
    distance: int
    load: int
    capacity: int
    utilization_pct: float
    is_valid: bool


@dataclass(frozen=True)
class ValidationResult:
    """Independent feasibility and objective validation result."""

    is_feasible: bool
    total_distance: int
    num_vehicles: int
    route_stats: list[RouteStats] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
