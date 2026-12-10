from __future__ import annotations

from collections import Counter

from cvrp.distance import euc_2d_edge
from cvrp.models import CVRPInstance, RouteStats, ValidationResult


def validate_solution(
    instance: CVRPInstance,
    routes: list[list[int]],
    reported_total_distance: int | None = None,
    capacity_override: int | None = None,
    max_vehicles: int | None = None,
) -> ValidationResult:
    """Independently validate CVRP routes against raw instance coordinates and demands.

    Each nonempty route must start and end at `instance.depot_id`, visit only valid
    customer node IDs in the interior, respect vehicle capacity, and together visit
    every customer in the instance exactly once.
    """
    errors: list[str] = []
    route_stats: list[RouteStats] = []
    capacity = instance.capacity if capacity_override is None else capacity_override
    depot_id = instance.depot_id
    valid_nodes = set(instance.node_ids)
    expected_customers = set(instance.customer_ids)

    visited_customers: list[int] = []
    total_distance = 0

    nonempty_routes = [r for r in routes if len(r) > 0]
    if max_vehicles is not None and len(nonempty_routes) > max_vehicles:
        errors.append(
            f"Used {len(nonempty_routes)} vehicles, exceeding max_vehicles={max_vehicles}."
        )

    for v_idx, route in enumerate(nonempty_routes, start=1):
        route_valid = True
        if len(route) < 3:
            errors.append(
                f"Vehicle {v_idx}: route {route} has fewer than 3 nodes (must be [depot, ..., depot])."
            )
            route_valid = False

        if route[0] != depot_id or route[-1] != depot_id:
            errors.append(
                f"Vehicle {v_idx}: route must start and end at depot {depot_id}, got {route[0]} -> {route[-1]}."
            )
            route_valid = False

        unknown_nodes = [nid for nid in route if nid not in valid_nodes]
        if unknown_nodes:
            errors.append(
                f"Vehicle {v_idx}: contains unknown node IDs {unknown_nodes}."
            )
            route_valid = False

        interior = route[1:-1] if len(route) >= 2 else []
        if depot_id in interior:
            errors.append(
                f"Vehicle {v_idx}: depot {depot_id} appears in the interior of the route."
            )
            route_valid = False

        visited_customers.extend(interior)

        # Compute route load and EUC_2D integer distance independently from raw data
        route_load = 0
        for nid in interior:
            if nid in instance.demands:
                route_load += instance.demands[nid]

        if route_load > capacity:
            errors.append(
                f"Vehicle {v_idx}: load {route_load} exceeds capacity {capacity}."
            )
            route_valid = False

        route_dist = 0
        if not unknown_nodes and len(route) >= 2:
            for u, v in zip(route[:-1], route[1:]):
                x1, y1 = instance.coords[u]
                x2, y2 = instance.coords[v]
                route_dist += euc_2d_edge(x1, y1, x2, y2)

        total_distance += route_dist
        util_pct = (route_load / capacity * 100.0) if capacity > 0 else 0.0
        route_stats.append(
            RouteStats(
                vehicle_id=v_idx,
                route_node_ids=list(route),
                customer_count=len(interior),
                distance=route_dist,
                load=route_load,
                capacity=capacity,
                utilization_pct=util_pct,
                is_valid=route_valid,
            )
        )

    counts = Counter(visited_customers)
    duplicates = sorted(nid for nid, c in counts.items() if c > 1)
    if duplicates:
        errors.append(f"Customers visited more than once: {duplicates[:10]} (total {len(duplicates)}).")

    visited_set = set(visited_customers)
    missing = sorted(expected_customers - visited_set)
    if missing:
        errors.append(f"Missing customers not visited: {missing[:10]} (total {len(missing)}).")

    unexpected = sorted(visited_set - expected_customers)
    if unexpected:
        errors.append(f"Unexpected non-customer nodes visited: {unexpected[:10]}.")

    if reported_total_distance is not None and reported_total_distance != total_distance:
        errors.append(
            f"Reported total distance ({reported_total_distance}) != validated distance ({total_distance})."
        )

    return ValidationResult(
        is_feasible=len(errors) == 0,
        total_distance=total_distance,
        num_vehicles=len(nonempty_routes),
        route_stats=route_stats,
        errors=errors,
    )
