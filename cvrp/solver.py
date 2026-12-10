from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass

import numpy as np

from cvrp.distance import build_euc_2d_matrix
from cvrp.models import CVRPInstance, ValidationResult
from cvrp.validator import validate_solution


@dataclass
class SolveResult:
    """Result returned by the CVRP solver."""

    instance_name: str
    routes: list[list[int]]
    total_distance: int
    num_vehicles: int
    elapsed_time: float
    best_found_time: float
    seed: int
    time_limit: float
    is_feasible: bool
    validation: ValidationResult
    iterations: int
    improvements: int


def _route_distance(route: list[int], depot: int, dist: list[list[int]]) -> int:
    if not route:
        return 0
    d = dist[depot][route[0]] + dist[route[-1]][depot]
    for i in range(len(route) - 1):
        d += dist[route[i]][route[i + 1]]
    return d


def _clarke_wright_savings(
    n: int,
    depot: int,
    demands: list[int],
    capacity: int,
    dist: list[list[int]],
    lam: float = 1.0,
    noise_rng: random.Random | None = None,
    deadline: float | None = None,
) -> list[list[int]]:
    """Construct initial feasible CVRP routes via Clarke-Wright parallel savings."""
    customers = [i for i in range(n) if i != depot]
    if not customers:
        return []

    # Compute savings for all customer pairs using NumPy for speed
    cust_arr = np.array(customers, dtype=np.int64)
    dist_np = np.array(dist, dtype=np.int64)
    d_depot = dist_np[depot, cust_arr]
    ii, jj = np.triu_indices(len(cust_arr), k=1)
    u_nodes = cust_arr[ii]
    v_nodes = cust_arr[jj]
    savings = (d_depot[ii] + d_depot[jj]).astype(np.float64) - lam * dist_np[u_nodes, v_nodes]
    if noise_rng is not None:
        # Small multiplicative jitter for diverse restarts
        jitter = np.fromiter(
            (noise_rng.uniform(0.95, 1.05) for _ in range(len(savings))),
            dtype=np.float64,
            count=len(savings),
        )
        savings = savings * jitter

    order = np.argsort(-savings, kind="mergesort")

    # Each customer starts in its own route
    routes: dict[int, list[int]] = {c: [c] for c in customers}
    loads: dict[int, int] = {c: demands[c] for c in customers}
    route_of: dict[int, int] = {c: c for c in customers}

    for idx in order:
        if deadline is not None and (idx & 4095) == 0 and time.monotonic() >= deadline:
            break
        if savings[idx] <= 0:
            break
        u = int(u_nodes[idx])
        v = int(v_nodes[idx])
        ru = route_of[u]
        rv = route_of[v]
        if ru == rv:
            continue
        if loads[ru] + loads[rv] > capacity:
            continue

        list_u = routes[ru]
        list_v = routes[rv]

        # Only merge if u and v are endpoints of their respective routes
        u_is_head = list_u[0] == u
        u_is_tail = list_u[-1] == u
        v_is_head = list_v[0] == v
        v_is_tail = list_v[-1] == v

        if not (u_is_head or u_is_tail) or not (v_is_head or v_is_tail):
            continue

        if u_is_tail and v_is_head:
            merged = list_u + list_v
        elif u_is_head and v_is_tail:
            merged = list_v + list_u
        elif u_is_tail and v_is_tail:
            merged = list_u + list_v[::-1]
        else:  # u_is_head and v_is_head
            merged = list_u[::-1] + list_v

        routes[ru] = merged
        loads[ru] += loads[rv]
        for node in list_v:
            route_of[node] = ru
        del routes[rv]
        del loads[rv]

    return list(routes.values())


def _two_opt_route(route: list[int], depot: int, dist: list[list[int]]) -> bool:
    """Intra-route 2-opt until local optimum. Returns True if improved."""
    m = len(route)
    if m < 3:
        return False
    improved_any = False
    while True:
        improved = False
        for i in range(m - 1):
            a = depot if i == 0 else route[i - 1]
            b = route[i]
            d_ab = dist[a][b]
            for j in range(i + 1, m):
                c = route[j]
                d_node = depot if j == m - 1 else route[j + 1]
                delta = (dist[a][c] + dist[b][d_node]) - (d_ab + dist[c][d_node])
                if delta < 0:
                    route[i : j + 1] = route[i : j + 1][::-1]
                    improved = True
                    improved_any = True
                    b = route[i]
                    d_ab = dist[a][b]
        if not improved:
            break
    return improved_any


def _intra_relocate_route(route: list[int], depot: int, dist: list[list[int]]) -> bool:
    """Intra-route single-customer relocate. Returns True if improved."""
    m = len(route)
    if m < 3:
        return False
    improved_any = False
    while True:
        improved = False
        for i in range(m):
            u = route[i]
            prev_u = depot if i == 0 else route[i - 1]
            next_u = depot if i == m - 1 else route[i + 1]
            rem_gain = dist[prev_u][next_u] - (dist[prev_u][u] + dist[u][next_u])

            best_delta = 0
            best_pos = -1
            for j in range(m + 1):
                if j == i or j == i + 1:
                    continue
                prev_j = depot if j == 0 else route[j - 1]
                next_j = depot if j == m else route[j]
                ins_cost = dist[prev_j][u] + dist[u][next_j] - dist[prev_j][next_j]
                delta = rem_gain + ins_cost
                if delta < best_delta:
                    best_delta = delta
                    best_pos = j
            if best_pos != -1:
                node = route.pop(i)
                if best_pos > i:
                    best_pos -= 1
                route.insert(best_pos, node)
                improved = True
                improved_any = True
                break
        if not improved:
            break
    return improved_any


def _polish_route(route: list[int], depot: int, dist: list[list[int]]) -> None:
    while _two_opt_route(route, depot, dist) or _intra_relocate_route(route, depot, dist):
        pass


def _local_search_vnd(
    routes: list[list[int]],
    depot: int,
    demands: list[int],
    capacity: int,
    dist: list[list[int]],
    neighbors: list[list[int]],
    deadline: float,
) -> list[list[int]]:
    """Variable Neighborhood Descent with granular neighbor lists."""
    routes = [list(r) for r in routes if r]
    loads = [sum(demands[c] for c in r) for r in routes]

    for r in routes:
        _polish_route(r, depot, dist)

    # Map customer -> (route_idx, pos_idx)
    n = len(dist)
    loc_route = [-1] * n
    loc_pos = [-1] * n

    def rebuild_loc() -> None:
        for r_idx, r in enumerate(routes):
            for p_idx, c in enumerate(r):
                loc_route[c] = r_idx
                loc_pos[c] = p_idx

    rebuild_loc()
    customers = [c for r in routes for c in r]

    while time.monotonic() < deadline:
        improved = False

        # 1. Inter-route Relocate (1-0) using nearest-neighbor candidate positions
        for u in customers:
            if time.monotonic() >= deadline:
                break
            ru = loc_route[u]
            pu = loc_pos[u]
            r_u = routes[ru]
            du = demands[u]
            prev_u = depot if pu == 0 else r_u[pu - 1]
            next_u = depot if pu == len(r_u) - 1 else r_u[pu + 1]
            rem_delta = dist[prev_u][next_u] - (dist[prev_u][u] + dist[u][next_u])

            best_delta = 0
            best_rv = -1
            best_pos = -1

            # Check insertion after/before each neighbor v of u
            seen_rv_pos: set[tuple[int, int]] = set()
            for v in neighbors[u]:
                rv = loc_route[v]
                if rv == ru or rv < 0:
                    continue
                if loads[rv] + du > capacity:
                    continue
                pv = loc_pos[v]
                r_v = routes[rv]
                for ins_p in (pv, pv + 1):
                    key = (rv, ins_p)
                    if key in seen_rv_pos:
                        continue
                    seen_rv_pos.add(key)
                    prev_v = depot if ins_p == 0 else r_v[ins_p - 1]
                    next_v = depot if ins_p == len(r_v) else r_v[ins_p]
                    ins_delta = dist[prev_v][u] + dist[u][next_v] - dist[prev_v][next_v]
                    delta = rem_delta + ins_delta
                    if delta < best_delta:
                        best_delta = delta
                        best_rv = rv
                        best_pos = ins_p

            if best_rv != -1:
                r_u.pop(pu)
                loads[ru] -= du
                routes[best_rv].insert(best_pos, u)
                loads[best_rv] += du
                _polish_route(routes[best_rv], depot, dist)
                if r_u:
                    _polish_route(r_u, depot, dist)
                else:
                    routes.pop(ru)
                    loads.pop(ru)
                rebuild_loc()
                improved = True

        if time.monotonic() >= deadline:
            break

        # 2. Inter-route Swap (1-1) using nearest neighbors
        for u in customers:
            if time.monotonic() >= deadline:
                break
            ru = loc_route[u]
            pu = loc_pos[u]
            r_u = routes[ru]
            du = demands[u]
            prev_u = depot if pu == 0 else r_u[pu - 1]
            next_u = depot if pu == len(r_u) - 1 else r_u[pu + 1]
            cost_u = dist[prev_u][u] + dist[u][next_u]

            best_delta = 0
            best_v = -1

            for v in neighbors[u]:
                rv = loc_route[v]
                if rv == ru or rv < 0:
                    continue
                dv = demands[v]
                if loads[ru] - du + dv > capacity or loads[rv] - dv + du > capacity:
                    continue
                pv = loc_pos[v]
                r_v = routes[rv]
                prev_v = depot if pv == 0 else r_v[pv - 1]
                next_v = depot if pv == len(r_v) - 1 else r_v[pv + 1]
                cost_v = dist[prev_v][v] + dist[v][next_v]
                new_cost = (
                    dist[prev_u][v]
                    + dist[v][next_u]
                    + dist[prev_v][u]
                    + dist[u][next_v]
                )
                delta = new_cost - (cost_u + cost_v)
                if delta < best_delta:
                    best_delta = delta
                    best_v = v

            if best_v != -1:
                rv = loc_route[best_v]
                pv = loc_pos[best_v]
                dv = demands[best_v]
                r_v = routes[rv]
                r_u[pu], r_v[pv] = best_v, u
                loads[ru] += dv - du
                loads[rv] += du - dv
                _polish_route(r_u, depot, dist)
                _polish_route(r_v, depot, dist)
                rebuild_loc()
                improved = True

        if time.monotonic() >= deadline:
            break

        # 3. Inter-route 2-opt* (tail exchange between two routes)
        for u in customers:
            if time.monotonic() >= deadline:
                break
            ru = loc_route[u]
            pu = loc_pos[u]
            r_u = routes[ru]
            # Prefix load of r_u up to pu (inclusive)
            pref_u = sum(demands[c] for c in r_u[: pu + 1])
            suff_u = loads[ru] - pref_u
            next_u = depot if pu == len(r_u) - 1 else r_u[pu + 1]

            best_delta = 0
            best_v = -1
            best_mode = 0  # 1: straight tail swap, 2: reverse-connect

            for v in neighbors[u]:
                rv = loc_route[v]
                if rv == ru or rv < 0:
                    continue
                pv = loc_pos[v]
                r_v = routes[rv]
                pref_v = sum(demands[c] for c in r_v[: pv + 1])
                suff_v = loads[rv] - pref_v
                next_v = depot if pv == len(r_v) - 1 else r_v[pv + 1]

                # Mode 1: r_u[:pu+1] + r_v[pv+1:] and r_v[:pv+1] + r_u[pu+1:]
                if pref_u + suff_v <= capacity and pref_v + suff_u <= capacity:
                    delta1 = (dist[u][next_v] + dist[v][next_u]) - (
                        dist[u][next_u] + dist[v][next_v]
                    )
                    if delta1 < best_delta:
                        best_delta = delta1
                        best_v = v
                        best_mode = 1

                # Mode 2: r_u[:pu+1] + reversed(r_v[:pv+1]) and reversed(r_u[pu+1:]) + r_v[pv+1:]
                if pref_u + pref_v <= capacity and suff_u + suff_v <= capacity:
                    delta2 = (dist[u][v] + dist[next_u][next_v]) - (
                        dist[u][next_u] + dist[v][next_v]
                    )
                    if delta2 < best_delta:
                        best_delta = delta2
                        best_v = v
                        best_mode = 2

            if best_v != -1:
                rv = loc_route[best_v]
                pv = loc_pos[best_v]
                r_v = routes[rv]
                head_u, tail_u = r_u[: pu + 1], r_u[pu + 1 :]
                head_v, tail_v = r_v[: pv + 1], r_v[pv + 1 :]
                if best_mode == 1:
                    new_u = head_u + tail_v
                    new_v = head_v + tail_u
                else:
                    new_u = head_u + head_v[::-1]
                    new_v = tail_u[::-1] + tail_v

                routes[ru] = new_u
                routes[rv] = new_v
                loads[ru] = sum(demands[c] for c in new_u)
                loads[rv] = sum(demands[c] for c in new_v)
                for idx_remove in sorted((ru, rv), reverse=True):
                    if not routes[idx_remove]:
                        routes.pop(idx_remove)
                        loads.pop(idx_remove)
                for r_mod in routes:
                    _polish_route(r_mod, depot, dist)
                rebuild_loc()
                improved = True

        if not improved:
            break

    return [r for r in routes if r]


def _ruin_and_recreate(
    routes: list[list[int]],
    depot: int,
    demands: list[int],
    capacity: int,
    dist: list[list[int]],
    neighbors: list[list[int]],
    rng: random.Random,
    max_vehicles: int | None,
) -> list[list[int]]:
    """Radial/neighbor ruin followed by cheapest feasible insertion (with noise)."""
    routes = [list(r) for r in routes if r]
    all_custs = [c for r in routes for c in r]
    if not all_custs:
        return routes

    lo = min(len(all_custs), max(2, len(all_custs) // 25))
    hi = min(len(all_custs), max(lo, len(all_custs) // 10))
    num_remove = rng.randint(lo, hi)
    seed_c = rng.choice(all_custs)
    removed_set = {seed_c}
    for nb in neighbors[seed_c]:
        if len(removed_set) >= num_remove:
            break
        if rng.random() < 0.75:
            removed_set.add(nb)
    while len(removed_set) < num_remove:
        removed_set.add(rng.choice(all_custs))

    new_routes: list[list[int]] = []
    loads: list[int] = []
    for r in routes:
        kept = [c for c in r if c not in removed_set]
        if kept:
            new_routes.append(kept)
            loads.append(sum(demands[c] for c in kept))

    removed = list(removed_set)
    # Insert larger-demand or random-ordered customers first
    if rng.random() < 0.5:
        removed.sort(key=lambda c: demands[c], reverse=True)
    else:
        rng.shuffle(removed)

    for c in removed:
        dc = demands[c]
        best_cost = math.inf
        best_r = -1
        best_p = -1

        for r_idx, r in enumerate(new_routes):
            if loads[r_idx] + dc > capacity:
                continue
            m = len(r)
            for p in range(m + 1):
                prev_n = depot if p == 0 else r[p - 1]
                next_n = depot if p == m else r[p]
                delta = dist[prev_n][c] + dist[c][next_n] - dist[prev_n][next_n]
                if delta < best_cost:
                    best_cost = delta
                    best_r = r_idx
                    best_p = p

        if best_r != -1:
            new_routes[best_r].insert(best_p, c)
            loads[best_r] += dc
        elif max_vehicles is None or len(new_routes) < max_vehicles:
            new_routes.append([c])
            loads.append(dc)
        else:
            # Forced insertion into least-overloaded route (will be flagged if infeasible)
            min_r = min(range(len(new_routes)), key=lambda i: loads[i])
            new_routes[min_r].append(c)
            loads[min_r] += dc

    return new_routes


def solve_cvrp(
    instance: CVRPInstance,
    time_limit_seconds: float = 30.0,
    seed: int = 42,
    capacity_override: int | None = None,
    max_vehicles: int | None = None,
) -> SolveResult:
    """Solve a CVRP instance from scratch within the monotonic wall-clock deadline.

    Uses Clarke-Wright parallel savings, granular VND local search (intra 2-opt,
    intra relocate, inter relocate, inter swap, inter 2-opt*), and Iterated Local
    Search / Ruin-and-Recreate restarts.
    """
    start_time = time.monotonic()
    effective_limit = max(0.1, float(time_limit_seconds))
    deadline = start_time + effective_limit
    search_deadline = start_time + effective_limit * 0.96

    capacity = instance.capacity if capacity_override is None else capacity_override
    rng = random.Random(seed)

    # Distance matrix construction is inside the timed budget
    dist_np = build_euc_2d_matrix(instance)
    dist = dist_np.tolist()
    n = instance.dimension
    depot = instance.depot_idx
    demands = [instance.demands[nid] for nid in instance.idx_to_id]

    # Nearest-neighbor candidate list per node (excluding depot and self)
    k_nn = min(30, max(1, n - 2))
    sorted_nn = np.argsort(dist_np, axis=1)
    neighbors: list[list[int]] = []
    for i in range(n):
        row = [int(j) for j in sorted_nn[i] if j != i and j != depot][:k_nn]
        neighbors.append(row)

    def eval_cost(rts: list[list[int]]) -> int:
        return sum(_route_distance(r, depot, dist) for r in rts)

    def is_cap_and_fleet_ok(rts: list[list[int]]) -> bool:
        if max_vehicles is not None and len(rts) > max_vehicles:
            return False
        return all(sum(demands[c] for c in r) <= capacity for r in rts)

    # Initial deterministic Clarke-Wright + VND
    best_routes: list[list[int]] = _clarke_wright_savings(
        n, depot, demands, capacity, dist, lam=1.0, noise_rng=None, deadline=search_deadline
    )
    if time.monotonic() < search_deadline:
        best_routes = _local_search_vnd(
            best_routes, depot, demands, capacity, dist, neighbors, search_deadline
        )

    best_cost = eval_cost(best_routes)
    best_feasible = is_cap_and_fleet_ok(best_routes)
    best_found_time = time.monotonic() - start_time

    current_routes = [list(r) for r in best_routes]
    current_cost = best_cost
    iterations = 0
    improvements = 0
    no_improve_streak = 0

    # Iterated Local Search + multi-lambda CW restarts until deadline
    while time.monotonic() < search_deadline:
        iterations += 1
        if iterations % 12 == 0:
            lam = rng.uniform(0.75, 1.35)
            cand = _clarke_wright_savings(
                n, depot, demands, capacity, dist, lam=lam, noise_rng=rng, deadline=search_deadline
            )
        else:
            base = best_routes if no_improve_streak >= 4 else current_routes
            cand = _ruin_and_recreate(
                base, depot, demands, capacity, dist, neighbors, rng, max_vehicles
            )
            if no_improve_streak >= 4:
                no_improve_streak = 0

        if time.monotonic() < search_deadline:
            cand = _local_search_vnd(
                cand, depot, demands, capacity, dist, neighbors, search_deadline
            )

        cand_cost = eval_cost(cand)
        cand_feasible = is_cap_and_fleet_ok(cand)

        # Prefer feasible over infeasible; among feasible, minimize distance
        is_better = (cand_feasible and not best_feasible) or (
            cand_feasible == best_feasible and cand_cost < best_cost
        )
        if is_better:
            best_routes = [list(r) for r in cand]
            best_cost = cand_cost
            best_feasible = cand_feasible
            best_found_time = time.monotonic() - start_time
            improvements += 1
            current_routes = [list(r) for r in cand]
            current_cost = cand_cost
            no_improve_streak = 0
        else:
            no_improve_streak += 1
            # Record-to-record acceptance within 1.5% of best
            if cand_feasible and cand_cost <= best_cost * 1.015:
                current_routes = [list(r) for r in cand]
                current_cost = cand_cost

    # Convert 0-based customer indices back to original node IDs with depot at both ends
    depot_id = instance.depot_id
    idx_to_id = instance.idx_to_id
    final_routes = [[depot_id] + [idx_to_id[c] for c in r] + [depot_id] for r in best_routes if r]

    elapsed_time = time.monotonic() - start_time
    validation = validate_solution(
        instance,
        final_routes,
        reported_total_distance=best_cost,
        capacity_override=capacity_override,
        max_vehicles=max_vehicles,
    )

    return SolveResult(
        instance_name=instance.name,
        routes=final_routes,
        total_distance=validation.total_distance,
        num_vehicles=validation.num_vehicles,
        elapsed_time=elapsed_time,
        best_found_time=best_found_time,
        seed=seed,
        time_limit=effective_limit,
        is_feasible=validation.is_feasible,
        validation=validation,
        iterations=iterations,
        improvements=improvements,
    )
