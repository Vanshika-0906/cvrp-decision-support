from __future__ import annotations

import argparse
import json
from pathlib import Path

from cvrp.parser import parse_vrp_file
from cvrp.solver import solve_cvrp


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproducible CLI for the custom CVRP solver (benchmark defaults: 30s, seed 42)."
    )
    parser.add_argument("vrp_path", type=Path, help="Path to a standard .vrp file")
    parser.add_argument(
        "--time-limit",
        type=float,
        default=30.0,
        help="Wall-clock optimization time limit in seconds (default: 30.0)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--capacity",
        type=int,
        default=None,
        help="Optional capacity override for scenario testing (default: instance capacity)",
    )
    parser.add_argument(
        "--max-vehicles",
        type=int,
        default=None,
        help="Optional max fleet size for scenario testing (default: unrestricted)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output full result including complete routes as JSON",
    )
    args = parser.parse_args()

    instance = parse_vrp_file(args.vrp_path)
    result = solve_cvrp(
        instance,
        time_limit_seconds=args.time_limit,
        seed=args.seed,
        capacity_override=args.capacity,
        max_vehicles=args.max_vehicles,
    )

    if args.json:
        payload = {
            "instance_name": result.instance_name,
            "is_feasible": result.is_feasible,
            "total_distance": result.total_distance,
            "num_vehicles": result.num_vehicles,
            "elapsed_time_sec": round(result.elapsed_time, 4),
            "best_found_time_sec": round(result.best_found_time, 4),
            "seed": result.seed,
            "time_limit_sec": result.time_limit,
            "iterations": result.iterations,
            "improvements": result.improvements,
            "validation_errors": result.validation.errors,
            "routes": result.routes,
        }
        print(json.dumps(payload, indent=2))
        return

    print(f"Instance        : {result.instance_name} (n={instance.dimension}, cap={instance.capacity})")
    print(f"Feasible        : {result.is_feasible}")
    print(f"Total Distance  : {result.total_distance}")
    print(f"Vehicles Used   : {result.num_vehicles}")
    print(f"Elapsed Time    : {result.elapsed_time:.3f}s (limit: {result.time_limit:.1f}s)")
    print(f"Best Found Time : {result.best_found_time:.3f}s")
    print(f"Seed            : {result.seed}")
    print(f"ILS Iterations  : {result.iterations} (improvements: {result.improvements})")
    if result.validation.errors:
        print(f"Validation Errors: {result.validation.errors}")
    print("Routes:")
    for stat in result.validation.route_stats:
        seq = " -> ".join(map(str, stat.route_node_ids))
        print(
            f"  Vehicle {stat.vehicle_id:2d} | load {stat.load:4d}/{stat.capacity} "
            f"({stat.utilization_pct:5.1f}%) | dist {stat.distance:5d} | {seq}"
        )


if __name__ == "__main__":
    main()
