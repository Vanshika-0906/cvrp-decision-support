from __future__ import annotations

from pathlib import Path

from cvrp.models import CVRPInstance


class VRPParseError(ValueError):
    """Raised when a .vrp input cannot be parsed as a valid standard CVRP instance."""


def _parse_number(token: str) -> float:
    val = float(token)
    return int(val) if val.is_integer() else val


def parse_vrp_text(text: str, source_name: str = "uploaded.vrp") -> CVRPInstance:
    """Parse standard TSPLIB/CVRPLIB .vrp content from an in-memory string."""
    name: str | None = None
    vrp_type: str | None = None
    dimension: int | None = None
    edge_weight_type: str | None = None
    capacity: int | None = None

    coords: dict[int, tuple[float, float]] = {}
    demands: dict[int, int] = {}
    node_order: list[int] = []
    depots: list[int] = []

    section: str | None = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        upper = line.upper()
        if upper == "EOF":
            break
        if upper == "NODE_COORD_SECTION":
            section = "NODE_COORD"
            continue
        if upper == "DEMAND_SECTION":
            section = "DEMAND"
            continue
        if upper == "DEPOT_SECTION":
            section = "DEPOT"
            continue
        if upper.endswith("_SECTION"):
            section = upper
            continue

        if section is None:
            if ":" in line:
                key, value = line.split(":", 1)
                key = key.strip().upper()
                value = value.strip()
                if key == "NAME":
                    name = value
                elif key == "TYPE":
                    vrp_type = value.upper()
                elif key == "DIMENSION":
                    dimension = int(value)
                elif key == "EDGE_WEIGHT_TYPE":
                    edge_weight_type = value.upper()
                elif key == "CAPACITY":
                    capacity = int(float(value))
            continue

        parts = line.split()
        if section == "NODE_COORD":
            if len(parts) < 3:
                raise VRPParseError(f"Malformed NODE_COORD_SECTION line: '{line}'")
            nid = int(parts[0])
            x = _parse_number(parts[1])
            y = _parse_number(parts[2])
            if nid in coords:
                raise VRPParseError(f"Duplicate node ID {nid} in NODE_COORD_SECTION.")
            coords[nid] = (float(x), float(y))
            node_order.append(nid)
        elif section == "DEMAND":
            if len(parts) < 2:
                raise VRPParseError(f"Malformed DEMAND_SECTION line: '{line}'")
            nid = int(parts[0])
            demand = int(float(parts[1]))
            if demand < 0:
                raise VRPParseError(f"Negative demand {demand} for node {nid}.")
            demands[nid] = demand
        elif section == "DEPOT":
            val = int(parts[0])
            if val == -1:
                section = None
            else:
                depots.append(val)

    if vrp_type is not None and vrp_type != "CVRP":
        raise VRPParseError(f"Unsupported TYPE '{vrp_type}'; expected CVRP.")
    if dimension is None or dimension < 2:
        raise VRPParseError("Missing or invalid DIMENSION (must be >= 2).")
    if capacity is None or capacity <= 0:
        raise VRPParseError("Missing or invalid CAPACITY (must be > 0).")
    if edge_weight_type is None:
        raise VRPParseError("Missing EDGE_WEIGHT_TYPE.")
    if edge_weight_type != "EUC_2D":
        raise VRPParseError(
            f"Unsupported EDGE_WEIGHT_TYPE '{edge_weight_type}'; only EUC_2D is supported."
        )
    if len(coords) != dimension:
        raise VRPParseError(
            f"DIMENSION is {dimension}, but found {len(coords)} coordinates."
        )
    if len(demands) != dimension:
        raise VRPParseError(
            f"DIMENSION is {dimension}, but found {len(demands)} demand entries."
        )
    if set(coords.keys()) != set(demands.keys()):
        raise VRPParseError("Node IDs in NODE_COORD_SECTION and DEMAND_SECTION do not match.")

    if len(depots) != 1:
        raise VRPParseError(
            f"Expected exactly 1 depot in DEPOT_SECTION, found {len(depots)}."
        )
    depot_id = depots[0]
    if depot_id not in coords:
        raise VRPParseError(f"Depot ID {depot_id} not found in NODE_COORD_SECTION.")
    if demands[depot_id] != 0:
        raise VRPParseError(
            f"Depot {depot_id} has non-zero demand ({demands[depot_id]})."
        )

    for nid in node_order:
        if nid != depot_id and demands[nid] > capacity:
            raise VRPParseError(
                f"Customer {nid} demand ({demands[nid]}) exceeds vehicle capacity ({capacity})."
            )

    id_to_idx = {nid: idx for idx, nid in enumerate(node_order)}
    return CVRPInstance(
        name=name or Path(source_name).stem,
        dimension=dimension,
        capacity=capacity,
        edge_weight_type=edge_weight_type,
        depot_id=depot_id,
        node_ids=node_order,
        coords=coords,
        demands=demands,
        id_to_idx=id_to_idx,
        idx_to_id=list(node_order),
        depot_idx=id_to_idx[depot_id],
    )


def parse_vrp_file(path: str | Path) -> CVRPInstance:
    """Read and parse a .vrp file from disk."""
    p = Path(path)
    return parse_vrp_text(p.read_text(encoding="utf-8"), source_name=p.name)
