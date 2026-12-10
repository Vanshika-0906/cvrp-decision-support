from __future__ import annotations

from pathlib import Path
import pytest

from cvrp.distance import build_euc_2d_matrix, euc_2d_edge
from cvrp.parser import VRPParseError, parse_vrp_file, parse_vrp_text
from cvrp.validator import validate_solution


ROOT = Path(__file__).resolve().parent.parent


def test_parse_supplied_instances():
    expected = [
        ("Instance_1.vrp", 401, 745, 1),
        ("Instance_2.vrp", 411, 216, 1),
        ("Instance_3.vrp", 429, 536, 1),
    ]
    for filename, dim, cap, depot in expected:
        inst = parse_vrp_file(ROOT / filename)
        assert inst.dimension == dim
        assert inst.capacity == cap
        assert inst.depot_id == depot
        assert inst.edge_weight_type == "EUC_2D"
        assert len(inst.customer_ids) == dim - 1
        assert inst.demands[depot] == 0

        # Check distance matrix matches scalar euc_2d_edge on sample pairs
        mat = build_euc_2d_matrix(inst)
        assert mat.shape == (dim, dim)
        assert mat[0, 0] == 0
        u_id, v_id = inst.node_ids[0], inst.node_ids[1]
        assert mat[0, 1] == euc_2d_edge(*inst.coords[u_id], *inst.coords[v_id])


def test_euc_2d_rounding():
    # sqrt(1^2 + 1^2) = 1.4142... -> floor(1.9142) = 1
    assert euc_2d_edge(0, 0, 1, 1) == 1
    # sqrt(3^2 + 4^2) = 5.0 -> floor(5.5) = 5
    assert euc_2d_edge(0, 0, 3, 4) == 5
    # sqrt(1^2 + 2^2) = 2.236 -> floor(2.736) = 2
    assert euc_2d_edge(0, 0, 1, 2) == 2
    # sqrt(2^2 + 2^2) = 2.8284 -> floor(3.3284) = 3
    assert euc_2d_edge(0, 0, 2, 2) == 3


def test_non_standard_ids_and_validation():
    vrp_text = """
    NAME : CustomIDs
    TYPE : CVRP
    DIMENSION : 4
    EDGE_WEIGHT_TYPE : EUC_2D
    CAPACITY : 10
    NODE_COORD_SECTION
    10 0 0
    20 3 4
    30 6 8
    40 0 5
    DEMAND_SECTION
    10 0
    20 6
    30 4
    40 5
    DEPOT_SECTION
    10
    -1
    EOF
    """
    inst = parse_vrp_text(vrp_text)
    assert inst.depot_id == 10
    assert inst.customer_ids == [20, 30, 40]

    # Feasible: [10, 20, 30, 10] (load 10), [10, 40, 10] (load 5)
    # Dist route 1: d(10,20)=5, d(20,30)=5, d(30,10)=10 => 20
    # Dist route 2: d(10,40)=5, d(40,10)=5 => 10
    res = validate_solution(inst, [[10, 20, 30, 10], [10, 40, 10]], reported_total_distance=30)
    assert res.is_feasible
    assert res.total_distance == 30
    assert res.num_vehicles == 2
    assert res.errors == []

    # Infeasible: overloaded
    bad_load = validate_solution(inst, [[10, 20, 40, 10], [10, 30, 10]])
    assert not bad_load.is_feasible
    assert any("exceeds capacity" in e for e in bad_load.errors)

    # Infeasible: missing customer
    missing = validate_solution(inst, [[10, 20, 30, 10]])
    assert not missing.is_feasible
    assert any("Missing customers" in e for e in missing.errors)

    # Infeasible: duplicate customer
    dup = validate_solution(inst, [[10, 20, 30, 10], [10, 20, 40, 10]])
    assert not dup.is_feasible
    assert any("more than once" in e for e in dup.errors)

    # Infeasible: wrong depot
    bad_depot = validate_solution(inst, [[20, 30, 40, 20]])
    assert not bad_depot.is_feasible
    assert any("start and end at depot" in e for e in bad_depot.errors)

    # Infeasible: reported total distance mismatch
    bad_dist = validate_solution(inst, [[10, 20, 30, 10], [10, 40, 10]], reported_total_distance=999)
    assert not bad_dist.is_feasible
    assert any("Reported total distance" in e for e in bad_dist.errors)


def test_parse_errors():
    with pytest.raises(VRPParseError):
        parse_vrp_text("NAME: Bad\nTYPE: TSP\nDIMENSION: 2\nEDGE_WEIGHT_TYPE: EUC_2D\nCAPACITY: 10\n")
