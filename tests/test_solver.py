from __future__ import annotations

from cvrp.parser import parse_vrp_text
from cvrp.solver import solve_cvrp


SAMPLE_VRP = """
NAME : MiniCVRP
TYPE : CVRP
DIMENSION : 7
EDGE_WEIGHT_TYPE : EUC_2D
CAPACITY : 10
NODE_COORD_SECTION
1 0 0
2 3 4
3 6 8
4 10 0
5 10 5
6 -3 4
7 -6 0
DEMAND_SECTION
1 0
2 4
3 6
4 5
5 5
6 3
7 7
DEPOT_SECTION
1
-1
EOF
"""


def test_solver_reproducibility_and_feasibility():
    inst = parse_vrp_text(SAMPLE_VRP)
    res1 = solve_cvrp(inst, time_limit_seconds=0.5, seed=42)
    res2 = solve_cvrp(inst, time_limit_seconds=0.5, seed=42)

    assert res1.is_feasible
    assert res1.validation.is_feasible
    assert res1.total_distance == res2.total_distance
    assert res1.routes == res2.routes
    assert 0.0 <= res1.best_found_time <= res1.elapsed_time
    assert res1.elapsed_time <= 1.0
