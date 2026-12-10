# Vehicle Routing Decision-Support System (CVRP)

An interactive Streamlit decision-support application and reproducible CLI solver for the classical Capacitated Vehicle Routing Problem (`EUC_2D`).

## Features
- **In-memory `.vrp` upload & parsing:** Supports standard TSPLIB/CVRPLIB `CVRP` (`EUC_2D`) instances regardless of filename, isolated by session.
- **Custom Metaheuristic Solver (`cvrp/solver.py`):** Implemented from scratch using Clarke-Wright Parallel Savings, Granular Variable Neighborhood Descent (intra-route 2-opt & relocate; inter-route relocate, swap, and 2-opt\*), and Iterated Local Search with Ruin-and-Recreate restarts under a strict monotonic wall-clock deadline (`<= 30s`).
- **Independent Feasibility Validator (`cvrp/validator.py`):** Independently verifies node IDs, depot start/end, exact customer coverage, route capacities, and integer `EUC_2D` edge distances (`floor(sqrt(dx^2 + dy^2) + 0.5)`).
- **Interactive Visualization & Analytics (`app.py`):** Depot/customer/route map, KPIs, vehicle-wise visit sequences, loads, capacity utilization, JSON export, and a separate Scenario Explorer for what-if operational analysis.

## Local Setup & Usage

```powershell
# Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Run unit tests
pytest -v

# Run reproducible CLI solver (default benchmark: 30s limit, seed 42)
python solve_cli.py path/to/instance.vrp

# Launch Streamlit application
streamlit run app.py
```
