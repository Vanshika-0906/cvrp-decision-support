from __future__ import annotations

import json
from dataclasses import replace

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from cvrp.models import CVRPInstance
from cvrp.parser import VRPParseError, parse_vrp_text
from cvrp.solver import SolveResult, solve_cvrp


st.set_page_config(
    page_title="CVRP Decision-Support System",
    page_icon="🚚",
    layout="wide",
)


def _scale_instance_demands(instance: CVRPInstance, multiplier: float) -> CVRPInstance:
    """Return a new CVRPInstance with scaled customer demands (for scenario analysis only)."""
    if abs(multiplier - 1.0) < 1e-9:
        return instance
    new_demands = {}
    for nid, d in instance.demands.items():
        if nid == instance.depot_id:
            new_demands[nid] = 0
        else:
            new_demands[nid] = max(1, int(round(d * multiplier)))
    return replace(instance, demands=new_demands)


def _build_route_figure(instance: CVRPInstance, result: SolveResult, title: str) -> go.Figure:
    """Build an interactive Plotly scatter+line map of depot, customers, and routes."""
    fig = go.Figure()
    palette = px.colors.qualitative.Dark24 + px.colors.qualitative.Light24

    for idx, stat in enumerate(result.validation.route_stats):
        color = palette[idx % len(palette)]
        seq = stat.route_node_ids
        xs = [instance.coords[nid][0] for nid in seq]
        ys = [instance.coords[nid][1] for nid in seq]

        # Route edges
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                name=f"V{stat.vehicle_id} (d={stat.distance}, {stat.utilization_pct:.0f}%)",
                legendgroup=f"v{stat.vehicle_id}",
                line=dict(color=color, width=1.8),
                hoverinfo="skip",
            )
        )

        # Customer markers on this route
        cust_ids = seq[1:-1]
        c_xs = [instance.coords[nid][0] for nid in cust_ids]
        c_ys = [instance.coords[nid][1] for nid in cust_ids]
        hover_texts = [
            f"Node {nid}<br>Vehicle: {stat.vehicle_id}<br>"
            f"Demand: {instance.demands[nid]}<br>"
            f"Coords: ({instance.coords[nid][0]:.0f}, {instance.coords[nid][1]:.0f})"
            for nid in cust_ids
        ]
        fig.add_trace(
            go.Scatter(
                x=c_xs,
                y=c_ys,
                mode="markers",
                name=f"V{stat.vehicle_id} stops",
                legendgroup=f"v{stat.vehicle_id}",
                showlegend=False,
                marker=dict(color=color, size=6, opacity=0.9),
                text=hover_texts,
                hoverinfo="text",
            )
        )

    # Depot marker on top
    dx, dy = instance.coords[instance.depot_id]
    fig.add_trace(
        go.Scatter(
            x=[dx],
            y=[dy],
            mode="markers",
            name=f"Depot (ID {instance.depot_id})",
            marker=dict(color="black", size=14, symbol="star", line=dict(color="white", width=1.5)),
            text=[f"Depot {instance.depot_id}<br>Coords: ({dx:.0f}, {dy:.0f})"],
            hoverinfo="text",
        )
    )

    fig.update_layout(
        title=title,
        xaxis_title="X Coordinate",
        yaxis_title="Y Coordinate",
        height=620,
        margin=dict(l=20, r=20, t=45, b=20),
        legend=dict(orientation="v", yanchor="top", y=1.0, xanchor="left", x=1.02),
        hovermode="closest",
    )
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


def _render_result_details(
    instance: CVRPInstance,
    result: SolveResult,
    key_prefix: str,
    title: str,
) -> None:
    """Render KPI metrics, interactive map, vehicle-wise breakdown, and export."""
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Distance", f"{result.total_distance:,}")
    c2.metric("Vehicles Used", f"{result.num_vehicles}")
    c3.metric("Feasibility", "Feasible" if result.is_feasible else "Infeasible")
    c4.metric("Elapsed Time", f"{result.elapsed_time:.2f} s")
    c5.metric("Best Found At", f"{result.best_found_time:.2f} s")

    if not result.is_feasible:
        st.error("Validation errors detected:\n- " + "\n- ".join(result.validation.errors))

    st.plotly_chart(
        _build_route_figure(instance, result, title),
        use_container_width=True,
        key=f"{key_prefix}_plot",
    )

    rows = []
    for stat in result.validation.route_stats:
        rows.append(
            {
                "Vehicle": stat.vehicle_id,
                "Customers": stat.customer_count,
                "Distance": stat.distance,
                "Load": stat.load,
                "Capacity": stat.capacity,
                "Utilization (%)": round(stat.utilization_pct, 1),
                "Valid": stat.is_valid,
                "Visit Sequence": " -> ".join(map(str, stat.route_node_ids)),
            }
        )
    df = pd.DataFrame(rows)
    st.subheader("Vehicle-Wise Route Breakdown")
    st.dataframe(df, use_container_width=True, hide_index=True)

    export_payload = {
        "instance_name": result.instance_name,
        "is_feasible": result.is_feasible,
        "total_distance": result.total_distance,
        "num_vehicles": result.num_vehicles,
        "elapsed_time_sec": round(result.elapsed_time, 4),
        "best_found_time_sec": round(result.best_found_time, 4),
        "seed": result.seed,
        "time_limit_sec": result.time_limit,
        "routes": result.routes,
    }
    st.download_button(
        label="Download Solution JSON",
        data=json.dumps(export_payload, indent=2),
        file_name=f"{result.instance_name}_solution.json",
        mime="application/json",
        key=f"{key_prefix}_dl",
    )


def main() -> None:
    st.title("Vehicle Routing Decision-Support System (CVRP)")
    st.caption(
        "Upload a standard EUC_2D CVRP `.vrp` file to compute, validate, visualize, and compare routing plans."
    )

    uploaded = st.file_uploader("Upload `.vrp` instance file", type=["vrp"])
    if uploaded is None:
        st.info("Please upload a standard CVRP `.vrp` file to begin.")
        return

    file_bytes = uploaded.getvalue()
    file_sig = (uploaded.name, len(file_bytes), hash(file_bytes))
    if st.session_state.get("uploaded_sig") != file_sig:
        try:
            text = file_bytes.decode("utf-8", errors="replace")
            inst = parse_vrp_text(text, source_name=uploaded.name)
        except VRPParseError as exc:
            st.error(f"Could not parse `.vrp` file: {exc}")
            return
        st.session_state["uploaded_sig"] = file_sig
        st.session_state["instance"] = inst
        st.session_state["benchmark_result"] = None
        st.session_state["scenario_runs"] = []

    instance: CVRPInstance = st.session_state["instance"]

    # Instance overview bar
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Instance", instance.name)
    m2.metric("Customers", instance.dimension - 1)
    m3.metric("Depot ID", instance.depot_id)
    m4.metric("Vehicle Capacity", instance.capacity)
    m5.metric("Total Demand", instance.total_demand)

    tab_bench, tab_scen = st.tabs(
        ["Benchmark Mode (Standard CVRP)", "Scenario Explorer (What-If Analysis)"]
    )

    with tab_bench:
        st.markdown(
            "**Default Benchmark Settings:** Original capacity, unrestricted homogeneous fleet, "
            "integer `EUC_2D` distance, `seed = 42`, monotonic deadline `<= 30.0s`."
        )
        col_t, col_btn = st.columns([2, 1])
        with col_t:
            bench_time = st.slider(
                "Optimization Time Limit (seconds)",
                min_value=2.0,
                max_value=30.0,
                value=30.0,
                step=1.0,
                key="bench_time",
            )
        with col_btn:
            st.write("")
            run_bench = st.button("Run Benchmark Optimization", type="primary", use_container_width=True)

        if run_bench:
            with st.spinner(f"Optimizing {instance.name} (up to {bench_time:.0f}s)..."):
                res = solve_cvrp(
                    instance,
                    time_limit_seconds=bench_time,
                    seed=42,
                )
            st.session_state["benchmark_result"] = res

        bench_res: SolveResult | None = st.session_state.get("benchmark_result")
        if bench_res is not None:
            _render_result_details(
                instance,
                bench_res,
                key_prefix="bench",
                title=f"Benchmark Routes — {instance.name} (Distance: {bench_res.total_distance:,})",
            )

    with tab_scen:
        st.markdown(
            "Explore alternative operating conditions separately from benchmark results. "
            "Saved scenarios can be compared side-by-side below."
        )
        sc1, sc2, sc3, sc4 = st.columns(4)
        with sc1:
            scen_name = st.text_input(
                "Scenario Label",
                value=f"Scenario {len(st.session_state.get('scenario_runs', [])) + 1}",
            )
        with sc2:
            scen_cap = st.number_input(
                "Vehicle Capacity",
                min_value=1,
                value=int(instance.capacity),
                step=10,
            )
        with sc3:
            demand_mult = st.slider(
                "Demand Multiplier",
                min_value=0.5,
                max_value=1.5,
                value=1.0,
                step=0.05,
            )
        with sc4:
            use_fleet_limit = st.checkbox("Limit Fleet Size", value=False)
            max_veh = (
                st.number_input("Max Vehicles", min_value=1, value=25, step=1)
                if use_fleet_limit
                else None
            )

        sc5, sc6, sc7 = st.columns([1, 1, 1])
        with sc5:
            scen_time = st.slider(
                "Scenario Time Limit (s)",
                min_value=2.0,
                max_value=30.0,
                value=10.0,
                step=1.0,
                key="scen_time",
            )
        with sc6:
            scen_seed = st.number_input("Random Seed", min_value=0, value=42, step=1)
        with sc7:
            st.write("")
            run_scen = st.button("Run & Save Scenario", type="primary", use_container_width=True)

        if run_scen:
            scen_inst = _scale_instance_demands(instance, demand_mult)
            max_cust_demand = max(scen_inst.demands[nid] for nid in scen_inst.customer_ids)
            if max_cust_demand > int(scen_cap):
                st.error(
                    f"Infeasible setup: maximum customer demand ({max_cust_demand}) "
                    f"exceeds scenario capacity ({int(scen_cap)})."
                )
            else:
                with st.spinner(f"Running {scen_name}..."):
                    s_res = solve_cvrp(
                        scen_inst,
                        time_limit_seconds=scen_time,
                        seed=int(scen_seed),
                        capacity_override=int(scen_cap),
                        max_vehicles=int(max_veh) if max_veh is not None else None,
                    )
                st.session_state["scenario_runs"].append(
                    {
                        "label": scen_name,
                        "capacity": int(scen_cap),
                        "demand_mult": demand_mult,
                        "max_vehicles": int(max_veh) if max_veh is not None else "Unrestricted",
                        "instance": scen_inst,
                        "result": s_res,
                    }
                )

        runs = st.session_state.get("scenario_runs", [])
        if runs:
            comp_rows = []
            for idx, item in enumerate(runs):
                r: SolveResult = item["result"]
                avg_util = (
                    sum(s.utilization_pct for s in r.validation.route_stats) / r.num_vehicles
                    if r.num_vehicles > 0
                    else 0.0
                )
                comp_rows.append(
                    {
                        "#": idx + 1,
                        "Scenario": item["label"],
                        "Capacity": item["capacity"],
                        "Demand Mult": item["demand_mult"],
                        "Fleet Limit": item["max_vehicles"],
                        "Feasible": r.is_feasible,
                        "Total Distance": r.total_distance,
                        "Vehicles": r.num_vehicles,
                        "Avg Util (%)": round(avg_util, 1),
                        "Elapsed (s)": round(r.elapsed_time, 2),
                    }
                )
            st.subheader("Scenario Comparison")
            comp_df = pd.DataFrame(comp_rows)
            st.dataframe(comp_df, use_container_width=True, hide_index=True)

            selected_idx = st.selectbox(
                "Inspect Scenario Details",
                options=list(range(len(runs))),
                format_func=lambda i: f"{runs[i]['label']} (Dist: {runs[i]['result'].total_distance:,}, Vehicles: {runs[i]['result'].num_vehicles})",
            )
            sel = runs[selected_idx]
            _render_result_details(
                sel["instance"],
                sel["result"],
                key_prefix=f"scen_{selected_idx}",
                title=f"{sel['label']} — Distance: {sel['result'].total_distance:,}",
            )


if __name__ == "__main__":
    main()
