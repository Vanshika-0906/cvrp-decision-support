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
    page_title="OptiRoute — Vehicle Routing Studio",
    page_icon="🧭",
    layout="wide",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 55%, #0ea5e9 100%);
        padding: 1.5rem 2rem;
        border-radius: 14px;
        color: #ffffff;
        margin-bottom: 1.25rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14);
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        font-size: 0.98rem;
        color: #e0f2fe;
        margin-top: 0.35rem;
        margin-bottom: 0;
    }
    div[data-testid="stMetric"] {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 0.75rem 1rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }
    .status-badge-ok {
        display: inline-block;
        background-color: #dcfce7;
        color: #166534;
        border: 1px solid #86efac;
        padding: 0.2rem 0.7rem;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .status-badge-bad {
        display: inline-block;
        background-color: #fee2e2;
        color: #991b1b;
        border: 1px solid #fca5a5;
        padding: 0.2rem 0.7rem;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.85rem;
    }
</style>
"""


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
    palette = px.colors.qualitative.Dark24 + px.colors.qualitative.Set2
    max_demand = max((instance.demands[nid] for nid in instance.customer_ids), default=1) or 1

    for idx, stat in enumerate(result.validation.route_stats):
        color = palette[idx % len(palette)]
        seq = stat.route_node_ids
        xs = [instance.coords[nid][0] for nid in seq]
        ys = [instance.coords[nid][1] for nid in seq]

        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                name=f"V{stat.vehicle_id} · d={stat.distance:,} · {stat.utilization_pct:.0f}%",
                legendgroup=f"v{stat.vehicle_id}",
                line=dict(color=color, width=2.0),
                opacity=0.85,
                hoverinfo="skip",
            )
        )

        cust_ids = seq[1:-1]
        c_xs = [instance.coords[nid][0] for nid in cust_ids]
        c_ys = [instance.coords[nid][1] for nid in cust_ids]
        sizes = [5 + 6 * (instance.demands[nid] / max_demand) for nid in cust_ids]
        hover_texts = [
            f"<b>Customer {nid}</b><br>"
            f"Vehicle: {stat.vehicle_id}<br>"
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
                marker=dict(
                    color=color,
                    size=sizes,
                    opacity=0.92,
                    line=dict(color="white", width=0.6),
                ),
                text=hover_texts,
                hoverinfo="text",
            )
        )

    dx, dy = instance.coords[instance.depot_id]
    fig.add_trace(
        go.Scatter(
            x=[dx],
            y=[dy],
            mode="markers",
            name=f"Depot (ID {instance.depot_id})",
            marker=dict(
                color="#0f172a",
                size=16,
                symbol="star",
                line=dict(color="#facc15", width=1.8),
            ),
            text=[f"<b>Depot {instance.depot_id}</b><br>Coords: ({dx:.0f}, {dy:.0f})"],
            hoverinfo="text",
        )
    )

    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        template="plotly_white",
        xaxis_title="X Coordinate",
        yaxis_title="Y Coordinate",
        height=600,
        margin=dict(l=20, r=20, t=50, b=20),
        legend=dict(
            orientation="v",
            yanchor="top",
            y=1.0,
            xanchor="left",
            x=1.01,
            font=dict(size=11),
        ),
        hovermode="closest",
    )
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


def _build_utilization_figure(df: pd.DataFrame) -> go.Figure:
    """Build a bar chart of capacity utilization across vehicles."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=df["Vehicle"].astype(str),
            y=df["Utilization (%)"],
            name="Capacity Utilization (%)",
            marker_color="#0ea5e9",
            text=df["Utilization (%)"].map(lambda v: f"{v:.0f}%"),
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Capacity Utilization by Vehicle",
        template="plotly_white",
        xaxis_title="Vehicle ID",
        yaxis_title="Utilization (%)",
        yaxis_range=[0, 115],
        height=340,
        margin=dict(l=20, r=20, t=45, b=20),
    )
    return fig


def _render_result_details(
    instance: CVRPInstance,
    result: SolveResult,
    key_prefix: str,
    title: str,
) -> None:
    """Render KPI metrics, interactive map, utilization chart, table, and export."""
    badge_html = (
        '<span class="status-badge-ok">✓ FEASIBLE SOLUTION</span>'
        if result.is_feasible
        else '<span class="status-badge-bad">✕ INFEASIBLE SOLUTION</span>'
    )
    st.markdown(badge_html, unsafe_allow_html=True)
    st.write("")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Distance", f"{result.total_distance:,}")
    c2.metric("Vehicles Used", f"{result.num_vehicles}")
    avg_util = (
        sum(s.utilization_pct for s in result.validation.route_stats) / result.num_vehicles
        if result.num_vehicles > 0
        else 0.0
    )
    c3.metric("Avg Utilization", f"{avg_util:.1f}%")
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

    st.plotly_chart(
        _build_utilization_figure(df),
        use_container_width=True,
        key=f"{key_prefix}_util",
    )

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
        label="⬇ Download Solution JSON",
        data=json.dumps(export_payload, indent=2),
        file_name=f"{result.instance_name}_solution.json",
        mime="application/json",
        key=f"{key_prefix}_dl",
    )


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown(
        """
        <div class="hero-banner">
            <p class="hero-title">🧭 OptiRoute — Vehicle Routing Studio</p>
            <p class="hero-subtitle">
                Interactive Capacitated Vehicle Routing (CVRP) Optimization, Validation & Scenario Analytics
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader("Upload a standard `EUC_2D` `.vrp` instance file", type=["vrp"])
    if uploaded is None:
        st.info("Upload a `.vrp` file above to inspect customers, run benchmark optimization, or compare what-if scenarios.")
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

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Instance", instance.name)
    m2.metric("Customers", instance.dimension - 1)
    m3.metric("Depot ID", instance.depot_id)
    m4.metric("Vehicle Capacity", instance.capacity)
    m5.metric("Total Demand", f"{instance.total_demand:,}")

    st.write("")
    tab_bench, tab_scen = st.tabs(
        ["📊 Benchmark Mode (Standard CVRP)", "🧪 Scenario Explorer (What-If Analysis)"]
    )

    with tab_bench:
        st.caption(
            "Default Benchmark Settings: Original capacity, unrestricted homogeneous fleet, "
            "integer EUC_2D distance, seed = 42, monotonic deadline <= 30.0s."
        )
        col_t, col_btn = st.columns([3, 1])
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
            run_bench = st.button("▶ Run Benchmark", type="primary", use_container_width=True)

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
        st.caption(
            "Explore alternative operating conditions separately from benchmark results. "
            "Saved scenarios are compared side-by-side below."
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

        sc5, sc6, sc7 = st.columns([2, 1, 1])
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
            run_scen = st.button("＋ Run & Save Scenario", type="primary", use_container_width=True)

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

            if len(comp_df) >= 2:
                fig_comp = px.bar(
                    comp_df,
                    x="Scenario",
                    y="Total Distance",
                    color="Vehicles",
                    text="Total Distance",
                    template="plotly_white",
                    title="Scenario Total Distance Comparison",
                )
                fig_comp.update_traces(texttemplate="%{text:,}", textposition="outside")
                fig_comp.update_layout(height=340, margin=dict(l=20, r=20, t=45, b=20))
                st.plotly_chart(fig_comp, use_container_width=True, key="scen_comp_chart")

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
