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

ROUTE_PALETTE = [
    "#2563eb", "#dc2626", "#16a34a", "#d97706", "#9333ea", "#0891b2",
    "#e11d48", "#65a30d", "#ea580c", "#4f46e5", "#0d9488", "#c026d3",
    "#ca8a04", "#0284c7", "#be123c", "#15803d", "#7c3aed", "#b45309",
    "#0369a1", "#a21caf", "#4d7c0f", "#c2410c", "#4338ca", "#0f766e",
]

HERO_SVG = """
<svg viewBox="0 0 260 130" width="240" height="120" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="routeGrad1" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#38bdf8"/>
      <stop offset="100%" stop-color="#818cf8"/>
    </linearGradient>
    <linearGradient id="routeGrad2" x1="0%" y1="100%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#34d399"/>
      <stop offset="100%" stop-color="#facc15"/>
    </linearGradient>
  </defs>
  <rect x="6" y="6" width="248" height="118" rx="14" fill="rgba(15,23,42,0.45)" stroke="rgba(255,255,255,0.2)" stroke-width="1.5"/>
  <path d="M130 65 L52 32 L38 82 L88 102 Z" fill="none" stroke="url(#routeGrad1)" stroke-width="2.5" stroke-dasharray="5 3"/>
  <path d="M130 65 L196 28 L226 68 L178 104 Z" fill="none" stroke="url(#routeGrad2)" stroke-width="2.5"/>
  <circle cx="52" cy="32" r="5" fill="#38bdf8" stroke="#fff" stroke-width="1.5"/>
  <circle cx="38" cy="82" r="5" fill="#818cf8" stroke="#fff" stroke-width="1.5"/>
  <circle cx="88" cy="102" r="5" fill="#38bdf8" stroke="#fff" stroke-width="1.5"/>
  <circle cx="196" cy="28" r="5" fill="#34d399" stroke="#fff" stroke-width="1.5"/>
  <circle cx="226" cy="68" r="5" fill="#facc15" stroke="#fff" stroke-width="1.5"/>
  <circle cx="178" cy="104" r="5" fill="#34d399" stroke="#fff" stroke-width="1.5"/>
  <polygon points="130,52 134,61 144,62 136,68 139,78 130,72 121,78 124,68 116,62 126,61" fill="#facc15" stroke="#0f172a" stroke-width="1.5"/>
</svg>
"""

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.25rem;
        padding-bottom: 2.5rem;
    }
    .hero-banner {
        background: linear-gradient(125deg, #0f172a 0%, #1e293b 40%, #0369a1 85%, #0ea5e9 100%);
        padding: 1.4rem 2rem;
        border-radius: 16px;
        color: #ffffff;
        margin-bottom: 1.25rem;
        box-shadow: 0 10px 28px rgba(15, 23, 42, 0.18);
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1.5rem;
        flex-wrap: wrap;
    }
    .hero-title {
        font-size: 2.05rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.02em;
        color: #ffffff !important;
    }
    .hero-subtitle {
        font-size: 0.98rem;
        color: #e0f2fe !important;
        margin-top: 0.35rem;
        margin-bottom: 0.6rem;
    }
    .hero-pills {
        display: flex;
        gap: 0.5rem;
        flex-wrap: wrap;
    }
    .hero-pill {
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.3);
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        color: #ffffff !important;
    }
    div[data-testid="stMetric"] {
        background: linear-gradient(180deg, #ffffff 0%, #f1f5f9 100%) !important;
        border: 1px solid #cbd5e1 !important;
        border-left: 4px solid #0ea5e9 !important;
        border-radius: 10px;
        padding: 0.75rem 1rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.08);
    }
    div[data-testid="stMetric"] label,
    div[data-testid="stMetric"] [data-testid="stMetricLabel"],
    div[data-testid="stMetric"] [data-testid="stMetricLabel"] * {
        color: #334155 !important;
        font-weight: 600 !important;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"],
    div[data-testid="stMetric"] [data-testid="stMetricValue"] * {
        color: #0f172a !important;
        font-weight: 700 !important;
    }
    .step-card {
        background: #ffffff !important;
        border: 1px solid #cbd5e1;
        border-radius: 14px;
        padding: 1.2rem;
        text-align: center;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.08);
        height: 100%;
    }
    .step-card h4 {
        margin: 0.6rem 0 0.3rem 0;
        color: #0f172a !important;
    }
    .step-card p {
        margin: 0;
        color: #334155 !important;
        font-size: 0.9rem;
    }
    .status-badge-ok {
        display: inline-block;
        background-color: #dcfce7;
        color: #166534;
        border: 1px solid #86efac;
        padding: 0.25rem 0.85rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.85rem;
    }
    .status-badge-bad {
        display: inline-block;
        background-color: #fee2e2;
        color: #991b1b;
        border: 1px solid #fca5a5;
        padding: 0.25rem 0.85rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.85rem;
    }
</style>
"""


def _util_color(pct: float) -> str:
    """Return semantic color code for capacity utilization."""
    if pct >= 85.0:
        return "#16a34a"  # High utilization (green)
    if pct >= 60.0:
        return "#f59e0b"  # Moderate utilization (amber)
    return "#ef4444"      # Low utilization (red)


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


def _build_route_figure(
    instance: CVRPInstance,
    result: SolveResult,
    title: str,
    color_mode: str,
    spotlight_vehicle: int | None,
    dark_canvas: bool,
) -> go.Figure:
    """Build an interactive Plotly map with color-coding modes and route spotlighting."""
    fig = go.Figure()
    max_demand = max((instance.demands[nid] for nid in instance.customer_ids), default=1) or 1

    for idx, stat in enumerate(result.validation.route_stats):
        is_spotlit = spotlight_vehicle is None or stat.vehicle_id == spotlight_vehicle
        if color_mode == "Capacity Utilization":
            base_color = _util_color(stat.utilization_pct)
        else:
            base_color = ROUTE_PALETTE[idx % len(ROUTE_PALETTE)]

        line_opacity = 0.92 if is_spotlit else 0.14
        line_width = 3.2 if (spotlight_vehicle is not None and is_spotlit) else 1.8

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
                line=dict(color=base_color, width=line_width),
                opacity=line_opacity,
                hoverinfo="skip",
            )
        )

        cust_ids = seq[1:-1]
        c_xs = [instance.coords[nid][0] for nid in cust_ids]
        c_ys = [instance.coords[nid][1] for nid in cust_ids]
        sizes = [
            (7 + 7 * (instance.demands[nid] / max_demand)) if is_spotlit else 4
            for nid in cust_ids
        ]
        hover_texts = [
            f"<b>Customer {nid}</b> (Stop #{stop_i}/{len(cust_ids)})<br>"
            f"Vehicle: <b>{stat.vehicle_id}</b> (Util: {stat.utilization_pct:.1f}%)<br>"
            f"Demand: <b>{instance.demands[nid]}</b><br>"
            f"Coords: ({instance.coords[nid][0]:.0f}, {instance.coords[nid][1]:.0f})"
            for stop_i, nid in enumerate(cust_ids, start=1)
        ]

        marker_dict: dict = dict(
            size=sizes,
            opacity=0.95 if is_spotlit else 0.22,
            line=dict(color="white" if not dark_canvas else "#0f172a", width=0.7),
        )
        if color_mode == "Customer Demand" and is_spotlit:
            marker_dict["color"] = [instance.demands[nid] for nid in cust_ids]
            marker_dict["colorscale"] = "Turbo"
            marker_dict["cmin"] = 1
            marker_dict["cmax"] = max_demand
            marker_dict["showscale"] = idx == 0 or (spotlight_vehicle == stat.vehicle_id)
            if marker_dict["showscale"]:
                marker_dict["colorbar"] = dict(title="Demand", x=1.18)
        else:
            marker_dict["color"] = base_color

        mode_str = (
            "markers+text"
            if (spotlight_vehicle is not None and is_spotlit and len(cust_ids) <= 30)
            else "markers"
        )
        fig.add_trace(
            go.Scatter(
                x=c_xs,
                y=c_ys,
                mode=mode_str,
                text=[str(i) for i in range(1, len(cust_ids) + 1)] if "text" in mode_str else None,
                textposition="top center",
                textfont=dict(size=9, color="#f8fafc" if dark_canvas else "#0f172a"),
                name=f"V{stat.vehicle_id} stops",
                legendgroup=f"v{stat.vehicle_id}",
                showlegend=False,
                marker=marker_dict,
                hovertext=hover_texts,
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
                color="#facc15",
                size=18,
                symbol="star",
                line=dict(color="#0f172a", width=2.0),
            ),
            text=[f"<b>Central Depot {instance.depot_id}</b><br>Coords: ({dx:.0f}, {dy:.0f})"],
            hoverinfo="text",
        )
    )

    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        template="plotly_dark" if dark_canvas else "plotly_white",
        paper_bgcolor="#0f172a" if dark_canvas else "#ffffff",
        plot_bgcolor="#111827" if dark_canvas else "#f8fafc",
        xaxis_title="X Coordinate",
        yaxis_title="Y Coordinate",
        height=620,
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
    fig.update_yaxes(scaleanchor="x", scaleratio=1, showgrid=True, gridcolor="rgba(148,163,184,0.2)")
    fig.update_xaxes(showgrid=True, gridcolor="rgba(148,163,184,0.2)")
    return fig


def _build_utilization_figure(df: pd.DataFrame) -> go.Figure:
    """Build a color-coded bar chart of capacity utilization across vehicles."""
    bar_colors = [_util_color(v) for v in df["Utilization (%)"]]
    fig = go.Figure(
        go.Bar(
            x=df["Vehicle"].astype(str),
            y=df["Utilization (%)"],
            marker_color=bar_colors,
            text=df["Utilization (%)"].map(lambda v: f"{v:.0f}%"),
            textposition="outside",
            hovertemplate="Vehicle %{x}<br>Utilization: %{y:.1f}%<extra></extra>",
        )
    )
    fig.add_hline(y=85, line_dash="dot", line_color="#16a34a", annotation_text="85% Target")
    fig.update_layout(
        title="Capacity Utilization by Vehicle (Green ≥85%, Amber ≥60%, Red <60%)",
        template="plotly_white",
        xaxis_title="Vehicle ID",
        yaxis_title="Utilization (%)",
        yaxis_range=[0, 115],
        height=350,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def _build_distance_load_scatter(df: pd.DataFrame) -> go.Figure:
    """Build a scatter plot of Vehicle Distance vs. Load colored by Utilization."""
    fig = px.scatter(
        df,
        x="Load",
        y="Distance",
        size="Customers",
        color="Utilization (%)",
        color_continuous_scale=["#ef4444", "#f59e0b", "#16a34a"],
        range_color=[0, 100],
        hover_data=["Vehicle", "Customers", "Capacity"],
        template="plotly_white",
        title="Route Distance vs. Load (Bubble Size = Stops)",
    )
    fig.update_layout(height=350, margin=dict(l=20, r=20, t=50, b=20))
    return fig


def _render_result_details(
    instance: CVRPInstance,
    result: SolveResult,
    key_prefix: str,
    title: str,
) -> None:
    """Render KPI metrics, interactive map controls, analytics charts, table, and export."""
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

    # Map styling & color-coding controls
    mc1, mc2, mc3 = st.columns([2, 2, 1])
    with mc1:
        color_mode = st.selectbox(
            "Map Color Coding",
            options=["Vehicle Route", "Capacity Utilization", "Customer Demand"],
            key=f"{key_prefix}_cmode",
        )
    with mc2:
        veh_options = [None] + [s.vehicle_id for s in result.validation.route_stats]
        spotlight = st.selectbox(
            "Spotlight Vehicle (shows numbered stop order)",
            options=veh_options,
            format_func=lambda v: "All Vehicles" if v is None else f"Vehicle {v}",
            key=f"{key_prefix}_spot",
        )
    with mc3:
        st.write("")
        dark_canvas = st.toggle("Dark Map", value=False, key=f"{key_prefix}_dark")

    st.plotly_chart(
        _build_route_figure(instance, result, title, color_mode, spotlight, dark_canvas),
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

    ch1, ch2 = st.columns(2)
    with ch1:
        st.plotly_chart(
            _build_utilization_figure(df),
            use_container_width=True,
            key=f"{key_prefix}_util",
        )
    with ch2:
        st.plotly_chart(
            _build_distance_load_scatter(df),
            use_container_width=True,
            key=f"{key_prefix}_scatter",
        )

    st.subheader("Vehicle-Wise Route Breakdown")
    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Utilization (%)": st.column_config.ProgressColumn(
                "Utilization (%)",
                min_value=0,
                max_value=100,
                format="%.1f%%",
            ),
        },
    )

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


def _render_onboarding_cards() -> None:
    """Render visual 3-step onboarding cards when no file is uploaded yet."""
    c1, c2, c3 = st.columns(3)
    cards = [
        (
            "📦 1. Upload `.vrp` Instance",
            "Load any standard EUC_2D CVRP file in memory — isolated per session.",
            "#e0f2fe",
        ),
        (
            "🧭 2. Optimize & Map Routes",
            "Run the 30s custom metaheuristic and inspect color-coded routes on the map.",
            "#dcfce7",
        ),
        (
            "🧪 3. Compare Scenarios",
            "Test capacity shifts, demand surges, or fleet caps side-by-side.",
            "#fef3c7",
        ),
    ]
    for col, (heading, desc, bg) in zip((c1, c2, c3), cards):
        with col:
            st.markdown(
                f"""
                <div class="step-card" style="border-top: 4px solid {bg};">
                    <h4>{heading}</h4>
                    <p>{desc}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="hero-banner">
            <div>
                <p class="hero-title">🧭 OptiRoute — Vehicle Routing Studio</p>
                <p class="hero-subtitle">
                    Capacitated Vehicle Routing Optimization, Independent Validation & Scenario Analytics
                </p>
                <div class="hero-pills">
                    <span class="hero-pill">EUC_2D Integer Metric</span>
                    <span class="hero-pill">30s Monotonic Deadline</span>
                    <span class="hero-pill">Color-Coded Route Mapping</span>
                    <span class="hero-pill">What-If Scenario Lab</span>
                </div>
            </div>
            <div>{HERO_SVG}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader("Upload a standard `EUC_2D` `.vrp` instance file", type=["vrp"])
    if uploaded is None:
        _render_onboarding_cards()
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
                    color_continuous_scale="Tealgrn",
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
