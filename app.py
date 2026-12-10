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

PALETTES: dict[str, list[str]] = {
    "Ocean & Emerald": [
        "#0284c7", "#0d9488", "#2563eb", "#059669", "#4f46e5", "#0891b2",
        "#16a34a", "#0369a1", "#1d4ed8", "#0f766e", "#047857", "#4338ca",
    ],
    "Vivid High-Contrast": [
        "#2563eb", "#dc2626", "#16a34a", "#d97706", "#9333ea", "#0891b2",
        "#e11d48", "#65a30d", "#ea580c", "#4f46e5", "#0d9488", "#c026d3",
        "#ca8a04", "#0284c7", "#be123c", "#15803d", "#7c3aed", "#b45309",
    ],
    "Sunset & Coral": [
        "#e11d48", "#ea580c", "#d97706", "#9333ea", "#db2777", "#dc2626",
        "#f59e0b", "#c026d3", "#be123c", "#c2410c", "#7c3aed", "#b91c1c",
    ],
    "Pastel Clean": [
        "#60a5fa", "#34d399", "#fbbf24", "#f472b6", "#a78bfa", "#38bdf8",
        "#fb7185", "#4ade80", "#facc15", "#818cf8", "#2dd4bf", "#fb923c",
    ],
}

HERO_SVG = """
<svg viewBox="0 0 280 130" width="260" height="120" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="g1" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#38bdf8"/>
      <stop offset="100%" stop-color="#818cf8"/>
    </linearGradient>
    <linearGradient id="g2" x1="0%" y1="100%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#34d399"/>
      <stop offset="100%" stop-color="#facc15"/>
    </linearGradient>
  </defs>
  <rect x="6" y="6" width="268" height="118" rx="14" fill="rgba(15,23,42,0.45)" stroke="rgba(255,255,255,0.22)" stroke-width="1.5"/>
  <path d="M140 65 L52 30 L34 82 L92 104 Z" fill="none" stroke="url(#g1)" stroke-width="2.5" stroke-dasharray="5 3"/>
  <path d="M140 65 L208 26 L244 68 L192 104 Z" fill="none" stroke="url(#g2)" stroke-width="2.5"/>
  <circle cx="52" cy="30" r="5" fill="#38bdf8" stroke="#fff" stroke-width="1.5"/>
  <circle cx="34" cy="82" r="5" fill="#818cf8" stroke="#fff" stroke-width="1.5"/>
  <circle cx="92" cy="104" r="5" fill="#38bdf8" stroke="#fff" stroke-width="1.5"/>
  <circle cx="208" cy="26" r="5" fill="#34d399" stroke="#fff" stroke-width="1.5"/>
  <circle cx="244" cy="68" r="5" fill="#facc15" stroke="#fff" stroke-width="1.5"/>
  <circle cx="192" cy="104" r="5" fill="#34d399" stroke="#fff" stroke-width="1.5"/>
  <polygon points="140,51 144,60 154,61 146,68 149,78 140,72 131,78 134,68 126,61 136,60" fill="#facc15" stroke="#0f172a" stroke-width="1.5"/>
</svg>
"""

CARD_ICONS = [
    """<svg viewBox="0 0 64 64" width="52" height="52" xmlns="http://www.w3.org/2000/svg">
      <circle cx="32" cy="32" r="28" fill="#e0f2fe"/>
      <path d="M20 22h24v20H20z" fill="#0284c7" rx="3"/>
      <path d="M24 28h16M24 34h12" stroke="#fff" stroke-width="2.5" stroke-linecap="round"/>
    </svg>""",
    """<svg viewBox="0 0 64 64" width="52" height="52" xmlns="http://www.w3.org/2000/svg">
      <circle cx="32" cy="32" r="28" fill="#dcfce7"/>
      <path d="M18 42 C22 22, 42 42, 46 20" fill="none" stroke="#16a34a" stroke-width="3.5" stroke-linecap="round"/>
      <circle cx="18" cy="42" r="4" fill="#0f172a"/>
      <circle cx="46" cy="20" r="4" fill="#16a34a"/>
    </svg>""",
    """<svg viewBox="0 0 64 64" width="52" height="52" xmlns="http://www.w3.org/2000/svg">
      <circle cx="32" cy="32" r="28" fill="#fef3c7"/>
      <rect x="18" y="32" width="7" height="14" rx="2" fill="#d97706"/>
      <rect x="29" y="22" width="7" height="24" rx="2" fill="#f59e0b"/>
      <rect x="40" y="27" width="7" height="19" rx="2" fill="#0284c7"/>
    </svg>""",
]

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 2.5rem;
    }
    .hero-banner {
        background: linear-gradient(125deg, #0f172a 0%, #1e293b 40%, #0369a1 85%, #0ea5e9 100%);
        padding: 1.4rem 2rem;
        border-radius: 16px;
        color: #ffffff;
        margin-bottom: 1.25rem;
        box-shadow: 0 10px 28px rgba(15, 23, 42, 0.16);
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
        padding: 1.25rem;
        text-align: center;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.07);
        height: 100%;
    }
    .step-card h4 {
        margin: 0.65rem 0 0.3rem 0;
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
        return "#16a34a"
    if pct >= 60.0:
        return "#f59e0b"
    return "#ef4444"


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
    palette_name: str,
    active_vehicles: set[int] | None,
    show_lines: bool,
    show_stop_numbers: bool,
    highlight_customer: int | None,
) -> go.Figure:
    """Build a clear, uncluttered Plotly route map with selectable palettes & filters."""
    fig = go.Figure()
    palette = PALETTES.get(palette_name, PALETTES["Ocean & Emerald"])
    max_demand = max((instance.demands[nid] for nid in instance.customer_ids), default=1) or 1

    # Draw background / unselected customers as subtle slate dots so map stays clean
    if active_vehicles is not None:
        bg_xs, bg_ys, bg_texts = [], [], []
        for stat in result.validation.route_stats:
            if stat.vehicle_id in active_vehicles:
                continue
            for nid in stat.route_node_ids[1:-1]:
                bg_xs.append(instance.coords[nid][0])
                bg_ys.append(instance.coords[nid][1])
                bg_texts.append(f"Customer {nid} · Vehicle {stat.vehicle_id} · Demand {instance.demands[nid]}")
        if bg_xs:
            fig.add_trace(
                go.Scatter(
                    x=bg_xs,
                    y=bg_ys,
                    mode="markers",
                    name="Other Customers",
                    marker=dict(color="#cbd5e1", size=5, opacity=0.55),
                    text=bg_texts,
                    hoverinfo="text",
                )
            )

    for idx, stat in enumerate(result.validation.route_stats):
        if active_vehicles is not None and stat.vehicle_id not in active_vehicles:
            continue

        if color_mode == "Capacity Utilization":
            base_color = _util_color(stat.utilization_pct)
        else:
            base_color = palette[idx % len(palette)]

        seq = stat.route_node_ids
        xs = [instance.coords[nid][0] for nid in seq]
        ys = [instance.coords[nid][1] for nid in seq]

        if show_lines:
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines",
                    name=f"V{stat.vehicle_id} · d={stat.distance:,} · {stat.utilization_pct:.0f}%",
                    legendgroup=f"v{stat.vehicle_id}",
                    line=dict(color=base_color, width=2.4 if active_vehicles else 1.7),
                    opacity=0.9 if active_vehicles else 0.78,
                    hoverinfo="skip",
                )
            )

        cust_ids = seq[1:-1]
        c_xs = [instance.coords[nid][0] for nid in cust_ids]
        c_ys = [instance.coords[nid][1] for nid in cust_ids]
        sizes = [6 + 6 * (instance.demands[nid] / max_demand) for nid in cust_ids]
        hover_texts = [
            f"<b>Customer {nid}</b> (Stop #{stop_i}/{len(cust_ids)})<br>"
            f"Vehicle: <b>{stat.vehicle_id}</b> (Util: {stat.utilization_pct:.1f}%)<br>"
            f"Demand: <b>{instance.demands[nid]}</b><br>"
            f"Coords: ({instance.coords[nid][0]:.0f}, {instance.coords[nid][1]:.0f})"
            for stop_i, nid in enumerate(cust_ids, start=1)
        ]

        marker_dict: dict = dict(
            size=sizes,
            opacity=0.95,
            line=dict(color="#ffffff", width=0.8),
        )
        if color_mode == "Customer Demand":
            marker_dict["color"] = [instance.demands[nid] for nid in cust_ids]
            marker_dict["colorscale"] = "Turbo"
            marker_dict["cmin"] = 1
            marker_dict["cmax"] = max_demand
            marker_dict["showscale"] = idx == 0 or (active_vehicles is not None and len(active_vehicles) == 1)
            if marker_dict["showscale"]:
                marker_dict["colorbar"] = dict(title="Demand", x=1.18)
        else:
            marker_dict["color"] = base_color

        show_nums = show_stop_numbers and (active_vehicles is not None and len(active_vehicles) <= 3)
        fig.add_trace(
            go.Scatter(
                x=c_xs,
                y=c_ys,
                mode="markers+text" if show_nums else "markers",
                text=[str(i) for i in range(1, len(cust_ids) + 1)] if show_nums else None,
                textposition="top center",
                textfont=dict(size=9, color="#0f172a"),
                name=f"V{stat.vehicle_id}" if not show_lines else f"V{stat.vehicle_id} stops",
                legendgroup=f"v{stat.vehicle_id}",
                showlegend=not show_lines,
                marker=marker_dict,
                hovertext=hover_texts,
                hoverinfo="text",
            )
        )

    # Highlight searched customer if any
    if highlight_customer is not None and highlight_customer in instance.coords:
        hx, hy = instance.coords[highlight_customer]
        fig.add_trace(
            go.Scatter(
                x=[hx],
                y=[hy],
                mode="markers",
                name=f"Customer {highlight_customer}",
                marker=dict(
                    color="#ef4444",
                    size=17,
                    symbol="diamond",
                    line=dict(color="#0f172a", width=2),
                ),
                text=[f"<b>Selected Customer {highlight_customer}</b><br>Demand: {instance.demands[highlight_customer]}"],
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
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#f8fafc",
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
    fig.update_yaxes(scaleanchor="x", scaleratio=1, showgrid=True, gridcolor="rgba(148,163,184,0.22)")
    fig.update_xaxes(showgrid=True, gridcolor="rgba(148,163,184,0.22)")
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
    """Render KPI metrics, clutter-free map controls, analytics charts, table, and exports."""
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

    # Build customer -> vehicle lookup for quick search
    cust_to_vehicle: dict[int, tuple[int, int]] = {}
    for s in result.validation.route_stats:
        for pos, nid in enumerate(s.route_node_ids[1:-1], start=1):
            cust_to_vehicle[nid] = (s.vehicle_id, pos)

    # Clear map filter & color palette controls
    st.subheader("Interactive Route Map")
    mc1, mc2, mc3, mc4 = st.columns([2, 2, 2, 1.5])
    with mc1:
        view_filter = st.selectbox(
            "Route Visibility",
            options=[
                "Top 5 Longest Routes (Clean)",
                "All Routes",
                "Lowest Utilization (< 75%)",
                "Pick Specific Vehicles",
            ],
            key=f"{key_prefix}_vfilter",
        )
    with mc2:
        color_mode = st.selectbox(
            "Color Coding",
            options=["Vehicle Route", "Capacity Utilization", "Customer Demand"],
            key=f"{key_prefix}_cmode",
        )
    with mc3:
        palette_name = st.selectbox(
            "Color Palette",
            options=list(PALETTES.keys()),
            key=f"{key_prefix}_pal",
        )
    with mc4:
        show_lines = st.checkbox("Show Route Lines", value=True, key=f"{key_prefix}_lines")
        show_nums = st.checkbox("Stop Numbers", value=True, key=f"{key_prefix}_nums")

    active_vehicles: set[int] | None = None
    if view_filter == "Top 5 Longest Routes (Clean)":
        top5 = sorted(result.validation.route_stats, key=lambda s: s.distance, reverse=True)[:5]
        active_vehicles = {s.vehicle_id for s in top5}
    elif view_filter == "Lowest Utilization (< 75%)":
        low = [s.vehicle_id for s in result.validation.route_stats if s.utilization_pct < 75.0]
        active_vehicles = set(low) if low else {result.validation.route_stats[0].vehicle_id}
    elif view_filter == "Pick Specific Vehicles":
        all_v = [s.vehicle_id for s in result.validation.route_stats]
        picked = st.multiselect(
            "Select Vehicles to Highlight",
            options=all_v,
            default=all_v[:3],
            key=f"{key_prefix}_pick",
        )
        active_vehicles = set(picked) if picked else set()

    # Customer ID lookup feature
    lk1, lk2 = st.columns([1.5, 3])
    with lk1:
        lookup_options = [None] + sorted(instance.customer_ids)
        highlight_customer = st.selectbox(
            "Find Customer ID on Map",
            options=lookup_options,
            format_func=lambda c: "— None —" if c is None else f"Customer {c}",
            key=f"{key_prefix}_cust_lookup",
        )
    with lk2:
        if highlight_customer is not None and highlight_customer in cust_to_vehicle:
            vid, stop_no = cust_to_vehicle[highlight_customer]
            st.info(
                f"Customer **{highlight_customer}** (Demand: {instance.demands[highlight_customer]}) "
                f"is served by **Vehicle {vid}** at **Stop #{stop_no}**."
            )
            if active_vehicles is not None:
                active_vehicles.add(vid)

    st.plotly_chart(
        _build_route_figure(
            instance,
            result,
            title,
            color_mode,
            palette_name,
            active_vehicles,
            show_lines,
            show_nums,
            highlight_customer,
        ),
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

    dl1, dl2, _ = st.columns([1, 1, 2])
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
    with dl1:
        st.download_button(
            label="⬇ Download Solution JSON",
            data=json.dumps(export_payload, indent=2),
            file_name=f"{result.instance_name}_solution.json",
            mime="application/json",
            key=f"{key_prefix}_dl_json",
        )
    with dl2:
        st.download_button(
            label="⬇ Download Route Table CSV",
            data=df.to_csv(index=False),
            file_name=f"{result.instance_name}_routes.csv",
            mime="text/csv",
            key=f"{key_prefix}_dl_csv",
        )


def _render_onboarding_cards() -> None:
    """Render visual 3-step onboarding cards with SVG icons when no file is uploaded."""
    c1, c2, c3 = st.columns(3)
    cards = [
        (
            CARD_ICONS[0],
            "1. Upload `.vrp` Instance",
            "Load any standard EUC_2D CVRP file in memory — isolated per session.",
            "#0284c7",
        ),
        (
            CARD_ICONS[1],
            "2. Clear Route Mapping",
            "Filter top routes, switch color palettes, and inspect stop sequences.",
            "#16a34a",
        ),
        (
            CARD_ICONS[2],
            "3. Compare Scenarios",
            "Test capacity shifts, demand surges, or fleet caps side-by-side.",
            "#d97706",
        ),
    ]
    for col, (icon_svg, heading, desc, accent) in zip((c1, c2, c3), cards):
        with col:
            st.markdown(
                f"""
                <div class="step-card" style="border-top: 4px solid {accent};">
                    <div>{icon_svg}</div>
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
                    <span class="hero-pill">4 Color Palettes</span>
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
