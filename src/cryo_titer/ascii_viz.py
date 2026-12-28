"""Pure 7-Bit ASCII Terminal Visualizer for Bioprocess, PLC, PAT, and GMP Telemetry.

Strictly enforces printable 7-bit ASCII characters (codes 0..127) across every
rendered chart, ladder diagram, control plot, and aggregation tree so Windows
cp1252 consoles and headless CI pipelines never encounter UnicodeEncodeError.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from cryo_titer.models import (
    ChromatographyResult,
    FloatArray,
    LyophilizationResult,
    PerfusionResult,
)
from cryo_titer.pat_analytics import PCASPCResult
from cryo_titer.plc_compiler import (
    ContactNode,
    LadderNode,
    LadderRung,
    ParallelNode,
    SeriesNode,
)


def ensure_ascii(text: str) -> str:
    """Guarantee strict 7-bit ASCII output (codes 0..127)."""
    return text.encode("ascii", errors="replace").decode("ascii")


def render_ascii_plot(
    x: FloatArray,
    series: Sequence[Tuple[str, FloatArray, str]],
    title: str,
    x_label: str,
    y_label: str,
    width: int = 62,
    height: int = 12,
    hlines: Optional[Sequence[Tuple[float, str, str]]] = None,
) -> str:
    """Render a multi-series 7-bit ASCII line/marker chart with axes and legend."""
    if x.size == 0 or not series:
        return ensure_ascii(f"[{title}] (no data)")

    all_y = np.concatenate([np.asarray(s[1], dtype=np.float64) for s in series])
    if hlines:
        hl_vals = np.array([h[0] for h in hlines], dtype=np.float64)
        all_y = np.concatenate([all_y, hl_vals])

    y_min = float(np.min(all_y))
    y_max = float(np.max(all_y))
    if abs(y_max - y_min) < 1e-9:
        y_min -= 1.0
        y_max += 1.0
    else:
        pad = 0.06 * (y_max - y_min)
        y_min -= pad
        y_max += pad

    x_min = float(np.min(x))
    x_max = float(np.max(x))
    if abs(x_max - x_min) < 1e-9:
        x_max = x_min + 1.0

    canvas = [[" " for _ in range(width)] for _ in range(height)]

    # Draw optional horizontal threshold reference lines first
    if hlines:
        for y_val, ch, _ in hlines:
            row = int(round((y_max - y_val) / (y_max - y_min) * (height - 1)))
            if 0 <= row < height:
                mark = ch[0] if ch else "-"
                for col in range(width):
                    if canvas[row][col] == " ":
                        canvas[row][col] = mark

    # Plot each curve by resampling onto pixel columns
    x_grid = np.linspace(x_min, x_max, width)
    for _, y_arr, marker in series:
        y_interp = np.interp(x_grid, x, y_arr)
        mark = marker[0] if marker else "*"
        for col in range(width):
            row = int(round((y_max - float(y_interp[col])) / (y_max - y_min) * (height - 1)))
            row = max(0, min(height - 1, row))
            canvas[row][col] = mark

    lines: List[str] = [f"=== {title} ==="]
    for r in range(height):
        val = y_max - (r / max(height - 1, 1)) * (y_max - y_min)
        tick = f"{val:8.2f} |" if r in (0, height // 2, height - 1) else "         |"
        lines.append(tick + "".join(canvas[r]))

    lines.append("         +" + "-" * width)
    x_mid = 0.5 * (x_min + x_max)
    axis_str = (
        f"          {x_min:<10.1f}"
        + " " * max(1, (width // 2) - 14)
        + f"{x_mid:^10.1f}"
        + " " * max(1, width - (width // 2) - 16)
        + f"{x_max:>10.1f}  [{x_label}]"
    )
    lines.append(axis_str)

    legend_parts = [f"[{m[0]}] {lbl}" for lbl, _, m in series]
    if hlines:
        legend_parts.extend([f"[{ch[0]}] {lbl}" for _, ch, lbl in hlines])
    lines.append(f"  Y: {y_label} | Legend: " + "  ".join(legend_parts))
    return ensure_ascii("\n".join(lines))


def render_perfusion_dashboard(res: PerfusionResult) -> str:
    """Render ASCII telemetry charts for ATF perfusion VCD, mAb titer, and TMP."""
    days = res.time_hours / 24.0
    p1 = render_ascii_plot(
        days,
        [
            ("VCD (1e6/mL)", res.vcd_e6_ml, "*"),
            ("mAb*10 (g/L)", res.mab_titer_g_l * 10.0, "+"),
            ("TMP*100 (bar)", res.tmp_bar * 100.0, ":"),
        ],
        title="ATF PERFUSION BIOREACTOR (VCD, TITER, TMP FOULING)",
        x_label="days",
        y_label="scaled units",
    )
    summary = (
        f"  Harvest Vol: {res.total_harvest_volume_l:.1f} L | "
        f"Total mAb: {res.total_mab_harvested_g:.1f} g | "
        f"Mean Titer: {res.mean_harvest_titer_g_l:.2f} g/L | "
        f"Galactosylation GI: {res.mean_galactosylation_index:.3f} | "
        f"Peak TMP: {res.peak_tmp_bar:.3f} bar | "
        f"Mass Err: {res.mass_balance_error_pct:.4f}%"
    )
    return ensure_ascii(p1 + "\n" + summary)


def render_chromatogram_ascii(res: ChromatographyResult) -> str:
    """Render ASCII 3-column PCC chromatogram (UV280, mAb, HCP, HMW)."""
    t_min = res.time_s / 60.0
    plot = render_ascii_plot(
        t_min,
        [
            ("UV280 (AU)", res.uv280_au, "#"),
            ("Eluted mAb (g/L)", res.outlet_mab_g_l, "*"),
            ("Breakthrough C1", res.breakthrough_col1_g_l, "."),
        ],
        title="3-COLUMN PCC CHROMATOGRAPHY CHROMATOGRAM",
        x_label="minutes",
        y_label="AU / g/L",
    )
    summary = (
        f"  Pool mAb: {res.pool_mab_g_l:.2f} g/L | Yield: {res.mab_yield_pct:.1f}% | "
        f"HCP LRV: {res.hcp_lrv:.2f} | DBC_10%: {res.dbc_10pct_g_l_resin:.1f} g/L | "
        f"Resin Util: {res.resin_utilization_pct:.1f}% | Mass Err: {res.mass_balance_error_pct:.5f}%"
    )
    return ensure_ascii(plot + "\n" + summary)


def render_lyo_trajectory_ascii(
    res: LyophilizationResult,
    collapse_temp_c: float,
) -> str:
    """Render ASCII lyophilization shelf/edge-ice thermal & collapse margin chart."""
    plot = render_ascii_plot(
        res.time_hours,
        [
            ("Shelf T (C)", res.shelf_temp_c, "+"),
            ("Edge Ice T (C)", res.edge_ice_temp_c, "*"),
            ("Center Ice T (C)", res.center_ice_temp_c, "."),
        ],
        title=f"STERILE LYOPHILIZATION PROFILE ({res.control_mode.upper()})",
        x_label="hours",
        y_label="degC",
        hlines=[(collapse_temp_c, "=", f"Collapse Tc ({collapse_temp_c:.1f} C)")],
    )
    summary = (
        f"  Primary: {res.primary_drying_hours:.2f} h | Total: {res.total_cycle_hours:.2f} h | "
        f"Min Margin: {res.min_collapse_margin_c:.2f} C | Max Mach: {res.max_choked_flow_ratio:.3f} | "
        f"Moisture: {res.final_moisture_pct:.2f}% | H2O Err: {res.water_mass_balance_error_pct:.5f}%"
    )
    return ensure_ascii(plot + "\n" + summary)


def _format_ladder_expr(node: LadderNode, variables: Dict[str, Any]) -> str:
    """Format a Ladder contact AST with live energization indicators."""
    if isinstance(node, ContactNode):
        val = bool(variables.get(node.tag, False))
        active = (not val) if node.normally_closed else val
        if node.normally_closed:
            sym = "[/]" if not active else "[/X]"
        else:
            sym = "[X]" if active else "[ ]"
        return f"-{sym}({node.tag})-"
    if isinstance(node, SeriesNode):
        return "".join(_format_ladder_expr(ch, variables) for ch in node.children)
    if isinstance(node, ParallelNode):
        inner = " | ".join(_format_ladder_expr(ch, variables) for ch in node.children)
        return f"({inner})"
    return ""


def render_ladder_diagram_ascii(
    rungs: Sequence[LadderRung],
    variables: Dict[str, Any],
    rung_states: Optional[Dict[str, bool]] = None,
) -> str:
    """Render IEC 61131-3 Ladder Logic rungs with live contact & coil states in ASCII."""
    lines: List[str] = ["=== IEC 61131-3 LADDER LOGIC RUNG DIAGRAM ==="]
    lines.append(
        "Legend: -[X]- closed/true  -[ ]- open/false  -[/X]- NC closed  -(*)- ON  -( )- OFF"
    )
    for rung in rungs:
        expr_str = _format_ladder_expr(rung.condition, variables)
        coil_on = bool(variables.get(rung.coil_tag, False))
        coil_sym = "(*)" if coil_on else "( )"
        state_lbl = "ON " if (rung_states or {}).get(rung.name, coil_on) else "OFF"
        lines.append(
            f"  {rung.name:<15} |{expr_str}---{coil_sym} "
            f"{rung.coil_op}:{rung.coil_tag} [{state_lbl}]|"
        )
    return ensure_ascii("\n".join(lines))


def render_pat_spc_ascii(spc: PCASPCResult) -> str:
    """Render PAT Hotelling T^2 and Q-residual control chart in pure ASCII."""
    idx = np.arange(spc.t2_scores.size, dtype=np.float64)
    plot_q = render_ascii_plot(
        idx,
        [("Q-Residual (SPE)", spc.q_residuals, "*")],
        title="PAT RAMAN MULTIVARIATE SPC (Q-RESIDUAL / SPE)",
        x_label="sample index",
        y_label="SPE",
        height=9,
        hlines=[(spc.q_ucl, "=", f"Q_UCL ({spc.q_ucl:.2f})")],
    )
    t2_max = float(np.max(spc.t2_scores))
    q_max = float(np.max(spc.q_residuals))
    summary = (
        f"  T2_max/UCL: {t2_max:.2f}/{spc.t2_ucl:.2f} (alarms={len(spc.t2_alarms)}) | "
        f"Q_max/UCL: {q_max:.2f}/{spc.q_ucl:.2f} (alarms={len(spc.q_alarms)})"
    )
    return ensure_ascii(plot_q + "\n" + summary)


def render_horizontal_bars_ascii(
    title: str,
    values: Dict[str, float],
    max_bar_width: int = 34,
) -> str:
    """Render a 7-bit ASCII horizontal bar chart (e.g. for Sobol sensitivity indices)."""
    lines = [f"=== {title} ==="]
    max_v = max([abs(v) for v in values.values()] + [1e-9])
    for name, val in values.items():
        n_chars = int(round((max(0.0, val) / max_v) * max_bar_width))
        bar = "#" * n_chars + "." * (max_bar_width - n_chars)
        lines.append(f"  {name:<20} |{bar}| {val:6.4f}")
    return ensure_ascii("\n".join(lines))


def render_dscsa_tree_ascii(dscsa: Dict[str, Any]) -> str:
    """Render 4-tier DSCSA packaging serialization tree in pure 7-bit ASCII."""
    counts = dscsa["hierarchy_counts"]
    sample = dscsa["sample_units"][0] if dscsa.get("sample_units") else {}
    lines = [
        "=== GS1 DSCSA SERIALIZATION & AGGREGATION HIERARCHY ===",
        f"  [PALLET] SSCC-18: {dscsa['pallet_sscc18']} (Lot: {dscsa['lot_id']})",
        f"   +-- [CASES]   x {counts['cases']}",
        f"        +-- [CARTONS] x {counts['cartons']}",
        f"             +-- [VIALS]   x {counts['vials']} (GTIN-14: {dscsa['gtin14']})",
    ]
    if sample:
        lines.append(f"  Sample GS1-128 : {sample['gs1_128']}")
        lines.append(f"  Sample SGTIN-96: {sample['sgtin_uri']}")
    return ensure_ascii("\n".join(lines))
