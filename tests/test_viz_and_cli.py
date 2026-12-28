"""Tests for pure 7-bit ASCII visualizer safety and all 8 CLI operational subcommands."""

from __future__ import annotations

from pathlib import Path
import pytest

from cryo_titer.ascii_viz import (
    render_chromatogram_ascii,
    render_dscsa_tree_ascii,
    render_horizontal_bars_ascii,
    render_ladder_diagram_ascii,
    render_lyo_trajectory_ascii,
    render_pat_spc_ascii,
    render_perfusion_dashboard,
)
from cryo_titer.campaign import run_biologics_campaign
from cryo_titer.cli import main as cli_main
from cryo_titer.models import CampaignConfig
from cryo_titer.plc_compiler import compile_plc_program
from cryo_titer.plc_runtime import DEFAULT_BIOPHARMA_LADDER, DEFAULT_BIOPHARMA_ST


def _assert_strict_7bit_ascii(text: str) -> None:
    assert len(text) > 0
    assert all(ord(ch) < 128 for ch in text), "Non-7-bit-ASCII character detected!"


def test_all_ascii_visualizers_emit_strict_7bit_ascii(fast_campaign_cfg: CampaignConfig) -> None:
    res = run_biologics_campaign(fast_campaign_cfg)
    prog = compile_plc_program(DEFAULT_BIOPHARMA_ST, DEFAULT_BIOPHARMA_LADDER)

    outputs = [
        render_perfusion_dashboard(res.perfusion),
        render_chromatogram_ascii(res.chromatography),
        render_lyo_trajectory_ascii(res.lyo_active, fast_campaign_cfg.lyophilization.collapse_temp_c),
        render_ladder_diagram_ascii(
            prog.ladder_rungs,
            res.plc_scan_summary["last_variables"],
            res.plc_scan_summary["last_rung_states"],
        ),
        render_pat_spc_ascii(res.pat_summary["spc"]),
        render_horizontal_bars_ascii("TEST BARS", {"shelf_temp_c": 0.65, "cake_rp_factor": 0.31}),
        render_dscsa_tree_ascii(res.dscsa_summary),
    ]
    for out in outputs:
        _assert_strict_7bit_ascii(out)


@pytest.mark.parametrize(
    "argv",
    [
        ["perfusion", "--days", "4"],
        ["chromatography", "--cycles", "1", "--n-cells", "20", "--isotherm", "langmuir"],
        ["chromatography", "--cycles", "1", "--n-cells", "20", "--isotherm", "sma"],
        ["lyo", "--n-vials", "400", "--compare-mpc"],
        ["plc", "--inject-fault", "estop"],
        ["plc", "--inject-fault", "dp_loss"],
        ["calibrate", "--sobol-samples", "10", "--mc-samples", "20"],
        ["audit", "--excursion-temp-c", "24.0", "--excursion-hours", "10.0"],
        ["benchmark"],
    ],
)
def test_cli_subcommands_run_cleanly_with_pure_ascii(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    rc = cli_main(argv)
    assert rc == 0
    captured = capsys.readouterr()
    _assert_strict_7bit_ascii(captured.out)


def test_cli_campaign_with_json_export(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    json_out = tmp_path / "cli_campaign.json"
    rc = cli_main(
        [
            "campaign",
            "--days",
            "4",
            "--pcc-cycles",
            "1",
            "--n-cells",
            "20",
            "--n-vials",
            "400",
            "--export-json",
            str(json_out),
        ]
    )
    assert rc == 0
    assert json_out.exists()
    captured = capsys.readouterr()
    _assert_strict_7bit_ascii(captured.out)
    assert "QP DISPOSITION" in captured.out
