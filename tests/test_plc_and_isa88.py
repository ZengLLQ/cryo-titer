"""Tests for IEC 61131-3 ST/Ladder compiler, formal safety verifier, runtime & ISA-88."""

from __future__ import annotations

import numpy as np
import pytest

from cryo_titer.control_isa88 import (
    ISA88BatchController,
    PackMLState,
    PackMLStateMachine,
    integrate_sip_lethality_f0,
    simulate_sip_sterilization,
)
from cryo_titer.models import CryoTiterError, PLCCompileError, SafetyInterlockError
from cryo_titer.plc_compiler import compile_plc_program, verify_safety_interlocks
from cryo_titer.plc_runtime import (
    DEFAULT_BIOPHARMA_LADDER,
    DEFAULT_BIOPHARMA_ST,
    FaultSpec,
    SAFETY_BOOLEAN_INPUTS,
    UNSAFE_DEMO_LADDER,
    VirtualPLCRuntime,
)


def test_compile_and_formally_verify_safe_biopharma_plc() -> None:
    prog = compile_plc_program(DEFAULT_BIOPHARMA_ST, DEFAULT_BIOPHARMA_LADDER)
    assert prog.name == "CryoTiterSafetyPLC"
    assert len(prog.ladder_rungs) == 5

    report = verify_safety_interlocks(prog, SAFETY_BOOLEAN_INPUTS)
    assert report.passed
    assert report.states_checked == 1024
    assert report.invariants_checked == 5
    assert len(report.violations) == 0
    assert len(report.dead_rungs) == 0


def test_formal_verifier_catches_unsafe_ladder_with_counterexamples() -> None:
    unsafe_prog = compile_plc_program(DEFAULT_BIOPHARMA_ST, UNSAFE_DEMO_LADDER)
    report = verify_safety_interlocks(unsafe_prog, SAFETY_BOOLEAN_INPUTS)
    assert not report.passed
    inv_ids = {v["invariant_id"] for v in report.violations}
    assert "INV-01-ESTOP-DOMINANCE" in inv_ids
    assert "INV-02-CIP-SIP-MUTEX" in inv_ids
    assert "INV-03-GRADE-A-DP-GATE" in inv_ids


def test_plc_compiler_rejects_undeclared_variable_and_bad_syntax() -> None:
    bad_st = """
    PROGRAM BadProg
    VAR
        A : BOOL := FALSE;
    END_VAR
    A := UNDECLARED_TAG;
    END_PROGRAM
    """
    with pytest.raises(PLCCompileError):
        compile_plc_program(bad_st)

    with pytest.raises(PLCCompileError):
        compile_plc_program(DEFAULT_BIOPHARMA_ST, "RUNG BAD: XIC(ESTOP_OK) => OTE(CIP_VALVE_OUT)")


def test_plc_st_control_constructs_timers_counters_and_pid() -> None:
    st_code = """
    PROGRAM FullFeatureTest
    VAR_INPUT
        TRIG : BOOL := FALSE;
        MODE : INT := 2;
        SP_V : REAL := 50.0;
        PV_V : REAL := 30.0;
    END_VAR
    VAR_OUTPUT
        TON_Q : BOOL := FALSE;
        TOF_Q : BOOL := FALSE;
        TP_Q : BOOL := FALSE;
        COUNT_V : INT := 0;
        CASE_OUT : INT := 0;
        WHILE_SUM : INT := 0;
        PID_OUT : REAL := 0.0;
    END_VAR
    VAR
        T_ON : TON;
        T_OF : TOF;
        T_PL : TP;
        CNT : CTU;
        EDGE : R_TRIG;
        CTRL : PID_FB;
        K : INT := 0;
    END_VAR

    T_ON(IN := TRIG, PT := 200.0);
    T_OF(IN := TRIG, PT := 200.0);
    T_PL(IN := TRIG, PT := 200.0);
    EDGE(CLK := TRIG);
    CNT(CU := EDGE.Q, R := FALSE, PV := 2);
    CTRL(
        SP := SP_V, PV := PV_V, KP := 2.0, KI := 0.5, KD := 0.1,
        OUT_MIN := 0.0, OUT_MAX := 100.0, AUTO := TRUE
    );

    TON_Q := T_ON.Q;
    TOF_Q := T_OF.Q;
    TP_Q := T_PL.Q;
    COUNT_V := CNT.CV;
    PID_OUT := CTRL.OUT;

    CASE MODE OF
        1: CASE_OUT := 10;
        2, 3: CASE_OUT := 25;
    ELSE
        CASE_OUT := 99;
    END_CASE;

    K := 1;
    WHILE_SUM := 0;
    WHILE K <= 4 DO
        WHILE_SUM := WHILE_SUM + K;
        K := K + 1;
    END_WHILE;

    END_PROGRAM
    """
    prog = compile_plc_program(st_code)
    rt = VirtualPLCRuntime(prog, scan_period_ms=100.0)

    s1 = rt.step({"TRIG": True, "MODE": 2, "SP_V": 50.0, "PV_V": 30.0})
    assert not s1.variables["TON_Q"]
    assert s1.variables["TOF_Q"]
    assert s1.variables["TP_Q"]
    assert s1.variables["COUNT_V"] == 1
    assert s1.variables["CASE_OUT"] == 25
    assert s1.variables["WHILE_SUM"] == 10
    assert s1.variables["PID_OUT"] > 0.0

    # After 2nd scan (200 ms elapsed), TON fires
    s2 = rt.step({"TRIG": True, "MODE": 2, "SP_V": 50.0, "PV_V": 30.0})
    assert s2.variables["TON_Q"]

    # Drop TRIG -> TOF holds TRUE for 1 scan then clears after 200 ms
    s3 = rt.step({"TRIG": False, "MODE": 9, "SP_V": 50.0, "PV_V": 50.0})
    assert not s3.variables["TON_Q"]
    assert s3.variables["TOF_Q"]
    assert s3.variables["CASE_OUT"] == 99
    s4 = rt.step({"TRIG": False, "MODE": 9, "SP_V": 50.0, "PV_V": 50.0})
    assert not s4.variables["TOF_Q"]


def test_plc_estop_fault_injection_deenergizes_within_one_scan() -> None:
    prog = compile_plc_program(DEFAULT_BIOPHARMA_ST, DEFAULT_BIOPHARMA_LADDER)
    faults = [FaultSpec(tag="ESTOP_OK", mode="stuck_at", value=0.0, start_scan=3)]
    rt = VirtualPLCRuntime(prog, scan_period_ms=100.0, faults=faults)

    nominal = {
        "ESTOP_OK": True,
        "DOOR_CLOSED": True,
        "GRADE_A_DP_OK": True,
        "CIP_CMD": False,
        "SIP_CMD": False,
        "VAC_CMD": True,
        "HEATER_CMD": True,
        "TRANSFER_CMD": False,
        "TEMP_SAFE": True,
        "CONDENSER_READY": True,
        "SHELF_SP_C": -10.0,
        "SHELF_PV_C": -18.0,
    }
    s1 = rt.step(nominal)
    assert s1.variables["VACUUM_PUMP_OUT"]
    assert s1.variables["SHELF_HEATER_OUT"]
    assert s1.variables["HEATER_DUTY_PCT"] > 0.0

    rt.step(nominal)
    s3 = rt.step(nominal)
    assert "ESTOP_OK:stuck_at" in s3.active_faults
    assert not s3.variables["VACUUM_PUMP_OUT"]
    assert not s3.variables["SHELF_HEATER_OUT"]
    assert not s3.variables["CIP_VALVE_OUT"]
    assert not s3.variables["SIP_STEAM_OUT"]
    assert s3.variables["HEATER_DUTY_PCT"] == 0.0
    assert s3.variables["ALARM_CODE"] == 900


def test_isa88_packml_transitions_and_sip_f0_sterility() -> None:
    # Analytical check: constant 121.1 C for 15.0 min must yield F0 == 15.000 min exactly
    t = np.linspace(0.0, 15.0, 31)
    temp = np.full_like(t, 121.1)
    assert abs(integrate_sip_lethality_f0(t, temp) - 15.0) < 1e-6

    sip = simulate_sip_sterilization(hold_temp_c=122.5, hold_minutes=20.0)
    assert sip["sterile_passed"]
    assert sip["f0_minutes"] > 20.0

    sm = PackMLStateMachine("LYO_UNIT")
    assert sm.transition(PackMLState.STARTING) == PackMLState.STARTING
    with pytest.raises(CryoTiterError):
        sm.transition(PackMLState.COMPLETE)  # Illegal direct jump from STARTING -> COMPLETE

    ctrl = ISA88BatchController("PROC_MAB")
    res = ctrl.execute_preparation_sequence(plc_interlocks_verified=True)
    assert res["final_state"] == PackMLState.COMPLETE.value

    ctrl_fail = ISA88BatchController("PROC_UNSAFE")
    with pytest.raises(SafetyInterlockError):
        ctrl_fail.execute_preparation_sequence(plc_interlocks_verified=False)

    ctrl_cold = ISA88BatchController("PROC_COLD_SIP")
    with pytest.raises(SafetyInterlockError):
        ctrl_cold.execute_preparation_sequence(
            plc_interlocks_verified=True, sip_hold_temp_c=112.0, sip_hold_min=5.0
        )


def test_plc_ladder_latch_unlatch_and_dead_rung_detection() -> None:
    st_src = """
    PROGRAM LatchTest
    VAR_INPUT
        SET_BTN : BOOL := FALSE;
        RST_BTN : BOOL := FALSE;
        CLK_IN : BOOL := FALSE;
    END_VAR
    VAR_OUTPUT
        LATCH_OUT : BOOL := FALSE;
        DEAD_OUT : BOOL := FALSE;
        FALL_SEEN : BOOL := FALSE;
        DOWN_CV : INT := 0;
        MOD_RES : INT := 0;
    END_VAR
    VAR
        FE : F_TRIG;
        DCNT : CTD;
    END_VAR
    FE(CLK := CLK_IN);
    FALL_SEEN := FE.Q;
    DCNT(CD := FE.Q, LD := SET_BTN, PV := 3);
    DOWN_CV := DCNT.CV;
    MOD_RES := (17 MOD 5);
    END_PROGRAM
    """
    ld_src = (
        "RUNG R_LATCH: XIC(SET_BTN) -> OTL(LATCH_OUT)\n"
        "RUNG R_UNLATCH: XIC(RST_BTN) -> OTU(LATCH_OUT)\n"
        "RUNG R_DEAD: XIC(SET_BTN) & XIO(SET_BTN) -> OTE(DEAD_OUT)\n"
    )
    prog = compile_plc_program(st_src, ld_src)
    rt = VirtualPLCRuntime(prog, scan_period_ms=100.0)
    s1 = rt.step({"SET_BTN": True, "RST_BTN": False, "CLK_IN": True})
    assert s1.variables["LATCH_OUT"] is True
    assert s1.variables["DOWN_CV"] == 3
    assert s1.variables["MOD_RES"] == 2

    # Release SET_BTN -> OTL latch holds TRUE; falling edge on CLK_IN decrements CTD
    s2 = rt.step({"SET_BTN": False, "RST_BTN": False, "CLK_IN": False})
    assert s2.variables["LATCH_OUT"] is True
    assert s2.variables["FALL_SEEN"] is True
    assert s2.variables["DOWN_CV"] == 2

    # Press RST_BTN -> OTU clears latch
    s3 = rt.step({"SET_BTN": False, "RST_BTN": True, "CLK_IN": False})
    assert s3.variables["LATCH_OUT"] is False

    # Formal verifier detects unsatisfiable R_DEAD rung
    ver = verify_safety_interlocks(prog, ("SET_BTN", "RST_BTN", "CLK_IN"), invariants=[])
    assert "R_DEAD" in ver.dead_rungs


def test_plc_sensor_drift_and_bias_fault_injection() -> None:
    prog = compile_plc_program(DEFAULT_BIOPHARMA_ST, DEFAULT_BIOPHARMA_LADDER)
    faults = [
        FaultSpec(tag="SHELF_PV_C", mode="linear_drift", value=2.5, start_scan=2),
        FaultSpec(tag="CHAMBER_DP_PA", mode="bias_offset", value=-5.0, start_scan=1),
    ]
    rt = VirtualPLCRuntime(prog, scan_period_ms=100.0, faults=faults)
    base = {"ESTOP_OK": True, "SHELF_PV_C": -20.0, "CHAMBER_DP_PA": 18.0}
    s1 = rt.step(base)
    s2 = rt.step(base)
    s3 = rt.step(base)
    assert abs(s1.variables["CHAMBER_DP_PA"] - 13.0) < 1e-6
    assert abs(s2.variables["SHELF_PV_C"] - (-20.0)) < 1e-6
    assert abs(s3.variables["SHELF_PV_C"] - (-17.5)) < 1e-6
