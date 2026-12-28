"""Example 03: IEC 61131-3 ST + Ladder Formal Verification, Fault Injection & ISA-88 SIP.

Demonstrates:
    - Compiling IEC 61131-3 Structured Text & Ladder Logic rungs in pure Python
    - Exhaustive 2^10 (1,024-state) formal safety-interlock model checking
    - Catching CIP/SIP mutual-exclusion & E-Stop bugs with counterexample witnesses
    - Deterministic OB1 scan-cycle runtime with mid-run E-Stop fault injection
    - ANSI/ISA-88.01 PackML CIP/SIP preparation and thermal F_0 lethality verification.
"""

from __future__ import annotations

from cryo_titer.ascii_viz import render_ladder_diagram_ascii
from cryo_titer.control_isa88 import ISA88BatchController
from cryo_titer.plc_compiler import compile_plc_program, verify_safety_interlocks
from cryo_titer.plc_runtime import (
    DEFAULT_BIOPHARMA_LADDER,
    DEFAULT_BIOPHARMA_ST,
    FaultSpec,
    SAFETY_BOOLEAN_INPUTS,
    UNSAFE_DEMO_LADDER,
    VirtualPLCRuntime,
)


def main() -> None:
    print("=== EXAMPLE 03: IEC 61131-3 PLC FORMAL SAFETY & ISA-88 SIP ===")
    safe_prog = compile_plc_program(DEFAULT_BIOPHARMA_ST, DEFAULT_BIOPHARMA_LADDER)
    safe_verif = verify_safety_interlocks(safe_prog, SAFETY_BOOLEAN_INPUTS)
    print(
        f"  Safe PLC Proof  : PASS={safe_verif.passed} "
        f"({safe_verif.states_checked} states x {safe_verif.invariants_checked} invariants)"
    )

    unsafe_prog = compile_plc_program(DEFAULT_BIOPHARMA_ST, UNSAFE_DEMO_LADDER)
    unsafe_verif = verify_safety_interlocks(unsafe_prog, SAFETY_BOOLEAN_INPUTS)
    print(f"  Unsafe PLC Audit: PASS={unsafe_verif.passed}, violations={len(unsafe_verif.violations)}")
    first = unsafe_verif.violations[0]
    print(f"  Counterexample  : {first['invariant_id']} -> inputs={first['counterexample_inputs']}")
    print("")

    # Inject hardware E-Stop trip at scan 5
    rt = VirtualPLCRuntime(
        safe_prog,
        scan_period_ms=100.0,
        faults=[FaultSpec(tag="ESTOP_OK", mode="stuck_at", value=0.0, start_scan=5)],
    )
    nominal_io = {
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
    for _ in range(4):
        snap_ok = rt.step(nominal_io)
    print("--- Normal Scan #4 (Pre-Fault) ---")
    print(render_ladder_diagram_ascii(safe_prog.ladder_rungs, snap_ok.variables, snap_ok.rung_states))
    snap_trip = rt.step(nominal_io)
    print("")
    print("--- Fault Scan #5 (E-Stop Tripped -> Immediate Fail-Safe De-Energization) ---")
    print(
        render_ladder_diagram_ascii(
            safe_prog.ladder_rungs, snap_trip.variables, snap_trip.rung_states
        )
    )
    print(
        f"  ALARM_CODE={snap_trip.variables['ALARM_CODE']} | "
        f"HEATER_DUTY={snap_trip.variables['HEATER_DUTY_PCT']:.1f}%"
    )
    print("")

    isa = ISA88BatchController(procedure_name="PROC_MAB_LYO")
    isa_res = isa.execute_preparation_sequence(plc_interlocks_verified=safe_verif.passed)
    print(
        f"  ISA-88 PackML   : state={isa_res['final_state']} | "
        f"SIP F0={isa_res['sip']['f0_minutes']:.2f} min (pass={isa_res['sip']['sterile_passed']})"
    )


if __name__ == "__main__":
    main()
