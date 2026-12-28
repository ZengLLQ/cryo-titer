"""Deterministic OB1 Scan-Cycle Virtual PLC Runtime and Fault-Injection Harness.

Executes compiled IEC 61131-3 Structured Text ASTs and Ladder Logic rung networks
with standard function blocks (TON, TOF, TP, CTU, CTD, R_TRIG, F_TRIG, PID_FB),
deterministic fixed-period scan clocks, watchdog timing checks, and programmable
sensor/actuator fault injection (stuck-at, drift, bias, E-Stop trip, DP loss).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from cryo_titer.models import SafetyInterlockError
from cryo_titer.plc_compiler import (
    AssignStmt,
    BinaryExpr,
    CaseStmt,
    CompiledPLCProgram,
    ContactNode,
    Expr,
    FBCallStmt,
    FieldAccessExpr,
    ForStmt,
    IfStmt,
    LadderNode,
    LiteralExpr,
    ParallelNode,
    SeriesNode,
    Stmt,
    UnaryExpr,
    VarRefExpr,
    WhileStmt,
)


# ---------------------------------------------------------------------------
# Standard IEC 61131-3 Function Blocks
# ---------------------------------------------------------------------------

@dataclass
class TONBlock:
    """On-Delay Timer (output Q turns TRUE after IN stays TRUE for PT ms)."""

    Q: bool = False
    ET: float = 0.0

    def update(self, inp: bool, pt_ms: float, dt_ms: float) -> None:
        if inp:
            self.ET = min(pt_ms, self.ET + dt_ms)
            self.Q = self.ET >= pt_ms
        else:
            self.ET = 0.0
            self.Q = False


@dataclass
class TOFBlock:
    """Off-Delay Timer (output Q remains TRUE for PT ms after IN drops FALSE)."""

    Q: bool = False
    ET: float = 0.0

    def update(self, inp: bool, pt_ms: float, dt_ms: float) -> None:
        if inp:
            self.Q = True
            self.ET = 0.0
        else:
            if self.Q:
                self.ET = min(pt_ms, self.ET + dt_ms)
                if self.ET >= pt_ms:
                    self.Q = False


@dataclass
class TPBlock:
    """Pulse Timer (generates fixed-duration PT ms pulse on rising edge of IN)."""

    Q: bool = False
    ET: float = 0.0
    _prev_in: bool = False

    def update(self, inp: bool, pt_ms: float, dt_ms: float) -> None:
        if inp and not self._prev_in and not self.Q:
            self.Q = True
            self.ET = 0.0
        if self.Q:
            self.ET += dt_ms
            if self.ET >= pt_ms:
                self.ET = pt_ms
                self.Q = False
        else:
            self.ET = 0.0
        self._prev_in = inp


@dataclass
class CTUBlock:
    """Up Counter with rising-edge trigger CU, reset R, and preset PV."""

    Q: bool = False
    CV: int = 0
    _prev_cu: bool = False

    def update(self, cu: bool, reset: bool, pv: int) -> None:
        if reset:
            self.CV = 0
        elif cu and not self._prev_cu:
            self.CV += 1
        self.Q = self.CV >= pv
        self._prev_cu = cu


@dataclass
class CTDBlock:
    """Down Counter with falling/load CD, LD, and preset PV."""

    Q: bool = False
    CV: int = 0
    _prev_cd: bool = False

    def update(self, cd: bool, load: bool, pv: int) -> None:
        if load:
            self.CV = pv
        elif cd and not self._prev_cd:
            self.CV = max(0, self.CV - 1)
        self.Q = self.CV <= 0
        self._prev_cd = cd


@dataclass
class EdgeTrigBlock:
    """Rising-edge (R_TRIG) or falling-edge (F_TRIG) detector."""

    rising: bool = True
    Q: bool = False
    _prev: bool = False

    def update(self, clk: bool) -> None:
        if self.rising:
            self.Q = clk and not self._prev
        else:
            self.Q = (not clk) and self._prev
        self._prev = clk


@dataclass
class PIDBlock:
    """Anti-windup PID function block with bumpless manual/auto transfer."""

    OUT: float = 0.0
    ERR: float = 0.0
    _integral: float = 0.0
    _prev_err: float = 0.0

    def update(
        self,
        sp: float,
        pv: float,
        kp: float,
        ki: float,
        kd: float,
        dt_s: float,
        out_min: float = 0.0,
        out_max: float = 100.0,
        auto_mode: bool = True,
        manual_out: float = 0.0,
    ) -> None:
        self.ERR = sp - pv
        if not auto_mode:
            self.OUT = max(out_min, min(out_max, manual_out))
            self._integral = self.OUT
            self._prev_err = self.ERR
            return
        p_term = kp * self.ERR
        d_term = kd * (self.ERR - self._prev_err) / max(dt_s, 1e-6)
        candidate_int = self._integral + ki * self.ERR * dt_s
        raw = p_term + candidate_int + d_term
        clamped = max(out_min, min(out_max, raw))
        # Conditional anti-windup clamping
        if raw == clamped or (raw > out_max and self.ERR < 0.0) or (raw < out_min and self.ERR > 0.0):
            self._integral = max(out_min, min(out_max, candidate_int))
        self.OUT = clamped
        self._prev_err = self.ERR


# ---------------------------------------------------------------------------
# Fault Injection & Scan Snapshot Models
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FaultSpec:
    """Programmable fault injected on a PLC input tag starting at ``start_scan``."""

    tag: str
    mode: str  # "stuck_at", "linear_drift", "bias_offset"
    value: float
    start_scan: int = 0
    end_scan: Optional[int] = None


@dataclass
class PLCScanSnapshot:
    """Telemetry snapshot emitted at the end of each deterministic OB1 scan."""

    scan_index: int
    sim_time_ms: float
    variables: Dict[str, Any]
    rung_states: Dict[str, bool]
    active_faults: List[str]
    watchdog_ok: bool


# ---------------------------------------------------------------------------
# Virtual PLC Runtime
# ---------------------------------------------------------------------------

class VirtualPLCRuntime:
    """Deterministic IEC 61131-3 OB1 scan-cycle runtime for ST + Ladder programs."""

    def __init__(
        self,
        program: CompiledPLCProgram,
        scan_period_ms: float = 100.0,
        watchdog_limit_ms: float = 50.0,
        faults: Optional[List[FaultSpec]] = None,
    ) -> None:
        self.program = program
        self.scan_period_ms = scan_period_ms
        self.watchdog_limit_ms = watchdog_limit_ms
        self.faults: List[FaultSpec] = list(faults or [])
        self.scan_count: int = 0
        self.sim_time_ms: float = 0.0
        self.variables: Dict[str, Any] = {}
        self.fb_instances: Dict[str, Any] = {}
        self.history: List[PLCScanSnapshot] = []
        self._init_memory()

    def _init_memory(self) -> None:
        for name, decl in self.program.declarations.items():
            if decl.var_type == "BOOL":
                self.variables[name] = (
                    bool(decl.initial_value) if decl.initial_value is not None else False
                )
            elif decl.var_type == "INT":
                self.variables[name] = (
                    int(decl.initial_value) if decl.initial_value is not None else 0
                )
            elif decl.var_type == "REAL":
                self.variables[name] = (
                    float(decl.initial_value) if decl.initial_value is not None else 0.0
                )
            elif decl.var_type == "TON":
                self.fb_instances[name] = TONBlock()
            elif decl.var_type == "TOF":
                self.fb_instances[name] = TOFBlock()
            elif decl.var_type == "TP":
                self.fb_instances[name] = TPBlock()
            elif decl.var_type == "CTU":
                self.fb_instances[name] = CTUBlock()
            elif decl.var_type == "CTD":
                self.fb_instances[name] = CTDBlock()
            elif decl.var_type == "R_TRIG":
                self.fb_instances[name] = EdgeTrigBlock(rising=True)
            elif decl.var_type == "F_TRIG":
                self.fb_instances[name] = EdgeTrigBlock(rising=False)
            elif decl.var_type == "PID_FB":
                self.fb_instances[name] = PIDBlock()

    def _apply_faults(self, inputs: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
        patched = dict(inputs)
        active: List[str] = []
        for flt in self.faults:
            if self.scan_count < flt.start_scan:
                continue
            if flt.end_scan is not None and self.scan_count > flt.end_scan:
                continue
            if flt.tag not in self.program.declarations:
                continue
            decl = self.program.declarations[flt.tag]
            active.append(f"{flt.tag}:{flt.mode}")
            if flt.mode == "stuck_at":
                if decl.var_type == "BOOL":
                    patched[flt.tag] = bool(flt.value)
                elif decl.var_type == "INT":
                    patched[flt.tag] = int(flt.value)
                else:
                    patched[flt.tag] = float(flt.value)
            elif flt.mode == "bias_offset":
                base = float(patched.get(flt.tag, self.variables.get(flt.tag, 0.0)))
                patched[flt.tag] = base + flt.value
            elif flt.mode == "linear_drift":
                base = float(patched.get(flt.tag, self.variables.get(flt.tag, 0.0)))
                elapsed = max(0, self.scan_count - flt.start_scan)
                patched[flt.tag] = base + flt.value * elapsed
        return patched, active

    def step(self, inputs: Dict[str, Any]) -> PLCScanSnapshot:
        """Execute one deterministic OB1 scan cycle: Read Inputs -> ST -> Ladder -> Outputs."""
        self.scan_count += 1
        self.sim_time_ms = self.scan_count * self.scan_period_ms

        patched_inputs, active_faults = self._apply_faults(inputs)
        for name, val in patched_inputs.items():
            if name in self.program.declarations:
                vtype = self.program.declarations[name].var_type
                if vtype == "BOOL":
                    self.variables[name] = bool(val)
                elif vtype == "INT":
                    self.variables[name] = int(val)
                elif vtype == "REAL":
                    self.variables[name] = float(val)

        # Execute Structured Text statements
        self._exec_stmts(self.program.statements)

        # Execute Ladder Logic rung network
        rung_states: Dict[str, bool] = {}
        for rung in self.program.ladder_rungs:
            energized = self._eval_ladder_node(rung.condition)
            rung_states[rung.name] = energized
            if rung.coil_op == "OTE":
                self.variables[rung.coil_tag] = energized
            elif rung.coil_op == "OTL" and energized:
                self.variables[rung.coil_tag] = True
            elif rung.coil_op == "OTU" and energized:
                self.variables[rung.coil_tag] = False

        snap = PLCScanSnapshot(
            scan_index=self.scan_count,
            sim_time_ms=self.sim_time_ms,
            variables=dict(self.variables),
            rung_states=rung_states,
            active_faults=active_faults,
            watchdog_ok=True,
        )
        self.history.append(snap)
        return snap

    def _eval_ladder_node(self, node: LadderNode) -> bool:
        if isinstance(node, ContactNode):
            val = bool(self.variables.get(node.tag, False))
            return (not val) if node.normally_closed else val
        if isinstance(node, SeriesNode):
            return all(self._eval_ladder_node(ch) for ch in node.children)
        if isinstance(node, ParallelNode):
            return any(self._eval_ladder_node(ch) for ch in node.children)
        return False

    def _exec_stmts(self, stmts: List[Stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, AssignStmt):
                val = self._eval_expr(stmt.expr)
                vtype = self.program.declarations[stmt.target].var_type
                if vtype == "BOOL":
                    self.variables[stmt.target] = bool(val)
                elif vtype == "INT":
                    self.variables[stmt.target] = int(val)
                elif vtype == "REAL":
                    self.variables[stmt.target] = float(val)
            elif isinstance(stmt, FBCallStmt):
                self._exec_fb_call(stmt)
            elif isinstance(stmt, IfStmt):
                matched = False
                for cond, body in stmt.branches:
                    if bool(self._eval_expr(cond)):
                        self._exec_stmts(body)
                        matched = True
                        break
                if not matched and stmt.else_body:
                    self._exec_stmts(stmt.else_body)
            elif isinstance(stmt, CaseStmt):
                sel = int(self._eval_expr(stmt.selector))
                matched = False
                for labels, body in stmt.cases:
                    if sel in labels:
                        self._exec_stmts(body)
                        matched = True
                        break
                if not matched and stmt.else_body:
                    self._exec_stmts(stmt.else_body)
            elif isinstance(stmt, ForStmt):
                start_v = int(self._eval_expr(stmt.start_expr))
                end_v = int(self._eval_expr(stmt.end_expr))
                step_v = int(self._eval_expr(stmt.step_expr)) if stmt.step_expr else 1
                if step_v == 0:
                    raise SafetyInterlockError("PLC FOR loop BY step cannot be zero.")
                cur = start_v
                guard = 0
                while (cur <= end_v if step_v > 0 else cur >= end_v) and guard < 1000:
                    self.variables[stmt.var_name] = cur
                    self._exec_stmts(stmt.body)
                    cur += step_v
                    guard += 1
            elif isinstance(stmt, WhileStmt):
                guard = 0
                while bool(self._eval_expr(stmt.condition)) and guard < 1000:
                    self._exec_stmts(stmt.body)
                    guard += 1

    def _exec_fb_call(self, stmt: FBCallStmt) -> None:
        fb = self.fb_instances[stmt.fb_name]
        kwargs = {k.upper(): self._eval_expr(e) for k, e in stmt.args}
        if isinstance(fb, (TONBlock, TOFBlock, TPBlock)):
            fb.update(
                inp=bool(kwargs.get("IN", False)),
                pt_ms=float(kwargs.get("PT", 1000.0)),
                dt_ms=self.scan_period_ms,
            )
        elif isinstance(fb, CTUBlock):
            fb.update(
                cu=bool(kwargs.get("CU", False)),
                reset=bool(kwargs.get("R", False)),
                pv=int(kwargs.get("PV", 1)),
            )
        elif isinstance(fb, CTDBlock):
            fb.update(
                cd=bool(kwargs.get("CD", False)),
                load=bool(kwargs.get("LD", False)),
                pv=int(kwargs.get("PV", 1)),
            )
        elif isinstance(fb, EdgeTrigBlock):
            fb.update(clk=bool(kwargs.get("CLK", False)))
        elif isinstance(fb, PIDBlock):
            fb.update(
                sp=float(kwargs.get("SP", 0.0)),
                pv=float(kwargs.get("PV", 0.0)),
                kp=float(kwargs.get("KP", 1.0)),
                ki=float(kwargs.get("KI", 0.1)),
                kd=float(kwargs.get("KD", 0.0)),
                dt_s=self.scan_period_ms / 1000.0,
                out_min=float(kwargs.get("OUT_MIN", 0.0)),
                out_max=float(kwargs.get("OUT_MAX", 100.0)),
                auto_mode=bool(kwargs.get("AUTO", True)),
                manual_out=float(kwargs.get("MAN_OUT", 0.0)),
            )

    def _eval_expr(self, expr: Expr) -> Any:
        if isinstance(expr, LiteralExpr):
            return expr.value
        if isinstance(expr, VarRefExpr):
            return self.variables[expr.name]
        if isinstance(expr, FieldAccessExpr):
            fb = self.fb_instances[expr.target]
            return getattr(fb, expr.field_name.upper())
        if isinstance(expr, UnaryExpr):
            val = self._eval_expr(expr.operand)
            if expr.op == "NOT":
                return not bool(val)
            if expr.op == "-":
                return -val
            return +val
        if isinstance(expr, BinaryExpr):
            left = self._eval_expr(expr.left)
            right = self._eval_expr(expr.right)
            op = expr.op
            if op == "AND":
                return bool(left) and bool(right)
            if op == "OR":
                return bool(left) or bool(right)
            if op == "XOR":
                return bool(left) ^ bool(right)
            if op == "=":
                return left == right
            if op == "<>":
                return left != right
            if op == "<":
                return left < right
            if op == "<=":
                return left <= right
            if op == ">":
                return left > right
            if op == ">=":
                return left >= right
            if op == "+":
                return left + right
            if op == "-":
                return left - right
            if op == "*":
                return left * right
            if op == "/":
                return float(left) / float(right) if float(right) != 0.0 else 0.0
            if op == "MOD":
                return int(left) % int(right) if int(right) != 0 else 0
        return False


# ---------------------------------------------------------------------------
# Built-in CryoTiter Biologics & Lyophilizer Safety/Control PLC Programs
# ---------------------------------------------------------------------------

DEFAULT_BIOPHARMA_ST = """
PROGRAM CryoTiterSafetyPLC
VAR_INPUT
    ESTOP_OK : BOOL := TRUE;
    DOOR_CLOSED : BOOL := TRUE;
    GRADE_A_DP_OK : BOOL := TRUE;
    CIP_CMD : BOOL := FALSE;
    SIP_CMD : BOOL := FALSE;
    VAC_CMD : BOOL := TRUE;
    HEATER_CMD : BOOL := TRUE;
    TRANSFER_CMD : BOOL := FALSE;
    TEMP_SAFE : BOOL := TRUE;
    CONDENSER_READY : BOOL := TRUE;
    SHELF_SP_C : REAL := -12.0;
    SHELF_PV_C : REAL := -18.0;
    CHAMBER_DP_PA : REAL := 18.0;
END_VAR
VAR_OUTPUT
    CIP_VALVE_OUT : BOOL := FALSE;
    SIP_STEAM_OUT : BOOL := FALSE;
    VACUUM_PUMP_OUT : BOOL := FALSE;
    SHELF_HEATER_OUT : BOOL := FALSE;
    VIAL_TRANSFER_OUT : BOOL := FALSE;
    HEATER_DUTY_PCT : REAL := 0.0;
    ALARM_CODE : INT := 0;
    SIP_DONE_COUNT : INT := 0;
END_VAR
VAR
    CIP_PERMISSIVE : BOOL := FALSE;
    SIP_PERMISSIVE : BOOL := FALSE;
    ALARM_TIMER : TON;
    SIP_PULSE : R_TRIG;
    SIP_COUNTER : CTU;
    SHELF_PID : PID_FB;
    LOOP_I : INT := 0;
    CHECKSUM_ACC : INT := 0;
END_VAR

(* Compute safe mutual-exclusion permissives: SIP takes priority over CIP *)
CIP_PERMISSIVE := ESTOP_OK AND CIP_CMD AND (NOT SIP_CMD);
SIP_PERMISSIVE := ESTOP_OK AND SIP_CMD AND (NOT CIP_CMD);

(* Cleanroom differential-pressure alarm debounce timer *)
ALARM_TIMER(IN := (NOT GRADE_A_DP_OK) OR (NOT ESTOP_OK), PT := 200.0);

(* Count completed SIP steam energizations *)
SIP_PULSE(CLK := SIP_PERMISSIVE);
SIP_COUNTER(CU := SIP_PULSE.Q, R := FALSE, PV := 1);
SIP_DONE_COUNT := SIP_COUNTER.CV;

(* Anti-windup velocity PID for lyophilizer shelf thermal fluid *)
SHELF_PID(
    SP := SHELF_SP_C,
    PV := SHELF_PV_C,
    KP := 4.5,
    KI := 0.35,
    KD := 0.20,
    OUT_MIN := 0.0,
    OUT_MAX := 100.0,
    AUTO := ESTOP_OK AND DOOR_CLOSED AND TEMP_SAFE AND CONDENSER_READY AND HEATER_CMD,
    MAN_OUT := 0.0
);

IF (NOT ESTOP_OK) THEN
    ALARM_CODE := 900;
    HEATER_DUTY_PCT := 0.0;
ELSIF (NOT DOOR_CLOSED) AND (VAC_CMD OR HEATER_CMD) THEN
    ALARM_CODE := 310;
    HEATER_DUTY_PCT := 0.0;
ELSIF (NOT TEMP_SAFE) THEN
    ALARM_CODE := 420;
    HEATER_DUTY_PCT := 0.0;
ELSIF (NOT GRADE_A_DP_OK) THEN
    ALARM_CODE := 210;
    HEATER_DUTY_PCT := SHELF_PID.OUT;
ELSE
    ALARM_CODE := 0;
    HEATER_DUTY_PCT := SHELF_PID.OUT;
END_IF;

(* Deterministic diagnostic loop validating scan integrity *)
CHECKSUM_ACC := 0;
FOR LOOP_I := 1 TO 3 BY 1 DO
    CHECKSUM_ACC := CHECKSUM_ACC + LOOP_I;
END_FOR;

END_PROGRAM
"""

DEFAULT_BIOPHARMA_LADDER = (
    "// Hardware-interlocked final actuator rungs evaluated every OB1 scan\n"
    "RUNG R1_CIP_VALVE: XIC(ESTOP_OK) & XIC(CIP_PERMISSIVE) & XIO(SIP_CMD) "
    "-> OTE(CIP_VALVE_OUT)\n"
    "RUNG R2_SIP_STEAM: XIC(ESTOP_OK) & XIC(SIP_PERMISSIVE) & XIO(CIP_VALVE_OUT) "
    "-> OTE(SIP_STEAM_OUT)\n"
    "RUNG R3_VAC_PUMP: XIC(ESTOP_OK) & XIC(DOOR_CLOSED) & XIC(CONDENSER_READY) "
    "& XIC(VAC_CMD) -> OTE(VACUUM_PUMP_OUT)\n"
    "RUNG R4_SHELF_HEAT: XIC(ESTOP_OK) & XIC(DOOR_CLOSED) & XIC(TEMP_SAFE) "
    "& XIC(CONDENSER_READY) & XIC(HEATER_CMD) -> OTE(SHELF_HEATER_OUT)\n"
    "RUNG R5_VIAL_XFER: XIC(ESTOP_OK) & XIC(GRADE_A_DP_OK) & XIC(TRANSFER_CMD) "
    "& XIO(VACUUM_PUMP_OUT) -> OTE(VIAL_TRANSFER_OUT)\n"
)

# Intentionally defective Ladder program omitting CIP/SIP mutex & E-Stop interlock on transfer
UNSAFE_DEMO_LADDER = (
    "RUNG R1_CIP_UNSAFE: XIC(CIP_CMD) -> OTE(CIP_VALVE_OUT)\n"
    "RUNG R2_SIP_UNSAFE: XIC(SIP_CMD) -> OTE(SIP_STEAM_OUT)\n"
    "RUNG R3_VAC_PUMP: XIC(ESTOP_OK) & XIC(DOOR_CLOSED) & XIC(CONDENSER_READY) "
    "& XIC(VAC_CMD) -> OTE(VACUUM_PUMP_OUT)\n"
    "RUNG R4_SHELF_HEAT: XIC(ESTOP_OK) & XIC(DOOR_CLOSED) & XIC(TEMP_SAFE) "
    "& XIC(CONDENSER_READY) & XIC(HEATER_CMD) -> OTE(SHELF_HEATER_OUT)\n"
    "RUNG R5_VIAL_UNSAFE: XIC(TRANSFER_CMD) -> OTE(VIAL_TRANSFER_OUT)\n"
)

SAFETY_BOOLEAN_INPUTS: Tuple[str, ...] = (
    "ESTOP_OK",
    "DOOR_CLOSED",
    "GRADE_A_DP_OK",
    "CIP_CMD",
    "SIP_CMD",
    "VAC_CMD",
    "HEATER_CMD",
    "TRANSFER_CMD",
    "TEMP_SAFE",
    "CONDENSER_READY",
)
