"""IEC 61131-3 Structured Text & Ladder Logic Compiler and Formal Safety Verifier.

Provides a pure-Python front-end and static analyzer for industrial pharmaceutical
PLC programs without external binary dependencies:
    1. Structured Text (ST) Lexer & Recursive-Descent AST Parser:
       Supports PROGRAM/END_PROGRAM, VAR_INPUT/VAR_OUTPUT/VAR declarations
       (BOOL, INT, REAL, TON, TOF, TP, CTU, CTD, R_TRIG, F_TRIG, PID_FB),
       arithmetic/boolean/comparison expressions, IF/ELSIF/ELSE, CASE, FOR,
       WHILE, and named-argument function-block calls.
    2. Ladder Logic (LD) Rung Network Parser:
       Compiles textual rungs (XIC, XIO, series '&', parallel '|', OTE, OTL,
       OTU) into canonical boolean ASTs for deterministic evaluation and ASCII
       contact-diagram visualization.
    3. Formal Exhaustive Safety-Interlock Verifier:
       Enumerates all 2^K combinations of discrete safety inputs over the
       compiled ST + Ladder program to mathematically prove critical GMP safety
       invariants (hardware E-Stop dominance, CIP/SIP steam mutual exclusion,
       Grade-A cleanroom differential pressure gating, lyophilizer door/vacuum
       interlock) and emits exact counterexample witnesses when violated.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from cryo_titer.models import PLCCompileError

# Supported IEC 61131-3 primitive and standard function-block types
PRIMITIVE_TYPES = {"BOOL", "INT", "REAL"}
FB_TYPES = {"TON", "TOF", "TP", "CTU", "CTD", "R_TRIG", "F_TRIG", "PID_FB"}
ALL_TYPES = PRIMITIVE_TYPES | FB_TYPES

KEYWORDS = {
    "PROGRAM",
    "END_PROGRAM",
    "VAR",
    "VAR_INPUT",
    "VAR_OUTPUT",
    "END_VAR",
    "IF",
    "THEN",
    "ELSIF",
    "ELSE",
    "END_IF",
    "CASE",
    "OF",
    "END_CASE",
    "FOR",
    "TO",
    "BY",
    "DO",
    "END_FOR",
    "WHILE",
    "END_WHILE",
    "AND",
    "OR",
    "XOR",
    "NOT",
    "MOD",
    "TRUE",
    "FALSE",
}


@dataclass(frozen=True)
class Token:
    """Single lexical token from IEC 61131-3 Structured Text source."""

    kind: str
    value: str
    line: int


# ---------------------------------------------------------------------------
# Structured Text AST Nodes
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class VarDecl:
    """Variable or function-block declaration inside a VAR block."""

    name: str
    var_type: str
    section: str  # VAR_INPUT, VAR_OUTPUT, VAR
    initial_value: Optional[Union[bool, int, float]] = None


class Expr:
    """Base class for ST expression AST nodes."""


@dataclass(frozen=True)
class LiteralExpr(Expr):
    value: Union[bool, int, float]


@dataclass(frozen=True)
class VarRefExpr(Expr):
    name: str


@dataclass(frozen=True)
class FieldAccessExpr(Expr):
    target: str
    field_name: str


@dataclass(frozen=True)
class UnaryExpr(Expr):
    op: str
    operand: Expr


@dataclass(frozen=True)
class BinaryExpr(Expr):
    op: str
    left: Expr
    right: Expr


class Stmt:
    """Base class for ST statement AST nodes."""


@dataclass(frozen=True)
class AssignStmt(Stmt):
    target: str
    expr: Expr


@dataclass(frozen=True)
class FBCallStmt(Stmt):
    fb_name: str
    args: List[Tuple[str, Expr]]


@dataclass(frozen=True)
class IfStmt(Stmt):
    branches: List[Tuple[Expr, List[Stmt]]]
    else_body: List[Stmt]


@dataclass(frozen=True)
class CaseStmt(Stmt):
    selector: Expr
    cases: List[Tuple[List[int], List[Stmt]]]
    else_body: List[Stmt]


@dataclass(frozen=True)
class ForStmt(Stmt):
    var_name: str
    start_expr: Expr
    end_expr: Expr
    step_expr: Optional[Expr]
    body: List[Stmt]


@dataclass(frozen=True)
class WhileStmt(Stmt):
    condition: Expr
    body: List[Stmt]


# ---------------------------------------------------------------------------
# Ladder Logic AST Nodes
# ---------------------------------------------------------------------------

class LadderNode:
    """Base class for Ladder Logic contact-network expressions."""


@dataclass(frozen=True)
class ContactNode(LadderNode):
    """Normally open (XIC) or normally closed (XIO) relay contact."""

    tag: str
    normally_closed: bool = False


@dataclass(frozen=True)
class SeriesNode(LadderNode):
    """Series (logical AND) rung connection."""

    children: List[LadderNode]


@dataclass(frozen=True)
class ParallelNode(LadderNode):
    """Parallel (logical OR) rung branch."""

    children: List[LadderNode]


@dataclass(frozen=True)
class LadderRung:
    """Single compiled Ladder Logic rung with coil action."""

    name: str
    condition: LadderNode
    coil_op: str  # OTE, OTL, OTU
    coil_tag: str


@dataclass
class CompiledPLCProgram:
    """Complete compiled IEC 61131-3 Structured Text + Ladder Logic program."""

    name: str
    declarations: Dict[str, VarDecl]
    statements: List[Stmt]
    ladder_rungs: List[LadderRung] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Structured Text Tokenizer & Parser
# ---------------------------------------------------------------------------

_TOKEN_SPEC = [
    ("COMMENT_LINE", r"//[^\n]*"),
    ("COMMENT_BLK", r"\(\*[\s\S]*?\*\)"),
    ("NEWLINE", r"\n"),
    ("SKIP", r"[ \t\r]+"),
    ("ASSIGN", r":="),
    ("NEQ", r"<>"),
    ("LE", r"<="),
    ("GE", r">="),
    ("FLOAT", r"\d+\.\d+"),
    ("INT", r"\d+"),
    ("IDENT", r"[A-Za-z_][A-Za-z0-9_]*"),
    ("OP", r"[+\-*/=<>(),;:.]"),
]
_TOKEN_RE = re.compile("|".join(f"(?P<{k}>{p})" for k, p in _TOKEN_SPEC))


def tokenize_st(source: str) -> List[Token]:
    """Tokenize IEC 61131-3 Structured Text source code."""
    tokens: List[Token] = []
    line = 1
    pos = 0
    length = len(source)
    while pos < length:
        match = _TOKEN_RE.match(source, pos)
        if not match:
            snippet = source[pos:pos + 16].replace("\n", "\\n")
            raise PLCCompileError(f"Unexpected character at line {line}: '{snippet}'")
        kind = match.lastgroup or ""
        text = match.group()
        pos = match.end()
        if kind == "NEWLINE":
            line += 1
            continue
        if kind in ("SKIP", "COMMENT_LINE"):
            continue
        if kind == "COMMENT_BLK":
            line += text.count("\n")
            continue
        if kind == "IDENT":
            upper = text.upper()
            if upper in KEYWORDS:
                tokens.append(Token(upper, upper, line))
            else:
                tokens.append(Token("IDENT", text, line))
        elif kind == "OP":
            tokens.append(Token(text, text, line))
        else:
            tokens.append(Token(kind, text, line))
    tokens.append(Token("EOF", "", line))
    return tokens


class _STParser:
    """Recursive-descent parser for IEC 61131-3 Structured Text."""

    def __init__(self, tokens: List[Token]) -> None:
        self._tokens = tokens
        self._pos = 0

    def _peek(self, offset: int = 0) -> Token:
        idx = min(self._pos + offset, len(self._tokens) - 1)
        return self._tokens[idx]

    def _advance(self) -> Token:
        tok = self._tokens[self._pos]
        if self._pos < len(self._tokens) - 1:
            self._pos += 1
        return tok

    def _expect(self, kind: str) -> Token:
        tok = self._peek()
        if tok.kind != kind:
            raise PLCCompileError(
                f"Line {tok.line}: expected '{kind}', got '{tok.kind}' ('{tok.value}')"
            )
        return self._advance()

    def parse_program(self) -> CompiledPLCProgram:
        self._expect("PROGRAM")
        name_tok = self._expect("IDENT")
        declarations: Dict[str, VarDecl] = {}
        while self._peek().kind in ("VAR", "VAR_INPUT", "VAR_OUTPUT"):
            section = self._advance().kind
            while self._peek().kind != "END_VAR":
                var_tok = self._expect("IDENT")
                self._expect(":")
                type_tok = self._expect("IDENT")
                var_type = type_tok.value.upper()
                if var_type not in ALL_TYPES:
                    raise PLCCompileError(
                        f"Line {type_tok.line}: unknown IEC 61131-3 type '{var_type}'"
                    )
                init_val: Optional[Union[bool, int, float]] = None
                if self._peek().kind == "ASSIGN":
                    self._advance()
                    init_val = self._parse_const_literal()
                self._expect(";")
                if var_tok.value in declarations:
                    raise PLCCompileError(
                        f"Line {var_tok.line}: duplicate variable '{var_tok.value}'"
                    )
                declarations[var_tok.value] = VarDecl(
                    name=var_tok.value,
                    var_type=var_type,
                    section=section,
                    initial_value=init_val,
                )
            self._expect("END_VAR")

        stmts = self._parse_stmt_list({"END_PROGRAM"})
        self._expect("END_PROGRAM")
        return CompiledPLCProgram(
            name=name_tok.value,
            declarations=declarations,
            statements=stmts,
        )

    def _parse_const_literal(self) -> Union[bool, int, float]:
        neg = False
        if self._peek().kind == "-":
            self._advance()
            neg = True
        tok = self._advance()
        if tok.kind == "TRUE":
            return True
        if tok.kind == "FALSE":
            return False
        if tok.kind == "INT":
            val_i = int(tok.value)
            return -val_i if neg else val_i
        if tok.kind == "FLOAT":
            val_f = float(tok.value)
            return -val_f if neg else val_f
        raise PLCCompileError(f"Line {tok.line}: invalid constant initializer '{tok.value}'")

    def _parse_stmt_list(self, terminators: set[str]) -> List[Stmt]:
        stmts: List[Stmt] = []
        while self._peek().kind not in terminators and self._peek().kind != "EOF":
            stmts.append(self._parse_stmt())
        return stmts

    def _parse_stmt(self) -> Stmt:
        tok = self._peek()
        if tok.kind == "IF":
            return self._parse_if()
        if tok.kind == "CASE":
            return self._parse_case()
        if tok.kind == "FOR":
            return self._parse_for()
        if tok.kind == "WHILE":
            return self._parse_while()
        if tok.kind == "IDENT":
            ident = self._advance()
            if self._peek().kind == "ASSIGN":
                self._advance()
                expr = self._parse_expr()
                self._expect(";")
                return AssignStmt(target=ident.value, expr=expr)
            if self._peek().kind == "(":
                self._advance()
                args: List[Tuple[str, Expr]] = []
                while self._peek().kind != ")":
                    arg_name = self._expect("IDENT").value
                    self._expect("ASSIGN")
                    arg_expr = self._parse_expr()
                    args.append((arg_name, arg_expr))
                    if self._peek().kind == ",":
                        self._advance()
                    else:
                        break
                self._expect(")")
                self._expect(";")
                return FBCallStmt(fb_name=ident.value, args=args)
            raise PLCCompileError(
                f"Line {tok.line}: expected ':=' or '(' after identifier '{ident.value}'"
            )
        raise PLCCompileError(f"Line {tok.line}: unexpected statement token '{tok.value}'")

    def _parse_if(self) -> IfStmt:
        self._expect("IF")
        branches: List[Tuple[Expr, List[Stmt]]] = []
        cond = self._parse_expr()
        self._expect("THEN")
        body = self._parse_stmt_list({"ELSIF", "ELSE", "END_IF"})
        branches.append((cond, body))
        while self._peek().kind == "ELSIF":
            self._advance()
            e_cond = self._parse_expr()
            self._expect("THEN")
            e_body = self._parse_stmt_list({"ELSIF", "ELSE", "END_IF"})
            branches.append((e_cond, e_body))
        else_body: List[Stmt] = []
        if self._peek().kind == "ELSE":
            self._advance()
            else_body = self._parse_stmt_list({"END_IF"})
        self._expect("END_IF")
        self._expect(";")
        return IfStmt(branches=branches, else_body=else_body)

    def _parse_case(self) -> CaseStmt:
        self._expect("CASE")
        selector = self._parse_expr()
        self._expect("OF")
        cases: List[Tuple[List[int], List[Stmt]]] = []
        else_body: List[Stmt] = []
        while self._peek().kind not in ("ELSE", "END_CASE"):
            labels: List[int] = []
            while True:
                neg = False
                if self._peek().kind == "-":
                    self._advance()
                    neg = True
                lbl_tok = self._expect("INT")
                lbl_val = -int(lbl_tok.value) if neg else int(lbl_tok.value)
                labels.append(lbl_val)
                if self._peek().kind == ",":
                    self._advance()
                else:
                    break
            self._expect(":")
            body = self._parse_stmt_list({"ELSE", "END_CASE", "INT"})
            # Continue collecting statements unless next looks like `<int>:` or terminator
            while (
                self._peek().kind == "INT"
                and self._peek(1).kind not in (":", ",")
            ):
                body.append(self._parse_stmt())
            cases.append((labels, body))
        if self._peek().kind == "ELSE":
            self._advance()
            else_body = self._parse_stmt_list({"END_CASE"})
        self._expect("END_CASE")
        self._expect(";")
        return CaseStmt(selector=selector, cases=cases, else_body=else_body)

    def _parse_for(self) -> ForStmt:
        self._expect("FOR")
        var_name = self._expect("IDENT").value
        self._expect("ASSIGN")
        start_expr = self._parse_expr()
        self._expect("TO")
        end_expr = self._parse_expr()
        step_expr: Optional[Expr] = None
        if self._peek().kind == "BY":
            self._advance()
            step_expr = self._parse_expr()
        self._expect("DO")
        body = self._parse_stmt_list({"END_FOR"})
        self._expect("END_FOR")
        self._expect(";")
        return ForStmt(
            var_name=var_name,
            start_expr=start_expr,
            end_expr=end_expr,
            step_expr=step_expr,
            body=body,
        )

    def _parse_while(self) -> WhileStmt:
        self._expect("WHILE")
        cond = self._parse_expr()
        self._expect("DO")
        body = self._parse_stmt_list({"END_WHILE"})
        self._expect("END_WHILE")
        self._expect(";")
        return WhileStmt(condition=cond, body=body)

    def _parse_expr(self) -> Expr:
        return self._parse_or()

    def _parse_or(self) -> Expr:
        left = self._parse_and()
        while self._peek().kind in ("OR", "XOR"):
            op = self._advance().kind
            right = self._parse_and()
            left = BinaryExpr(op=op, left=left, right=right)
        return left

    def _parse_and(self) -> Expr:
        left = self._parse_comparison()
        while self._peek().kind == "AND":
            op = self._advance().kind
            right = self._parse_comparison()
            left = BinaryExpr(op=op, left=left, right=right)
        return left

    def _parse_comparison(self) -> Expr:
        left = self._parse_add()
        while self._peek().kind in ("=", "NEQ", "<", "LE", ">", "GE"):
            tok = self._advance()
            op = tok.value
            right = self._parse_add()
            left = BinaryExpr(op=op, left=left, right=right)
        return left

    def _parse_add(self) -> Expr:
        left = self._parse_mul()
        while self._peek().kind in ("+", "-"):
            op = self._advance().kind
            right = self._parse_mul()
            left = BinaryExpr(op=op, left=left, right=right)
        return left

    def _parse_mul(self) -> Expr:
        left = self._parse_unary()
        while self._peek().kind in ("*", "/", "MOD"):
            op = self._advance().kind
            right = self._parse_unary()
            left = BinaryExpr(op=op, left=left, right=right)
        return left

    def _parse_unary(self) -> Expr:
        if self._peek().kind in ("NOT", "-", "+"):
            op = self._advance().kind
            return UnaryExpr(op=op, operand=self._parse_unary())
        return self._parse_primary()

    def _parse_primary(self) -> Expr:
        tok = self._peek()
        if tok.kind == "TRUE":
            self._advance()
            return LiteralExpr(True)
        if tok.kind == "FALSE":
            self._advance()
            return LiteralExpr(False)
        if tok.kind == "INT":
            self._advance()
            return LiteralExpr(int(tok.value))
        if tok.kind == "FLOAT":
            self._advance()
            return LiteralExpr(float(tok.value))
        if tok.kind == "IDENT":
            ident = self._advance()
            if self._peek().kind == ".":
                self._advance()
                fld = self._expect("IDENT").value
                return FieldAccessExpr(target=ident.value, field_name=fld)
            return VarRefExpr(name=ident.value)
        if tok.kind == "(":
            self._advance()
            inner = self._parse_expr()
            self._expect(")")
            return inner
        raise PLCCompileError(f"Line {tok.line}: unexpected expression token '{tok.value}'")


# ---------------------------------------------------------------------------
# Ladder Logic (LD) Parser
# ---------------------------------------------------------------------------

_LADDER_TOK_RE = re.compile(
    r"(?P<SKIP>[ \t]+)|(?P<CONTACT>(?:XIC|XIO)\([A-Za-z_][A-Za-z0-9_]*\))|(?P<OP>[&|()])"
)


def _parse_ladder_expr(expr_text: str, line_no: int) -> LadderNode:
    """Parse boolean series/parallel Ladder Logic contact network."""
    tokens: List[Tuple[str, str]] = []
    pos = 0
    while pos < len(expr_text):
        m = _LADDER_TOK_RE.match(expr_text, pos)
        if not m:
            raise PLCCompileError(
                f"Ladder line {line_no}: invalid token near '{expr_text[pos:pos + 16]}'"
            )
        pos = m.end()
        if m.lastgroup == "SKIP":
            continue
        tokens.append((m.lastgroup or "", m.group()))

    idx = 0

    def parse_parallel() -> LadderNode:
        nonlocal idx
        nodes = [parse_series()]
        while idx < len(tokens) and tokens[idx][1] == "|":
            idx += 1
            nodes.append(parse_series())
        return nodes[0] if len(nodes) == 1 else ParallelNode(nodes)

    def parse_series() -> LadderNode:
        nonlocal idx
        nodes = [parse_atom()]
        while idx < len(tokens) and tokens[idx][1] == "&":
            idx += 1
            nodes.append(parse_atom())
        return nodes[0] if len(nodes) == 1 else SeriesNode(nodes)

    def parse_atom() -> LadderNode:
        nonlocal idx
        if idx >= len(tokens):
            raise PLCCompileError(f"Ladder line {line_no}: unexpected end of rung expression")
        kind, text = tokens[idx]
        if text == "(":
            idx += 1
            inner = parse_parallel()
            if idx >= len(tokens) or tokens[idx][1] != ")":
                raise PLCCompileError(f"Ladder line {line_no}: missing closing ')'")
            idx += 1
            return inner
        if kind == "CONTACT":
            idx += 1
            op = text[:3]
            tag = text[4:-1]
            return ContactNode(tag=tag, normally_closed=(op == "XIO"))
        raise PLCCompileError(f"Ladder line {line_no}: unexpected token '{text}'")

    root = parse_parallel()
    if idx != len(tokens):
        raise PLCCompileError(f"Ladder line {line_no}: trailing tokens in rung expression")
    return root


def parse_ladder_program(source: str) -> List[LadderRung]:
    """Parse textual IEC 61131-3 Ladder Logic rungs.

    Expected line format:
        ``RUNG <name>: <contact_expr> -> OTE|OTL|OTU(<coil_tag>)``
    """
    rungs: List[LadderRung] = []
    rung_re = re.compile(
        r"^RUNG\s+([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(.+?)\s*->\s*(OTE|OTL|OTU)\(([A-Za-z_][A-Za-z0-9_]*)\)$"
    )
    for line_no, raw_line in enumerate(source.splitlines(), start=1):
        line = raw_line.split("//", 1)[0].strip()
        if not line:
            continue
        m = rung_re.match(line)
        if not m:
            raise PLCCompileError(f"Ladder line {line_no}: malformed rung syntax '{line}'")
        name, cond_str, coil_op, coil_tag = m.groups()
        cond_node = _parse_ladder_expr(cond_str, line_no)
        rungs.append(LadderRung(name=name, condition=cond_node, coil_op=coil_op, coil_tag=coil_tag))
    return rungs


def _collect_expr_vars(expr: Expr) -> set[str]:
    """Return all identifier names referenced in an ST expression AST."""
    if isinstance(expr, VarRefExpr):
        return {expr.name}
    if isinstance(expr, FieldAccessExpr):
        return {expr.target}
    if isinstance(expr, UnaryExpr):
        return _collect_expr_vars(expr.operand)
    if isinstance(expr, BinaryExpr):
        return _collect_expr_vars(expr.left) | _collect_expr_vars(expr.right)
    return set()


def _collect_stmt_vars(stmts: Sequence[Stmt]) -> Tuple[set[str], set[str]]:
    """Collect (read_vars, written_vars) across ST statement list."""
    reads: set[str] = set()
    writes: set[str] = set()
    for stmt in stmts:
        if isinstance(stmt, AssignStmt):
            writes.add(stmt.target)
            reads |= _collect_expr_vars(stmt.expr)
        elif isinstance(stmt, FBCallStmt):
            writes.add(stmt.fb_name)
            for _, arg_expr in stmt.args:
                reads |= _collect_expr_vars(arg_expr)
        elif isinstance(stmt, IfStmt):
            for cond, body in stmt.branches:
                reads |= _collect_expr_vars(cond)
                r_b, w_b = _collect_stmt_vars(body)
                reads |= r_b
                writes |= w_b
            r_e, w_e = _collect_stmt_vars(stmt.else_body)
            reads |= r_e
            writes |= w_e
        elif isinstance(stmt, CaseStmt):
            reads |= _collect_expr_vars(stmt.selector)
            for _, body in stmt.cases:
                r_b, w_b = _collect_stmt_vars(body)
                reads |= r_b
                writes |= w_b
            r_e, w_e = _collect_stmt_vars(stmt.else_body)
            reads |= r_e
            writes |= w_e
        elif isinstance(stmt, ForStmt):
            writes.add(stmt.var_name)
            reads |= _collect_expr_vars(stmt.start_expr) | _collect_expr_vars(stmt.end_expr)
            if stmt.step_expr is not None:
                reads |= _collect_expr_vars(stmt.step_expr)
            r_b, w_b = _collect_stmt_vars(stmt.body)
            reads |= r_b
            writes |= w_b
        elif isinstance(stmt, WhileStmt):
            reads |= _collect_expr_vars(stmt.condition)
            r_b, w_b = _collect_stmt_vars(stmt.body)
            reads |= r_b
            writes |= w_b
    return reads, writes


def _collect_ladder_tags(node: LadderNode) -> set[str]:
    if isinstance(node, ContactNode):
        return {node.tag}
    if isinstance(node, (SeriesNode, ParallelNode)):
        tags: set[str] = set()
        for child in node.children:
            tags |= _collect_ladder_tags(child)
        return tags
    return set()


def compile_plc_program(
    st_source: str,
    ladder_source: str = "",
) -> CompiledPLCProgram:
    """Compile IEC 61131-3 Structured Text + optional Ladder Logic with static checks.

    Verifies all referenced variables exist in declarations (or registers Ladder
    I/O tags safely while checking ST strict declaration compliance).
    """
    tokens = tokenize_st(st_source)
    parser = _STParser(tokens)
    program = parser.parse_program()
    if ladder_source.strip():
        program.ladder_rungs = parse_ladder_program(ladder_source)

    declared = set(program.declarations.keys())
    reads, writes = _collect_stmt_vars(program.statements)
    undeclared_st = (reads | writes) - declared
    if undeclared_st:
        names = ", ".join(sorted(undeclared_st))
        raise PLCCompileError(f"Undeclared Structured Text variables: {names}")

    # Check Ladder references against declared symbols
    for rung in program.ladder_rungs:
        for tag in _collect_ladder_tags(rung.condition) | {rung.coil_tag}:
            if tag not in declared:
                raise PLCCompileError(
                    f"Ladder rung '{rung.name}' references undeclared tag '{tag}'"
                )

    # Emit warnings for declared inputs/outputs never read or written
    all_used = reads | writes
    for rung in program.ladder_rungs:
        all_used |= _collect_ladder_tags(rung.condition) | {rung.coil_tag}
    for name, decl in program.declarations.items():
        if name not in all_used and decl.var_type in PRIMITIVE_TYPES:
            program.warnings.append(f"Unused variable '{name}' ({decl.section})")

    return program


# ---------------------------------------------------------------------------
# Formal Static Safety-Interlock Verifier
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SafetyInvariant:
    """Formal boolean safety property verified over all discrete PLC input states."""

    invariant_id: str
    description: str
    predicate: Callable[[Dict[str, Any]], bool]


@dataclass
class VerificationReport:
    """Result of exhaustive formal verification across all 2^K safety input states."""

    passed: bool
    states_checked: int
    invariants_checked: int
    violations: List[Dict[str, Any]]
    dead_rungs: List[str]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize verification report to plain JSON-friendly dictionary."""
        return {
            "passed": self.passed,
            "states_checked": self.states_checked,
            "invariants_checked": self.invariants_checked,
            "violation_count": len(self.violations),
            "violations": self.violations[:5],
            "dead_rungs": self.dead_rungs,
        }


def default_biopharma_invariants() -> List[SafetyInvariant]:
    """Canonical GMP pharmaceutical safety invariants for CryoTiter skids."""
    return [
        SafetyInvariant(
            invariant_id="INV-01-ESTOP-DOMINANCE",
            description="Hardware E-Stop de-energizes all valves, pumps, heaters, and transfer gates.",
            predicate=lambda st: (
                bool(st.get("ESTOP_OK", False))
                or (
                    not bool(st.get("CIP_VALVE_OUT", False))
                    and not bool(st.get("SIP_STEAM_OUT", False))
                    and not bool(st.get("VACUUM_PUMP_OUT", False))
                    and not bool(st.get("SHELF_HEATER_OUT", False))
                    and not bool(st.get("VIAL_TRANSFER_OUT", False))
                )
            ),
        ),
        SafetyInvariant(
            invariant_id="INV-02-CIP-SIP-MUTEX",
            description="Caustic CIP valve and live SIP steam valve can never open simultaneously.",
            predicate=lambda st: not (
                bool(st.get("CIP_VALVE_OUT", False)) and bool(st.get("SIP_STEAM_OUT", False))
            ),
        ),
        SafetyInvariant(
            invariant_id="INV-03-GRADE-A-DP-GATE",
            description=(
                "Sterile vial transfer gate requires verified Grade-A positive "
                "differential pressure."
            ),
            predicate=lambda st: (
                (not bool(st.get("VIAL_TRANSFER_OUT", False)))
                or bool(st.get("GRADE_A_DP_OK", False))
            ),
        ),
        SafetyInvariant(
            invariant_id="INV-04-DOOR-VAC-HEATER",
            description="Chamber vacuum pump and shelf heater require closed lyophilizer door.",
            predicate=lambda st: (
                bool(st.get("DOOR_CLOSED", False))
                or (
                    not bool(st.get("VACUUM_PUMP_OUT", False))
                    and not bool(st.get("SHELF_HEATER_OUT", False))
                )
            ),
        ),
        SafetyInvariant(
            invariant_id="INV-05-COLLAPSE-THERMAL-GUARD",
            description="Shelf heater cannot energize when thermal collapse guard is tripped.",
            predicate=lambda st: (
                (not bool(st.get("SHELF_HEATER_OUT", False)))
                or (bool(st.get("TEMP_SAFE", False)) and bool(st.get("CONDENSER_READY", False)))
            ),
        ),
    ]


def verify_safety_interlocks(
    program: CompiledPLCProgram,
    boolean_inputs: Sequence[str],
    invariants: Optional[Sequence[SafetyInvariant]] = None,
    fixed_numeric_inputs: Optional[Dict[str, float]] = None,
) -> VerificationReport:
    """Exhaustively model-check all 2^K discrete safety states of a compiled PLC program.

    Executes the compiled ST + Ladder logic cleanly from reset state on every truth-table
    assignment of ``boolean_inputs`` (2 scans per assignment to capture latches/interlocks)
    and verifies every safety invariant, recording concrete counterexample witnesses.
    """
    from cryo_titer.plc_runtime import VirtualPLCRuntime

    checks = list(invariants) if invariants is not None else default_biopharma_invariants()
    numeric_defaults = dict(fixed_numeric_inputs or {})
    violations: List[Dict[str, Any]] = []
    rung_energized: Dict[str, bool] = {r.name: False for r in program.ladder_rungs}

    n_states = 1 << len(boolean_inputs)
    for bits in itertools.product((False, True), repeat=len(boolean_inputs)):
        runtime = VirtualPLCRuntime(program, scan_period_ms=100.0)
        inp: Dict[str, Any] = dict(numeric_defaults)
        for name, val in zip(boolean_inputs, bits):
            inp[name] = val

        # Run 2 scan cycles to evaluate both immediate combinational & 1-scan latched outputs
        snap = runtime.step(inp)
        snap = runtime.step(inp)

        for r_name, energized in snap.rung_states.items():
            if energized:
                rung_energized[r_name] = True

        merged_state = dict(snap.variables)
        for inv in checks:
            if not inv.predicate(merged_state):
                violations.append(
                    {
                        "invariant_id": inv.invariant_id,
                        "description": inv.description,
                        "counterexample_inputs": {
                            k: bool(v) for k, v in zip(boolean_inputs, bits)
                        },
                        "outputs": {
                            k: merged_state.get(k)
                            for k, decl in program.declarations.items()
                            if decl.section == "VAR_OUTPUT"
                        },
                    }
                )

    dead_rungs = [name for name, hit in rung_energized.items() if not hit]
    return VerificationReport(
        passed=(len(violations) == 0),
        states_checked=n_states,
        invariants_checked=len(checks),
        violations=violations,
        dead_rungs=dead_rungs,
    )
