import ast
import json
import re

from pydantic import BaseModel, ConfigDict, Field, StrictInt

import ir_solver
import llm
from answer import Answer


class HybridError(Exception):
    def __init__(self, message, trace):
        super().__init__(message)
        self.trace = trace


class ExplicitDomain(BaseModel):
    model_config = ConfigDict(extra="forbid")

    values: list[StrictInt]


class IRModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    variables: dict[str, tuple[StrictInt, StrictInt] | ExplicitDomain]
    all_different: list[list[str]] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    objective: dict[str, str] | None = None


SYSTEM = "Translate logic puzzles into integer constraints. Return only the requested JSON."

IR_SPEC = """Return a JSON object with variables, all_different, constraints, and objective.
variables maps identifier names to inclusive integer ranges [lo, hi] or {"values": [v1, v2]}.
all_different lists groups of variables that must be pairwise distinct.
constraints is a list of strings. Use integer constants, declared names, + - * // %,
comparisons == != < <= > >=, and/or/not, parentheses and abs(). No other functions.
Comparisons inside arithmetic are 1 for true and 0 for false.
Use null for objective unless the task explicitly asks to minimize or maximize.
An objective is {"minimize": "expression"} or {"maximize": "expression"}."""

FORMALIZER_PROMPT = """Write only a compact JSON constraint model.
Every variable is an integer. A variable name is a label, never a value in a domain.
Use one short, valid expression per constraint. No labels, prose, or quote marks inside expression strings.
Do not add deductions or a proposed solution.

{ir_spec}

Examples of conventions:
Before: P < Q. Immediately before: P + 1 == Q. Immediately after P: Q == P + 1.
Adjacency: abs(P - Q) == 1. '<' alone never implies immediate adjacency.
Encode named times with integer slot numbers, starting at 1. Never use a slot label as an undeclared variable.
For several attributes with unique positions, group each attribute's values separately.
For a pair of conflicting activities, require Unequal slots with U != V.
Truth-tellers are 1, liars are 0. If P says Q is truthful, encode P == (Q == 1).
Boolean truth values may repeat. Never put truth states in all_different.

Example: Red and Gold use different numbered slots from 1 to 3. Gold is immediately after Red.
{{"variables": {{"Red": [1, 3], "Gold": [1, 3]}}, "all_different": [["Red", "Gold"]],
"constraints": ["Red + 1 == Gold"], "objective": null}}

Puzzle:
{text}
{feedback}"""

PRESENT_PROMPT = """Convert the solver assignment to the requested answer format.
Copy positions and values exactly. Do not solve the puzzle again or change the assignment.
When each variable represents the position of a named attribute, invert the position map
to fill each row. When answers use day names, map the ordered integer slots to the days in the puzzle.

Puzzle:
{text}

Formal encoding:
{ir}

Solver assignment:
{assignment}

{answer_format}"""


def formalize(problem, feedback=None):
    correction = f"\nFix the previous encoding errors: {feedback}" if feedback else ""
    prompt = FORMALIZER_PROMPT.format(ir_spec=IR_SPEC, text=problem["text"],
                                    feedback=correction)
    parsed, _ = llm.ask_json(prompt, IRModel, system=SYSTEM)
    return parsed.model_dump(mode="json", exclude_none=True)


def valid_domain(domain):
    if isinstance(domain, list):
        return len(domain) == 2 and all(type(value) is int for value in domain) and domain[0] <= domain[1]
    if isinstance(domain, dict) and set(domain) == {"values"}:
        values = domain["values"]
        return isinstance(values, list) and bool(values) and all(type(value) is int for value in values)
    return False


def validate_ir(ir):
    errors = []
    variables = ir.get("variables", {})
    if not variables:
        errors.append("Declare at least one variable")
    for name, domain in variables.items():
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            errors.append(f"Invalid variable name: {name}")
        if not valid_domain(domain):
            errors.append(f"Invalid integer domain for {name}: {domain}")
    for group in ir.get("all_different", []):
        missing = sorted(set(group) - variables.keys())
        if missing:
            errors.append(f"Unknown variables in all_different: {', '.join(missing)}")
        if len(set(group)) != len(group):
            errors.append("An all_different group repeats a variable")
    objective = ir.get("objective")
    if objective is not None and (
        len(objective) != 1 or not set(objective) <= {"minimize", "maximize"}
    ):
        errors.append("Use exactly one objective: minimize or maximize")
    if errors:
        return errors
    try:
        _, _, convert = ir_solver.build(ir)
        if objective:
            convert(ast.parse(next(iter(objective.values())), mode="eval"))
    except (SyntaxError, ValueError, KeyError) as error:
        errors.append(str(error))
    return errors


def run_solver(ir):
    return ir_solver.solve(ir, limit=2)


def present(problem, ir, result):
    status = result["status"]
    if status == "none":
        return Answer(status=status).model_dump()
    prompt = PRESENT_PROMPT.format(text=problem["text"], ir=json.dumps(ir, ensure_ascii=False),
                                   assignment=json.dumps(result["solutions"][0], ensure_ascii=False),
                                   answer_format=problem["answer_format"])
    parsed, _ = llm.ask_json(prompt, Answer)
    return Answer(status=status, solution=parsed.solution, objective=result.get("objective")).model_dump()


def solve(problem):
    trace = {"attempts": []}
    feedback = None
    for _ in range(2):
        try:
            ir = formalize(problem, feedback)
        except llm.LLMError as error:
            feedback = str(error)
            trace["attempts"].append({"ir": None, "errors": [feedback], "raw_model_output": error.raw})
        else:
            errors = validate_ir(ir)
            trace["attempts"].append({"ir": ir, "errors": errors})
            if not errors:
                break
            feedback = "; ".join(errors)
    else:
        raise HybridError(f"invalid IR: {feedback}", trace)

    try:
        result = run_solver(ir)
    except ValueError as error:
        raise HybridError(f"solver rejected the IR: {error}", trace) from error
    solutions = result["solutions"]
    trace["solver"] = {"status": result["status"], "n_solutions": len(solutions),
                       "objective": result.get("objective"),
                       "first_solution": solutions[0] if solutions else None}
    try:
        answer = present(problem, ir, result)
    except llm.LLMError as error:
        trace["presentation_error"] = {"message": str(error), "raw_model_output": error.raw}
        raise HybridError(f"presentation failed: {error}", trace) from error
    return {"answer": answer, "trace": trace}
