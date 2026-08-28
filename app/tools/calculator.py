"""
tools/calculator.py — Safe Calculator Tool
============================================

This is the first concrete tool. It demonstrates the full tool lifecycle:
  1. Function defined with type hints + docstring.
  2. @tool decorator wraps it as a BaseTool with auto-generated JSON Schema.
  3. registry.register() makes it available to the agent loop.

Why a calculator at all?
  LLMs are notoriously unreliable at arithmetic (GPT-4 can get "7 * 8 = 54").
  A calculator tool lets the model offload exact computation to Python, which
  is always correct. This is the canonical first tool in any agent demo.

Safety:
  We use the `simpleeval` library instead of Python's `eval()`.
  - `eval("__import__('os').system('rm -rf /')")` would be catastrophic.
  - `simpleeval` only allows arithmetic operators, math functions, and literals.
  - It raises `EvalWithCompoundTypes` for anything it can't handle safely.
  - Permission = SAFE because it has no side effects.

Example LLM interaction:
  User: "What is 17 * 23 + sqrt(144)?"
  LLM:  tool_call(calculator, {"expression": "17 * 23 + math.sqrt(144)"})
  Tool: 403.0
  LLM:  "The answer is 403."
"""

import math

from simpleeval import SimpleEval, InvalidExpression, FeatureNotAvailable, NameNotDefined

from app.tools.base import tool, ToolPermission
from app.tools.registry import registry


# ── Tool definition ────────────────────────────────────────────────────────────

@tool(
    name="calculator",
    description=(
        "Evaluate a mathematical expression and return the numeric result. "
        "Supports basic arithmetic (+, -, *, /, **, %) and common math functions "
        "such as sqrt(), sin(), cos(), log(), abs(), round(), min(), max(). "
        "Always use this tool for any numerical calculation instead of computing yourself."
    ),
    permission=ToolPermission.SAFE,
)
async def calculator(expression: str) -> str:
    """
    Evaluate a safe mathematical expression.

    Args:
        expression: A mathematical expression string, e.g. '2 + 2' or 'sqrt(16) * 3'.

    Returns:
        The numeric result as a string.
    """
    # Build a safe evaluator with a curated set of math functions.
    # In simpleeval 1.x: constants go in evaluator.names, callables in evaluator.functions.
    safe_names: dict[str, object] = {
        "pi": math.pi,
        "e": math.e,
        "inf": math.inf,
    }

    safe_functions: dict[str, object] = {
        "sqrt": math.sqrt,
        "abs": abs,
        "round": round,
        "floor": math.floor,
        "ceil": math.ceil,
        "log": math.log,
        "log2": math.log2,
        "log10": math.log10,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "pow": math.pow,
        "exp": math.exp,
        "min": min,
        "max": max,
        "sum": sum,
        "factorial": math.factorial,
    }

    evaluator = SimpleEval()
    evaluator.names = safe_names      # type: ignore[assignment]
    evaluator.functions = safe_functions  # type: ignore[assignment]

    try:
        result = evaluator.eval(expression)
    except (InvalidExpression, FeatureNotAvailable, NameNotDefined) as e:
        raise ValueError(f"Expression not allowed: {e}") from e
    except ZeroDivisionError:
        raise ValueError("Division by zero.")
    except OverflowError:
        raise ValueError("Result is too large to compute.")
    except Exception as e:
        raise ValueError(f"Could not evaluate expression '{expression}': {e}") from e

    # Format the result: integers shown as int, floats shown with up to 10 sig figs.
    if isinstance(result, float) and result.is_integer():
        return str(int(result))
    return str(result)


# ── Self-registration ──────────────────────────────────────────────────────────
# Registering here means: importing this module = registering the tool.
# The agent runner imports all tool modules once at startup.
registry.register(calculator)
