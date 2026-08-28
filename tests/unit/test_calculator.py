"""
tests/unit/test_calculator.py — Unit Tests for the Calculator Tool
====================================================================

These tests verify that the calculator tool:
  1. Evaluates correct expressions correctly.
  2. Rejects dangerous expressions (code injection).
  3. Handles edge cases (division by zero, overflow).
  4. Returns a ToolResult with the right shape.

We test both the raw `calculator` BaseTool and its `execute()` path,
which is what the agent loop actually calls.

Running:
    pytest tests/unit/test_calculator.py -v
"""

import pytest

from app.tools.calculator import calculator
from app.tools.base import ToolPermission


class TestCalculatorDefinition:
    """Tests for the tool's metadata and JSON Schema."""

    def test_name(self):
        assert calculator.name == "calculator"

    def test_permission_is_safe(self):
        assert calculator.permission == ToolPermission.SAFE

    def test_definition_has_required_fields(self):
        defn = calculator.definition
        assert defn.name == "calculator"
        assert "expression" in defn.parameters["properties"]
        assert "expression" in defn.parameters["required"]

    def test_definition_to_openai_dict(self):
        d = calculator.definition.to_openai_dict()
        assert d["type"] == "function"
        assert d["function"]["name"] == "calculator"
        assert "parameters" in d["function"]


class TestCalculatorExecution:
    """Tests for the calculator's actual computation."""

    @pytest.mark.asyncio
    async def test_basic_addition(self):
        result = await calculator.execute("call-1", '{"expression": "2 + 2"}')
        assert result.success is True
        assert result.output == "4"

    @pytest.mark.asyncio
    async def test_multiplication(self):
        result = await calculator.execute("call-2", '{"expression": "17 * 23"}')
        assert result.success is True
        assert result.output == "391"

    @pytest.mark.asyncio
    async def test_sqrt(self):
        result = await calculator.execute("call-3", '{"expression": "sqrt(144)"}')
        assert result.success is True
        assert result.output == "12"

    @pytest.mark.asyncio
    async def test_complex_expression(self):
        result = await calculator.execute("call-4", '{"expression": "17 * 23 + sqrt(144)"}')
        assert result.success is True
        assert result.output == "403"

    @pytest.mark.asyncio
    async def test_float_result(self):
        result = await calculator.execute("call-5", '{"expression": "1 / 3"}')
        assert result.success is True
        assert "0.333" in result.output

    @pytest.mark.asyncio
    async def test_power_operator(self):
        result = await calculator.execute("call-6", '{"expression": "2 ** 10"}')
        assert result.success is True
        assert result.output == "1024"

    @pytest.mark.asyncio
    async def test_division_by_zero(self):
        result = await calculator.execute("call-7", '{"expression": "1 / 0"}')
        assert result.success is False
        assert "zero" in result.output.lower()

    @pytest.mark.asyncio
    async def test_invalid_json_arguments(self):
        result = await calculator.execute("call-8", "not-json")
        assert result.success is False
        assert "Invalid JSON" in result.output

    @pytest.mark.asyncio
    async def test_code_injection_blocked(self):
        """Ensure simpleeval blocks os.system and similar."""
        result = await calculator.execute(
            "call-9", '{"expression": "__import__(\'os\').system(\'echo pwned\')"}'
        )
        assert result.success is False

    @pytest.mark.asyncio
    async def test_pi_constant(self):
        result = await calculator.execute("call-10", '{"expression": "round(pi, 4)"}')
        assert result.success is True
        assert result.output == "3.1416"

    @pytest.mark.asyncio
    async def test_factorial(self):
        result = await calculator.execute("call-11", '{"expression": "factorial(5)"}')
        assert result.success is True
        assert result.output == "120"
