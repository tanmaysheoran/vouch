from __future__ import annotations

import ast
from decimal import Decimal, InvalidOperation
from typing import Any

ALLOWED_FUNCTIONS: dict[str, Any] = {
    "abs": abs,
    "min": min,
    "max": max,
    "round": lambda v, n=0: round(v, int(n)),
    "sum": lambda *args: sum(args, Decimal("0")),
}


class FormulaSyntaxError(ValueError):
    pass


class FormulaMissingVariableError(ValueError):
    pass


class FormulaEvaluationError(ValueError):
    pass


class SafeFormulaEvaluator:
    """Deterministic AST-based arithmetic evaluator using Decimal (zero eval/exec)."""

    @classmethod
    def parse_and_validate(cls, expression: str) -> list[str]:
        expr = expression.strip()
        if not expr:
            raise FormulaSyntaxError("Formula expression cannot be empty")
        try:
            tree = ast.parse(expr, mode="eval")
        except SyntaxError as exc:
            raise FormulaSyntaxError(f"Invalid expression syntax: {exc}") from exc

        variables: list[str] = []
        cls._validate_node(tree.body, variables)
        # Preserve deterministic order while deduplicating
        seen: set[str] = set()
        unique_vars: list[str] = []
        for var in variables:
            if var not in seen:
                seen.add(var)
                unique_vars.append(var)
        return unique_vars

    @classmethod
    def _validate_node(cls, node: ast.AST, variables: list[str]) -> None:
        if isinstance(node, ast.BinOp):
            if not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
                raise FormulaSyntaxError(
                    f"Unsupported binary operator: {type(node.op).__name__}"
                )
            cls._validate_node(node.left, variables)
            cls._validate_node(node.right, variables)
            return

        if isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, (ast.UAdd, ast.USub)):
                raise FormulaSyntaxError(
                    f"Unsupported unary operator: {type(node.op).__name__}"
                )
            cls._validate_node(node.operand, variables)
            return

        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise FormulaSyntaxError(
                    f"Only numeric constants are allowed, got {type(node.value).__name__}"
                )
            return

        if isinstance(node, ast.Name):
            if node.id.startswith("__"):
                raise FormulaSyntaxError(f"Forbidden identifier: {node.id}")
            variables.append(node.id)
            return

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in ALLOWED_FUNCTIONS:
                func_name = getattr(node.func, "id", type(node.func).__name__)
                raise FormulaSyntaxError(f"Function '{func_name}' is not whitelisted")
            if node.keywords:
                raise FormulaSyntaxError("Keyword arguments are not supported in formulas")
            for arg in node.args:
                cls._validate_node(arg, variables)
            return

        raise FormulaSyntaxError(f"Forbidden AST construct: {type(node).__name__}")

    @classmethod
    def evaluate(
        cls,
        expression: str,
        variables: dict[str, Decimal | int | float],
    ) -> Decimal:
        required = cls.parse_and_validate(expression)
        missing = [v for v in required if v not in variables or variables[v] is None]
        if missing:
            raise FormulaMissingVariableError(
                f"Missing required formula variables: {', '.join(missing)}"
            )

        decimal_vars: dict[str, Decimal] = {}
        for k in required:
            try:
                decimal_vars[k] = Decimal(str(variables[k]))
            except (InvalidOperation, ValueError) as exc:
                raise FormulaEvaluationError(f"Non-numeric value for '{k}': {variables[k]}") from exc

        tree = ast.parse(expression.strip(), mode="eval")
        return cls._eval_node(tree.body, decimal_vars)

    @classmethod
    def _eval_node(cls, node: ast.AST, variables: dict[str, Decimal]) -> Decimal:
        if isinstance(node, ast.Constant):
            return Decimal(str(node.value))

        if isinstance(node, ast.Name):
            return variables[node.id]

        if isinstance(node, ast.UnaryOp):
            val = cls._eval_node(node.operand, variables)
            return -val if isinstance(node.op, ast.USub) else val

        if isinstance(node, ast.BinOp):
            left = cls._eval_node(node.left, variables)
            right = cls._eval_node(node.right, variables)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                if right == 0:
                    raise FormulaEvaluationError("Division by zero during formula evaluation")
                return left / right

        if isinstance(node, ast.Call):
            fn_name = node.func.id  # type: ignore[attr-defined]
            args = [cls._eval_node(a, variables) for a in node.args]
            result = ALLOWED_FUNCTIONS[fn_name](*args)
            return Decimal(str(result))

        raise FormulaSyntaxError(f"Unsupported AST node: {type(node).__name__}")
