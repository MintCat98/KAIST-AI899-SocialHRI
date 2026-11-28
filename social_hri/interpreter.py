"""Interpreter for the small Python subset the models write policies in.

Supported: one ``def policy(robot):`` with assignments, if/elif/else, return, and calls to
the robot API. Nothing is ever passed to ``exec``/``eval``; unsupported syntax, unknown API
names and out-of-range literal arguments are rejected before any skill runs.
"""

from __future__ import annotations

import ast
import operator
import re
from collections.abc import Generator
from dataclasses import dataclass, fields


class PolicyCodeError(Exception):
    """Rejected before execution (syntax, unsupported construct, bad API use)."""


class PolicyRuntimeError(Exception):
    """Raised while interpreting (undefined name, bad operand, bad argument value)."""


@dataclass(frozen=True)
class SkillCall:
    name: str
    args: dict


@dataclass(frozen=True)
class SkillResult:
    ok: bool
    held: bool
    error: str | None = None


@dataclass(frozen=True)
class Finish:
    pass


@dataclass(frozen=True)
class ViewRequest:
    camera: str


@dataclass(frozen=True)
class Param:
    name: str
    types: tuple[type, ...]
    default: object = ...
    choices: tuple | None = None
    bounds: tuple[float, float] | None = None


def api(cameras: tuple[str, ...]) -> dict[str, tuple[Param, ...]]:
    return {
        "pick": (Param("object_id", (str,)), Param("grasp_variant", (int,), 0, bounds=(0, 3))),
        "rotate_held": (Param("delta_yaw_deg", (int, float), bounds=(-180.0, 180.0)),),
        "present": (Param("person_id", (str,)),),
        "request_view": (Param("camera", (str,), choices=cameras),),
        "finish": (),
    }


SKILLS = ("pick", "rotate_held", "present")
_RESULT_FIELDS = tuple(f.name for f in fields(SkillResult))
_STATEMENTS = (ast.Assign, ast.If, ast.Return, ast.Expr, ast.Pass)
_EXPRESSIONS = (
    ast.Constant, ast.Name, ast.Attribute, ast.Call, ast.Compare, ast.BoolOp, ast.UnaryOp, ast.BinOp, ast.IfExp,
    ast.Load, ast.Store, ast.keyword, ast.And, ast.Or, ast.Not, ast.USub, ast.UAdd,
    ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Is, ast.IsNot,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod,
)  # fmt: skip
_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Mod: operator.mod}
_COMPARE = {
    ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le,
    ast.Gt: operator.gt, ast.GtE: operator.ge, ast.Is: operator.is_, ast.IsNot: operator.is_not,
}  # fmt: skip
_FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)


def extract_code(text: str) -> str:
    """The last fenced block if the reply has one, otherwise the whole reply."""
    blocks = _FENCE.findall(text)
    return (blocks[-1] if blocks else text).strip()


def _check_value(method: str, param: Param, value) -> None:
    if isinstance(value, bool) or not isinstance(value, param.types):
        expected = " or ".join(t.__name__ for t in param.types)
        raise PolicyRuntimeError(f"robot.{method}: {param.name} must be {expected}, got {value!r}")
    if param.choices is not None and value not in param.choices:
        raise PolicyRuntimeError(f"robot.{method}: {param.name} must be one of {list(param.choices)}")
    if param.bounds is not None and not param.bounds[0] <= value <= param.bounds[1]:
        raise PolicyRuntimeError(f"robot.{method}: {param.name} must be within {list(param.bounds)}")


def _bind(method: str, params: tuple[Param, ...], args: list, kwargs: dict) -> dict:
    if len(args) > len(params):
        raise PolicyRuntimeError(f"robot.{method} takes at most {len(params)} argument(s)")
    bound = dict(zip((p.name for p in params), args))
    for key, value in kwargs.items():
        if key not in {p.name for p in params} or key in bound:
            raise PolicyRuntimeError(f"robot.{method}: unexpected or repeated argument {key!r}")
        bound[key] = value
    for param in params:
        if param.name not in bound:
            if param.default is ...:
                raise PolicyRuntimeError(f"robot.{method}: missing argument {param.name!r}")
            bound[param.name] = param.default
        _check_value(method, param, bound[param.name])
    return bound


class Program:
    """A validated policy function, ready to be stepped skill by skill."""

    def __init__(self, source: str, cameras: tuple[str, ...]):
        self.source = source
        self._api = api(cameras)
        try:
            tree = ast.parse(source)
        except SyntaxError as exc:
            raise PolicyCodeError(f"syntax error on line {exc.lineno}: {exc.msg}") from exc
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
        if len(functions) != 1 or len(tree.body) != 1:
            raise PolicyCodeError("the reply must contain exactly one function: def policy(robot): ...")
        self._func = functions[0]
        arguments = self._func.args
        simple = not (arguments.vararg or arguments.kwarg or arguments.kwonlyargs or arguments.defaults or arguments.posonlyargs)
        if self._func.name != "policy" or len(arguments.args) != 1 or not simple or self._func.decorator_list:
            raise PolicyCodeError("the function must be declared as: def policy(robot):")
        self._robot = arguments.args[0].arg
        for statement in self._func.body:
            self._validate(statement)

    # -- static validation ----------------------------------------------------

    def _fail(self, node: ast.AST, message: str):
        raise PolicyCodeError(f"line {getattr(node, 'lineno', '?')}: {message}")

    def _validate(self, node: ast.AST) -> None:
        for child in ast.walk(node):
            if isinstance(child, _STATEMENTS):
                if isinstance(child, ast.Assign) and not (len(child.targets) == 1 and isinstance(child.targets[0], ast.Name)):
                    self._fail(child, "only `name = value` assignments are supported")
            elif isinstance(child, ast.Call):
                self._validate_call(child)
            elif isinstance(child, ast.Attribute):
                if self._is_robot(child.value):
                    if child.attr not in self._api:
                        self._fail(child, f"robot has no method {child.attr!r}; available: {', '.join(self._api)}")
                elif child.attr not in _RESULT_FIELDS:
                    self._fail(child, f"unknown field {child.attr!r}; skill results have: {', '.join(_RESULT_FIELDS)}")
            elif isinstance(child, ast.Constant):
                if not isinstance(child.value, (str, int, float, bool, type(None))):
                    self._fail(child, "unsupported literal")
            elif not isinstance(child, _EXPRESSIONS):
                self._fail(child, f"unsupported syntax: {type(child).__name__}")

    def _is_robot(self, node: ast.AST) -> bool:
        return isinstance(node, ast.Name) and node.id == self._robot

    def _validate_call(self, node: ast.Call) -> None:
        func = node.func
        if not (isinstance(func, ast.Attribute) and self._is_robot(func.value)):
            self._fail(node, "only robot.<method>(...) calls are allowed")
        if func.attr not in self._api:
            self._fail(node, f"robot has no method {func.attr!r}; available: {', '.join(self._api)}")
        if any(isinstance(a, ast.Starred) for a in node.args) or any(k.arg is None for k in node.keywords):
            self._fail(node, "argument unpacking is not supported")
        literal = all(isinstance(a, ast.Constant) for a in node.args) and all(isinstance(k.value, ast.Constant) for k in node.keywords)
        if literal:
            try:
                _bind(func.attr, self._api[func.attr], [a.value for a in node.args], {k.arg: k.value.value for k in node.keywords})
            except PolicyRuntimeError as exc:
                self._fail(node, str(exc))

    # -- execution --------------------------------------------------------------

    def run(self) -> Generator[SkillCall, SkillResult, Finish | ViewRequest | None]:
        """Yield each skill call and receive its result; return how the function ended."""
        env: dict[str, object] = {}
        done, value = yield from self._block(self._func.body, env)
        return value if done and isinstance(value, (Finish, ViewRequest)) else None

    def _block(self, body: list[ast.stmt], env: dict):
        for statement in body:
            if isinstance(statement, ast.Return):
                value = None if statement.value is None else (yield from self._eval(statement.value, env))
                return True, value
            if isinstance(statement, ast.Assign):
                env[statement.targets[0].id] = yield from self._eval(statement.value, env)
            elif isinstance(statement, ast.Expr):
                yield from self._eval(statement.value, env)
            elif isinstance(statement, ast.If):
                branch = statement.body if (yield from self._eval(statement.test, env)) else statement.orelse
                done, value = yield from self._block(branch, env)
                if done:
                    return True, value
        return False, None

    def _eval(self, node: ast.expr, env: dict):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise PolicyRuntimeError(f"line {node.lineno}: name {node.id!r} is not defined")
            return env[node.id]
        if isinstance(node, ast.Attribute):
            target = yield from self._eval(node.value, env)
            if not isinstance(target, SkillResult):
                raise PolicyRuntimeError(f"line {node.lineno}: .{node.attr} is only available on skill results")
            return getattr(target, node.attr)
        if isinstance(node, ast.Call):
            args = []
            for arg in node.args:
                args.append((yield from self._eval(arg, env)))
            kwargs = {}
            for keyword in node.keywords:
                kwargs[keyword.arg] = yield from self._eval(keyword.value, env)
            method = node.func.attr
            bound = _bind(method, self._api[method], args, kwargs)
            if method == "finish":
                return Finish()
            if method == "request_view":
                return ViewRequest(bound["camera"])
            return (yield SkillCall(method, bound))
        if isinstance(node, ast.BoolOp):
            value = None
            for operand in node.values:
                value = yield from self._eval(operand, env)
                if bool(value) != isinstance(node.op, ast.And):
                    break
            return value
        if isinstance(node, ast.UnaryOp):
            operand = yield from self._eval(node.operand, env)
            return self._apply(node, lambda: (not operand) if isinstance(node.op, ast.Not) else (-operand if isinstance(node.op, ast.USub) else +operand))
        if isinstance(node, ast.BinOp):
            left = yield from self._eval(node.left, env)
            right = yield from self._eval(node.right, env)
            return self._apply(node, lambda: _BINARY[type(node.op)](left, right))
        if isinstance(node, ast.Compare):
            left = yield from self._eval(node.left, env)
            for op, comparator in zip(node.ops, node.comparators):
                right = yield from self._eval(comparator, env)
                if not self._apply(node, lambda left=left, right=right, op=op: _COMPARE[type(op)](left, right)):
                    return False
                left = right
            return True
        if isinstance(node, ast.IfExp):
            chosen = node.body if (yield from self._eval(node.test, env)) else node.orelse
            return (yield from self._eval(chosen, env))
        raise PolicyRuntimeError(f"unsupported expression: {type(node).__name__}")

    @staticmethod
    def _apply(node: ast.AST, compute):
        try:
            return compute()
        except (TypeError, ZeroDivisionError) as exc:
            raise PolicyRuntimeError(f"line {node.lineno}: {exc}") from exc
