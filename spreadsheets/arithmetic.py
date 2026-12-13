"""Finite arithmetic over populated cells, with a bounded A1 grammar."""

import math
import re

_ADDRESS = r"[A-Z]\$?[1-9][0-9]?"
_REF = rf"(?:[A-Z]+!)?\$?{_ADDRESS}"
_TOKEN = re.compile(rf"\s*({_REF}|SUM|ABS|[0-9]+(?:\.[0-9]+)?|[-+*/(),:])", re.ASCII)
MAX_LENGTH = 160
MAX_NESTING = 8


class FormulaError(ValueError):
    """A formula is outside the declared grammar or has no finite value."""


def _range(start, end):
    sheet, start = start.split("!")
    if "!" in end:
        other, end = end.split("!")
        if sheet != other:
            raise FormulaError("Ranges must stay on one sheet")
    cols = range(ord(start[0]), ord(end[0]) + 1)
    rows = range(int(start[1:]), int(end[1:]) + 1)
    if not 1 <= len(cols) * len(rows) <= 64:
        raise FormulaError("Use an ordered range of 1 to 64 populated cells")
    for row in rows:
        for col in cols:
            yield f"{sheet}!{chr(col)}{row}"


def _tokens(formula):
    if not formula.startswith("=") or len(formula) > MAX_LENGTH or not formula.isascii():
        raise FormulaError("Use a bounded ASCII formula starting with =")
    source = formula.upper().rstrip()
    pos = 1
    while pos < len(source):
        token = _TOKEN.match(source, pos)
        if not token:
            raise FormulaError("Unsupported token")
        yield token[1].replace("$", "")
        pos = token.end()


class _Expression:
    def __init__(self, formula, sheet, lookup):
        self.tokens = list(reversed(list(_tokens(formula))))
        depth = signs = 0
        for token in reversed(self.tokens):
            depth += (token == "(") - (token == ")")
            signs = signs + 1 if token in ("+", "-") else 0
            if max(depth, signs) > MAX_NESTING:
                raise FormulaError("Formula nesting limit exceeded")
        self.sheet = sheet
        self.lookup = lookup

    def result(self):
        result = self._sum()
        if self.tokens:
            raise FormulaError("Unexpected trailing tokens")
        return result

    def _accept(self, token):
        if self.tokens and self.tokens[-1] == token:
            self.tokens.pop()
            return True
        return False

    def _sum(self):
        value = self._product()
        while self.tokens and self.tokens[-1] in ("+", "-"):
            op = self.tokens.pop()
            term = self._product()
            value = value + term if op == "+" else value - term
        return value

    def _product(self):
        value = self._atom()
        while self.tokens and self.tokens[-1] in ("*", "/"):
            op = self.tokens.pop()
            term = self._atom()
            if op == "/" and not term:
                raise FormulaError("Division by zero")
            value = value * term if op == "*" else value / term
        return value

    def _atom(self):
        if self._accept("-"):
            return -self._atom()
        if self._accept("+"):
            return self._atom()
        if self._accept("SUM"):
            if not self._accept("("):
                raise FormulaError("Expected opening parenthesis")
            value = self._argument()
            while self._accept(","):
                value += self._argument()
        elif self._accept("ABS"):
            if not self._accept("("):
                raise FormulaError("Expected opening parenthesis")
            value = abs(self._sum())
        elif self._accept("("):
            value = self._sum()
        elif self.tokens and self.tokens[-1][0].isdigit():
            return float(self.tokens.pop())
        else:
            return self.lookup(self._reference())
        if not self._accept(")"):
            raise FormulaError("Expected closing parenthesis")
        return value

    def _reference(self):
        if not self.tokens or not re.fullmatch(_REF, self.tokens[-1]):
            raise FormulaError("Expected a cell")
        ref = self.tokens.pop()
        return ref if "!" in ref else f"{self.sheet}!{ref}"

    def _argument(self):
        if len(self.tokens) < 2 or self.tokens[-2] != ":":
            return self._sum()
        start = self._reference()
        self.tokens.pop()
        if not self.tokens or not re.fullmatch(_REF, self.tokens[-1]):
            raise FormulaError("Expected end of range")
        return sum(self.lookup(cell) for cell in _range(start, self.tokens.pop()))


def recalculate(cells):
    """Return all numeric cells. Reject text dependencies, errors and cycles."""
    source = {k.upper(): v for k, v in cells.items()}
    if len(source) != len(cells) or any(not re.fullmatch(r"[A-Z]+![A-Z][1-9][0-9]?", k) for k in source):
        raise FormulaError("Use unique Sheet!A1 addresses")
    values = {}
    active = set()

    def read(key):
        if key in values:
            return values[key]
        if key in active or key not in source:
            raise FormulaError("Circular or missing reference")
        active.add(key)
        raw = source[key]
        if isinstance(raw, str):
            result = _Expression(raw, key.split("!")[0], read).result()
        elif type(raw) in (int, float):
            result = float(raw)
        else:
            raise FormulaError("Expected a number")
        if not math.isfinite(result):
            raise FormulaError("Non-finite result")
        active.remove(key)
        values[key] = result
        return result

    return {k: read(k.upper()) for k, v in cells.items() if not isinstance(v, str) or v.startswith("=")}
