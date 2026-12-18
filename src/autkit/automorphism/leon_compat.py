"""Shared Leon text-format helpers.

Writes Leon/Cayley matrices, parses Leon permutation objects (slash style
`/1,2,3,4/` or cycle notation `(1,2,3)(4,5)`) and exact group-order tokens,
and decodes strict JSON payloads from the native helpers.
"""

from __future__ import annotations

import math
import re
import sys
import numpy as np

from .._validation import nonnegative_int, positive_int
from ..matrix_io import as_bin_matrix
from .permutation_validation import validate_image_permutation


def _nonnegative_permutation_degree(value: object) -> int:
    return nonnegative_int(value, "permutation degree")


def write_cayley_matrix(path: str, matrix: object, var_name: str = "Mat") -> None:
    """Write one binary matrix in Leon/Cayley text format."""
    rows = as_bin_matrix(matrix)
    count, width = (int(value) for value in rows.shape)
    if width:
        # Each row is `d0,d1,...,d{w-1},` plus a newline; the last row drops its comma.
        lines = np.full((count, 2 * width + 1), ord(","), dtype=np.uint8)
        lines[:, 0 : 2 * width : 2] = rows + ord("0")
        lines[:, -1] = ord("\n")
        body = lines.tobytes()
        if count:
            body = body[:-2] + b"\n"
    else:
        body = b",\n" * max(0, count - 1) + (b"\n" if count else b"")
    with open(path, "wb") as handle:
        handle.write(f"LIBRARY {var_name};\n{var_name} = seq( 2, {count}, {width}, seq(\n".encode())
        handle.write(body)
        handle.write(b"));\nFINISH;\n")


def _split_tokens(line: str) -> list[str]:
    out: list[str] = []
    cur: list[str] = []
    for ch in line:
        if ch == "," or ch.isspace():
            if cur:
                out.append("".join(cur))
                cur = []
        else:
            cur.append(ch)
    if cur:
        out.append("".join(cur))
    return out


_MAX_ORDER_BITS = 1_000_000


def _positive_bit_bound(value: object) -> int:
    return positive_int(value, "max_bits")


def _digit_limit_error() -> ValueError:
    limit = sys.get_int_max_str_digits()
    return ValueError(
        f"the group order has more than {limit} decimal digits, Python's integer-to-text limit; "
        "raise it with sys.set_int_max_str_digits"
    )


def order_to_text(order: int) -> str:
    """The decimal text of a group order.

    Raises:
        ValueError: The order has more decimal digits than
            `sys.get_int_max_str_digits()` allows.
    """
    try:
        return str(int(order))
    except ValueError as ex:
        raise _digit_limit_error() from ex


def order_from_text(text: str) -> int:
    """The group order of an ASCII decimal text.

    Raises:
        ValueError: `text` is not ASCII decimal, or has more digits than
            `sys.get_int_max_str_digits()` allows.
    """
    if not _is_ascii_decimal(text):
        raise ValueError(f"group order text must be ASCII decimal digits, got {text[:32]!r}")
    try:
        return int(text)
    except ValueError as ex:
        raise _digit_limit_error() from ex


def _decimal_token_may_fit(token: str, max_bits: int) -> bool:
    significant = token.lstrip("0")
    if not significant:
        return True
    return (len(significant) - 1) * math.log2(10.0) < max_bits


def _is_ascii_decimal(token: str) -> bool:
    return bool(token) and all("0" <= char <= "9" for char in token)


def parse_order_expr(expr: str, *, max_bits: int = _MAX_ORDER_BITS) -> int:
    """Parse a positive Leon order expression under a result-bit bound."""
    bit_limit = _positive_bit_bound(max_bits)
    expr = "".join(ch for ch in expr if not ch.isspace())
    if not expr:
        raise ValueError("group order expression must not be empty")
    val = 1
    for term in expr.split("*"):
        if not term:
            raise ValueError(f"invalid empty factor in order expression: {expr!r}")
        if "^" in term:
            if term.count("^") != 1:
                raise ValueError(f"invalid factor in group order expression: {term!r}")
            base, exp = term.split("^", 1)
            if not _is_ascii_decimal(base) or not _is_ascii_decimal(exp) or not base.lstrip("0"):
                raise ValueError(f"invalid factor in group order expression: {term!r}")
            if not exp.lstrip("0") or base.lstrip("0") == "1":
                factor_value = 1
            else:
                significant_exp = exp.lstrip("0")
                if len(significant_exp) > 18:
                    raise ValueError("group order expression exceeds the configured resource bit bound")
                exponent = int(significant_exp)
                if exponent >= bit_limit or not _decimal_token_may_fit(base, bit_limit):
                    raise ValueError("group order expression exceeds the configured resource bit bound")
                base_value = order_from_text(base)
                if exponent * math.log2(base_value) >= bit_limit:
                    raise ValueError("group order expression exceeds the configured resource bit bound")
                factor_value = base_value**exponent
        else:
            if not _is_ascii_decimal(term) or not term.lstrip("0"):
                raise ValueError(f"invalid factor in group order expression: {term!r}")
            if not _decimal_token_may_fit(term, bit_limit):
                raise ValueError("group order expression exceeds the configured resource bit bound")
            factor = order_from_text(term)
            if factor <= 0:
                raise ValueError(f"invalid factor in group order expression: {term!r}")
            factor_value = factor
        if val.bit_length() + factor_value.bit_length() > bit_limit + 1:
            raise ValueError("group order expression exceeds the configured resource bit bound")
        val *= factor_value
        if val.bit_length() > bit_limit:
            raise ValueError("group order expression exceeds the configured resource bit bound")
    if val <= 0:
        raise ValueError("group order must be positive")
    return int(val)


def parse_order_token_to_int(token: object, *, max_bits: int = _MAX_ORDER_BITS) -> int:
    """Parse one exact automorphism-order token into an integer.

    Backends surface group orders in three formats:
    plain decimal integers, Leon-style factor expressions such as `2^3*3`,
    and integral scientific/decimal notation from nauty summaries. This helper
    rejects non-integral decimal tokens so approximate orders do
    not silently become exact.
    """
    bit_limit = _positive_bit_bound(max_bits)
    text = str(token).strip().rstrip(";,")
    if not text:
        raise ValueError("empty order token")
    if "^" in text or "*" in text:
        return parse_order_expr(text, max_bits=bit_limit)
    if re.fullmatch(r"[0-9]+", text):
        return parse_order_expr(text, max_bits=bit_limit)
    from decimal import Decimal, InvalidOperation  # first needed by this branch

    try:
        decimal_value = Decimal(text)
    except (InvalidOperation, ValueError) as ex:
        raise ValueError(f"cannot parse order token {token!r}") from ex
    if decimal_value.is_finite() and decimal_value == decimal_value.to_integral_value():
        if decimal_value > 0 and decimal_value.adjusted() * math.log2(10.0) >= bit_limit:
            raise ValueError("group order token exceeds the configured resource bit bound")
        value = int(decimal_value)
        if value <= 0:
            raise ValueError("group order must be positive")
        if value.bit_length() > bit_limit:
            raise ValueError("group order token exceeds the configured resource bit bound")
        return value
    raise ValueError(f"non-integral order token {token!r}")


def _parse_cycle_permutation(segment: str, degree: int) -> np.ndarray:
    if degree <= 0:
        raise ValueError("cycle permutation requires positive degree")
    perm = np.arange(degree, dtype=np.int64)
    found = False
    used_labels: set[int] = set()
    consumed = 0
    matches = list(re.finditer(r"\(([^()]*)\)", segment))
    for cycle_index, match in enumerate(matches):
        if segment[consumed : match.start()].strip():
            raise ValueError("invalid text between permutation cycles")
        consumed = match.end()
        cycle_text = match.group(1).strip()
        if not cycle_text or re.search(r"[^0-9,\s]", cycle_text):
            raise ValueError(f"invalid permutation cycle {cycle_index}")
        vals = [int(a) - 1 for a in re.split(r"[,\s]+", cycle_text) if a.strip()]
        if not vals:
            raise ValueError(f"empty permutation cycle {cycle_index}")
        found = True
        if any(value < 0 or value >= degree for value in vals):
            raise ValueError(f"permutation cycle {cycle_index} has a label outside degree {degree}")
        if len(set(vals)) != len(vals) or used_labels.intersection(vals):
            raise ValueError(f"permutation cycle {cycle_index} repeats a point")
        used_labels.update(vals)
        for q, a in enumerate(vals):
            b = vals[(q + 1) % len(vals)]
            perm[a] = b
    if segment[consumed:].strip() or not found:
        raise ValueError("malformed permutation cycle segment")
    return validate_image_permutation(perm, degree, name="cycle permutation")


def parse_leon_permutation_text(text: str, *, degree: int | None = None) -> np.ndarray:
    """Parse a Leon permutation object from text into 0-based image form."""
    m = re.search(r"/([0-9,\s]+?)/", text)
    if m is not None:
        tok = _split_tokens(m.group(1))
        if not tok:
            raise ValueError("empty image permutation")
        # Slash/image notation is defined by Leon as one-based.  Convert it
        # explicitly, then use the strict zero-based validator, so a zero token is
        # reported as malformed.
        p = np.asarray([int(x) - 1 for x in tok], dtype=np.int64)
        return validate_image_permutation(
            p,
            degree=degree,
            name="Leon image permutation",
        )

    # Fallback: parse cycle notation from assignment `name = (...)`.
    segment = text
    i = segment.find("=")
    if i >= 0:
        segment = segment[i + 1 :]
    j = segment.find(";")
    if j >= 0:
        segment = segment[:j]

    if degree is not None:
        degree = _nonnegative_permutation_degree(degree)
    if degree is None or degree <= 0:
        labels: list[int] = []
        for cyc in re.findall(r"\(([^()]+)\)", segment):
            labels.extend(int(a) for a in re.split(r"[,\s]+", cyc.strip()) if a.strip())
        if not labels:
            raise ValueError("cannot infer permutation degree from cycle notation")
        degree = max(labels)
    return _parse_cycle_permutation(segment, degree)
