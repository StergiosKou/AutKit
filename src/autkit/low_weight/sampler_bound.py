"""Exact detection probabilities and miss-probability bounds of the rigorous subset samplers.

The native rigorous sampler (`low_weight_params={"rigorousSampler": "ge" | "stern"}` on the Stern method) draws an
ordered triple (Q1, Q2, L) of disjoint coordinate sets of sizes s1, s2 and l uniformly at random and produces every
codeword whose support meets Q1 in at most p1 coordinates, Q2 in at most p2 and L in none. Coordinates are qubits for
tripled stabilizer rows and columns for binary codes. This module mirrors the native arithmetic
(src/cpp/core/low_weight/sampler_bound.hpp) in exact integer arithmetic, for tests and reports.
"""

from __future__ import annotations

import decimal
import math
from dataclasses import dataclass
from fractions import Fraction
from collections.abc import Iterable

__all__ = [
    "TrialShape",
    "bound_terms",
    "data_class_bound",
    "detection_probability",
    "detection_probability_exact",
    "trials_for_bound",
    "weight_class_cap",
]


@dataclass(frozen=True)
class TrialShape:
    """The sizes and thresholds of one trial event: |S & Q1| <= p1, |S & Q2| <= p2, S & L empty."""

    n: int
    s1: int
    s2: int = 0
    l: int = 0  # noqa: E741 - the window's conventional name
    p1: int = 1
    p2: int = 0

    def __post_init__(self) -> None:
        if min(self.n, self.s1, self.s2, self.l, self.p1, self.p2) < 0 or self.s1 + self.s2 + self.l > self.n:
            raise ValueError("a trial shape needs non-negative sizes with s1 + s2 + l <= n")


def detection_probability_exact(shape: TrialShape, w: int) -> Fraction:
    """q_w as an exact fraction: the multivariate-hypergeometric probability of the trial event for a weight-w word."""
    n, s1, s2, window = shape.n, shape.s1, shape.s2, shape.l
    if not 0 < w <= n:
        return Fraction(0)
    if window == 0 and shape.p1 >= min(w, s1) and shape.p2 >= min(w, s2):
        return Fraction(1)
    # Support outside the two sampled sets also has to fit outside the window.
    outside = n - s1 - s2 - window
    max_a = min(shape.p1, s1, w)
    max_b = min(shape.p2, s2, w)
    if w > outside + max_a + max_b:
        return Fraction(0)
    # By symmetry, either fix the split and draw the support, or fix the support and draw the split.
    # Use the smaller binomial arguments. A light word in a large split then costs only small combinations,
    # and a tiny split on a dense word still avoids constructing C(n, w).
    draw_support = min(w, n - w) <= min(s1, n - s1) + min(s2, n - s1 - s2) + min(window, outside)
    total = (
        math.comb(n, w) if draw_support else math.comb(n, s1) * math.comb(n - s1, s2) * math.comb(n - s1 - s2, window)
    )
    count = 0
    for a in range(max(0, w - max_b - outside), max_a + 1):
        for b in range(max(0, w - a - outside), min(max_b, w - a) + 1):
            if draw_support:
                count += math.comb(s1, a) * math.comb(s2, b) * math.comb(outside, w - a - b)
                continue
            rest1 = n - w - (s1 - a)
            rest2 = rest1 - (s2 - b)
            count += (
                math.comb(w, a)
                * math.comb(w - a, b)
                * math.comb(n - w, s1 - a)
                * math.comb(rest1, s2 - b)
                * math.comb(rest2, window)
            )
    return Fraction(count, total)


def detection_probability(shape: TrialShape, w: int) -> float:
    """q_w as a float."""
    return float(detection_probability_exact(shape, w))


def weight_class_cap(n: int, w: int, *, pauli: bool, rank: int) -> int:
    """The count of all nonzero words of weight w (C(n, w), times 3^w Pauli symbols), at most 2^rank - 1."""
    return min(math.comb(n, w) * (3**w if pauli else 1), (1 << rank) - 1)


def data_class_bound(detections: int, trials: int, q: float, delta: float) -> float:
    """An upper bound on A_w that holds with probability >= 1 - delta; inf when N q <= 2 log(1/delta).

    Maurer's lower-tail bound: X_t >= 0 counts the weight-w words trial t detects, E[X_t] = A_w q and
    E[X_t^2] <= A_w^2 q, so
    A_w <= T / (N q (1 - sqrt(2 log(1/delta) / (N q)))) with T the total count.
    """
    if not (math.isfinite(delta) and 0.0 < delta < 1.0):
        raise ValueError("delta must lie in (0, 1)")
    if isinstance(detections, bool) or detections < 0:
        raise ValueError("detections must be non-negative")
    if isinstance(trials, bool):
        raise TypeError("trials must be an integer")
    # A trial detects every word satisfying its split, so its tally can exceed one.
    if not math.isfinite(q) or not 0 <= q <= 1:
        raise ValueError("q must lie in [0, 1]")
    if trials <= 0 or q <= 0.0:
        return math.inf
    nq = trials * q
    ratio = -2.0 * math.log(delta) / nq
    if ratio >= 1.0:
        return math.inf
    return detections / (nq * (1.0 - math.sqrt(ratio)))


def bound_terms(shape: TrialShape, trials: int, counts: Iterable[tuple[int, float]], *, pi_upper: float = 0.0) -> float:
    """sum over (w, U_w) of min(1, U_w (1 - q_w + pi_upper)^trials): the union bound before slack."""
    if isinstance(trials, bool) or not isinstance(trials, int) or trials < 0:
        raise ValueError("trials must be a non-negative integer")
    if (
        isinstance(pi_upper, bool)
        or not math.isfinite(float(pi_upper))
        or float(pi_upper) < 0.0
        or float(pi_upper) > 1.0
    ):
        raise ValueError("pi_upper must lie in [0, 1]")
    total = 0.0
    for w, upper in counts:
        if isinstance(w, bool) or isinstance(upper, bool):
            raise TypeError("weight and class upper bound must not be booleans")
        if upper != upper or upper < 0:
            raise ValueError("class upper bound must be non-negative and not NaN")
        if upper == 0.0:
            continue
        # The complement is taken exactly, so a miss probability below float resolution of q survives.
        miss = 1 - detection_probability_exact(shape, w) + Fraction(pi_upper)
        if trials == 0 or miss == 1:
            total += min(1.0, upper)
            continue
        if miss <= 0:
            continue
        if upper == math.inf:
            total += 1.0
            continue
        log_miss = math.log1p(float(miss - 1)) if miss > 1 else _log_fraction(miss)
        log_term = math.log(upper) + trials * log_miss
        total += 1.0 if log_term >= 0.0 else math.exp(log_term)
    return total


def _log_fraction(value: Fraction) -> float:
    """log of a fraction in (0, 1], accurate in absolute terms near 1 and in relative terms near 0.

    Near 1 it is log1p of the exact (small) difference; otherwise the integer parts' logarithms, which then differ
    by at least log 2 and do not cancel.
    """
    if value > Fraction(1, 2):
        return math.log1p(-float(1 - value))
    return math.log(value.numerator) - math.log(value.denominator)


def trials_for_bound(q: float | Fraction, count: float | Fraction, delta: float | Fraction) -> int:
    """The smallest N with count (1 - q)^N <= delta: the trials one class needs on its own.

    Pass q as a Fraction (`detection_probability_exact`) to keep a complement below float resolution. The count is
    computed and checked with certified decimal error bounds and exact rational boundary checks so N is guaranteed to
    be the exact smallest integer satisfying the inequality.
    """
    if isinstance(q, bool) or isinstance(count, bool) or isinstance(delta, bool):
        raise TypeError("q, count and delta must not be booleans")
    if not (math.isfinite(delta) and delta > 0.0):
        raise ValueError("delta must be positive and finite")
    if isinstance(count, float):
        if math.isnan(count) or count < 0.0:
            raise ValueError("count must be non-negative")
        if math.isinf(count):
            raise ValueError("an infinite class count cannot be bounded by a finite trial count")
    elif count < 0:
        raise ValueError("count must be non-negative")
    if isinstance(q, float) and not math.isfinite(q):
        raise ValueError("q must be finite")
    q_f = Fraction(q)
    if q_f > 1:
        raise ValueError("q must not exceed 1")
    c_f = Fraction(count)
    d_f = Fraction(delta)
    if c_f <= d_f:
        return 0
    if q_f == 1:
        return 1
    if q_f <= 0:
        raise ValueError("a class with q = 0 is never detected: no trial count bounds it")
    miss_f = 1 - q_f
    ratio_f = d_f / c_f
    a, b = miss_f.numerator, miss_f.denominator
    u, v = ratio_f.numerator, ratio_f.denominator
    b_bits, v_bits = b.bit_length(), v.bit_length()
    a_bits, u_bits = a.bit_length(), u.bit_length()

    def _exact_cmp(exp: int) -> int | None:
        if exp <= 0:
            return 1
        if b_bits * exp + v_bits <= 4096:
            lhs = pow(a, exp) * v
            rhs = u * pow(b, exp)
            return -1 if lhs < rhs else (0 if lhs == rhs else 1)
        # Since gcd(a, b) = gcd(u, v) = 1, (a/b)^exp == u/v iff a^exp == u and b^exp == v.
        if (
            (b_bits - 1) * exp + 1 <= v_bits <= b_bits * exp
            and ((a == 1 and u == 1) or ((a_bits - 1) * exp + 1 <= u_bits <= a_bits * exp))
            and pow(b, exp) == v
            and pow(a, exp) == u
        ):
            return 0
        return None

    def _certified_le(
        exp: int,
        neg_ln_m: decimal.Decimal,
        err_m: decimal.Decimal,
        neg_ln_r: decimal.Decimal,
        err_r: decimal.Decimal,
    ) -> bool | None:
        if exp * (neg_ln_m - err_m) >= neg_ln_r + err_r:
            return True
        if exp * (neg_ln_m + err_m) < neg_ln_r - err_r:
            return False
        cmp_val = _exact_cmp(exp)
        return None if cmp_val is None else (cmp_val <= 0)

    base_digits = max(a_bits, b_bits, u_bits, v_bits) * 31 // 100 + 12
    extra = 80
    while True:
        prec = base_digits + extra
        with decimal.localcontext() as context:
            context.prec = prec
            ln_b = decimal.Decimal(b).ln()
            ln_a = decimal.Decimal(a).ln()
            ln_v = decimal.Decimal(v).ln()
            ln_u = decimal.Decimal(u).ln()
            neg_ln_m = ln_b - ln_a
            neg_ln_r = ln_v - ln_u
            err_m = decimal.Decimal(10) ** (max(ln_b.adjusted(), 0) - prec + 3)
            err_r = decimal.Decimal(10) ** (max(ln_v.adjusted(), 0) - prec + 3)
            if neg_ln_m <= err_m or neg_ln_r <= err_r:
                extra *= 2
                continue
            cand = max(1, int((neg_ln_r / neg_ln_m).to_integral_value(rounding=decimal.ROUND_CEILING)))
            # Step cand if needed using midpoint, then certify both cand and cand - 1 outside error bars.
            while cand > 1 and (cand - 1) * neg_ln_m >= neg_ln_r:
                cand -= 1
            while cand * neg_ln_m < neg_ln_r:
                cand += 1

            ok_hi = _certified_le(cand, neg_ln_m, err_m, neg_ln_r, err_r)
            if ok_hi is False:
                cand += 1
                ok_hi = _certified_le(cand, neg_ln_m, err_m, neg_ln_r, err_r)
            ok_lo = False if cand == 1 else _certified_le(cand - 1, neg_ln_m, err_m, neg_ln_r, err_r)
            if ok_hi is True and ok_lo is False:
                return cand
        extra *= 2
