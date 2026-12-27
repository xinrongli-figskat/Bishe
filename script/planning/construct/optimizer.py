from __future__ import annotations

import math
from bisect import insort
from dataclasses import asdict, dataclass
from itertools import product
from numbers import Integral
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .model import (
    ConstructPlan, OsteotomySpec, ScrewCandidate, _finite, _json_value, _nonempty, _side,
)
from .objectives import (
    ConstructObjectiveReport, _nonnegative, evaluate_construct_objectives, fit_rod_from_screws,
)


@dataclass
class RankedConstruct:
    """Indices refer to the input pools in the same order as plan.screws."""

    plan: ConstructPlan
    report: ConstructObjectiveReport
    candidate_indices: Tuple[int, ...]


@dataclass
class ConstructOptimizationResult:
    best_plan: ConstructPlan
    best_report: ConstructObjectiveReport
    top_results: List[RankedConstruct]
    method: str
    evaluated_count: int
    feasible_count: int

    def to_dict(self) -> Dict[str, Any]:
        return _json_value(asdict(self))


def _ordered_pools(levels, candidates_by_slot):
    if not isinstance(levels, Sequence) or isinstance(levels, str) or not levels:
        raise ValueError("levels must be a non-empty sequence of labels")
    for level in levels:
        _nonempty("level", level)
    if len(set(levels)) != len(levels):
        raise ValueError("duplicate levels")
    if not isinstance(candidates_by_slot, Mapping) or not candidates_by_slot:
        raise ValueError("candidates_by_slot must be a non-empty mapping")
    for slot in candidates_by_slot:
        if not isinstance(slot, tuple) or len(slot) != 2:
            raise ValueError("each slot must be a (level, side) pair")
        if slot[0] not in levels:
            raise ValueError(f"unknown slot level: {slot[0]}")
        _side(slot[1])

    sides = ("L", "R")
    rod_sides = [side for side in sides
                 if sum((level, side) in candidates_by_slot for level in levels) >= 2]
    pools = []
    for level, side in product(levels, sides):
        slot = (level, side)
        if slot not in candidates_by_slot:
            continue
        pool = candidates_by_slot[slot]
        if not isinstance(pool, Sequence) or not pool:
            raise ValueError(f"expected a non-empty candidate sequence at {slot}")
        for screw in pool:
            if not isinstance(screw, ScrewCandidate) or (screw.level, screw.side) != slot:
                raise ValueError(f"candidate does not match slot {slot}")
            screw.validate()
            if side in rod_sides and screw.resolved_tulip_center_lps() is None:
                raise ValueError(f"missing tulip center at {slot}")
        pools.append(pool)
    return pools, rod_sides


def _rank(report, indices):
    return not report.feasible, report.total_cost, indices


def optimize_construct(
    case_id: str,
    levels: Sequence[str],
    candidates_by_slot: Mapping[Tuple[str, str], Sequence[ScrewCandidate]],
    *,
    smooth_lambda: float = 0.0,
    rod_diameter_mm: float = 5.5,
    rod_material: str = "Ti6Al4V",
    osteotomies: Optional[Sequence[OsteotomySpec]] = None,
    weights: Optional[Dict[str, float]] = None,
    fill_target_range: Tuple[float, float] = (0.55, 0.85),
    max_bend_limit_deg: float = 45.0,
    max_tulip_offset_mm: float = 6.0,
    top_k: int = 3,
    exhaustive_limit: int = 2000,
    max_rounds: int = 10,
) -> ConstructOptimizationResult:
    """Minimize cost with feasibility first, then break ties by candidate indices.

    Slots follow the supplied levels, L before R, skipping absent slots. Small
    products are enumerated. Larger ones start at the independent screw optima
    and immediately use each coordinate's winner for the next coordinate.
    Counts and top results include distinct full index tuples only. Descent
    returns the best visited construct and need not find a global optimum.
    """
    for name, value in (("top_k", top_k), ("exhaustive_limit", exhaustive_limit),
                        ("max_rounds", max_rounds)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    _nonempty("case_id", case_id)
    _nonnegative("smooth_lambda", smooth_lambda)
    _finite("rod_diameter_mm", rod_diameter_mm)
    if rod_diameter_mm <= 0:
        raise ValueError("rod_diameter_mm must be positive")
    _nonempty("rod_material", rod_material)
    pools, rod_sides = _ordered_pools(levels, candidates_by_slot)
    cuts = list(osteotomies) if osteotomies is not None else []
    ranges = [range(len(pool)) for pool in pools]
    total_combos = math.prod(map(len, pools))
    method = "exhaustive" if total_combos <= exhaustive_limit else "coordinate_descent"

    def evaluate(plan):
        return evaluate_construct_objectives(
            plan, weights=weights, fill_target_range=fill_target_range,
            max_bend_limit_deg=max_bend_limit_deg, max_tulip_offset_mm=max_tulip_offset_mm,
        )

    # Keep full plans only for the leaders. A previously visited tuple can
    # never improve on the best-so-far under the fixed total ordering.
    seen = set()
    leaders = []
    feasible_count = 0

    def visit(indices):
        nonlocal feasible_count
        if indices in seen:
            return
        screws = [pool[i] for pool, i in zip(pools, indices)]
        rods = [
            fit_rod_from_screws(screws, side, smooth_lambda=smooth_lambda,
                                diameter_mm=rod_diameter_mm, material=rod_material)
            for side in rod_sides
        ]
        plan = ConstructPlan(case_id, screws, rods, cuts.copy())
        report = evaluate(plan)
        seen.add(indices)
        feasible_count += int(report.feasible)
        key = _rank(report, indices)
        if len(leaders) < top_k or key < leaders[-1][0]:
            insort(leaders, (key, RankedConstruct(plan, report, indices)))
            if len(leaders) > top_k:
                leaders.pop()

    if method == "exhaustive":
        for indices in product(*ranges):
            visit(indices)
    elif len(pools) == 1:
        # For one slot the single-screw scan already evaluates all full plans.
        for i in ranges[0]:
            visit((i,))
    else:
        def seed_index(pool):
            def key(i):
                report = evaluate(ConstructPlan(case_id, [pool[i]]))
                return _rank(report, (i,))

            return min(range(len(pool)), key=key)

        visit(tuple(seed_index(pool) for pool in pools))
        for _ in range(max_rounds):
            start = leaders[0][1].candidate_indices
            for slot, choices in enumerate(ranges):
                current = leaders[0][1].candidate_indices
                for i in choices:
                    visit(current[:slot] + (i,) + current[slot + 1:])
            if leaders[0][1].candidate_indices == start:
                break

    top = [item for _, item in leaders]
    return ConstructOptimizationResult(
        best_plan=top[0].plan, best_report=top[0].report, top_results=top,
        method=method, evaluated_count=len(seen), feasible_count=feasible_count,
    )
