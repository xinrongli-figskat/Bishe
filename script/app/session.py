from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from planning.construct import (
    ConstructObjectiveReport, ConstructPlan, export_construct_html, export_construct_json,
)
from planning.coords import Volume
from planning.metrics import PrePostMetricRow

from .mpr_service import CT_WINDOW_PRESETS, _validate_window


WORKFLOW_STEPS = (
    "load_case", "anatomy_and_landmarks", "construct_planning", "review_and_export",
)
_Snapshot = Tuple[Optional[ConstructPlan], Optional[ConstructObjectiveReport]]


class PlanningSession:
    """One case with independent display state and paired plan/report history.

    Submit edits through update_construct. CT, masks, anatomy, comparison rows
    and display settings stay with the case across undo and redo.
    """

    def __init__(self, case_id: str, *, volume: Optional[Volume] = None,
                 bone_mask: Any = None, anatomy: Any = None,
                 pre_post_rows: Optional[List[PrePostMetricRow]] = None,
                 metadata: Optional[Dict[str, Any]] = None):
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError("case_id must be a non-empty string")
        self.case_id = case_id
        self.metadata = deepcopy(metadata or {})
        self.current_step = WORKFLOW_STEPS[0]
        self.volume = volume
        self.bone_mask = bone_mask
        self.anatomy = anatomy
        self.construct: Optional[ConstructPlan] = None
        self.objective_report: Optional[ConstructObjectiveReport] = None
        self.pre_post_rows = pre_post_rows
        self.window_level, self.window_width = CT_WINDOW_PRESETS["bone"]
        self._undo: List[_Snapshot] = []
        self._redo: List[_Snapshot] = []

    def set_step(self, step: str) -> None:
        if step not in WORKFLOW_STEPS:
            raise ValueError(f"unknown workflow step: {step}")
        self.current_step = step

    def set_window(self, window_level: float, window_width: float) -> None:
        self.window_level, self.window_width = _validate_window(window_level, window_width)

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    def _snapshot(self) -> _Snapshot:
        return deepcopy((self.construct, self.objective_report))

    @property
    def plan_version(self) -> Optional[Dict[str, Any]]:
        """Read the committed settings and cost from the same history snapshot."""
        if self.construct is None:
            return None
        meta = self.construct.metadata
        return dict(weight_preset=meta.get("weight_preset"),
                    smooth_lambda=meta.get("smooth_lambda"),
                    total_cost=self.objective_report.total_cost if self.objective_report else None)

    def update_construct(
        self,
        construct: ConstructPlan,
        *,
        report: Optional[ConstructObjectiveReport] = None,
        record_history: bool = True,
    ) -> None:
        """Replace the pair, clearing obsolete redo entries on every new edit.

        A recorded first edit can be undone to the empty case. Use
        record_history=False to load a baseline without adding an undo entry.
        """
        construct.validate()
        if construct.case_id != self.case_id:
            raise ValueError("construct.case_id differs from the session case_id")
        replacement = deepcopy((construct, report))
        if record_history:
            self._undo.append(self._snapshot())
        self._redo.clear()
        self.construct, self.objective_report = replacement

    def _restore(self, source: List[_Snapshot], destination: List[_Snapshot]) -> bool:
        if not source:
            return False
        destination.append(self._snapshot())
        self.construct, self.objective_report = source.pop()
        return True

    def undo(self) -> bool:
        return self._restore(self._undo, self._redo)

    def redo(self) -> bool:
        return self._restore(self._redo, self._undo)

    def export_report(self, output_dir: Union[str, Path], *,
                      title: Optional[str] = None) -> Dict[str, Path]:
        """Export the active plan and its optional assessment and comparison."""
        if self.construct is None:
            raise ValueError("a construct is required before exporting a report")
        root = Path(output_dir)
        options = dict(report=self.objective_report, pre_post_rows=self.pre_post_rows)
        return {
            "json": export_construct_json(self.construct, root / "construct_report.json", **options),
            "html": export_construct_html(self.construct, root / "construct_report.html",
                                          title=title, **options),
        }

    def summary(self) -> Dict[str, Any]:
        """Return a JSON-ready summary without image data or history snapshots."""
        plan = self.construct
        report = self.objective_report
        return {
            "case_id": self.case_id,
            "current_step": self.current_step,
            "has_volume": self.volume is not None,
            "has_bone_mask": self.bone_mask is not None,
            "has_anatomy": self.anatomy is not None,
            "has_construct": plan is not None,
            "can_undo": self.can_undo,
            "can_redo": self.can_redo,
            "window_level": self.window_level,
            "window_width": self.window_width,
            "screw_count": len(plan.screws) if plan is not None else 0,
            "rod_count": len(plan.rods) if plan is not None else 0,
            "feasible": bool(report.feasible) if report is not None else None,
        }
