from __future__ import annotations

import html
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Dict, Optional, Sequence, Union

from ..metrics import PrePostMetricRow, pre_post_table_to_dict
from .model import ConstructPlan, ScrewCandidate, _json_value
from .objectives import ConstructObjectiveReport, _observed
from .optimizer import ConstructOptimizationResult


_SCHEMA = "construct_plan_v1"
_DASH = "—"


def _write(output_path: Union[str, Path], text: str) -> Path:
    """Replace the target only after a complete UTF-8 write on the same volume."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    try:
        with tmp:
            tmp.write(text)
        Path(tmp.name).replace(path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    return path


def export_construct_json(
    plan: ConstructPlan,
    output_path: Union[str, Path],
    *,
    report: Optional[ConstructObjectiveReport] = None,
    optimization: Optional[ConstructOptimizationResult] = None,
    pre_post_rows: Optional[Sequence[PrePostMetricRow]] = None,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """Export the validated plan and optional summaries without duplicating Top-K plans."""
    # ConstructPlan.to_dict validates the plan and all child records before conversion.
    payload = {"schema_version": _SCHEMA, "construct": plan.to_dict()}
    if report is not None:
        payload["objective_report"] = report.to_dict()
    if optimization is not None:
        payload["optimization_summary"] = {
            "method": optimization.method,
            "evaluated_count": optimization.evaluated_count,
            "feasible_count": optimization.feasible_count,
        }
    if pre_post_rows is not None:
        payload["spinopelvic_pre_post"] = pre_post_table_to_dict(pre_post_rows)
    payload["extra_metadata"] = _json_value(extra_metadata or {})
    return _write(output_path, json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False))


def _text(value) -> str:
    return _DASH if value is None else html.escape(str(value), quote=True)


def _num(value, fmt=".2f", suffix="") -> str:
    number = _observed(value)
    if number is None:
        return _DASH
    text = format(number, fmt)
    if text in ("-0.00", "+0.00"):
        text = "0.00"
    return text + suffix


def _table(kind, headers, rows):
    """Escape all cell values at the last step, before adding any markup."""
    headings = "".join(f"<th scope='col'>{_text(label)}</th>" for label in headers)
    body = []
    for row in rows:
        cells = []
        for label, value in zip(headers, row):
            content = _text(value)
            if label == "安全灯态" and value in ("green", "yellow", "red"):
                content = f'<span class="tag {content}">{content}</span>'
            cells.append(f"<td>{content}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    if not body:
        body.append(f'<tr><td colspan="{len(headers)}">{_DASH}</td></tr>')
    return (f'<div class="scroll"><table class="{_text(kind)}"><thead><tr>{headings}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def _screw_row(screw: ScrewCandidate):
    spec, scores = screw.spec, screw.scores
    diameter = spec.outer_diameter_mm if spec else screw.plan.outer_diameter
    length = spec.length_mm if spec else screw.plan.length
    feedback = screw.safety
    fill = feedback.pedicle_fill_ratio if feedback else None
    if fill is None:
        fill = scores.get("fill_ratio")
    metrics = (
        ("拔出力", scores.get("pullout_force_n", scores.get("estimated_pullout_force_n")), " N"),
        ("力学分", scores.get("mechanical_score"), ""),
        ("稳定性", scores.get("stability_score", scores.get("long_term_stability_score")), ""),
    )
    mechanics = "\n".join(f"{name} {_num(value, suffix=unit)}" for name, value, unit in metrics
                          if _observed(value) is not None)
    return (
        screw.level, screw.side, f"{_num(diameter, 'g')} × {_num(length, 'g')}",
        feedback.gr_grade if feedback else None, feedback.status if feedback else None,
        _num(feedback.max_breach_mm if feedback else None),
        _num(feedback.tip_margin_mm if feedback else None),
        _num(feedback.entry_obliquity_deg if feedback else None),
        _num(fill, ".1%"), mechanics or None,
    )


def _hardware(plan: ConstructPlan) -> str:
    screws = _table("screws", (
        "节段", "侧别", "外径 × 长度\nmm", "GR 分级", "安全灯态", "最大穿出量\nmm",
        "钉尖余量\nmm", "入点斜角\n°", "填充率", "力学指标",
    ), (_screw_row(screw) for screw in plan.screws))
    rods = _table("rods", (
        "侧别", "覆盖节段", "棒径 (mm)", "材料", "最大弯角 (°)", "最大钉尾偏距 (mm)",
    ), (
        (rod.side, " → ".join(rod.levels), _num(rod.diameter_mm, "g"), rod.material,
         _num(max([rod.max_bend_deg] + [abs(v) for v in rod.bend_angles_deg])),
         _num(max((abs(v) for v in rod.tulip_offsets_mm.values()), default=None)))
        for rod in plan.rods
    ))
    cuts = ""
    if plan.osteotomies:
        cuts = _table("cuts", ("截骨节段", "截骨类型", "目标楔角 (°)", "顶点 LPS (mm)"), (
            (cut.level, cut.kind, _num(cut.target_wedge_deg),
             ", ".join(_num(v) for v in cut.apex_lps) if cut.apex_lps is not None else None)
            for cut in plan.osteotomies
        ))
    return (f"<section><h2>螺钉明细</h2>{screws}</section>"
            f"<section><h2>连接棒与截骨</h2>{rods}{cuts}</section>")


def _comparison(rows: Sequence[PrePostMetricRow]) -> str:
    labels = {
        "coronal_cobb_deg": "冠状面 Cobb", "sva_mm": "SVA", "pt_deg": "PT", "pi_deg": "PI",
        "ss_deg": "SS", "ll_deg": "LL", "pi_ll_deg": "PI-LL",
    }
    table = _table("comparison", ("指标", "单位", "Pre", "Post", "Delta", "参考说明"), (
        (labels.get(row.metric, row.metric), row.unit, _num(row.pre), _num(row.post),
         _num(row.delta, "+.2f"), row.reference_note)
        for row in rows
    ))
    return f"<section><h2>脊柱-骨盆参数 Pre/Post</h2>{table}</section>"


_CSS = """
*{box-sizing:border-box}
body{margin:0;background:#edf2f4;color:#183443;font:14px/1.5 "Segoe UI","Microsoft YaHei",sans-serif;
     font-variant-numeric:tabular-nums}
main{margin:28px auto;max-width:1100px;padding:32px 38px;background:white;border-top:5px solid #08796f}
header,section,footer{overflow-wrap:anywhere}
.kicker,footer{color:#526d79;font-size:12px;letter-spacing:.04em}
.headline{display:flex;align-items:center;gap:15px;flex-wrap:wrap;margin:6px 0 16px}
h1,h2,dl,dd,p{margin:0}
h1{font-size:26px;line-height:1.35}
h2{font-size:17px;line-height:1.3;border-left:4px solid #08796f;padding-left:9px;margin:24px 0 10px}
.tag{display:inline-block;font-size:.94em;font-weight:600;border-radius:5px;padding:2px 9px;
     background:#eef2f4;color:#405461}
.green{background:#e0f4ec;color:#076449}.yellow{background:#fff0c7;color:#805000}
.red{background:#fce6e6;color:#a3282f}
dl{display:flex;gap:12px;flex-wrap:wrap;background:#f0f6f7;padding:12px 16px;border-radius:6px}
dl div{flex:1 1 95px}dl div:first-child{flex-grow:2}
dt{color:#526d79;font-size:.9em}dd{font-weight:600;font-size:1.1em;margin-top:2px}
p{margin-top:9px;font-size:.93em;color:#49616d}.alert{color:#962434}
.scroll{overflow-x:auto}.scroll+.scroll{margin-top:12px}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{padding:8px 6px;text-align:center;border-bottom:1px solid #dce6e9;white-space:pre-line}
th{color:#325764;background:#eaf1f3;font-weight:600}
tbody tr:nth-child(even){background:#f8fafb}
td:first-child{font-weight:600}
.comparison :is(th,td):first-child,.comparison :is(th,td):last-child{text-align:left;padding-left:12px}
.comparison :is(th,td):last-child{width:47%;color:#49616d}
.comparison td:nth-child(5){color:#086a62;font-weight:600}
footer{margin-top:22px;border-top:1px solid #bbced3;padding-top:10px}
@media screen and (max-width:850px){
  main{margin:0;padding:20px 16px}.screws{min-width:780px}.comparison{min-width:650px}.rods{min-width:570px}
}
@page{size:A4 portrait;margin:12mm 10mm}
@media print{
  body{background:white;font-size:9pt;print-color-adjust:exact;-webkit-print-color-adjust:exact}
  main{margin:0;padding:4mm 0 0;max-width:none;border-width:3px}
  h1{font-size:17pt}h2{font-size:11pt;margin:5mm 0 2mm;break-after:avoid}
  .headline{margin:1mm 0 3mm}dl{padding:2mm 3mm;gap:2mm}
  table{font-size:8.5pt}th,td{padding:1.65mm .8mm}.scroll{overflow:visible}
  .tag{padding:1px 5px}tr,header{break-inside:avoid}thead{display:table-header-group}
  .kicker,footer{font-size:8pt}footer{margin-top:4mm;padding-top:2mm}
}
"""


def export_construct_html(
    plan: ConstructPlan,
    output_path: Union[str, Path],
    *,
    report: Optional[ConstructObjectiveReport] = None,
    optimization: Optional[ConstructOptimizationResult] = None,
    pre_post_rows: Optional[Sequence[PrePostMetricRow]] = None,
    title: Optional[str] = None,
) -> Path:
    """Write a self-contained, printable summary of the supplied plan."""
    plan.validate()
    heading = _text(title if title is not None else "手术规划摘要")
    status, color = _DASH, ""
    facts = [("病例代号", plan.case_id), ("总代价", _num(report.total_cost if report else None, ".4f"))]
    if report is not None:
        status, color = ("Feasible", "green") if report.feasible else ("Infeasible", "red")
    if optimization is not None:
        facts.extend([("优化方法", optimization.method), ("评估组合", optimization.evaluated_count),
                      ("可行组合", optimization.feasible_count)])
    summary = "".join(f"<div><dt>{_text(k)}</dt><dd>{_text(v)}</dd></div>" for k, v in facts)
    notes = []
    if plan.metadata.get("report_note"):
        notes.append(f'<p>{_text(plan.metadata["report_note"])}</p>')
    if report is not None and report.violations:
        notes.append(f'<p class="alert">约束违规 · {_text(" / ".join(report.violations))}</p>')
    comparison = _comparison(pre_post_rows) if pre_post_rows is not None else ""
    document = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{heading}</title><style>{_CSS}</style></head>
<body><main>
<header><div class="kicker">PlanningSystem22 &nbsp; / &nbsp; CT · LPS</div>
<div class="headline"><h1>{heading}</h1><span class="tag {_text(color)}">{_text(status)}</span></div>
<dl>{summary}</dl>{"".join(notes)}</header>
{_hardware(plan)}
{comparison}
<footer>仅供研究复核。可行性仅涵盖已评估的约束。破折号表示数据缺失。</footer>
</main></body></html>
"""
    return _write(output_path, document)
