from __future__ import annotations

"""Anonymised single-side and physical support diagnostics for the M5-2 cohort."""
import csv
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import SimpleITK as sitk

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from planning.anatomy import pedicle as ped
from planning.anatomy.body import same_image_geometry
from planning.construct.model import _json_value
from planning.params import load_params
from planning.providers import ExistingPedicleAnalyzerAdapter
from tools import batch_eval_cases as batch


OUT = Path("result/m5_2_audit")
FOLDERS = [Path("result") / name for name in
           ("batch_eval_real", "batch_eval_m5_1", "batch_eval_m5_2")]


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _rows(folder):
    with (folder / "per_level_results.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def paired(root):
    files = batch._files(root)
    signature = _json(FOLDERS[1] / ".progress.json")["signature"]
    if batch._fingerprint(files, root) != signature[0]:
        raise ValueError("input changed")
    for i, (ct, mask, level) in enumerate(batch.discover(files)[0], 1):
        labels = sitk.ReadImage(batch._reader_path(mask))
        batch._labels(labels, "lumase", level)
        volume, bone = batch._load(batch._reader_path(ct), labels, None, False)
        yield f"CASE_{i:04d}", level, volume, bone, labels


def _detail(volume, bone):
    """Capture the actual chosen section and connected component, including rejected edges."""
    events = {"left": {}, "right": {}}
    sweep = ped._sweep
    state = {}

    def observe(frame, *args, **kwargs):
        result = sweep(frame, *args, **kwargs)
        state.update(frame=frame, sweep=result)
        return result

    def trace(event):
        side = events[event["side"]]
        why = event["reason"]
        if why == "initial_support":
            side["support_span_mm"] = event["support_span_mm"]
            side["support"] = [{k: v for k, v in plane.items() if k != "center_lps"}
                               for plane in event["planes"]]
        if event["iteration"] != 1 or why not in ("candidate", "minimum_at_window_edge"):
            return
        s, areas, _, comps = state["sweep"]
        frame = state["frame"]
        sm = ped._median3(areas)
        valid = np.flatnonzero(np.isfinite(sm) & (abs(s) <= 8.))
        tied = valid[sm[valid] <= sm[valid].min()+frame.spacing**2]
        j = tied[np.argmin(abs(s[tied]))]
        comp = comps[j]
        if comp is None:
            return
        rr, cc = np.nonzero(comp)
        u, w = frame.coord(0), frame.coord(2)
        edges = dict(u_minus=int(comp[:, 0].sum()), u_plus=int(comp[:, -1].sum()),
                     w_minus=int(comp[0].sum()), w_plus=int(comp[-1].sum()))
        side["refinement"] = dict(offset_mm=s[j], area_mm2=areas[j], median_area_mm2=sm[j],
            edges=edges, u_span_mm=[u[cc.min()], u[cc.max()]], w_span_mm=[w[rr.min()], w[rr.max()]],
            grid_mm=[np.ptp(frame.coord(i)) for i in range(3)], spacing_mm=frame.spacing,
            complete_sections=sum(comps[i] is not None and not ped._touches_edge(comps[i]) for i in valid),
            search_sections=len(valid), center_area_mm2=sm[np.argmin(abs(s))])

    trace.record_support = True
    with patch.object(ped, "_sweep", observe):
        anatomy = ExistingPedicleAnalyzerAdapter().analyze(
            volume, bone, tight_roi=True, trace=trace, params=load_params())
    b = anatomy.body_region
    frame = anatomy.pedicles.frame
    for p in anatomy.pedicles.sides.values():
        obj = events[p.side_lps]
        obj.update(status=p.status, reason=p.exit_reason, iterations=p.iterations,
                   width_mm=p.width_inscribed_inner, last_angle_deg=p.last_angle_change_deg)
        if p.side_lps in b.junction_points:
            point = np.asarray(b.junction_points[p.side_lps])
            obj["junction_ap_mm"] = (point-frame.canal_center) @ frame.ap
            obj["junction_inside_bone"] = anatomy.bone_mask.GetPixel(
                anatomy.bone_mask.TransformPhysicalPointToIndex(tuple(point))) > 0
    return dict(sides=events, aligned=same_image_geometry(anatomy.bone_mask, anatomy.volume.to_sitk()),
                padded="tight_roi_padded" in anatomy.flags, body_flags=b.flags,
                body_mask_voxels=int(np.count_nonzero(sitk.GetArrayViewFromImage(b.mask))),
                junction_status=b.junction_status, plane=b.plane_origin is not None,
                ap_norm=np.linalg.norm(frame.ap), canal_anterior_mm=frame.canal_s_range[1],
                body_center_ap_mm=(frame.body_center-frame.canal_center) @ frame.ap,
                canal=anatomy.phi_canal is not None, regions=anatomy.regions is not None)


def capture(root):
    baseline = _rows(FOLDERS[1])
    records = {}
    for (code, level, vol, bone, _), row in zip(paired(root), baseline):
        record = _detail(vol, bone)
        if row["case_id"] != code or row["level_tag"] != level or any(
                record["sides"][side]["reason"] != row[side[0].upper()+"_exit_reason"]
                for side in record["sides"]):
            raise ValueError("must replay frozen M5-1 code before changing the algorithm")
        records[code] = record
        print(code, "traced", flush=True)
    if len(records) != 6:
        raise ValueError("incomplete trace")
    batch._json_file(OUT / "m5_1_trace.json", _json_value(records))


def baseline_text(records):
    lines = ["# M5-2 单侧安全区与截面支撑审计", "", "## 修改前复现", "",
             "按 M5-1 的相同匿名顺序、物理网格和参数回放六个单椎体。逐侧退出原因与历史表一致。"
             "参考标签不参与几何决策。", "", "### 单侧定位后安全区丢失", "",
             "| 编号 | 有效侧 | 交界投影 mm | 位于骨内 | AP 模长 | 填充 | 椎管场 | 椎体区域体素 |",
             "|---|---|---:|---|---:|---|---|---:|"]
    for code, r in records.items():
        if r["body_flags"] != ["body_junction_unavailable"]:
            continue
        for side, info in r["sides"].items():
            if info["status"] == "ok":
                lines.append(f"| {code} | {side} | {info['junction_ap_mm']:.3f} | "
                             f"{info['junction_inside_bone']} | {r['ap_norm']:.3f} | "
                             f"{r['padded']} | {r['canal']} | {r['body_mask_voxels']} |")
    lines += ["", "两例均几何对齐，未命中原图触边保护，主轴与椎管场可用。失败侧达 25 轮上限。"
              "body_region_from_pedicles 仅返回一个有效交界点，prepare_body_region 要求两个点，"
              "故标记 body_junction_unavailable，平面为空且 F4 区为空。safety_regions 在回查空区域时"
              "返回空，候选生成入口随即停止。保留 F4 对两侧交界的要求，可单独验证同侧交界平面。", "",
              "### 初始支撑", "",
              "原始规则从中心逐侧连续检查 ±5 mm，要求面积偏差不超 20%，横向趋势残差不超过一个"
              "扫描步长 0.5 mm，中心前后均有支撑、至少三点且总跨度 ≥2 mm。", ""]
    for side, r in records["CASE_0001"]["sides"].items():
        breaks = [f"{v['offset_mm']:+.1f} mm 处误差 {v['prediction_error_mm']:.3f} mm"
                  for v in r["support"] if v["decision"] == "transverse_trend"]
        lines.append(f"- CASE_0001 {side} · " + "、".join(breaks) +
                     f"。连续跨度 {r['support_span_mm']:.1f} mm。")
    lines += ["", "左侧还缺少中心后方支撑。两侧首个拒绝点均为横向趋势跳变，"
              "不能直接把单侧短段作为完整轴线。", "", "### 首次垂轴重扫", "",
              "细化网格 30 × 24 × 30 mm，步长 0.5 mm，u、w 为 ±15 mm，轴向搜索 ±8 mm。"
              "边界计数按各边的连通域像素数统计，角点可能同时属于两条边。", "",
              "| 编号 | 侧 | 极小值 mm | 完整截面数 | −u / +u / −w / +w | 首个退出原因 |",
              "|---|---|---:|---:|---|---|"]
    for code in ("CASE_0002", "CASE_0006"):
        for side, r in records[code]["sides"].items():
            f = r["refinement"]
            edges = " / ".join(str(v) for v in f["edges"].values())
            lines.append(f"| {code} | {side} | {f['offset_mm']:+.1f} | {f['complete_sections']}/"
                         f"{f['search_sections']} | {edges} | {r['reason']} |")
    lines += ["", "四侧在首轮均没有不触框的截面。CASE_0002 左侧先触发窗口端点拒绝，其端点轮廓"
              "也不完整。单纯换相邻下标无效。应核查初始方向是否受到连通域合并的牵引，"
              "并保留完整轮廓、搜索端点和解剖合理性检查。"]
    return "\n".join(lines) + "\n"


def _plot(series):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14.7, 6.1), gridspec_kw={"width_ratios": [5, 3]})
    fig.subplots_adjust(left=.065, right=.98, bottom=.245, top=.747, wspace=.22)
    ink = "#142d46"
    fig.text(.045, .915, "From localization to feasible constructs", color=ink, weight="bold", size=19)
    fig.text(.045, .86, "Same six vertebral CT crops across three stages   /   development cohort",
             color="#51667b", size=11)
    groups = (["S1\nAlignment", "S2\nLocalization", "S3\nCandidates", "S4\nSafety +\nmechanics",
               "S5\nFeasible\nconstruct"], ["Initial\nhit", "Reported\nOK", "Confirmed\nhit"])
    for j, (ax, labels, denom) in enumerate(zip(axes, groups, (6, 12))):
        ax.set_title(("Passing volumes   /   n = 6", "Independent label check   /   n = 12 sides")[j],
                     loc="left", size=12, weight="bold", color=ink, pad=10)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dbe3ea", lw=.8)
        for index, ((name, obj), color) in enumerate(zip(series.items(), ("#71839a", "#3362a6", "#008477"))):
            counts = ([s["passed"] for s in obj["funnel"]] if not j else
                      [obj[key] for key in ("initial_hits", "ok", "hits")])
            x = np.arange(len(labels)) + (index-1)*.254
            y = np.asarray(counts) * 100 / denom
            ax.bar(x, y, width=.226, color=color, label=name)
            for pos, value, count in zip(x, y, counts):
                ax.text(pos, value + 1.8, str(count), color=color, size=10.5, weight="bold", ha="center")
        ax.set_ylim(0, 112)
        ax.set_xticks(np.arange(len(labels)), labels)
        ticks = np.arange(0, 7)*100/6
        ax.set_yticks(ticks, [f"{t:.0f}%" if t in (0, 50, 100) else f"{t:.1f}%" for t in ticks])
        ax.tick_params(colors=ink, length=0, pad=7, labelsize=9.6)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#abbdcb")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(.98, .957),
               ncol=3, frameon=False, fontsize=11)
    fig.text(.045, .066, "Labels show counts. One eligible side suffices for a volume. "
             "Confirmed hit = OK centre inside the ipsilateral pedicle label.", color=ink, size=10.5)
    fig.savefig(OUT / "funnel_m4_m5_1_m5_2.png", dpi=240)
    plt.close(fig)


def compare():
    from tools.audit_m5_1_localization import _read

    signatures = [_json(d / ".progress.json")["signature"][0] for d in FOLDERS]
    if len(set(signatures)) != 1:
        raise ValueError("cohort mismatch")
    series = {}
    keys = None
    for name, folder in zip(("M4", "M5-1", "M5-2"), FOLDERS):
        obj, rows = _read(folder)
        current = (obj["parameter_fingerprint"], obj["weights"],
                   [(r["case_id"], r["level_tag"], r["spacing_mm"], r["size_xyz"]) for r in rows])
        if keys is not None and keys != current:
            raise ValueError("unpaired inputs")
        keys = current
        data = {k: obj[k] for k in ("funnel", "initial_hits", "ok", "hits", "side_outcomes", "outcomes")}
        data["sides"] = []
        refs = {r["case_id"]: r for r in obj["reference_checks"]}
        for row in rows:
            for side, label in (("L", "left"), ("R", "right")):
                known = refs[row["case_id"]]["centers"].get(label)
                status = row[side+"_status"]
                candidates = int(row[side+"_candidates"])
                if (status == "ok") != (known is not None) or (status != "ok" and candidates):
                    raise ValueError("inconsistent side result")
                data["sides"].append(dict(case_id=row["case_id"], side=side, status=status,
                    reason=row[side+"_exit_reason"], candidates=candidates,
                    confirmed=bool(known and known["inside"])))
        series[name] = data
    _plot(series)
    batch._json_file(OUT / "comparison.json", series)
    lines = [baseline_text(_json(OUT / "m5_1_trace.json")), "## 修复和复测口径", "",
             "单侧模式仅使用通过解剖守卫的同侧实测交界点与共同 AP 法向。复核原始对齐、同侧唯一性、"
             "骨内连续性、椎管前方延伸和关节突代理。交界面限于安全计算，保留 F4 缺失及失败侧状态。"
             "未填充的真实截断仍拒绝。", "",
             "初始连续支撑不足或首轮搜索窗内无完整截面时，在 AP 到椎体方向之间按 10° 探测，"
             "俯仰取 0°、±10°、±20°，候选方向必须在至少 2 mm 范围内连续、居中、不触框且通过原面积和趋势规则。"
             "选择平均面积最小者，质心按局部骨内深度平方加权以减小薄突起影响。仅恢复路径使用该权重。"
             "面积、触框和内宽仍按完整截面计算。先选方向再迭代，不重启，仍为 0.2° 和最多 25 轮。", "",
             "M4 使用原始紧裁剪输入，M5-1 和 M5-2 在定位后显式补背景。各阶段保持同一批次、"
             "节段顺序、几何、权重及参数文件指纹。不同阶段算法有变更，不能只用参数指纹识别版本。", "",
             "![三阶段对照](funnel_m4_m5_1_m5_2.png)", "", "### 五级漏斗", "",
             "| 阶段 | M4 | M5-1 | M5-2 |", "|---|---:|---:|---:|"]
    for i, items in enumerate(zip(*(d["funnel"] for d in series.values())), 1):
        values = [f"{s['passed']}/6（{s['rate']:.1%}）" for s in items]
        lines.append(f"| S{i} {items[0]['name']} | " + " | ".join(values) + " |")
    lines += ["", "至少一侧可用即计入通过。单侧可行不代表双侧已完成。", "",
              "### 标签 3 独立复核", "", "| 指标 | M4 | M5-1 | M5-2 |", "|---|---:|---:|---:|"]
    for k, label in (("initial_hits", "初始命中"), ("ok", "算法自报 ok"), ("hits", "最终确认命中")):
        values = [f"{d[k]}/12（{d[k]/12:.1%}）" for d in series.values()]
        lines.append(f"| {label} | " + " | ".join(values) + " |")
    lines.append("| 自报成功中确认命中 | " + " | ".join(
        f"{d['hits']}/{d['ok']}" for d in series.values())+" |")
    lines += ["", "确认命中要求自报 ok 且峡部中心最近体素落在同侧标签 3。"
              "该标准仅复核中心，未验证整条轴线或临床安全性。", "",
              "| 编号 | 侧别 | M4 | M5-1 | M5-2 |", "|---|---|---|---|---|"]
    for stages in zip(*(d["sides"] for d in series.values())):
        verdict = ["命中" if s["confirmed"] else "偏离" if s["status"] == "ok" else s["reason"] for s in stages]
        lines.append(f"| {stages[0]['case_id']} | {stages[0]['side']} | " + " | ".join(verdict) + " |")
    lines += ["", "### 逐侧首个阻断原因或候选成功", "",
              "| 结果 | M4 | M5-1 | M5-2 |", "|---|---:|---:|---:|"]
    for k in sorted(set().union(*(d["side_outcomes"] for d in series.values()))):
        lines.append(f"| {k} | " + " | ".join(str(d["side_outcomes"].get(k, 0)) for d in series.values())+" |")
    lines += ["", "### 最终结果", "",
              "| 编号 | 节段 | 特殊处理 | 候选 L/R | 结局 | 本级停止 |", "|---|---|---|---|---|---|"]
    for row in rows:
        flags = [f for f in json.loads(row["flags"]) if "unilateral" in f or "oblique_support" in f]
        lines.append(f"| {row['case_id']} | {row['level_tag']} | {', '.join(flags) or '常规'} | "
                     f"{row['L_candidates']} / {row['R_candidates']} | {row['overall_status']} | "
                     f"{row['stage_failed'] or '通过'} |")
    from tools.eval_real_case import _GRID
    minimum = min(_GRID.diameters_mm)
    reasons = {"isthmus_contour_truncated": "局部轮廓触框",
               "minimum_at_window_edge": "最小值位于搜索端点",
               "iteration_limit": "达到迭代上限"}
    lines += [""]
    for row in rows:
        flags = json.loads(row["flags"])
        sides = []
        for side, label in (("L", "左"), ("R", "右")):
            reason = row[side+"_exit_reason"]
            if int(row[side+"_candidates"]):
                note = f"{row[side+'_gr_grade']} 级 / {row[side+'_safety']}"
            elif side+"_no_diameter_fits" in flags:
                width = float(row[side+"_width_mm"])
                note = f"内宽 {width:.3f} mm，小于 {minimum:g} mm 最小直径加 1 mm 留量"
            else:
                note = reasons.get(reason, reason)
            sides.append(label + "侧" + note)
        lines.append(f"- {row['case_id']} · " + "，".join(sides) + "。")
    lines += ["",
              "六例同属调参分析集，尚非独立外部验证集。数据仅含单椎体，不能用于推断多节段表现。"
              "力学量为代理参考，结果限于研究评测。"]
    batch._write(OUT / "audit_summary.md", "\n".join(lines)+"\n")
    return {key: [s["passed"] for s in value["funnel"]] for key, value in series.items()}


def main():
    parser = batch._Parser(description="De-identified M5-2 audit")
    parser.add_argument("--data-root", type=Path, help="Required to reconstruct a missing pre-change trace")
    parser.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()
    if args.data_root:
        root = args.data_root.resolve(strict=True)
        if root == OUT.resolve() or root in OUT.resolve().parents:
            raise ValueError("overlapping directories")
    trace = OUT / "m5_1_trace.json"
    if not trace.exists():
        if not args.data_root:
            parser.error("missing input")
        OUT.mkdir(parents=True, exist_ok=True)
        sitk.ProcessObject.SetGlobalWarningDisplay(False)
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
        # Reproduce the pre-change branches when the frozen trace is absent.
        # capture verifies the real side exit reasons against the historical CSV.
        with patch.object(ped, "_oblique_support_axis", return_value=None), \
                patch.object(ped, "_unilateral_boundary", return_value=None):
            capture(root)
    if args.baseline_only:
        batch._write(OUT / "audit_summary.md", baseline_text(_json(trace)))
    else:
        print(json.dumps(compare()))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("Audit failed", type(exc).__name__, file=sys.stderr)
        sys.exit(1)
