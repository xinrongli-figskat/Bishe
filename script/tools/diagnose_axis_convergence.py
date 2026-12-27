from __future__ import annotations

import inspect
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import matplotlib
import numpy as np

matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "script"))

from planning.anatomy import pedicle as ped
from planning.anatomy.body import same_image_geometry
from planning.coords import Volume
from planning.feature_pipeline import volume_fingerprint
from planning.image_io import read_scalar_image
from planning.params import load_params, parameter_fingerprint

RESULT = ROOT / "result"
SOURCE = RESULT / "ct_check_1b6fqs_w"
PREVIOUS = RESULT / "step6_5_real_case_a" / "report.json"
AUDIT = RESULT / "l3_right_cycle_audit"
OUTPUT = RESULT / "step6_6_axis_diagnosis"
SIDES = {"L": "left", "R": "right"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def distance(a, b):
    return float(np.linalg.norm(np.subtract(a, b)))


def angle(a, b):
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b), -1, 1))))


class Capture:
    """Observe the trace and the section masks that the public callback omits."""

    record_refit = True

    def __init__(self, half_window):
        self.half_window = half_window
        self.states = {name: {} for name in SIDES.values()}
        self.original = ped._trace

    def __call__(self, event):
        states = self.states[event["side"]]
        k = event["iteration"]
        if event["reason"] == "automatic_initial_before_refinement":
            states[0] = dict(center=event["center"], axis=event["axis"])
        elif event["reason"] == "refit_before_damping":
            states[k].update(raw_axis=event["axis"], raw_center=event["center"],
                             delta_deg=event["residual_deg"],
                             displacement_mm=event["displacement_mm"])
        elif k and event["reason"] == "candidate":
            states[k].update(input_axis=event["axis"], candidate_clipped=event["clipped"])

    def observe(self, trace, side, it, frame, s, areas, comps, j, center, axis, reason):
        # No arguments or results are mutated. The fit excludes missing/edge sections.
        if it and j is not None and comps[j] is not None:
            selected = comps[j]
            window = np.flatnonzero(np.abs(s - s[j]) <= self.half_window)
            support = []
            for k in window:
                mask = comps[k]
                why = "empty" if mask is None else ("edge" if ped._touches_edge(mask) else "used")
                item = {"offset_mm": float(s[k]-s[j]), "state": why}
                if mask is not None:
                    rr, cc = np.nonzero(mask)
                    xyz = frame.geom.index_to_world([cc.mean(), k, rr.mean()])[0]
                    item.update(area_mm2=float(areas[k]), center=xyz.tolist())
                support.append(item)
            smoothed = ped._median3(areas)
            eligible = (np.abs(s) <= 8.0) & (smoothed == smoothed[j])
            self.states[side.side_lps][it] = {
                "iter": it, "input_center": frame.center.tolist(),
                "selected_offset_mm": float(s[j]), "area_mm2": float(areas[j]),
                "median_area_mm2": float(smoothed[j]), "minimum_ties_mm": s[eligible].tolist(),
                "section_inscribed_diameter_mm": ped._inscribed_diameter(selected, frame.spacing),
                "fit_sections": support, "used_sections": sum(i["state"] == "used" for i in support),
                "edge_sections": sum(i["state"] == "edge" for i in support),
            }
        return self.original(trace, side, it, frame, s, areas, comps, j, center, axis, reason)


def iterations(states, side, cfg):
    # Next pass inputs are the actual committed states, not reconstructed fits.
    rows = []
    committed = [(np.array(states[0]["center"]), np.array(states[0]["axis"]))]
    previous_turn = None
    for k in range(1, side.iterations + 1):
        row = states[k]
        p, d = committed[-1]
        np.testing.assert_allclose(row["input_axis"], d, atol=1e-10, rtol=0)
        np.testing.assert_allclose(row["input_center"], p, atol=1e-10, rtol=0)
        if k < side.iterations:
            nxt = states[k + 1]
            center, axis = np.array(nxt["input_center"]), np.array(nxt["input_axis"])
        else:
            center, axis = side.isthmus_center, side.axis
        turn = np.array(row["raw_axis"]) - d
        damped = previous_turn is not None and float(turn @ previous_turn) < 0
        weight = 0.5 if damped else 1.
        expected = d + weight * turn
        np.testing.assert_allclose(axis, expected / np.linalg.norm(expected), atol=1e-10, rtol=0)
        np.testing.assert_allclose(center, p + weight*(np.array(row["raw_center"])-p), atol=1e-10, rtol=0)
        previous_turn = turn
        committed.append((center.copy(), axis.copy()))
        two_deg = angle(axis, committed[-3][1]) if k >= 2 else None
        two_mm = distance(center, committed[-3][0]) if k >= 2 else None
        row.update(
            axis=axis.tolist(), center=center.tolist(), damped=damped,
            committed_delta_deg=angle(axis, d), committed_displacement_mm=distance(center, p),
            delta_2step_deg=two_deg, center_2step_mm=two_mm,
            raw_2step_deg=angle(row["raw_axis"], states[k-2]["raw_axis"]) if k >= 3 else None,
            center_from_initial_mm=distance(center, committed[0][0]),
            two_step_near=(two_deg <= cfg["tol_deg"] and two_mm <= cfg["spacing"]/2) if k >= 2 else None,
            cycle_detected=bool(ped._two_cycle(committed[1:][-6:], cfg["spacing"], cfg["tol_deg"])),
            angle_pass=row["delta_deg"] < cfg["tol_deg"],
            displacement_pass=row["displacement_mm"] <= cfg["spacing"],
            update="reverse_half_step" if damped else "full_step",
            state=side.exit_reason if k == side.iterations else "continue",
        )
        rows.append(row)
    return rows


def capture_case():
    prior = read_json(PREVIOUS)
    # Use ASCII relative paths from the repository root on Windows.
    source = SOURCE.relative_to(ROOT) if Path.cwd() == ROOT else SOURCE
    ct = read_scalar_image(source / "ct_roi.mha")
    bone = read_scalar_image(source / "bone.mha")
    params = load_params()
    cfg = params["localization"]
    hashes = {"volume_fingerprint": volume_fingerprint(Volume.from_sitk(ct)),
              "mask_fingerprint": volume_fingerprint(Volume.from_sitk(bone)),
              "parameters_fingerprint": parameter_fingerprint(params)}
    if not same_image_geometry(ct, bone) or any(prior[k] != v for k, v in hashes.items()):
        raise ValueError("CASE_A input or parameter mismatch with Step 6.5")
    window = inspect.signature(ped.localize_pedicles).parameters["refinement_half_window_mm"].default
    recorder = Capture(window)
    with patch.object(ped, "_trace", recorder.observe):
        result = ped.localize_pedicles(bone, ct, trace=recorder, **cfg)
    report = {"case_id": "CASE_A", **hashes, "localization": cfg,
              "refinement_half_window_mm": window, "status": result.status, "sides": {}}
    for key, name in SIDES.items():
        side = next(s for s in result.sides.values() if s.side_lps == name)
        prev = prior["pedicle"]["sides"][key]
        if ((side.status, side.exit_reason, side.iterations) !=
                (prev["status"], prev["exit_reason"], prev["iterations"]) or
                not np.isclose(side.last_angle_change_deg, prev["last_angle_change_deg"], atol=1e-8, rtol=0)):
            raise ValueError("CASE_A result differs from Step 6.5")
        states = recorder.states[name]
        report["sides"][key] = {"status": side.status, "exit_reason": side.exit_reason,
                                "initial": states[0], "iterations": iterations(states, side, cfg)}
    return report

def audit_comparison(cfg):
    """Apply the production predicate to the archived committed axes, without replaying the fit."""
    tests = read_json(AUDIT / "fit_window_test.json")
    replay = read_json(AUDIT / "replay.json")
    rows = replay["iterations"]
    states = [(np.array(x["committed_center"]), np.array(x["committed_axis"])) for x in rows]
    hit = ped._two_cycle(states[-6:], cfg["spacing"], cfg["tol_deg"])
    return {
        "reference_seed_5mm": tests["5.0"], "reference_seed_2mm": tests["2.0"],
        "automatic_5mm": tests["automatic_5.0"], "automatic_2mm": tests["automatic_2.0"],
        "cycle_detected_last_six": bool(hit),
        "final_delta_2step_deg": angle(states[-1][1], states[-3][1]),
        "final_center_2step_mm": distance(states[-1][0], states[-3][0]),
        "raw_axis_interfit_deg": replay["pair"]["raw_interfit_angle_deg"],
        "final_used_sections": [len(x["accepted_offsets"]) for x in rows[-6:]],
    }


def assess_support(row):
    """Offline fits on recorded centroids only. Neither fit is sent to the localizer."""
    points = [x for x in row["fit_sections"] if x["state"] == "used"]
    xyz = np.array([x["center"] for x in points])
    offsets = np.array([x["offset_mm"] for x in points])
    d = np.asarray(row["input_axis"])
    raw = ped._fit_axis(xyz, d)
    np.testing.assert_allclose(raw, row["raw_axis"], atol=1e-9, rtol=0)
    inside = np.abs(offsets) <= 2.0
    center_fit = ped._fit_axis(xyz[inside], d) if inside.sum() >= 3 else None
    row["used_range_mm"] = [float(offsets.min()), float(offsets.max())]
    row["offline_central_2mm"] = {
        "n": int(inside.sum()),
        "delta_deg": angle(d, center_fit) if center_fit is not None else None,
        "angle_to_original_fit_deg": angle(raw, center_fit) if center_fit is not None else None,
    }


def summarize(section):
    rows = section["iterations"]
    for i, row in enumerate(rows):
        assess_support(row)
        # A repeating choice of section can modulate an otherwise alternating axis.
        row["delta_4step_deg"] = angle(row["axis"], rows[i-4]["axis"]) if i >= 4 else None
        row["center_4step_mm"] = distance(row["center"], rows[i-4]["center"]) if i >= 4 else None
    last = rows[-10:]
    two_step = [x for x in rows if x["iter"] >= 3 and x["two_step_near"]]
    best = min(rows, key=lambda x: x["delta_deg"])
    def median(values):
        return float(np.median(values))
    return {
        "n": len(rows), "damped_n": sum(x["damped"] for x in rows),
        "candidate_clipped_n": sum(x["candidate_clipped"] for x in rows),
        "cycle_detected_iters": [x["iter"] for x in rows if x["cycle_detected"]],
        "two_step_near_iters_excluding_seed": [x["iter"] for x in two_step],
        "angle_pass_n": sum(x["angle_pass"] for x in rows),
        "displacement_pass_n": sum(x["displacement_pass"] for x in rows),
        "max_center_from_initial_mm": max(x["center_from_initial_mm"] for x in rows),
        "best_iter": best["iter"], "min_delta_deg": best["delta_deg"],
        "last10_median_delta_deg": median([x["delta_deg"] for x in last]),
        "last10_median_committed_deg": median([x["committed_delta_deg"] for x in last]),
        "last10_median_2step_deg": median([x["delta_2step_deg"] for x in last]),
        "last10_median_offline_central_2mm_delta_deg": median(
            [x["offline_central_2mm"]["delta_deg"] for x in last]),
        "last10_used_sections": [x["used_sections"] for x in last],
        "last10_offset_mm": [x["selected_offset_mm"] for x in last],
        "last10_area_mm2": [x["area_mm2"] for x in last],
        "last10_tied_minima_n": sum(len(x["minimum_ties_mm"]) > 1 for x in last),
        "zero_tied_but_not_selected_iters": [x["iter"] for x in rows if x["selected_offset_mm"] != 0
                                              and 0 in x["minimum_ties_mm"]],
    }


def analyze(report):
    cfg = report["localization"]
    report["definitions"] = {
        "iter": "第 0 轮为自动初值。第 1 至 25 轮为沿当前轴重采样后重新拟合。",
        "coordinates": "LPS mm。axis、center 是实际更新值，input 为更新前状态，raw 为未阻尼候选。",
        "delta_deg": "输入轴到未阻尼拟合轴的夹角，与 Step 6.5 的 last_angle_change_deg 同义。",
        "committed_delta_deg": "输入轴到实际更新轴的夹角。",
        "delta_2step_deg": "实际更新轴与两轮前实际轴的夹角。第 2 轮对比初值，第 1 轮为 null。",
        "delta_4step_deg": "与四轮前已提交的迭代轴比较，从第 5 轮起记录。仅作诊断，不是退出条件。",
        "raw_2step_deg": "未阻尼拟合轴与两轮前未阻尼拟合轴的夹角。",
        "displacement_mm": "输入中心到候选中心的距离。committed_displacement_mm 为实际位移。",
        "section_inscribed_diameter_mm": "选中截面的二维内切圆直径，按 0.5 mm 网格测量，非收敛后的正式内径。",
        "fit_sections": "以选中截面为零点。used 纳入拟合，edge 接触局部视野边界，empty 无连通域。",
        "selected_offset_mm": "相对本轮输入中心沿输入轴的偏移。minimum_ties_mm 为三点中值平滑后并列最小位置。",
        "convergence": "原始角度变化 < 0.2° 且候选中心位移 <= 0.5 mm，按原始判据判断。",
        "two_cycle": "六个已更新状态中，最后相邻两态不同，四组隔轮状态均须角差 <= 0.2°、中心距 <= 0.25 mm。",
        "offline_central_2mm": "仅用已记录的中心 ±2 mm 截面重新拟合，以评估窗口敏感性。未回写轴线或重新迭代。",
    }
    report["prior_audit"] = audit_comparison(cfg)
    for s in report["sides"].values():
        s["summary"] = summarize(s)
    # Interpret only the reproduced CASE_A run, not arbitrary inputs.
    left, right = [report["sides"][k]["iterations"] for k in ("L", "R")]
    report["analysis"] = {
        "L": (f"大幅近两周期振荡。末轮原始角差 {left[-1]['delta_deg']:.3f}°，实际更新 "
              f"{left[-1]['committed_delta_deg']:.3f}°，隔轮角差 {left[-1]['delta_2step_deg']:.3f}°。"
              f"与第 21 轮仅差 {left[-1]['delta_4step_deg']:.3f}° 和 {left[-1]['center_4step_mm']:.3f} mm。"
              "末段选面偏移每四轮重复，拟合截面数量交替变化，未通过严格两周期判据。"),
        "R": (f"先衰减后回弹。第 17 轮 {right[16]['delta_deg']:.3f}°，第 22 轮 "
              f"{right[21]['delta_deg']:.3f}°，末轮 {right[-1]['delta_deg']:.3f}°。"
              "小幅振荡伴选面跳动，非持续单调收敛，亦非稳定两周期。"),
        "comparison": ("旧审计的参考初值、±5 mm 窗口触发严格两周期。自动初值在首轮因选中截面触边退出。"
                       "CASE_A 左侧有类似反向更新，双侧均未出现这两种退出条件。"),
        "hypothesis": ("pedicle.py 389–394 行中值平滑后优先选取首个并列最小值。"
                       "第 25 轮两侧均在 -0.5 与 0 mm 并列时选取前者。"
                       "570–573 行触边剔除会改变参与拟合的截面。建议验证并列时就近选面及持续反转时自适应阻尼。"),
        "window_check": ("对原轨迹中的截面离线缩窗至 ±2 mm，双侧末 10 轮角差中位数均上升。"
                         "未按新窗口重新迭代，不能据此推断最终收敛与否。"),
        "limits": "未发现选中截面触边或中心持续远离初始位置。无独立峡部真值，不能据此证明初始位置正确。",
    }

def plot(report, path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    matplotlib.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"],
                                "axes.unicode_minus": False})
    fig = Figure(figsize=(13.6, 8.5), facecolor="#f4f7fa")
    FigureCanvasAgg(fig)
    ink, muted = "#142d44", "#465f73"
    series = [("delta_deg", "阻尼前拟合角差", "#00695e", "o", "-"),
              ("committed_delta_deg", "实际更新角差", "#ce5714", "s", "-"),
              ("delta_2step_deg", "隔轮角差", "#6149ac", "D", "--")]
    fig.text(.065, .925, "CASE_A    /    椎弓根轴线收敛诊断", size=21, weight="bold", color=ink)
    fig.text(.065, .88, "每侧 25 轮    ·    角度单位为度    ·    隔轮角差采用阻尼后的实际轴线",
             size=11, color=muted)
    legend = [Line2D([], [], lw=2, marker=m, ms=5, color=c, ls=ls, label=label)
              for _, label, c, m, ls in series]
    legend.append(Line2D([], [], lw=1.3, color="#9b3542", ls=":", label="角度阈值 0.2°"))
    fig.legend(handles=legend, loc="center left", bbox_to_anchor=(.055, .827),
               ncol=4, frameon=False, labelcolor=ink, fontsize=10.5, columnspacing=2.5)
    tol = report["localization"]["tol_deg"]
    for i, key in enumerate(("L", "R")):
        rows = report["sides"][key]["iterations"]
        y = .495 - i * .37
        name = ("左侧    /    近两周期振荡", "右侧    /    衰减后回弹")[i]
        fig.text(.065, y+.25, name, size=13, weight="bold", color=ink)
        fig.text(.655, y+.25, ("末 10 轮    /    隔轮角差", "末 10 轮    /    角差放大")[i],
                 size=12, weight="bold", color=ink)
        for zoom in (False, True):
            ax = fig.add_axes([.655, y, .302, .218] if zoom else [.065, y, .525, .218])
            subset = rows[-10:] if zoom else rows
            plot_series = series[2:] if zoom and i == 0 else series
            for field, _, color, marker, style in plot_series:
                ax.plot([r["iter"] for r in subset], [r[field] for r in subset], color=color,
                        linewidth=1.9, marker=marker, markersize=4 if zoom else 3.2, linestyle=style)
            ax.axhline(tol, color="#9b3542", lw=1.3, ls=":", zorder=1)
            if not zoom:
                ax.axvspan(15.5, 25.5, facecolor="#e6f0f5", zorder=0)
            ax.set(xlim=(15.6, 25.4) if zoom else (.5, 25.5),
                   ylim=((-0.04, 1.4) if i == 0 else (-.3, 10)) if zoom
                   else ((-1, 38) if i == 0 else (-2, 71)))
            ax.set_xticks(range(16, 26) if zoom else [1, 5, 10, 15, 20, 25])
            ax.tick_params(axis="both", labelsize=9, labelcolor=muted, length=0, pad=6)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#d8e2e9", lw=.7)
            for sp in ax.spines.values():
                sp.set_visible(False)
            if not zoom:
                ax.annotate(f"{rows[-1]['delta_deg']:.2f}°", (25, rows[-1]["delta_deg"]),
                            xytext=(4, 10), textcoords="offset points", ha="right",
                            size=10, weight="bold", color=series[0][2])
    fig.text(.065, .045, "横轴为迭代轮次。收敛还要求候选中心位移不超过 0.5 mm。两侧均达到迭代上限。",
             size=10, color=muted)
    fig.savefig(path, dpi=155, metadata={"Title": "CASE_A axis convergence", "Software": "Step 6.6"})


def main():
    if OUTPUT.exists():
        raise FileExistsError("choose a new output folder to preserve the previous trace")
    report = capture_case()
    analyze(report)
    with TemporaryDirectory(dir=RESULT) as tmp:
        folder = Path(tmp) / "diagnosis"
        folder.mkdir()
        data = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
        (folder / "trace.json").write_text(data + "\n", encoding="utf-8")
        plot(report, folder / "delta_plot.png")
        folder.rename(OUTPUT)
    for key, side in report["sides"].items():
        print("CASE_A", key, side["exit_reason"], len(side["iterations"]),
              "last delta_deg", round(side["iterations"][-1]["delta_deg"], 6))


if __name__ == "__main__":
    main()
