from __future__ import annotations

"""Read-only localisation audit. No annotation is passed to the localizer."""
import argparse
from collections import Counter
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
from planning.coords import Volume
from planning.construct.model import _json_value
from planning.params import load_params
from planning.public_reference import side_masks
from tools import batch_eval_cases as batch


OUT = Path("result/m5_1_audit")
BEFORE = Path("result/batch_eval_real")
AFTER = Path("result/batch_eval_m5_1")
ANGLES = np.deg2rad(np.arange(180))
NORMALS = np.vstack((np.cos(ANGLES), np.sin(ANGLES)))


def _plane(frame, j, comp, labels, restrict, sign, limit):
    u, w = frame.coord(0), frame.coord(2)
    if restrict:
        u = u[sign * u > 0]
    w = w[abs(w) <= limit]
    s = frame.coord(1)[j]
    local = np.array([[x, s, z] for x in (u[0], u[-1]) for z in (w[0], w[-1])])
    geom = labels.geom
    corners = geom.world_to_cindex(frame.center + local @ frame.axes.T)
    out = dict(offset_mm=s, image_outside=bool(((corners < -.5) | (corners >= geom.size-.5)).any()),
               min_feret_mm=None, frame_clipped=False, boundary_voxels=0, label=None)
    if comp is None:
        return out
    rr, cc = np.nonzero(comp)
    pts = frame.geom.index_to_world(np.column_stack((cc, np.full_like(rr, j), rr)))
    idx = geom.world_to_index(pts)
    on_edge = np.any((idx == 0) | (idx == geom.size - 1), axis=1)
    # Project the pixel squares, not only their centres, at one-degree intervals.
    edge = comp.copy()
    edge[1:-1, 1:-1] &= ~(comp[:-2, 1:-1] & comp[2:, 1:-1] &
                           comp[1:-1, :-2] & comp[1:-1, 2:])
    spans = np.ptp(np.argwhere(edge) @ NORMALS, axis=0) + abs(NORMALS).sum(axis=0)
    out.update(min_feret_mm=frame.spacing*spans.min(), frame_clipped=ped._touches_edge(comp),
               boundary_voxels=int(on_edge.sum()), center=pts.mean(axis=0),
               label=int(labels.sample_nearest(pts.mean(axis=0), fill=-1)[0]))
    return out


def _track(labels, bone, ct, options):
    # Observe the exact component and search window used, including rejected minima.
    sweep, choose = ped._sweep, ped._isthmus_index
    history = []
    events = []
    state = {}

    def observe(frame, sign, seed_u, seed_w, restrict, limit):
        result = sweep(frame, sign, seed_u, seed_w, restrict, limit)
        state.update(frame=frame, sign=sign, restrict=restrict, limit=limit, result=result)
        return result

    def minimum(s, areas, window, **kwargs):
        j, reason = choose(s, areas, window, **kwargs)
        f = state["frame"]
        _, _, centers, comps = state["result"]
        sm = ped._median3(areas)
        valid = np.flatnonzero(np.isfinite(sm) & (s >= window[0]) & (s <= window[1]))
        pick = j
        if pick is None and len(valid):
            pick = valid[np.argmin(sm[valid])]
            if kwargs.get("prefer_offset_mm", 0.) is not None:
                tied = valid[np.isclose(sm[valid], sm[pick], atol=kwargs.get("area_atol_mm2", 1e-9), rtol=0)]
                pick = tied[np.argmin(abs(s[tied] - kwargs.get("prefer_offset_mm", 0.)))]
        if state["restrict"]:
            side = "left" if state["sign"] * f.axes[0, 0] > 0 else "right"
            history.append(dict(side=side, sweeps=[]))
        steps = history[-1]["sweeps"]
        u = f.coord(0)
        if state["restrict"]:
            u = u[u * state["sign"] > 0]
        rec = dict(iteration=len(steps), window_mm=window, u_mm=[u[0], u[-1]],
                   w_limit_mm=state["limit"], sweep_mm=[s[0], s[-1]], spacing=f.spacing,
                   center=f.center, axes=f.axes, rejected=reason, selected=j is not None)
        # Full diagnostic curves for the first three sweeps. Later steps keep the minimum.
        indices = range(len(s)) if len(steps) <= 2 else ([] if pick is None else [pick])
        planes = []
        for k in indices:
            plane = _plane(f, k, comps[k], labels, state["restrict"], state["sign"], state["limit"])
            plane.update(area_mm2=areas[k], median_area_mm2=sm[k])
            planes.append(plane)
            if k == pick:
                rec["minimum"] = plane
        if len(steps) <= 2:
            rec["curve"] = planes
        if pick is not None:
            support = centers[(np.abs(s - s[pick]) <= 5) & np.isfinite(centers).all(axis=1)]
            if len(support) > 1:
                rec["support_max_jump_mm"] = np.linalg.norm(np.diff(support, axis=0), axis=1).max()
        steps.append(rec)
        return j, reason

    def trace(event):
        if event["reason"] in ("refit_before_damping", "automatic_initial_before_refinement"):
            events.append(event)

    trace.record_refit = True
    with patch.object(ped, "_sweep", observe), patch.object(ped, "_isthmus_index", minimum):
        result = ped.localize_pedicles(bone, ct, trace=trace, **options)
    return result, history, events


def _case(case_id, level, vol, mask, bone):
    # The historical path is still available for diagnostics. Do not bypass
    # the new guard. Historical outcomes come from the frozen ledger below.
    options = dict(load_params()["localization"], initial_support="original")
    ct = vol.to_sitk()
    labels = Volume.from_sitk(mask)
    result, history, events = _track(labels, bone, ct, options)
    pad = np.ceil(12 / np.asarray(bone.GetSpacing())).astype(int).tolist()
    padded = ped.localize_pedicles(sitk.ConstantPad(bone, pad, pad, 0),
                                    sitk.ConstantPad(ct, pad, pad, -1000), **options)
    refs, _ = side_masks(mask, 3, 7)
    fr = result.frame
    axes = np.stack([fr.lr, fr.ap, fr.si], axis=1)
    checks = batch._reference_check(mask, bone, result)
    sides = {}
    for key, p in result.sides.items():
        side = p.side_lps
        rec = next(r for r in history if r["side"] == side)
        q = padded.sides[key]
        rec.update(status=p.status, reason=p.exit_reason, iterations=p.iterations,
                   residual=p.last_angle_change_deg, final_center=p.isthmus_center, axis=p.axis,
                   padded_reason=q.exit_reason, padded_iterations=q.iterations,
                   padded_center_shift_mm=np.linalg.norm(q.isthmus_center-p.isthmus_center),
                   updates=[r for r in events if r["side"] == side])
        ref = refs[side]
        pts = labels.geom.index_to_world(np.argwhere(sitk.GetArrayViewFromImage(ref))[:, ::-1])
        rec["reference_local"] = (pts.mean(0)-fr.canal_center) @ axes
        for sweep in rec["sweeps"]:
            if "minimum" in sweep and "center" in sweep["minimum"]:
                c = sweep["minimum"]["center"]
                sweep.update(local=(c-fr.canal_center) @ axes,
                             nearest_voxel_mm=np.linalg.norm(pts-c, axis=1).min())
        if len(rec["sweeps"]) > 1:
            d = rec["sweeps"][1]["axes"][:, 1]
            rec["initial_axis_local"] = d @ axes
            rec["initial_ap_angle_deg"] = ped._angle_deg(d, fr.ap)
        sides[side] = rec
    return dict(case_id=case_id, level=level, frame=vars(fr), reference=checks, sides=sides)


def capture(root):
    state = json.loads((BEFORE / ".progress.json").read_text(encoding="utf-8"))
    paths = batch._files(root)
    if batch._fingerprint(paths, root) != state["signature"][0]:
        raise ValueError("different cohort")
    pairs, _ = batch.discover(paths)
    cases = []
    for i, (ct, m, level) in enumerate(pairs, 1):
        code = f"CASE_{i:04d}"
        mask = sitk.ReadImage(batch._reader_path(m))
        batch._labels(mask, "lumase", level)
        vol, bone = batch._load(batch._reader_path(ct), mask, None, False)
        rec = _case(code, level, vol, mask, bone)
        old = state["done"][code]["rows"][0]
        for side, data in rec["sides"].items():
            prefix = side[0].upper()
            prior = old[prefix+"_exit_reason"]
            if prior == "angle_converged" and data["reason"] == "anatomical_plausibility_failed":
                if not np.isclose(data["residual"], old[prefix+"_last_angle_deg"], atol=1e-9, rtol=0):
                    raise ValueError("different historical solution")
                data["replay_guard"] = data["reason"]
                data["reason"], data["status"] = prior, old[prefix+"_status"]
                rec["reference"] = old["reference"]
            if (old[prefix+"_exit_reason"], old[prefix+"_iters"]) != (data["reason"], data["iterations"]):
                raise ValueError("audit must use frozen baseline")
        cases.append(rec)
        print(code, "traced", flush=True)
    batch._json_file(OUT / "baseline_trace.json", _json_value(cases))


def _plotting():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": "#142c43",
                         "axes.titlecolor": "#142c43", "savefig.facecolor": "white"})
    return plt


def overlay(c, vol, labels):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    plt = _plotting()
    fig = plt.figure(figsize=(13.2, 9.4))
    fig.text(.04, .945, "CASE_0002    /    Bilateral false convergence", fontsize=21, weight="bold")
    body, bridge, seed, end = "#ac9aff", "#23e6c7", "#ffcc47", "#ff516a"
    fig.legend(handles=[Patch(color=bridge, label="Pedicle  ·  3"), Patch(color=body, label="Body  ·  7"),
                        Line2D([], [], color=seed, marker="x", lw=0, mew=2, ms=9, label="Initial centre (projected)"),
                        Line2D([], [], color=end, marker="o", lw=0, mfc="none", mew=2, ms=9, label="Final centre")],
               loc="upper left", bbox_to_anchor=(.035, .92), ncol=4, frameon=False, fontsize=11)
    # Isotropic physical sampling. All three planes cross the final point, even
    # with oblique source geometry. The seed symbol is an orthogonal projection.
    axes = np.eye(3)
    planes = [("Axial", axes[0], axes[1], "R", "L"),
              ("Sagittal", axes[1], -axes[2], "A", "P"),
              ("Coronal", axes[0], -axes[2], "R", "L")]
    for row, side in enumerate(("left", "right")):
        data = c["sides"][side]
        pt = np.asarray(data["final_center"])
        delta = np.asarray(data["sweeps"][0]["minimum"]["center"])-pt
        distance = c["reference"]["centers"][side]["nearest_voxel_mm"]
        y = .515 - row*.40
        fig.text(.04, y+.322, side.upper() + f"    /    {distance:.3f} mm", weight="bold", fontsize=14)
        fig.text(.305, y+.322, f"{data['iterations']} iterations     ·     residual {data['residual']:.3f}°"
                 "     ·     final label 2", fontsize=11)
        for col, (name, u, v, lo, hi) in enumerate(planes):
            ax = fig.add_axes([.04+col*.31, y, .299, .304])
            x, z = np.meshgrid(np.linspace(-30, 30, 601), np.linspace(-21.6, 21.6, 433))
            pts = pt + x[..., None]*u + z[..., None]*v
            ct = vol.sample_linear(pts.reshape(-1, 3), fill=-1000).reshape(x.shape)
            seg = labels.sample_nearest(pts.reshape(-1, 3), fill=0).reshape(x.shape)
            ax.imshow(ct, extent=(-30, 30, 21.6, -21.6), vmin=-400, vmax=1300, cmap="gray")
            for k, color in ((7, body), (3, bridge)):
                if (seg == k).any():
                    ax.contourf(x, z, seg==k, levels=[.5, 1.5], colors=[color], alpha=.28)
                    ax.contour(x, z, seg==k, levels=[.5], colors=[color], linewidths=1.1)
            for xx, zz, symbol, color in [(delta@u, delta@v, "x", seed), (0., 0., "o", end)]:
                for stroke, width in [("#101929", 4.2), (color, 2.2)]:
                    ax.plot(xx, zz, marker=symbol, ms=11, mfc="none", mec=stroke, mew=width, ls="none")
            ax.text(.035, .9, name, transform=ax.transAxes, color="white", weight="bold",
                    bbox=dict(fc="#102337", alpha=.86, ec="none", pad=3.5))
            for xx, text in [(.048, lo), (.95, hi)]:
                ax.text(xx, .06, text, color="white", ha="center", weight="bold", transform=ax.transAxes)
            ax.plot([14, 24], [17.7, 17.7], lw=2, color="white")
            ax.text(19, 16.3, "10 mm", color="white", ha="center", fontsize=9)
            ax.set_axis_off()
    fig.text(.04, .053, "Distances are 3D offsets to the nearest ipsilateral pedicle voxel centre. "
             "Each plane passes through the final centre.", fontsize=10.5)
    fig.savefig(OUT / "case_0002_false_convergence_overlay.png", dpi=250)
    plt.close(fig)


def curves(cases):
    plt = _plotting()
    fig, axs = plt.subplots(4, 3, figsize=(14, 12), sharex=True)
    fig.subplots_adjust(top=.90, bottom=.07, left=.055, right=.985, hspace=.44, wspace=.18)
    fig.suptitle("Minimum Feret width by scan position", fontsize=19, weight="bold", y=.982)
    for i, ax in enumerate(axs.flat):
        case = cases[i//2]
        side = ("left", "right")[i % 2]
        data = case["sides"][side]
        for sweep, color in zip(data["sweeps"][:3], ("#194a79", "#008577", "#d05222")):
            it = sweep["iteration"]
            curve = [p for p in sweep["curve"] if abs(p["offset_mm"]) <= 12]
            ax.plot([p["offset_mm"] for p in curve], [p["min_feret_mm"] for p in curve],
                    color=color, lw=1.8, label=("Initial AP" if not it else f"Refinement {it}"))
            m = sweep["minimum"]
            ax.scatter(m["offset_mm"], m["min_feret_mm"], s=52, color=color, zorder=5,
                       marker="o" if sweep["selected"] and not m["frame_clipped"] else "X",
                       edgecolor="white", linewidth=.7)
        ax.axvspan(-8, 8, color="#e9f1f7", zorder=-1)
        ax.set_title(case["case_id"] + "   /   " + side.upper(), loc="left", weight="bold", fontsize=11)
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_xticks(np.arange(-12, 13, 4))
        ax.grid(axis="y", alpha=.25)
    fig.legend(*axs.flat[2].get_legend_handles_labels(), ncol=3, loc="upper center",
               bbox_to_anchor=(.5, .957), frameon=False)
    fig.text(.52, .018, "Offset from each scan centre (mm)    /    Shading: refinement search window"
             "    /    X: rejected or clipped minimum", ha="center")
    fig.supylabel("Minimum Feret width (mm)", x=.005, fontsize=11)
    fig.savefig(OUT / "section_width_profiles.png", dpi=190)
    plt.close(fig)


def baseline_report(cases):
    lines = ["# M5-1 修复前定位审计", "",
             "逐侧回放上一轮筛选，保持原始网格、收敛与触边判据。金标准只参与复核。"
             "第 0 轮按 AP 方向，随后垂直于上一轮轴线扫描。"
             "薄层轮廓最小 Feret 宽度以像素方格为单位按 1° 投影计算，选点仍用三点中值截面积。"
             "完整逐平面数据见 baseline_trace.json，图中展示相对中心 ±12 mm。", "",
             "## 早退归因", "",
             "| 编号 | 侧 | 初始轴偏离 AP (°) | 初始 ±5 mm 最大相邻中心跳变 (mm) | "
             "退出轮 | 末轮偏移 (mm) | 平面越界 | 骨触原图边界 | 局部触框 | 退出原因 |",
             "|---|---|---:|---:|---:|---:|---|---|---|---|"]
    failed = []
    for c in cases:
        for side, r in c["sides"].items():
            m = r["sweeps"][-1]["minimum"]
            if r["status"] != "ok":
                failed.append(r)
            lines.append(f"| {c['case_id']} | {side} | {r['initial_ap_angle_deg']:.1f} | "
                         f"{r['sweeps'][0]['support_max_jump_mm']:.2f} | {r['iterations']} | "
                         f"{m['offset_mm']:.2f} | {m['image_outside']} | {m['boundary_voxels'] > 0} | "
                         f"{m['frame_clipped']} | {r['reason']} |")
    n = len(failed)
    counts = Counter(r["reason"] for r in failed)
    contact = sum(r["sweeps"][-1]["minimum"]["boundary_voxels"] > 0 for r in failed)
    outside = sum(r["sweeps"][-1]["minimum"]["image_outside"] for r in failed)
    same = sum(r["reason"] == r["padded_reason"] for r in failed)
    lines += ["", f"早退 {n} 侧中，末轮所选平面有 {outside} 侧部分超出原图，"
              f"但所选连通域命中原图边界体素为 {contact} 侧。只向外补 12 mm 背景后，"
              f"{same}/{n} 侧退出原因不变。无直接证据支持由缺少背景外圈引发早退。"
              "背景无法还原视野外未知骨组织。", "",
              f"细化框为 30 × 24 × 30 mm，轴向搜索范围为 ±8 mm。"
              f"{counts['minimum_at_window_edge']} 侧在后端 −8 mm 选到面积极小值，"
              f"{counts['isthmus_contour_truncated']} 侧的所选连通域触及局部截面框。"
              "两者按首个拒绝原因互斥计数。初始轴来自 ±5 mm 范围的截面质心拟合，"
              "邻接截面并入突起或椎体使质心跳变。应优先剔除不连续支撑，不能仅据此推断窗口太小。", "",
              "![截面曲线](section_width_profiles.png)", "", "## CASE_0002 假收敛", ""]
    case = cases[1]
    for side, data in case["sides"].items():
        first = data["sweeps"][0]
        m = first["minimum"]
        alt = min((p for p in first["curve"] if p["label"] == 3 and
                   first["window_mm"][0] <= p["offset_mm"] <= first["window_mm"][1]),
                  key=lambda p: p["median_area_mm2"])
        lines.append(f"- {side} 初始扫描在 {m['offset_mm']:.2f} mm 选到标签 {m['label']}，"
                     f"中值面积 {m['median_area_mm2']:.2f} mm²。中心位于标签 3 的候选最小中值面积"
                     f"为 {alt['median_area_mm2']:.2f} mm²，出现在 {alt['offset_mm']:.2f} mm。"
                     f"初始至末轮的中心标签序列为 {','.join(str(v['minimum']['label']) for v in data['sweeps'])}。"
                     f"第 {data['iterations']} 轮残差 {data['residual']:.3f}°，距同侧标签 3 最近体素中心"
                     f" {case['reference']['centers'][side]['nearest_voxel_mm']:.3f} mm。")
    lines += ["", "后方较小的骨截面使全窗面积最小值选错骨性结构。"
              "随后的局部重采样仍追随相邻连通域，收敛条件只检验角差和位移。"
              "两条轴线均向前外上方离开椎体，需独立检验骨桥是否朝向椎体并到达椎管前方。", "",
              "![假收敛](case_0002_false_convergence_overlay.png)"]
    batch._write(OUT / "audit_summary.md", "\n".join(lines)+"\n")


def render_baseline(root):
    cases = json.loads((OUT / "baseline_trace.json").read_text(encoding="utf-8"))
    paths = batch._files(root)
    signature = json.loads((BEFORE / ".progress.json").read_text(encoding="utf-8"))["signature"]
    if batch._fingerprint(paths, root) != signature[0]:
        raise ValueError("different cohort")
    ct, m, _ = batch.discover(paths)[0][1]
    mask = sitk.ReadImage(batch._reader_path(m))
    vol, _ = batch._load(batch._reader_path(ct), mask, None, False)
    overlay(cases[1], vol, Volume.from_sitk(mask))
    curves(cases)
    baseline_report(cases)


def controls(root):
    """Isolate numerical padding sensitivity and the final guard with the old seed."""
    from planning.anatomy.padding import pad_volume_and_mask_if_touching_boundary
    from itertools import product
    paths = batch._files(root)
    state = json.loads((BEFORE / ".progress.json").read_text(encoding="utf-8"))
    if batch._fingerprint(paths, root) != state["signature"][0]:
        raise ValueError("different cohort")
    options = load_params()["localization"]
    results = []
    for i, (ct, m, _) in enumerate(batch.discover(paths)[0], 1):
        code = f"CASE_{i:04d}"
        mask = sitk.ReadImage(batch._reader_path(m))
        v, bone = batch._load(batch._reader_path(ct), mask, None, False)
        pv, pb = pad_volume_and_mask_if_touching_boundary(v, bone)
        corners = np.array(list(product(*[(0, x-1) for x in v.geom.size])))
        shift = (pv.geom.size-v.geom.size)//2
        error = np.linalg.norm(pv.geom.index_to_world(corners+shift) -
                               v.geom.index_to_world(corners), axis=1).max()
        if error >= 1e-9:
            raise ValueError("coordinate shift")
        r = ped.localize_pedicles(bone, v.to_sitk(), **options)
        record = dict(case_id=code, max_corner_error_mm=float(error),
                      adaptive_unpadded={s.side_lps: s.exit_reason for s in r.sides.values()})
        early = ped.localize_pedicles(pb, pv.to_sitk(), **options)
        record["pad_first_control"] = {s.side_lps: s.exit_reason for s in early.sides.values()}
        if code == "CASE_0002":
            old = ped.localize_pedicles(bone, v.to_sitk(), initial_support="original", **options)
            record["original_seed_guard"] = {
                s.side_lps: [s.exit_reason, s.iterations, s.last_angle_change_deg]
                for s in old.sides.values()}
        results.append(record)
    batch._json_file(OUT / "padding_control.json", results)


def _read(folder):
    obj = json.loads((folder / "failure_summary.json").read_text(encoding="utf-8"))
    with (folder / "per_level_results.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    refs = {c["case_id"]: c for c in obj["reference_checks"]}
    if len(rows) != 6 or len(refs) != len(rows) or obj["errors"]:
        raise ValueError("incomplete evaluation")
    counts = Counter()
    for row in rows:
        ref = refs[row["case_id"]]
        for side, name in (("L", "left"), ("R", "right")):
            status = row[side+"_status"]
            if status == "ok":
                if name not in ref["centers"]:
                    raise ValueError("missing independent reference")
                if int(row[side+"_candidates"]) > 0:
                    outcome = "candidates"
                else:
                    outcome = next((flag[2:] for flag in json.loads(row["flags"])
                                    if flag.startswith(side+"_")), "no_candidates")
            else:
                outcome = row[side+"_exit_reason"]
            counts[outcome] += 1
    obj["side_outcomes"] = dict(counts)
    obj["initial_hits"] = sum(v["inside"] for r in refs.values() for v in r["initial"].values())
    obj["ok"] = sum(r[s+"_status"] == "ok" for r in rows for s in "LR")
    obj["hits"] = sum(v["inside"] for r in refs.values() for v in r["centers"].values())
    return obj, rows


def _funnel_plot(before, after):
    plt = _plotting()
    fig, ax = plt.subplots(figsize=(11.6, 5.7))
    fig.subplots_adjust(left=.085, bottom=.23, right=.974, top=.79)
    fig.text(.045, .912, "Five-stage evaluation on paired vertebral CT crops", size=18, weight="bold")
    fig.text(.045, .848, "Six matched volumes    /    L1, L3 and L5    /    At least one eligible side at each stage",
             size=10.5, color="#47627a")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e1e8ee", lw=.85)
    x = np.arange(5)
    for offset, obj, name, color in ((-.188, before, "Baseline", "#506988"),
                                    (.188, after, "M5-1", "#007e73")):
        values = [r["passed"] for r in obj["funnel"]]
        ax.bar(x+offset, values, width=.33, color=color, label=name, zorder=3)
        for xi, value in zip(x+offset, values):
            label = f"{value} / 6" + "\n" + (f"{value/6:.1%}" if value not in (0, 6) else f"{value/6:.0%}")
            ax.text(xi, value+.12, label, ha="center", color=color, fontsize=9.6, weight="bold")
    ax.set_ylim(0, 7.13)
    ax.set_yticks(range(7))
    ax.set_ylabel("Volumes passing", fontsize=11)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#a3b2c2")
    ax.tick_params(length=0, pad=8, colors="#253f54")
    labels = ["Input alignment", "Localization", "Candidates", "Safety + mechanics", "Feasible construct"]
    ax.set_xticks(x, [f"S{i+1}\n{s}" for i, s in enumerate(labels)])
    ax.legend(loc="upper right", frameon=False, ncol=2, fontsize=11)
    fig.text(.045, .048, f"Independent pedicle check across 12 sides     |     "
             f"Reported OK   {before['ok']} → {after['ok']}     |     "
             f"Confirmed centres   {before['hits']} → {after['hits']}", size=11, color="#234461")
    fig.savefig(OUT / "funnel_before_after_m5_1.png", dpi=300)
    plt.close(fig)


def compare():
    before, original = _read(BEFORE)
    after, current = _read(AFTER)
    if before["parameter_fingerprint"] != after["parameter_fingerprint"]:
        raise ValueError("different parameters")
    key = lambda rows: [(r["case_id"], r["level_tag"], r["spacing_mm"], r["size_xyz"]) for r in rows]
    if key(original) != key(current):
        raise ValueError("different inputs")
    signatures = [json.loads((d / ".progress.json").read_text(encoding="utf-8"))["signature"][0]
                  for d in (BEFORE, AFTER)]
    if signatures[0] != signatures[1]:
        raise ValueError("different cohort")
    _funnel_plot(before, after)
    control = json.loads((OUT / "padding_control.json").read_text(encoding="utf-8"))
    lines = ["", "## 修复与配对复测", "",
             "仅对显式声明为完整外接框的 ROI 补背景。各轴两端按 12 mm 向上取整，CT 填 −1000 HU，"
             "掩膜填 0。原点减去方向矩阵乘以物理扩边向量，未经确认的输入保留原始触边保护。"
             f"所有体素网格角点的最大坐标差为 {max(t['max_corner_error_mm'] for t in control):.3g} mm。"
             "是否缺失视野外组织不能由这项检查判断。", "",
             "后方、位于椎管侧缘内且初始轴朝外的极小值改在椎管中心前方重新搜索。"
             "相邻 AP 质心位移大于两个采样步或非有限时，复用连续截面支撑筛选。"
             "最终检查侧别、前方骨连续性和轴线在椎体中心深度处的偏离。"
             "不使用参考标签选点，不扩大细化框，不增加迭代预算。", "",
             "![五级漏斗](funnel_before_after_m5_1.png)", "",
             "| 阶段 | 修复前 | 修复后 |", "|---|---:|---:|"]
    for i, (a, b) in enumerate(zip(before["funnel"], after["funnel"]), 1):
        lines.append(f"| S{i} {a['name']} | {a['passed']}/6 ({a['rate']:.1%}) | "
                     f"{b['passed']}/6 ({b['rate']:.1%}) |")
    lines += ["", "## 侧别结局与独立复核", "",
              "| 每侧首个阻断原因或候选成功 | 修复前 | 修复后 |", "|---|---:|---:|"]
    a, b = before["side_outcomes"], after["side_outcomes"]
    for reason in sorted(set(a) | set(b)):
        lines.append(f"| {reason} | {a.get(reason, 0)} | {b.get(reason, 0)} |")
    lines += ["", "真值命中定义为算法返回 ok 且峡部中心最近体素落在同侧标签 3。未收敛侧不计命中。", ""]
    for label, data in (("修复前", before), ("修复后", after)):
        lines.append(f"- {label}初始中心命中 {data['initial_hits']}/12，自报 ok {data['ok']}/12，"
                     f"确认命中 {data['hits']}/12（{data['hits']/12:.1%}），"
                     f"自报成功中命中 {data['hits']}/{data['ok']}。")
    lines += ["", "## CASE_0002 守卫消融", "",
              "只保留原始初值和拟合方式，独立检查收敛后的守卫。", ""]
    for side, (reason, it, angle) in control[1]["original_seed_guard"].items():
        lines.append(f"- {side} · {it} 轮 · {angle:.3f}° · {reason}")
    lines += ["", "## 修复后逐侧结果", "",
              "| 编号 | 节段 | 左侧退出 | 右侧退出 | 左/右候选 | 本级停止 |",
              "|---|---|---|---|---|---|"]
    sensitive = []
    changes = []
    for row, test in zip(current, control):
        lines.append(f"| {row['case_id']} | {row['level_tag']} | {row['L_exit_reason']} | "
                     f"{row['R_exit_reason']} | {row['L_candidates']} / {row['R_candidates']} | "
                     f"{row['stage_failed'] or '通过'} |")
        for side, old in test["adaptive_unpadded"].items():
            new = row[side[0].upper()+"_exit_reason"]
            early = test["pad_first_control"][side]
            if old != early:
                changes.append(f"- {row['case_id']} {side} · 原图 {old}，先填充再定位 {early}")
            if old != new:
                sensitive.append(f"- {row['case_id']} {side} · 未填充 {old}，填充后 {new}")
    lines += ["", "## 填充敏感性与限制", "",
              "消融对照先填充再定位，以下侧别的退出原因相对原图发生变化。", "",
              *(changes or ["无变化。"]), "",
              "正式流程只在定位后、建立安全区和距离场之前外扩。相对未填充组的退出原因变化如下。", "",
              *(sensitive or ["无变化。"]), "",
              "坐标一致不保证最近邻重采样在半体素分界处逐点相同。"
              "触框和迭代上限仍保持失败，未构造替代轴线。"
              "仅有单侧成功时，双侧交界可能不完整而使安全区域继续缺失。"
              "本组样本参与根因分析，不能视为独立外部验证。每项构造均为单节段，"
              "未验证多节段棒优化或临床安全性。"]
    report = OUT / "audit_summary.md"
    prefix = report.read_text(encoding="utf-8").split("\n## 修复与配对复测")[0].rstrip()
    batch._write(report, prefix+"\n"+"\n".join(lines)+"\n")
    keys = ("funnel", "ok", "hits", "initial_hits", "side_outcomes")
    batch._json_file(OUT / "comparison.json", {
        k: {name: data[name] for name in keys} for k, data in (("before", before), ("after", after))})


def main():
    parser = batch._Parser(description="Anonymous paired localization audit")
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    root = args.data_root.resolve(strict=True)
    if root == OUT.resolve() or root in OUT.resolve().parents:
        raise ValueError("invalid output")
    sitk.ProcessObject.SetGlobalWarningDisplay(False)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    if not (OUT / "baseline_trace.json").exists():
        capture(root)
    render_baseline(root)
    if args.compare:
        controls(root)
        compare()
    print("Audit complete")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("Audit failed", type(exc).__name__, file=sys.stderr)
        sys.exit(1)
