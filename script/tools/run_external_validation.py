from __future__ import annotations

"""Offline M5-3 screening and frozen evaluation. Run from the repository root."""

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import re
import subprocess
import sys

import numpy as np
import SimpleITK as sitk

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from planning.anatomy.body import same_image_geometry
from planning.params import parameter_fingerprint
from tools import batch_eval_cases as batch

OUT = Path("result/m5_3_external_val")
BASE = Path("result/batch_eval_m5_2")
PROTECTED = ("script/planning", "script/implant_lib", "script/app", "script/ui")
LEVELS = tuple(f"L{i}" for i in range(1, 6))
SEED = 5301


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL).decode().strip()


def freeze():
    files = {p.as_posix(): sha(p) for folder in PROTECTED
             for p in sorted(Path(folder).rglob("*")) if p.is_file() and "__pycache__" not in p.parts}
    baseline = read(BASE / "failure_summary.json")
    fingerprint = parameter_fingerprint()
    require(fingerprint == baseline["parameter_fingerprint"], "parameter_mismatch")
    require(sha(Path(batch.__file__)) == read(BASE / ".progress.json")["signature"][-1],
            "batch_driver_mismatch")
    return dict(git_head=git("rev-parse", "HEAD"), parameter_fingerprint=fingerprint,
                matches_m5_2_parameters=True, batch_sha256=sha(Path(batch.__file__)),
                protected_sha256=files, manifest_sha256=digest(files),
                git_stat=git("diff", "--stat", "--", *PROTECTED),
                git_diff_sha256=hashlib.sha256(subprocess.check_output(
                    ["git", "diff", "--binary", "--", *PROTECTED], stderr=subprocess.DEVNULL)).hexdigest(),
                tracked_delta=git("diff", "--shortstat", "--", *PROTECTED),
                untracked=git("ls-files", "--others", "--exclude-standard", "--", *PROTECTED).splitlines())


def subject(path):
    # Drop modality, segmentation and vertebra suffixes before comparing across datasets.
    key = re.sub(r"(?i)[_.-]l[1-5]$", "", batch._identity(path)[1])
    key = re.sub("[^a-z0-9]", "", key.lower())
    require(bool(key), "unknown_subject")
    return key


def tuning(root):
    paths = batch._files(root)
    token = batch._fingerprint(paths, root)
    pairs, skipped = batch.discover(paths)
    require(len(pairs) == 6 and not skipped, "unverified_tuning_set")
    for folder in (Path("result/batch_eval_m5_1"), BASE):
        state = read(folder / ".progress.json")
        require(state["signature"][0] == token and len(state["done"]) == 6, "tuning_set_changed")
        for i, (_, _, level) in enumerate(pairs, 1):
            rows = state["done"][f"CASE_{i:04d}"]["rows"]
            require(len(rows) == 1 and rows[0]["level_tag"] == level, "tuning_level_changed")
    keys = {subject(c): f"CASE_{i:04d}" for i, (c, _, _) in enumerate(pairs, 1)}
    require(len(keys) == len(pairs), "ambiguous_tuning_subject")
    return keys, {sha(c) for c, _, _ in pairs}, {sha(m) for _, m, _ in pairs}


def b_metadata(ct, mask):
    # A separate model-produced whole mask in the historical manifest is ineligible.
    for path in Path("docs").glob("*.json"):
        if b"LumVBCanSeg" not in path.read_bytes():
            continue
        obj = read(path)
        for rec in obj.get("cases", []):
            if (rec["dataset"] == "LumVBCanSeg" and Path(rec["ct"]).name == ct.name
                    and Path(rec["labels"]).name == mask.name and rec.get("known_common_space")
                    and rec.get("cancellous_label") == 3 and rec["level"] == "L3"
                    and "L1–L5" in obj["sources"]["LumVBCanSeg"]["mapping"]):
                return True
    return False


def screen(root, group, exclusion):
    paths = batch._files(root)
    pairs, skipped = batch.discover(paths)
    ids, cts, masks = exclusion
    counts = Counter()
    aligned, eligible = Counter(), []
    evidence, files = [], []
    for ct, mask, level in pairs:
        key = subject(ct)
        require(subject(mask) == key, "unmatched_subject")
        c, m = sha(ct), sha(mask)
        files.append((c, m))
        duplicate = key in ids or c in cts or m in masks
        counts["same_subject"] += key in ids
        counts["same_ct_file"] += c in cts
        counts["same_mask_file"] += m in masks
        counts["overlap_excluded"] += duplicate
        try:
            image = sitk.ReadImage(batch._reader_path(ct))
            seg = sitk.ReadImage(batch._reader_path(mask))
            if not same_image_geometry(image, seg):
                counts["misaligned"] += 1
                continue
            _, labels, tags = batch._labels(seg, "lumase" if group == "A" else "levels", level)
        except (RuntimeError, batch.InputError):
            counts["invalid_input"] += 1
            continue
        counts["aligned_pairs"] += 1
        if group == "B":
            verified = (b_metadata(ct, mask) and labels == list(range(1, 6))
                        and [v for _, v in tags] == labels)
            # The verified reference is cancellous bone only. Never extrapolate
            # a posterior arch or a pedicle from this subset of the anatomy.
            counts["cancellous_only" if verified else "unverified_mapping"] += 1
            if verified:
                aligned.update(LEVELS)
            evidence.append(dict(size_xyz=list(seg.GetSize()), spacing_mm=list(seg.GetSpacing()),
                                 labels=labels, cancellous_mapping_confirmed=verified,
                                 tuning_subject_match=key in ids, tuning_alias=ids.get(key)))
            continue
        if level not in LEVELS or labels != list(range(1, 8)):
            counts["unverified_mapping"] += 1
            continue
        aligned[level] += 1
        if not duplicate:
            eligible.append((c, m, key, (ct, mask, level)))
    counts["incomplete_files"] = sum(p.suffix == ".part" for p in paths)
    counts["discovered_pairs"] = len(pairs)
    counts["unpaired_masks"] = sum(skipped.values())
    counts["eligible_pairs"] = len(eligible)
    return dict(counts=dict(counts), aligned_by_level={l: aligned[l] for l in LEVELS},
                eligible_by_level={l: sum(x[3][2] == l for x in eligible) for l in LEVELS},
                paired_files_digest=digest(sorted(files)), evidence=evidence), eligible


def select(pool):
    rng = random.Random(SEED)
    result = []
    for level in LEVELS:
        items = sorted((x for x in pool if x[3][2] == level), key=lambda x: x[:2])
        if len(pool) > 30:
            rng.shuffle(items)
            items = items[:6]
        result.extend(items)
    return result


def ratio(hits, n):
    return dict(count=hits, n=n, rate=hits / n if n else None)


def metrics(rows):
    summary = batch.summarize(rows)
    n = len(rows)
    both = summary["outcomes"].get("bilateral", 0)
    partial = summary["outcomes"].get("partial", 0)
    initial = ok = seen = hits = 0
    failures = Counter()
    for row in rows:
        ref = row.get("reference", {})
        if row["error_type"]:
            failures[row["error_type"]] += 1
            continue
        for side, name in (("L", "left"), ("R", "right")):
            initial += int(ref.get("initial", {}).get(name, {}).get("inside", False))
            if row[side + "_status"] == "ok":
                ok += 1
                check = ref.get("centers", {}).get(name)
                if check is not None:
                    seen += 1
                    hits += int(check["inside"])
            reason = batch._reason(row, side)
            if reason:
                failures[(row[side + "_exit_reason"] if row[side + "_status"] != "ok" else None)
                         or reason] += 1
    truth = dict(initial=ratio(initial, 2*n), reported_ok=ok, confirmed=ratio(hits, 2*n),
                 ok_accuracy=ratio(hits, seen), unchecked_ok=ok-seen,
                 false_convergence=seen-hits if seen else None)
    return dict(cases=summary["cases"], levels=n, funnel=summary["funnel"],
                at_least_one=ratio(both+partial, n), bilateral=ratio(both, n), partial=ratio(partial, n),
                elapsed_sec=summary["elapsed_sec"], label3=truth, outcomes=summary["outcomes"],
                top_5=[dict(reason=k, count=v) for k, v in failures.most_common(5)])


def grouped(rows):
    return dict(**metrics(rows), by_level={l: metrics([r for r in rows if r["level_tag"] == l])
                                          for l in LEVELS})


def evaluate(selected, signature, resume, tight_roi):
    # Same case checkpoint and isolated probe/level workers as the existing batch driver.
    checkpoint = OUT / ".progress.json"
    state = dict(signature=signature, done={})
    if checkpoint.exists():
        state = read(checkpoint)
        require(resume and state["signature"] == signature, "resume_signature_mismatch")
    else:
        batch._json_file(checkpoint, state)
    args = argparse.Namespace(weights="balanced", mask_mode="lumase", tight_roi=tight_roi,
                              timeout_sec=90)
    rows = []
    for i, (c, m, _, pair) in enumerate(selected, 1):
        code = f"EXT_{i:04d}"
        if code not in state["done"]:
            require(sha(pair[0]) == c and sha(pair[1]) == m, "input_changed")
            state["done"][code] = batch._case(pair, code, args)
            batch._json_file(checkpoint, state)
        rows.extend(state["done"][code]["rows"])
    return rows


def table(rows):
    buf = io.StringIO(newline="")
    refs = [s+"_"+k+"_hit" for s in "LR" for k in ("initial", "centers")]
    writer = csv.DictWriter(buf, fieldnames=["cohort", *batch.FIELDS, *refs])
    writer.writeheader()
    for row in rows:
        data = {k: json.dumps(row[k]) if isinstance(row[k], list) else row[k] for k in batch.FIELDS}
        for side, name in (("L", "left"), ("R", "right")):
            for kind in ("initial", "centers"):
                data[side+"_"+kind+"_hit"] = row.get("reference", {}).get(kind, {}).get(name, {}).get("inside")
        writer.writerow(dict(cohort="A", **data))
    batch._write(OUT / "external_per_level.csv", buf.getvalue())


def show(value):
    return "NE" if not value["n"] else f"{value['count']}/{value['n']} ({value['rate']:.1%})"


def stages(g):
    return [ratio(x["passed"], g["levels"]) for x in g["funnel"]] + [g["bilateral"]]


def plot(base, ext):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    ink, dim, blue, teal = "#112f46", "#495f72", "#235980", "#007b71"
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False})
    fig = plt.figure(figsize=(13, 6.2), facecolor="white")
    fig.text(.043, .893, "椎弓根定位与规划可行性", color=ink, size=21, weight="bold")
    fig.text(.044, .82, f"M5-2  调参集  n = {base['levels']}     /     M5-3  独立集  n = {ext['levels']}"
             + ("     ·     排除重叠后无可用独立样本" if not ext["levels"] else ""),
             size=12, color=dim)
    labels = ["S1  读入与对齐", "S2  定位成功", "S3  生成候选", "S4  安全与力学", "S5  至少一侧", "S5  严格双侧"]
    for j, (pos, title) in enumerate([([.04, .19, .47, .54], "A    五级漏斗与严格双侧结果"),
                                      ([.55, .19, .41, .54], "B    各节段 S5 通过率")]):
        ax = fig.add_axes(pos)
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.axis("off")
        ax.text(0, .99, title, va="top", color=ink, size=13, weight="bold")
        for x, name, color in ((.43, "M5-2", blue), (.805, "M5-3", teal)):
            ax.text(x, .815, name, ha="center", color=color, weight="bold", size=11)
        if j == 0:
            for i, label in enumerate(labels):
                y = .704 - i*.122
                ax.text(0, y, label, size=10.5, va="center", color=ink)
                for x, data, color in ((.43, base, blue), (.805, ext, teal)):
                    value = stages(data)[i]
                    ax.add_patch(Rectangle((x-.174, y-.047), .348, .094, fc="#eef3f7"))
                    if value["n"]:
                        ax.add_patch(Rectangle((x-.174, y-.047), .348*value["rate"], .094,
                                               fc=color, alpha=.22))
                    ax.text(x, y, show(value), ha="center", va="center", size=10,
                            color=color if value["n"] else dim)
        else:
            for x in (.43, .805):
                for offset, name in zip((-.12, 0, .12), ("n", "至少一侧", "双侧")):
                    ax.text(x+offset, .724, name, color=dim, ha="center", size=9.4)
            for i, level in enumerate(LEVELS):
                y = .617-i*.135
                ax.text(.058, y, level, color=ink, size=11, weight="bold", va="center")
                for x, data, color in ((.43, base, blue), (.805, ext, teal)):
                    part = data["by_level"][level]
                    ax.text(x-.12, y, str(part["levels"]), color=ink, ha="center", va="center")
                    for offset, metric in ((0, "at_least_one"), (.12, "bilateral")):
                        rate = part[metric]["rate"]
                        ax.add_patch(Rectangle((x+offset-.057, y-.052), .114, .104, fc="#eef3f7"))
                        if rate is not None:
                            ax.add_patch(Rectangle((x+offset-.057, y-.052), .114, .104,
                                                   fc=color, alpha=.1+.73*rate))
                        ax.text(x+offset, y, "NE" if rate is None else f"{rate:.0%}",
                                color=dim if rate is None else ("white" if rate >= .5 else ink),
                                ha="center", va="center", size=9.8)
    fig.text(.044, .104, "n 为纳入椎体数。S2–S5 按至少一侧计，严格双侧要求同一椎体左右侧均可行。"
             "各阶段均以该组全部纳入椎体为分母。", size=10, color=ink)
    fig.text(.044, .047, "NE 表示分母为零，无法估计通过率。调参集数据仅供描述，不能用于推断外部性能。",
             size=10, color=dim)
    fig.savefig(OUT / "external_funnel_by_level.png", dpi=260)
    plt.close(fig)


def report(doc):
    a, b = (doc["screening"][k]["counts"] for k in "AB")
    base, ext, frozen = doc["m5_2"], doc["external"], doc["freeze"]
    lines = ["# M5-3 独立外部验证准入与结果", ""]
    if not ext["levels"]:
        lines += ["**本地没有符合独立性和标注要求的样本。** 已完成全量准入筛查。"
                  "零个单元进入规划，未执行多节段拆分或双棒优化。不能由此估计外部性能或假收敛风险。", ""]
    lines += [
        "## 1　样本流向与独立性", "",
        "|队列|对齐 CT–标注对|命中调参病例键|CT 文件哈希重合|去重并核实标注后可用对数|纳入椎体|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, name, group in (("A", "LumASe", a), ("B", "LumVBCanSeg", b)):
        lines.append(f"|{key} · {name}|{group.get('aligned_pairs', 0)}|{group.get('same_subject', 0)}|"
                     f"{group.get('same_ct_file', 0)}|{group['eligible_pairs']}|{doc['cohorts'][key]['levels']}|")
    lines += [
        "", "以 M5-1 和 M5-2 两份相符的冻结批次清单还原 6 个调参病例。移除模态、标注、节段和分隔符后，"
        "按病例键跨库排除全部节段，另查 CT 与标注文件 SHA-256。任一命中即排除。"
        f"两库共排除 {doc['overlap']['removed_pairs']} 个重叠配对，涉及 6 个既有病例键。最终交集为 0。"
        "相同病例不同裁剪可以产生不同文件哈希。病例键命中即保守排除，不推断患者身份。",
        "", "几何检查覆盖尺寸、间距、原点与方向，尺寸须完全相同，其他量绝对容差为 1e-6。"
        "几何对齐仅用于输入筛选。A 为单椎体，1–7 合并为骨，标签 3 只用于事后椎弓根分侧复核。"
        "仅显式确认完整的单椎体紧裁剪才开启安全填充。本轮 A 开关为"
        + ("开。" if doc["tight_roi"]["A"] else "关。"),
    ]
    if b.get("cancellous_only"):
        item = next(x for x in doc["screening"]["B"]["evidence"] if x["cancellous_mapping_confirmed"])
        shape = " × ".join(map(str, item["size_xyz"]))
        spacing = " × ".join(f"{x:g}" for x in item["spacing_mm"])
        duplicate = (f"该对与调参集 {item['tuning_alias']} 的规范化病例键一致，只排除一次。"
                     if item["tuning_subject_match"] else "")
        lines += [
            "", f"B 为连续 L1–L5 视野，{shape}，间距 {spacing} mm。"
            "本地清单将 1–5 映射至 L1–L5，明确记录 L3 为松质骨，实际标签沿头尾顺序排列。"
            "这些标注不能提供完整椎弓根，B 的 3 代表 L3，不能用于标签 3 椎弓根命中复核。"
            f"{duplicate}另有 {b['incomplete_files']} 个未完成文件不计入配对。"
            "B 关闭紧裁剪填充，未借用模型生成的整椎掩膜。"
        ]
    lines += [
        "", f"抽样种子 {SEED}。A 合格配对不超过 30 时全纳入，超过时按 L1–L5 分层，"
        "每层按文件摘要排序后确定性抽取最多 6 对。本轮" + ("未抽样。" if a["eligible_pairs"] <= 30 else "已分层抽样。"),
        "按单元隔离子进程，超时 90 秒，平衡权重。续跑要求数据、算法、参数与执行策略指纹匹配。",
        "", "|节段|A 对齐|B 对齐标签|A 纳入|B 纳入|外部 S5 至少一侧|外部 S5 双侧|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for l in LEVELS:
        s = ext["by_level"][l]
        counts = [doc["screening"][k]["aligned_by_level"][l] for k in "AB"]
        counts += [doc["cohorts"][k]["by_level"][l]["levels"] for k in "AB"]
        lines.append(f"|{l}|" + "|".join(map(str, counts)) + f"|{show(s['at_least_one'])}|{show(s['bilateral'])}|")
    lines += [
        "", "## 2　按椎体和按侧的结果", "",
        "NE 表示没有可用分母。各阶段均以该组纳入椎体为分母，S2–S5 任一侧通过即可。"
        "严格双侧另列。真值复核仅检查峡部中心是否位于同侧椎弓根，不代表整条轨迹的安全性。",
        "", "|指标|M5-2 调参集|M5-3 独立集|", "|---|---:|---:|",
    ]
    for name, x, y in zip([f"S{i} {s}" for i, s in enumerate(batch.STAGE_NAMES, 1)]
                          + ["S5 严格双侧"], stages(base), stages(ext)):
        lines.append(f"|{name}|{show(x)}|{show(y)}|")
    for key, name in (("initial", "初始中心命中"), ("reported_ok", "自报成功侧数"),
                      ("confirmed", "最终确认命中"), ("ok_accuracy", "可复核成功侧准确率"),
                      ("false_convergence", "已证实假收敛侧数")):
        vals = [g["label3"][key] for g in (base, ext)]
        lines.append(f"|{name}|" + "|".join(show(x) if isinstance(x, dict) else "NE" if x is None
                                          else str(x) for x in vals) + "|")
    for k in ("median", "p95", "max"):
        values = [g["elapsed_sec"][k] for g in (base, ext)]
        lines.append(f"|每椎体耗时 {k}（秒）|" + "|".join("NE" if x is None else f"{x:.5f}" for x in values) + "|")
    lines += ["", "## 3　失败原因与泛化边界", ""]
    if ext["top_5"]:
        lines.extend(f"- {x['reason']}，{x['count']} 次" for x in ext["top_5"])
    else:
        lines.append("外部失败排行无可统计的观察。准入排除不计为算法失败，未验证双棒可行性。")
    lines += ["", "调参集按侧统计的历史原因仅供对照。"]
    lines.extend(f"- {x['reason']}，{x['count']} 侧" for x in base["top_5"])
    lines += [
        "", "同一开发样本的成功率不能代表新病例表现。跨数据集名称不能保证病例独立。"
        "后续需要与既有病例键无交集的完整椎骨标注，复核椎弓根还须同侧精细参考标签。",
        "", "## 4　冻结与回归", "",
        f"- HEAD 为 `{frozen['git_head']}`。",
        f"- 参数指纹 `{frozen['parameter_fingerprint']}`，与 M5-2 相同。",
        f"- 四个保护目录共 {len(frozen['protected_sha256'])} 个文件，清单摘要 `{frozen['manifest_sha256']}`。"
        "运行前后逐文件 SHA-256 与 Git 差异指纹一致。清单含未跟踪文件。",
        "- 开工时已有未暂存差异 " + (frozen["tracked_delta"] or "无") +
        f"，另有 {len(frozen['untracked'])} 个未跟踪文件。HEAD 不能单独代表冻结工作树。",
        "- 保持收敛角 0.2°、25 轮上限、原细化网格及解剖守卫。没有对排除样本调用规划器。",
    ]
    if doc.get("regression"):
        r = doc["regression"]
        lines.append(f"- pytest 全量回归 {r['passed']} 通过，{r['failed']} 失败，{r['warnings']} 条警告，"
                     f"耗时 {r['seconds']:.2f} 秒。")
    batch._write(OUT / "external_validation_report.md", "\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tuning-root", type=Path, required=True)
    parser.add_argument("--lumase-root", type=Path, required=True)
    parser.add_argument("--lumvb-root", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--confirmed-complete-tight-roi", "--tight-roi", action="store_true",
                        help="Only for independently certified complete single-vertebra crops in A")
    args = parser.parse_args()
    sitk.ProcessObject.SetGlobalWarningDisplay(False)
    frozen = freeze()
    for root in (args.tuning_root, args.lumase_root, args.lumvb_root):
        require(root.is_dir() and not OUT.resolve().is_relative_to(root.resolve()), "invalid_root")
    exclusions = tuning(args.tuning_root)
    a, pool = screen(args.lumase_root, "A", exclusions)
    b, b_pool = screen(args.lumvb_root, "B", exclusions)
    require(not b_pool, "review_new_B_annotation_contract")
    selected = select(pool)
    ids, cts, masks = exclusions
    overlap = sum(k in ids or c in cts or m in masks for c, m, k, _ in selected)
    require(overlap == 0, "overlap")
    require(len({x[:2] for x in selected}) == len(selected), "duplicate_pair")
    tight = args.confirmed_complete_tight_roi
    signature = digest([frozen, SEED, tight, 90, "balanced", [(c, m, pair[2]) for c, m, _, pair in selected]])
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "external_summary.json"
    if path.exists():
        prev = read(path)
        require(args.resume and prev["freeze"] == frozen and prev.get("signature", signature) == signature,
                "existing_run_mismatch")
        for key, check in (("A", a), ("B", b)):
            previous = prev["screening"][key].get("paired_files_digest")
            require(previous is None or previous == check["paired_files_digest"], "input_changed")
    doc = dict(status="frozen", freeze=frozen, screening=dict(A=a, B=b), signature=signature,
               overlap=dict(tuning_cases=len(ids), removed_pairs=sum(
                   g["counts"].get("overlap_excluded", 0) for g in (a, b)), final_overlap=overlap),
               seed=SEED, sampling="all <=30 else seeded up to 6 per level",
               tight_roi=dict(A=tight, B=False), timeout_sec=90, weights="balanced")
    batch._json_file(path, doc)
    rows = evaluate(selected, signature, args.resume, tight)
    require(frozen == freeze(), "protected_files_changed")
    for root, check in ((args.lumase_root, a), (args.lumvb_root, b)):
        pairs = batch.discover(batch._files(root))[0]
        require(check["paired_files_digest"] == digest(sorted((sha(c), sha(m)) for c, m, _ in pairs)),
                "input_changed")
    historic = [r for case in read(BASE / ".progress.json")["done"].values() for r in case["rows"]]
    doc.update(status="complete" if rows else "no_eligible_cases", protected_files_unchanged=True,
               paired_files_unchanged=True, evaluated_units=len(rows),
               m5_2=grouped(historic), external=grouped(rows), cohorts=dict(A=grouped(rows), B=grouped([])))
    test_path = OUT / "regression.json"
    if test_path.exists():
        regression = read(test_path)
        require(regression["manifest_sha256"] == frozen["manifest_sha256"], "test_version_changed")
        doc["regression"] = regression
    table(rows)
    plot(doc["m5_2"], doc["external"])
    report(doc)
    batch._json_file(path, doc)
    print(json.dumps(dict(status=doc["status"], levels=len(rows), overlap=overlap)))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(json.dumps(dict(error=type(exc).__name__)), file=sys.stderr)
        sys.exit(1)
