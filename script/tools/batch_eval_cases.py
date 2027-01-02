from __future__ import annotations

"""Read-only discovery and isolated, de-identified CT/vertebra evaluation.

No identifiers, paths, DICOM text or exception messages cross the public result
boundary. Archives are inspected in memory for coverage, never extracted.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import zipfile

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

VOLUME = (".mha", ".mhd", ".nii", ".nii.gz")
DICOM = ("none", ".dcm", ".ima", ".dicom")
STAGES = ("input", "localization", "candidates", "safety_mechanics", "construct")
STAGE_NAMES = ("读入、对齐与非空标签", "至少一侧定位成功", "至少一侧通过候选筛查",
               "至少一侧安全与代理力学完整", "可行单节段构造")
SIDE = ("status", "exit_reason", "iters", "last_angle_deg", "width_mm", "candidates",
        "gr_grade", "safety", "min_clearance_mm", "obliquity_deg")
FIELDS = (["case_id", "level_tag", "stage_failed", "overall_status", "spacing_mm",
           "size_xyz", "pedicle_status", "flags"] +
          [f"{s}_{key}" for s in "LR" for key in SIDE] + ["elapsed_sec", "error_type"])
WEIGHTS = ("balanced", "safety_first", "biomechanics_first", "rod_alignment_first")
LEVELS = [f"{region}{i+1}" for region, count in (("C", 7), ("T", 12), ("L", 5), ("S", 1))
          for i in range(count)]


def _ext(path):
    text = str(path).lower()
    suffix = ".nii.gz" if text.endswith(".nii.gz") else Path(text).suffix
    allowed = VOLUME + DICOM + (".zip", ".stl", ".nrrd", ".pdf", ".raw", ".zraw", ".obj")
    return suffix if suffix in allowed else ("other" if suffix else "none")


def _token(value):
    """Allow machine status codes only; never carry explanatory text into reports."""
    code = str(value).partition(":")[0]
    return code if re.fullmatch("[a-z][a-z0-9_]{0,79}", code) else "unknown"


def _json_file(path, value):
    encoded = json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    _write(path, encoded)


def _write(path, data):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent,
                                     delete=False) as f:
        f.write(data)
    os.replace(f.name, path)


def _fingerprint(paths, base):
    digest = hashlib.sha256()
    for path in paths:
        info = path.stat()
        digest.update(os.fsencode(path.relative_to(base)))
        digest.update(f":{info.st_size}:{info.st_mtime_ns}\n".encode())
    return digest.hexdigest()


def _files(root):
    paths = []
    for base, dirs, names in os.walk(root, onerror=_raise_read_error):
        folder = Path(base)
        dirs[:] = sorted(d for d in dirs if not (folder / d).is_symlink()
                         and not (getattr((folder / d).stat(), "st_file_attributes", 0) & 1024))
        paths.extend(folder / n for n in sorted(names) if not (folder / n).is_symlink())
    return paths


def _raise_read_error(exc):
    raise OSError("scan failed") from None


def inventory(root, paths):
    """Count DICOM objects and distinct Study/Series UIDs without exporting the UIDs."""
    import logging
    import warnings
    import pydicom

    logging.getLogger("pydicom").setLevel(logging.CRITICAL)
    extensions, depths, archive_ext = Counter(), Counter(), Counter()
    kinds = {"loose": Counter(), "archive": Counter()}
    scans = defaultdict(set)
    per_study = defaultdict(set)
    source_studies = defaultdict(set)
    slices = defaultdict(set)
    axial, thick, secondary = set(), {}, set()
    tags = ["StudyInstanceUID", "SeriesInstanceUID", "Modality", "SOPClassUID", "BitsStored",
            "SegmentationType", "ImagePositionPatient", "ImageOrientationPatient",
            "PixelSpacing", "SliceThickness", "SeriesDescription", "ImageType"]

    def inspect(stream, source):
        counts = kinds[source]
        try:
            raw = stream.read(2048)
            if len(raw) <= 8:
                counts["tiny_sidecar"] += 1
                return
            if raw[128:132] != b"DICM" and raw[:2] not in (b"\x08\x00", b"\x02\x00"):
                counts["unrecognized"] += 1
                return
            # Stop before pixel data. Parse only geometry and classification fields.
            stream.seek(0)
            ds = pydicom.dcmread(stream, force=True, stop_before_pixels=True, specific_tags=tags)
            uid = ds.file_meta.get("MediaStorageSOPClassUID") or ds.get("SOPClassUID")
            name = getattr(uid, "name", "")
            mod = ds.get("Modality")
            study, series = ds.get("StudyInstanceUID"), ds.get("SeriesInstanceUID")
            if "Segmentation" in name or mod == "SEG" or "SegmentationType" in ds:
                kind = "seg"
            elif "RT Structure" in name or mod == "RTSTRUCT":
                kind = "rtstruct"
            elif "Secondary Capture" in name:
                kind = "secondary"
                if study:
                    secondary.add(study)
            elif "CT Image" in name and mod == "CT":
                kind = "ct"
            elif "Directory" in name:
                kind = "dicom_directory"
            elif mod in ("MR", "DX", "CR"):
                kind = mod.lower()
            else:
                kind = "other_dicom"
            counts[kind] += 1
            hints = str(ds.get("SeriesDescription", "")) + str(ds.get("ImageType", ""))
            if ds.get("BitsStored", 16) == 1 or re.search("mask|segmentation|labelmap|分割|掩膜", hints, re.I):
                counts["possible_mask"] += 1
            if kind != "ct" or not study or not series:
                return
            per_study[study].add(series)
            source_studies[source].add(study)
            scans[source].add(series)
            if "ImagePositionPatient" in ds and "ImageOrientationPatient" in ds:
                x, y, _, r, s, _ = map(float, ds.ImageOrientationPatient)
                if abs(x*s - y*r) >= .9:
                    axial.add(series)
                    slices[series].add(tuple(map(float, ds.ImagePositionPatient)))
                    if ds.get("SliceThickness"):
                        thick[series] = float(ds.SliceThickness)
        except Exception:
            counts["header_errors"] += 1

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for path in paths:
            ext = _ext(path)
            extensions[ext] += 1
            depths[len(path.relative_to(root).parts)-1] += 1
            try:
                if ext in DICOM:
                    with path.open("rb") as stream:
                        inspect(stream, "loose")
                elif ext == ".zip":
                    with zipfile.ZipFile(path) as z:
                        for item in sorted(z.infolist(), key=lambda t: t.header_offset):
                            if item.is_dir():
                                continue
                            ext = _ext(item.filename)
                            archive_ext[ext] += 1
                            if ext in DICOM:
                                try:
                                    with z.open(item) as stream:
                                        inspect(stream, "archive")
                                except Exception:
                                    kinds["archive"]["read_errors"] += 1
            except (OSError, zipfile.BadZipFile):
                kinds["loose"]["read_errors"] += 1

    stacks = {key for key in axial if len(slices[key]) >= 20}
    stack_studies = [s for s, series in per_study.items() if series & stacks]
    by_thickness = Counter("unknown" if key not in thick else "le1" if thick[key] <= 1
                           else "le2" if thick[key] <= 2 else "gt2" for key in stacks)
    # These IDs apply only to the unpaired CT inventory, never to paired samples.
    cohorts = Counter()
    examples = defaultdict(list)
    for i, study in enumerate(sorted(per_study), 1):
        ss = per_study[study] & stacks
        reasons = ["ct_without_verified_mask"]
        if len(ss) > 1:
            reasons.append("multiple_axial_series")
        if study in secondary:
            reasons.append("secondary_capture_present")
        if study in source_studies["loose"] and study in source_studies["archive"]:
            reasons.append("repeated_study_across_sources")
        if any(thick.get(key, 0) > 2 for key in ss):
            reasons.append("thick_series_present")
        if not ss:
            reasons.append("no_axial_stack_20")
        for reason in reasons:
            cohorts[reason] += 1
            if len(examples[reason]) < 3:
                examples[reason].append(f"CASE_{i:04d}")
    return dict(total_files=len(paths), extensions=extensions, file_depths=depths,
                archive_members=sum(archive_ext.values()), archive_extensions=archive_ext,
                dicom=kinds, ct_studies=len(per_study), ct_series=len(scans["loose"] | scans["archive"]),
                sources={k: dict(studies=len(source_studies[k]), series=len(scans[k])) for k in kinds},
                axial_stacks_20=len(stacks), axial_studies_20=len(stack_studies),
                slice_thickness_mm=by_thickness, study_groups=cohorts, examples=examples)


_MASK = re.compile(r"^(?:seg|segmentation|label|mask|bone|msk|seg-vert_msk)[_.-]|[_.-](?:seg-vert_msk|seg|segmentation|labels?|mask|bone|msk)$", re.I)
_MASK_DIRS = {"seg", "segmentations", "masks", "labels", "labelstr", "mask", "labelsts"}
_CT_DIRS = {"ct", "images", "imagestr", "imagests", "image", "ct_images"}
_LEVEL = re.compile(r"(?:^|[_.-])(C[1-7]|T(?:1[0-2]|[1-9])|L[1-5]|S1)$", re.I)


def _identity(path):
    stem = path.name[:-len(_ext(path))].lower()
    folder = path.parent
    mask = (stem in {"mask", "bone", "seg", "label", "labels", "segmentation"}
            or bool(_MASK.search(stem)) or folder.name.lower() in _MASK_DIRS)
    if folder.name.lower() in _MASK_DIRS | _CT_DIRS:
        folder = folder.parent
    key = _MASK.sub("", stem) if mask else stem
    if key in ("ct", "ct_roi", "image", "scan", "volume", "seg", "mask", "bone", "label", "labels", "segmentation"):
        key = ""
    key = re.sub(r"^(ct|image)[_.-]|[_.-](ct|image|0000)$", "", key)
    level = _LEVEL.search(key)
    return folder, key, mask, level.group(1).upper() if level else None


def discover(paths):
    """Unique normalized stem within a case folder or matching image/label folders.

    Never use traversal order to resolve ambiguous CTs. A DICOM-only folder with
    a volume mask is checked for exactly one CT series inside an isolated worker.
    """
    images, masks, dicom = defaultdict(list), [], set()
    for path in paths:
        if _ext(path) in VOLUME:
            folder, key, is_mask, level = _identity(path)
            if is_mask:
                masks.append((path, folder, key, level))
            else:
                images[folder].append((key, path))
        elif _ext(path) in DICOM:
            dicom.add(path.parent)
    matches, skipped = [], Counter()
    for mask, folder, key, level in masks:
        choices = [p for k, p in images[folder] if k == key]
        if not choices and len(images[folder]) == 1 and (not key or not images[folder][0][0]):
            choices = [images[folder][0][1]]
        if not choices and not images[folder] and folder in dicom:
            choices = [folder]
        if len(choices) != 1:
            skipped["ambiguous_ct" if choices else "no_ct"] += 1
            continue
        matches.append((choices[0], mask, level))
    return sorted(matches, key=lambda pair: pair[1]), skipped


class InputError(ValueError):
    """A controlled input diagnosis with no underlying file information."""


def _labels(mask, mode, level):
    import numpy as np
    import SimpleITK as sitk

    if mask.GetDimension() != 3 or mask.GetNumberOfComponentsPerPixel() != 1:
        raise InputError("invalid_dimensions")
    a = sitk.GetArrayViewFromImage(mask)
    if a.dtype.kind not in "fiu" or not np.isfinite(a).all() or (a < 0).any():
        raise InputError("invalid_labels")
    if a.dtype.kind == "f" and not np.equal(a, np.rint(a)).all():
        raise InputError("noninteger_labels")
    values = np.unique(a)
    values = [int(n) for n in values if n]
    if not values:
        raise InputError("empty_mask")
    if len(values) > 128 or max(values) > 65535:
        raise InputError("unexpected_labels")
    # Do not infer a clinical level from the numeric ID of a spinal label.
    if mode == "lumase":
        if not set(values).issubset(range(1, 8)):
            raise InputError("unknown_substructure")
        return "lumase", values, [[level or "V01", None]]
    if len(values) == 1:
        return "binary", values, [[level or "V01", values[0]]]
    if mode == "auto" and level and values == list(range(1, 8)):
        raise InputError("specify_substructure_or_levels")
    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(sitk.Cast(mask, sitk.sitkUInt16))
    values_by_z = sorted(values, key=lambda v: (-stats.GetCentroid(v)[2], v))
    return "levels", values, [[f"V{v:02d}", v] for v in values_by_z]


def _load(ct, labels, value, crop):
    import numpy as np
    import SimpleITK as sitk
    from app import load_volume_and_mask
    from planning.coords import Volume
    from planning.anatomy.body import same_image_geometry

    if Path(ct).is_dir():
        reader = sitk.ImageSeriesReader()
        choices = []
        for uid in reader.GetGDCMSeriesIDs(ct) or ():
            names = reader.GetGDCMSeriesFileNames(ct, uid)
            if len(names) < 3:
                continue
            head = sitk.ImageFileReader()
            head.SetFileName(names[0])
            head.ReadImageInformation()
            if head.HasMetaDataKey("0008|0060") and head.GetMetaData("0008|0060").strip() == "CT":
                choices.append(names)
        if len(choices) != 1:
            raise InputError("ambiguous_or_missing_dicom_series")
        reader.SetFileNames(choices[0])
        image = reader.Execute()
        vol = Volume.from_sitk(image)
    else:
        vol, _ = load_volume_and_mask(ct)
        image = vol.to_sitk()
    if not same_image_geometry(image, labels):
        raise InputError("geometry_mismatch")
    binary = sitk.Cast(labels > 0 if value is None else labels == value, sitk.sitkUInt8)
    if not np.any(sitk.GetArrayViewFromImage(binary)):
        raise InputError("empty_mask")
    if crop:
        # Crop both images in the same index box, keeping the original physical LPS frame.
        stats = sitk.LabelShapeStatisticsImageFilter()
        stats.Execute(binary)
        box = np.asarray(stats.GetBoundingBox(1))
        pad = np.ceil(10. / np.asarray(binary.GetSpacing())).astype(int)
        start = np.maximum(0, box[:3] - pad)
        end = np.minimum(binary.GetSize(), box[:3] + box[3:] + pad)
        args = (list(map(int, end - start)), list(map(int, start)))
        binary = sitk.RegionOfInterest(binary, *args)
        vol = Volume.from_sitk(sitk.RegionOfInterest(image, *args))
    return vol, binary


def _new_row(case_id, level):
    row = dict.fromkeys(FIELDS)
    row.update(case_id=case_id, level_tag=level, overall_status="failed", stage_failed="input",
               flags=[], L_candidates=0, R_candidates=0)
    return row


def _construct(job):
    from app import WEIGHT_PRESETS
    from implant_lib import ScrewSpec
    from planning.anatomy.safety import SafetyFeedback
    from planning.construct import ScrewCandidate, optimize_construct
    from planning.plan import Plan

    slots = {}
    for level, pools in job["pools"].items():
        for side, candidates in pools.items():
            slots[level, side] = [
                ScrewCandidate(level, side, Plan(**c["plan"]),
                               spec=ScrewSpec(**c["spec"]) if c["spec"] else None,
                               tulip_center_lps=c["tulip_center_lps"],
                               safety=SafetyFeedback(**c["safety"]), scores=c["scores"])
                for c in candidates]
    result = optimize_construct(job["case_id"], job["levels"], slots,
                                weights=WEIGHT_PRESETS[job["weights"]])
    return dict(feasible=result.best_report.feasible, rod_count=len(result.best_plan.rods),
                total_cost=result.best_report.total_cost, method=result.method,
                evaluated_count=result.evaluated_count, feasible_count=result.feasible_count)


def _reference_check(labels, bone, pedicles, initial=None):
    """Inspect independent substructure labels without feeding them to the planner."""
    import numpy as np
    import SimpleITK as sitk
    from planning.public_reference import side_masks

    a = sitk.GetArrayViewFromImage(bone)
    faces = sum(bool(a.take(i, axis=axis).any()) for axis in range(3) for i in (0, -1))
    checks = dict(contact_faces=faces, bilateral=False, initial={}, centers={})
    try:
        refs, _ = side_masks(labels, 3, 7)
    except (RuntimeError, ValueError):
        return checks
    checks["bilateral"] = True

    def compare(ref, voxels, point):
        point = tuple(map(float, point))
        idx = ref.TransformPhysicalPointToIndex(point)
        valid = all(0 <= i < n for i, n in zip(idx, ref.GetSize()))
        delta = (voxels - ref.TransformPhysicalPointToContinuousIndex(point)) * ref.GetSpacing()
        distance = np.linalg.norm(delta, axis=1).min()
        return dict(inside=bool(valid and ref.GetPixel(idx)), nearest_voxel_mm=float(distance),
                    label=int(labels.GetPixel(idx)) if valid else None)

    for p in pedicles.sides.values():
        side = p.side_lps
        if side not in refs:
            continue
        ref = refs[side]
        voxels = np.argwhere(sitk.GetArrayViewFromImage(ref))[:, ::-1]
        if initial and side in initial:
            checks["initial"][side] = compare(ref, voxels, initial[side])
        if p.status == "ok" and p.isthmus_center is not None:
            checks["centers"][side] = compare(ref, voxels, p.isthmus_center)
    return checks


def _evaluate(job, row, emit):
    import SimpleITK as sitk
    from app import WEIGHT_PRESETS
    from planning.construct import optimize_construct
    from planning.params import load_params
    from planning.providers import ExistingPedicleAnalyzerAdapter, TrajectoryOptimizerGenerator
    from tools.eval_real_case import _side_pool

    level = row["level_tag"]
    mask = sitk.ReadImage(job["mask"])
    row.update(spacing_mm=list(mask.GetSpacing()), size_xyz=list(mask.GetSize()))
    vol, bone = _load(job["ct"], mask, job["value"], job["crop"])
    row["stage_failed"] = "localization"
    emit(dict(row=row))
    params = load_params()
    initial = {}

    def trace(record):
        if record["reason"] == "initial":
            initial[record["side"]] = record["center"]

    anatomy = ExistingPedicleAnalyzerAdapter().analyze(
        vol, bone, params=params, tight_roi=job["tight_roi"],
        trace=trace if job["kind"] == "lumase" else None)
    row["padding_xyz"] = ((anatomy.volume.geom.size - vol.geom.size) // 2).tolist()
    ped = anatomy.pedicles
    row["pedicle_status"] = _token(ped.status)
    flags = set(anatomy.flags) | set(anatomy.body_region.flags)
    if anatomy.regions is None:
        flags.add("safety_regions_unavailable")
    if anatomy.phi_canal is None:
        flags.add("canal_field_unavailable")
    if job["kind"] == "lumase":
        check = row["reference"] = _reference_check(mask, bone, ped, initial)
        flags.add(f"contact_faces_{check['contact_faces']}")
        flags.add("bilateral_pedicle_reference" if check["bilateral"] else "reference_sides_unavailable")
        for key in ("initial", "centers"):
            for side, center in check[key].items():
                if not center["inside"]:
                    flags.add(f"reference_{key}_outside_{side}")
    row["flags"] = sorted({_token(flag) for flag in flags})
    for side, label in (("L", "left"), ("R", "right")):
        matches = [p for p in ped.sides.values() if p.side_lps == label]
        if len(matches) == 1:
            p = matches[0]
            row.update({side+"_status": _token(p.status), side+"_exit_reason": _token(p.exit_reason),
                        side+"_iters": p.iterations, side+"_last_angle_deg": p.last_angle_change_deg,
                        side+"_width_mm": p.width_inscribed_inner})
        else:
            reason = "ambiguous_side" if matches else ("missing_side" if ped.sides else _token(ped.status))
            row[side+"_status"] = row[side+"_exit_reason"] = reason
    if not any(row[s+"_status"] == "ok" for s in "LR"):
        return dict(row=row)
    row["stage_failed"] = "candidates"
    emit(dict(row=row))
    generator = TrajectoryOptimizerGenerator()
    pools = {}
    for side in "LR":
        if row[side+"_status"] != "ok":
            continue
        info, candidates = _side_pool(anatomy, generator, level, side, params)
        row[side+"_candidates"] = len(candidates)
        if not candidates:
            row["flags"].append(side + "_" + _token(info["failure_reason"]))
            continue
        valid = [s for s in candidates if s.safety and not s.safety.missing
                 and s.safety.status in ("green", "yellow")
                 and math.isfinite(s.scores.get("pullout_force_n", math.nan))]
        if valid:
            pools[level, side] = valid
        else:
            row["flags"].append(side + "_missing_safety_or_mechanics")
        emit(dict(row=row))
    if not any(row[s+"_candidates"] for s in "LR"):
        return dict(row=row)
    if not pools:
        row["stage_failed"] = "safety_mechanics"
        return dict(row=row)
    row["stage_failed"] = "construct"
    emit(dict(row=row))
    result = optimize_construct(row["case_id"], [level], pools, weights=WEIGHT_PRESETS[job["weights"]])
    for candidate in result.best_plan.screws:
        side = candidate.side
        feedback = candidate.safety
        row[side+"_gr_grade"] = feedback.gr_grade
        row[side+"_safety"] = feedback.status
        row[side+"_min_clearance_mm"] = candidate.scores.get("min_clearance_mm")
        row[side+"_obliquity_deg"] = feedback.entry_obliquity_deg
    if not result.best_report.feasible:
        row["flags"].append("infeasible")
        return dict(row=row)
    row.update(stage_failed=None, overall_status="bilateral" if len(pools) == 2 else "partial")
    return dict(row=row, pools={s: [c.to_dict() for c in pool] for (_, s), pool in pools.items()})


def _worker():
    """Only generated status records go to stdout. Silence native library diagnostics."""
    import SimpleITK as sitk
    from planning.construct.model import _json_value

    sitk.ProcessObject.SetGlobalWarningDisplay(False)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    job = json.load(sys.stdin)
    row = _new_row(job["case_id"], job.get("level", "V01"))

    def emit(record):
        print(json.dumps(_json_value(record), ensure_ascii=True, allow_nan=False), flush=True)

    try:
        if job["op"] == "probe":
            image = sitk.ReadImage(job["mask"])
            kind, values, levels = _labels(image, job["mode"], job.get("level"))
            result = dict(kind=kind, values=values, levels=levels)
        elif job["op"] == "multi":
            result = _construct(job)
        else:
            result = _evaluate(job, row, emit)
        emit(dict(result=result))
    except Exception as exc:
        reason = str(exc) if isinstance(exc, InputError) else type(exc).__name__
        row["error_type"] = reason
        emit(dict(error=reason, row=row))


def _isolate(job, timeout):
    """No source paths on the child command line. Keep the latest completed checkpoint."""
    before = time.monotonic()
    try:
        result = subprocess.run([sys.executable, "-B", "-u", str(Path(__file__).resolve()), "--worker"],
                                input=json.dumps(job).encode("ascii"), capture_output=True, timeout=timeout)
        raw = result.stdout
        error = "worker_crash" if result.returncode else "invalid_worker_output"
    except subprocess.TimeoutExpired as exc:
        raw, error = exc.stdout or b"", "timeout"
    except OSError:
        raw, error = b"", "worker_start_failed"
    elapsed = round(time.monotonic() - before, 4)
    row = _new_row(job["case_id"], job.get("level") or "V01")
    for line in raw.splitlines():
        try:
            data = json.loads(line)
        except (UnicodeError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        if "row" in data:
            row = data["row"]
        if error == "invalid_worker_output" and "result" in data:
            return data["result"], elapsed
        if "error" in data:
            error = data["error"]
    row.update(error_type=error, overall_status="timeout" if error == "timeout" else "error")
    return dict(error=error, row=row), elapsed


def _runs(levels):
    """Only consecutive numeric labels in consecutive cranial-to-caudal positions."""
    current = []
    for tag, value in levels:
        if current and abs(value-current[-1][1]) != 1:
            if len(current) > 1:
                yield [t for t, _ in current]
            current = []
        current.append((tag, value))
    if len(current) > 1:
        yield [t for t, _ in current]


def _reader_path(path):
    # On Windows the NIfTI reader can fail on a non-ASCII absolute prefix
    # even when the relative name of the very same file is supported.
    try:
        relative = os.path.relpath(path)
    except ValueError:  # different Windows drives
        return str(path)
    return relative if relative.isascii() else str(path)


def _case(pair, case_id, args):
    ct, mask, level = pair
    ct, mask = _reader_path(ct), _reader_path(mask)
    common = dict(case_id=case_id, weights=args.weights, tight_roi=args.tight_roi)
    probe, elapsed = _isolate(dict(common, op="probe", mask=mask, level=level,
                                   mode=args.mask_mode), args.timeout_sec)
    if "error" in probe:
        row = probe["row"]
        row["level_tag"] = level or "V01"
        row["elapsed_sec"] = elapsed
        return dict(rows=[row], kind="unreadable", labels=[], multi=[])
    rows, pools, multi = [], {}, []
    for tag, value in probe["levels"]:
        result, elapsed = _isolate(dict(common, op="level", ct=ct, mask=mask, kind=probe["kind"],
                                        level=tag, value=value, crop=probe["kind"] == "levels"),
                                   args.timeout_sec)
        row = result["row"]
        row["elapsed_sec"] = elapsed
        rows.append(row)
        if result.get("pools"):
            pools[tag] = result["pools"]
    if probe["kind"] == "levels":
        runs = list(_runs(probe["levels"]))
        # Keep an incomplete sequence visible, but still evaluate any usable
        # adjacent sub-run. Never bridge an unavailable intermediate level.
        for run in list(runs):
            if not all(tag in pools for tag in run):
                runs.extend(_runs([(tag, v) for tag, v in probe["levels"]
                                   if tag in run and tag in pools]))
        for run in runs:
            item = dict(case_id=case_id, levels=run)
            if not all(level in pools for level in run):
                item.update(status="incomplete_slots")
            else:
                result, elapsed = _isolate(dict(common, op="multi", levels=run,
                                                pools={k: pools[k] for k in run}), args.timeout_sec)
                if "error" in result:
                    item.update(status="error", error_type=result["error"])
                else:
                    item.update(result, status="feasible" if result["feasible"] else "infeasible")
                item["elapsed_sec"] = elapsed
            multi.append(item)
    return dict(rows=rows, multi=multi, kind=probe["kind"], labels=probe["values"])


def _stats(values):
    import numpy as np

    observed = [float(x) for x in values if x is not None and math.isfinite(x)]
    if not observed:
        return dict(n=0, min=None, median=None, p95=None, max=None)
    q = np.percentile(observed, [0, 50, 95, 100])
    return dict(n=len(observed), **dict(zip(("min", "median", "p95", "max"), map(float, q))))


def _reason(row, side):
    status = row[side+"_status"]
    if not status:
        return None
    if status != "ok":
        return status
    prefix = side + "_"
    return next((flag[len(prefix):] for flag in row["flags"] if flag.startswith(prefix)), None)


def summarize(rows):
    n = len(rows)
    failures = Counter(row["stage_failed"] for row in rows)
    passed = n
    funnel = []
    for stage, name in zip(STAGES, STAGE_NAMES):
        previous = passed
        passed -= failures[stage]
        funnel.append(dict(stage=stage, name=name, passed=passed, failed=failures[stage],
                           rate=passed/n if n else None, conditional_rate=passed/previous if previous else None))
    ranks, dist, affected = {}, {}, defaultdict(set)
    for i, row in enumerate(rows):
        for side in "LR":
            reason = _reason(row, side)
            if reason:
                affected[reason].add(i)
        if row["error_type"]:
            affected[row["error_type"]].add(i)
        for key in ("initial", "centers"):
            if any(f.startswith(f"reference_{key}_outside_") for f in row["flags"]):
                affected[key + "_outside_pedicle_reference"].add(i)
        for flag in ("bone_touches_image_boundary", "body_junction_unavailable",
                     "safety_regions_unavailable", "infeasible", "canal_field_unavailable"):
            # Boundary contact already explains this particular missing safety region.
            if flag == "safety_regions_unavailable" and "bone_touches_image_boundary" in row["flags"]:
                continue
            if flag in row["flags"]:
                affected[flag].add(i)
    for side in "LR":
        ranks[side] = dict(Counter(reason for row in rows if (reason := _reason(row, side))).most_common())
        dist[side] = dict(
            axis_not_converged_deg=_stats(r[side+"_last_angle_deg"] for r in rows
                                           if r[side+"_status"] == "axis_not_converged"),
            width_mm=_stats(r[side+"_width_mm"] for r in rows),
            exits=dict(Counter(r[side+"_exit_reason"] for r in rows if r[side+"_exit_reason"]).most_common()),
            localized=sum(r[side+"_status"] == "ok" for r in rows),
            with_candidates=sum(r[side+"_candidates"] > 0 for r in rows))
    modes = []
    for reason, indexes in sorted(affected.items(), key=lambda x: (-len(x[1]), x[0])):
        cases = sorted({rows[i]["case_id"] for i in indexes})
        modes.append(dict(issue=reason, levels=len(indexes), cases=len(cases), examples=cases[:3]))
    canal = [r for r in rows if r["pedicle_status"] == "canal_not_found"]
    references = [dict(case_id=r["case_id"], level_tag=r["level_tag"], **r["reference"])
                  for r in rows if "reference" in r]
    exits = defaultdict(Counter)
    for row in rows:
        for side in "LR":
            if row[side+"_iters"] is not None:
                exits[row[side+"_exit_reason"]][str(row[side+"_iters"])] += 1
    return dict(levels=n, cases=len({r["case_id"] for r in rows}), funnel=funnel,
                level_distribution=dict(Counter(r["level_tag"] for r in rows)),
                iterations_by_exit=dict(exits), reference_checks=references,
                outcomes=dict(Counter(r["overall_status"] for r in rows)), side_failures=ranks,
                side_metrics=dist, canal_not_found=dict(count=len(canal),
                    spacing_mm=[_stats(r["spacing_mm"][i] for r in canal) for i in range(3)],
                    size_xyz=[_stats(r["size_xyz"][i] for r in canal) for i in range(3)]),
                elapsed_sec=_stats(r["elapsed_sec"] for r in rows),
                errors=dict(Counter(r["error_type"] for r in rows if r["error_type"]).most_common()),
                flags=dict(Counter(f for r in rows for f in sorted(set(r["flags"]))).most_common()),
                issues=modes, top_5=modes[:5])


def _pct(value):
    return "—" if value is None else f"{value:.1%}"


def _describe(stats):
    if not stats["n"]:
        return "无观测"
    return (f"n={stats['n']}，最小 {stats['min']:.3f}，中位 {stats['median']:.3f}，"
            f"P95 {stats['p95']:.3f}，最大 {stats['max']:.3f}")


def _counts(data):
    return "、".join(f"{k} × {v}" for k, v in data.items()) or "无"


NOTES = {
    "anatomical_plausibility_failed": "数值收敛后未通过椎管侧别与前方骨桥连续性检查",
    "axis_fit_failed": "轴线拟合支撑不足或不连续，需核查退出原因",
    "axis_not_converged": "轴线未达到现有收敛要求，保留退出原因，不使用末轮轴线",
    "no_minimum_ap_sweep": "初步前后扫描无法选择内部最小截面",
    "no_minimum_axis_sweep": "轴向细化扫描无法选择内部最小截面",
    "incomplete_section": "截面不完整，需结合触边与测量状态复核",
    "canal_not_found": "未识别满足条件的椎管，核对标注闭合与裁剪范围",
    "bone_touches_image_boundary": "骨标注接触影像边界，当前安全区域构建遇此标志直接返回空",
    "initial_outside_pedicle_reference": "初始截面中心在同侧椎弓根标注外，需核查初始定位",
    "centers_outside_pedicle_reference": "轴线收敛，但峡部中心与同侧椎弓根标注不符，需独立复核",
    "body_junction_unavailable": "椎体交界不可用，核查定位与交界支撑",
    "safety_geometry_unavailable": "缺少椎管场或安全区域，未进入轨迹筛查",
    "safety_regions_unavailable": "未建立安全区域，可能是上游失败的连带结果",
    "no_diameter_fits": "内宽与研究搜索直径及留量条件不匹配",
    "no_candidate_passed_screening": "现有搜索范围内没有通过全部筛查的轨迹",
    "geometry_mismatch": "CT 与标签的物理网格不匹配，未执行重采样",
    "timeout": "单元超时，未将其判作定位失败",
}


def _report(s):
    inv = s["inventory"]
    lines = ["# 单椎体批量评测", "",
             f"输入 {inv['total_files']} 个文件，发现 {s['discovered_pairs']} 对，"
             f"本次计入 {s['cases']} 组、{s['levels']} 个评测单元。编号代表影像配对，不代表独立受试者。",
             "", "扩展名分布为 " + _counts(inv["extensions"]) + "。层级按文件父目录的相对深度统计，有 "
             + _counts(inv["file_depths"]) + "。压缩包只做对象盘点。",
             "", "按同目录或平行影像与标签目录的唯一对应主干配对，使用原始物理几何。"
             "不生成阈值掩膜，不以网格文件代替标注。", "",
             f"显式紧裁剪模式为 {s['tight_roi']}，实际补背景 {len(s['padding'])} 个单元。"
             "触边统计基于原图，外圈仅提供背景，不能恢复缺失组织。", "", s["label_mapping"], "",
             "实际非零标签集合及频次为 " + _counts(s["label_sets"]) + "。"
             "节段分布为 " + _counts(s["level_distribution"]) + "。", "",
             "## 五级漏斗", "", "| 阶段 | 通过 | 本级停止 | 总通过率 | 相对上一级 |",
             "|---|---:|---:|---:|---:|"]
    for stage in s["funnel"]:
        lines.append(f"| {stage['name']} | {stage['passed']} | {stage['failed']} | "
                     f"{_pct(stage['rate'])} | {_pct(stage['conditional_rate'])} |")
    lines += ["", "允许仅一侧可用，部分成功与双侧成功分开计数。"
              "生成器已包含几何与安全过滤，第四级复核反馈完整性和有限的泡沫模型参考值。"
              "未进入的下游环节不能据此判定算法失败。", "",
              "结果分布为 " + _counts(s["outcomes"]) + "。", "", "## 左右侧与几何", ""]
    for side in "LR":
        m = s["side_metrics"][side]
        lines.extend([f"- {side} 侧定位成功 {m['localized']}，有候选 {m['with_candidates']}。"
                      f"失败分布为 {_counts(s['side_failures'][side])}。",
                      f"- {side} 侧退出原因分布为 {_counts(m['exits'])}。",
                      f"- {side} 侧未收敛末轮角差（°）{_describe(m['axis_not_converged_deg'])}。",
                      f"- {side} 侧内宽（mm）{_describe(m['width_mm'])}。"])
    if s["iterations_by_exit"]:
        lines += ["", "按退出原因统计迭代轮数（轮次 × 侧数）", ""]
        for reason, rounds in s["iterations_by_exit"].items():
            lines.append(f"- {reason} · {_counts(rounds)}")
    c = s["canal_not_found"]
    lines += ["", f"未识别椎管共 {c['count']} 个单元。"]
    if c["count"]:
        for i, axis in enumerate("XYZ"):
            lines.append(f"- {axis} 轴间距（mm）{_describe(c['spacing_mm'][i])}。"
                         f"尺寸（体素）{_describe(c['size_xyz'][i])}。")
    if s["reference_checks"]:
        refs = s["reference_checks"]
        contact = Counter(r["contact_faces"] for r in refs)
        initial = [v for r in refs for v in r["initial"].values()]
        initial_in = sum(v["inside"] for v in initial)
        checked = sum(len(r["centers"]) for r in refs)
        inside = sum(c["inside"] for r in refs for c in r["centers"].values())
        lines += ["", "## 独立标注复核", "",
                  "骨标注接触图像外表面的分布（面数 × 单元数）为 " + _counts(contact) + "。"
                  f"全组有 {s['flags'].get('safety_regions_unavailable', 0)} 个单元缺少安全区域。"
                  "图像外表面接触和算法局部截面触边是两项独立检查。", "",
                  f"按标签 3 连通域与标签 7 中心分侧，{sum(r['bilateral'] for r in refs)}/{len(refs)} "
                  f"个单元可分辨双侧椎弓根。细化前初始截面中心共 {len(initial)} 侧，"
                  f"其中 {initial_in} 侧在同侧标注内。最终中心只复核算法返回 ok 的侧别，共 {checked} 侧，"
                  f"其中 {inside} 侧峡部中心的最近体素属于同侧椎弓根。"
                  "距离按 LPS 毫米计算，量至同侧标签 3 最近体素中心。该检查不参与定位和筛选。", ""]
        for ref in refs:
            for side, center in sorted(ref["centers"].items()):
                label = center["label"] if center["label"] is not None else "图外"
                lines.append(f"- {ref['case_id']} {side} · 中心标签 {label} · "
                             f"距离 {center['nearest_voxel_mm']:.3f} mm")
    lines.extend(["", "单元耗时（秒，含进程启动，不含发现与标签盘点）" + _describe(s["elapsed_sec"]) + "。",
                  "异常与超时计数为 " + _counts(s["errors"]) + "。", "",
                  "## 影响范围前五项", "", "同一单元同一原因仅计一次。不同原因可能重叠，包含连带症状。", ""])
    for issue in s["top_5"]:
        reason = issue["issue"]
        lines.append(f"- {reason} 涉及 {issue['levels']} 个单元。{NOTES.get(reason, '需按状态码复核')}。"
                     f"示例为 {', '.join(issue['examples'])}。")
    if not s["top_5"]:
        lines.append("无可排行的问题。")
    lines += ["", "## 多节段与边界", "",
              f"同一多标签 CT 中共识别 {len(s['multi_level'])} 组连续节段。"
              "不同裁剪体不跨病例拼接。多节段结果另计，不进入上面的分母。"]
    for r in s["multi_level"]:
        lines.append(f"- {r['case_id']} {' / '.join(r['levels'])} · {r['status']} · "
                     f"连接棒 {r.get('rod_count', '—')}。")
    lines += ["", "本报告仅评估软件行为。研究搜索参数、代理力学与几何反馈均不用于临床决策。"]
    return "\n".join(lines) + "\n"


def _export(out, records, inv, found, skipped, args):
    rows = [r for case in records for r in case["rows"]]
    table = io.StringIO(newline="")
    writer = csv.DictWriter(table, fieldnames=FIELDS)
    writer.writeheader()
    for row in rows:
        writer.writerow({k: (json.dumps(v, separators=(",", ":")) if isinstance(v, list) else v)
                         for k, v in row.items() if k in FIELDS})
    _write(out / "per_level_results.csv", table.getvalue())
    summary = summarize(rows)
    mapping = ("二值标注的单个非零值作为骨。整段脊柱标签按非零编号拆分，按 LPS 高度降序排列，"
               "仅在编号相邻且物理顺序连续时测试多节段。数值 ID 不转换成解剖节段。")
    if args.mask_mode == "lumase":
        mapping = ("LumASe 单椎体子结构标注按 0 → 背景、1–7 → 骨合并。"
                   "3 为椎弓根，7 为椎体，其余 1、2、4、5、6 合计覆盖椎板、棘突、横突和上下关节突。"
                   "七类均为骨性子结构，不拆成七个节段，不加入椎管或软组织。"
                   "标签 3 和 7 仅用于独立分侧复核。参见[原始数据说明](https://doi.org/10.5281/zenodo.7181338)。")
    summary.update(inventory=inv, discovered_pairs=found, pairing_exclusions=skipped,
                   tight_roi=args.tight_roi,
                   padding=[dict(case_id=r["case_id"], level_tag=r["level_tag"], xyz=r["padding_xyz"])
                            for r in rows if any(r.get("padding_xyz", []))],
                   label_sets=dict(Counter(str(r["labels"]) for r in records)),
                   mask_mode=args.mask_mode, label_mapping=mapping, weights=args.weights,
                   timeout_sec=args.timeout_sec, parameter_fingerprint=args.fingerprint,
                   multi_level=[m for case in records for m in case["multi"]])
    _json_file(out / "failure_summary.json", summary)
    _write(out / "failure_report.md", _report(summary))
    return summary


def run(args):
    from planning.params import parameter_fingerprint

    root = args.data_root.resolve(strict=True)
    out = args.out_dir.resolve()
    if not root.is_dir() or out == root or root in out.parents or out in root.parents:
        raise InputError("overlapping_or_invalid_roots")
    if args.max_cases < 0 or not math.isfinite(args.timeout_sec) or args.timeout_sec <= 0:
        raise InputError("invalid_limits")
    paths = _files(root)
    pairs, skipped = discover(paths)
    inv = inventory(root, paths)
    if pairs:
        inv.pop("examples", None)
        inv.pop("study_groups", None)
    args.fingerprint = parameter_fingerprint()
    out.mkdir(parents=True, exist_ok=True)
    cache = out / ".progress.json"
    signature = [_fingerprint(paths, root), args.fingerprint, args.weights, args.mask_mode,
                 args.timeout_sec, args.tight_roi, hashlib.sha256(Path(__file__).read_bytes()).hexdigest()]
    done = {}
    if args.resume and cache.is_file():
        state = json.loads(cache.read_text(encoding="utf-8"))
        if state.get("signature") == signature:
            done = state["done"]
    selected = pairs[:args.max_cases or None]
    records = []
    reused = 0
    for i, pair in enumerate(selected, 1):
        code = f"CASE_{i:04d}"
        cached = code in done
        if cached:
            reused += 1
        else:
            done[code] = _case(pair, code, args)
            _json_file(cache, dict(signature=signature, done=done))
        records.append(done[code])
        print(code, "resumed" if cached else "completed",
              len(records[-1]["rows"]), flush=True)
    summary = _export(out, records, inv, len(pairs), skipped, args)
    print(json.dumps(dict(cases=summary["cases"], levels=summary["levels"], resumed=reused,
                          outcomes=summary["outcomes"], elapsed_sec=summary["elapsed_sec"])))
    return summary


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "Invalid batch arguments. See --help.\n")


def main(argv=None):
    parser = _Parser(description="Anonymous single-vertebra evaluation. Input tree is read-only.")
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--max-cases", type=int, default=0, help="0 for all matched CT/mask pairs")
    parser.add_argument("--timeout-sec", type=float, default=90.)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--weights", choices=WEIGHTS, default="balanced")
    parser.add_argument("--tight-roi", action="store_true",
                        help="Pad known complete bounding-box crops only. Do not use for physical cuts.")
    parser.add_argument("--mask-mode", choices=("auto", "levels", "lumase"), default="auto",
                        help="Use lumase explicitly for 1-7 substructures within a single vertebra")
    args = parser.parse_args(argv)
    run(args)
    return 0


if __name__ == "__main__":
    try:
        if sys.argv[1:] == ["--worker"]:
            _worker()
        else:
            sys.exit(main())
    except Exception as exc:
        print("Batch error", str(exc) if isinstance(exc, InputError) else type(exc).__name__,
              file=sys.stderr)
        sys.exit(1)
