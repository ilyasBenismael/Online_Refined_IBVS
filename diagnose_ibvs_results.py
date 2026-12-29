#!/usr/bin/env python3
"""Diagnose IBVS scales, reference poses, stopping rules, and CSV calculations.

Never modifies input NPY, COLMAP, config, image, or audit files. Writes a new
directory containing report.txt, summary.csv, comparisons.csv, and report.json.
Requires NumPy; binary COLMAP reconstructions additionally require pycolmap.
COLMAP text exports can be read without pycolmap. No project-helper imports.

Default: scan all 96 expected cases; inspect suspicious audit cases first.
Use --variants gs --only-suspicious to inspect just converged 3DGS runs with
rotation >3 deg or normalized translation >0.2 in the supplied audit CSV.
Scale evidence uses the FIRST pose, never closeness of the final pose to GT.
No automatic repairs are attempted. The first stored pose is post-update,
so small differences from the reconstruction's initial pose are expected.
"""

import argparse
import csv
import json
import math
import re
from collections import Counter, deque
from datetime import datetime, timezone
from itertools import combinations, product
from pathlib import Path

import numpy as np


SCALES = {"playroom": 1 / 2.65, "livingroom": 1 / 2.12, "thehouse": 1.0}
LEVEL4 = {"playroom": {1: 4, 2: 19}, "livingroom": {1: 6, 2: 18}, "thehouse": {1: 1, 2: 34}}
NAMES = {"init": "No refinement", "gs": "3DGS", "mesh": "Mesh", "cloud": "Cloud"}
BASE = "/home/user/Bureau/visual_navigation/IBVS_CODE/my_results/online_ibvs_test"


def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def pose_array(value):
    pose = np.array(value, dtype=float, copy=True)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError("Pose is not a finite 4x4 matrix")
    return pose


def rigid_issues(pose):
    issues = []
    if not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-6, rtol=0):
        issues.append("bad_last_row")
    if np.linalg.norm(pose[:3, :3].T @ pose[:3, :3] - np.eye(3)) > 1e-3:
        issues.append("nonorthogonal_rotation")
    if abs(np.linalg.det(pose[:3, :3]) - 1) > 1e-3:
        issues.append("rotation_determinant_not_1")
    return issues


def scale_pose(pose, factor):
    result = pose.copy()
    result[:3, 3] *= factor
    return result


def position_distance(a, b):
    return float(np.linalg.norm(a[:3, 3] - b[:3, 3]))


def angle(a, b):
    cosine = (np.trace(a[:3, :3].T @ b[:3, :3]) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))


def errors_at(pose, initial, gt):
    absolute = position_distance(pose, gt)
    denominator = position_distance(initial, gt)
    return {"R_deg": angle(pose, gt), "t_abs": absolute, "t_denominator": denominator,
            "t_norm": absolute / denominator if denominator > 1e-12 else None,
            "matrix_error": float(np.linalg.norm(pose - gt))}


def rotation_from_quaternion(q):
    q = np.asarray(q, dtype=float)
    if not np.isfinite(q).all() or np.linalg.norm(q) < 1e-12:
        raise ValueError("Invalid COLMAP quaternion")
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def read_text_poses(path):
    """COLMAP images.txt: a world-to-camera pose line then a points2D line."""
    lines = path.read_text(encoding="utf-8").splitlines()
    poses, i = {}, 0
    while i < len(lines):
        line = lines[i].strip()
        if not line or line.startswith("#"):
            i += 1
            continue
        values = line.split(maxsplit=9)
        if len(values) != 10:
            raise ValueError(f"Invalid image pose line in {path}: {line[:100]}")
        world_to_cam = np.eye(4)
        world_to_cam[:3, :3] = rotation_from_quaternion([float(x) for x in values[1:5]])
        world_to_cam[:3, 3] = [float(x) for x in values[5:8]]
        poses[values[9]] = np.linalg.inv(world_to_cam)
        i += 2
    return poses


def read_model_poses(folder):
    if (folder / "images.bin").is_file():
        try:
            import pycolmap
        except ImportError as exc:
            raise RuntimeError("Binary model needs pycolmap: run in your existing COLMAP environment") from exc
        reconstruction = pycolmap.Reconstruction(str(folder))
        poses = {}
        for image in reconstruction.images.values():
            has_pose = image.has_pose
            if not (has_pose() if callable(has_pose) else has_pose):
                continue
            transform = image.cam_from_world
            transform = transform() if callable(transform) else transform
            world_to_cam = np.eye(4)
            world_to_cam[:3, :3] = transform.rotation.matrix()
            world_to_cam[:3, 3] = transform.translation
            poses[image.name] = np.linalg.inv(world_to_cam)
        return poses
    return read_text_poses(folder / "images.txt")


def find_models(parent):
    """Find model folders inside every gs1_sfm_aligned* sibling."""
    models = []
    roots = sorted((p for p in parent.glob("gs1_sfm_aligned*") if p.is_dir()),
                   key=lambda p: (p.name != "gs1_sfm_aligned", p.name))
    for root in roots:
        candidates = {p.parent for pattern in ("images.bin", "images.txt") for p in root.rglob(pattern)}
        for folder in sorted(candidates):
            models.append((root, folder))
    return models


def init_image_name(case_path, override=None):
    if override:
        return override
    text = (case_path / "configs.txt").read_text(encoding="utf-8")
    pattern = r"(?m)^\s*['\"]?init_img_gs1_name['\"]?\s*(?:=|:|\s)\s*(.+?)\s*$"
    match = re.search(pattern, text)
    if not match:
        raise ValueError("Cannot find init_img_gs1_name in configs.txt; use --init-image NAME")
    value = match.group(1).strip().rstrip(",").strip().strip("'\"")
    if not re.search(r"\.(?:jpg|jpeg|png|bmp|tif|tiff)$", value, re.I):
        raise ValueError(f"Unrecognized initial image value: {value!r}; use --init-image NAME")
    return value


def load_records(path):
    if path.stat().st_size == 0:
        raise ValueError("Empty file (zero bytes)")
    data = np.load(path, allow_pickle=True)
    if not isinstance(data, np.ndarray):
        close = getattr(data, "close", None)
        if close:
            close()
        raise ValueError("Expected an NPY array")
    if data.size == 0:
        raise ValueError("Empty NPY array")
    infos = data.item()
    if not isinstance(infos, dict) or not infos:
        raise ValueError("Expected a nonempty dictionary")
    records, malformed = [], []
    for key, entry in infos.items():
        iteration = int(key)
        if not np.isfinite(float(key)) or float(key) != iteration:
            raise ValueError(f"Invalid iteration key: {key!r}")
        record = {"iteration": iteration, "entry": entry, "error": np.nan, "pose": None,
                  "timestamp": None, "stored_error": None, "matches": None, "pose_issues": [], "velocity_valid": False}
        try:
            value = np.asarray(entry[0], dtype=float).squeeze()
            if value.size == 0:
                raise ValueError("Empty feature error")
            record["error"] = float(value) if value.ndim == 0 else float(np.linalg.norm(value.reshape(-1)))
            if record["error"] < 0:
                record["error"] = np.nan
                raise ValueError("Negative feature-error norm")
        except Exception as exc:
            malformed.append(f"iteration {iteration}, 2D error: {exc}")
        try:
            record["pose"] = pose_array(entry[5])
            record["pose_issues"] = rigid_issues(record["pose"])
        except Exception as exc:
            malformed.append(f"iteration {iteration}, pose: {exc}")
        for field, index in (("timestamp", 6), ("stored_error", 1)):
            try:
                record[field] = number(entry[index])
            except Exception:
                pass
        try:
            record["matches"] = len(entry[4][0])
        except Exception:
            pass
        try:
            velocity = np.asarray(entry[3], dtype=float).reshape(-1)
            record["velocity_valid"] = velocity.size == 6 and bool(np.isfinite(velocity).all())
        except Exception:
            pass
        records.append(record)
    records.sort(key=lambda r: r["iteration"])
    if len({r["iteration"] for r in records}) != len(records):
        raise ValueError("Duplicate numeric iteration keys")
    return records, malformed


def stopping_rule(records, threshold=0.02, window_size=10, hits=2):
    """First convergence/stagnation event; convergence wins ties. Preserve gaps."""
    window, block = deque(maxlen=window_size), []
    best, progress, previous = None, 0, None
    for index, record in enumerate(records):
        iteration, error, count = record["iteration"], record["error"], index + 1
        if previous is not None and iteration != previous + 1:
            window.clear()
            block.clear()
            best, progress = None, count
        previous = iteration
        if np.isfinite(error) and error >= 0:
            window.append(error < threshold)
        else:
            window.clear()
        if sum(window) >= hits:
            return "converged", index
        block.append(error)
        if count % 50 or len(block) < 50:
            continue
        recent = np.asarray(block[-50:])
        if not np.isfinite(recent).all():
            best, progress = None, count
            continue
        median = float(np.median(recent))
        if best is None or median < best * 0.98:
            best, progress = median, count
        elif count - progress >= 1500:
            return "stagnation", index
    return "neither_conv_stag", len(records) - 1


def elapsed(records, index):
    times = [r["timestamp"] for r in records[:index+1]]
    if any(t is None for t in times) or np.any(np.diff(times) < 0):
        return None
    return float(times[-1] - times[0])


def hypotheses(raw_init, raw_gt, factor):
    values = [("raw", 1.0), ("scaled_once", factor), ("scaled_twice", factor * factor)]
    if factor == 1:
        values = [("raw_equals_scaled", 1.0)]
    result = [(name, scale_pose(raw_init, s), scale_pose(raw_gt, s)) for name, s in values]
    if factor != 1:
        result.append(("inverse_scale", scale_pose(raw_init, 1/factor), scale_pose(raw_gt, 1/factor)))
    # Convention checks are evidence only; they are never used for audit metrics.
    result.extend([("world_to_camera_raw", np.linalg.inv(raw_init), np.linalg.inv(raw_gt)),
                   ("world_to_camera_scaled", np.linalg.inv(scale_pose(raw_init, factor)), np.linalg.inv(scale_pose(raw_gt, factor)))])
    return result


def load_audit(path):
    if path is None or not path.is_file():
        return {}, []
    index, duplicates = {}, []
    with path.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            key = (row["scene"], int(row["level"]), int(row["case"]), row["representation"])
            if key in index:
                duplicates.append(key)
            index.setdefault(key, []).append(row)
    return index, duplicates


def csv_differences(row, expected):
    differences = []
    for field, value in expected.items():
        if field not in row:
            continue
        old = row[field]
        if isinstance(value, str):
            if old != value:
                differences.append(f"{field}: CSV={old}, recomputed={value}")
        elif value is not None and (number(old) is None or abs(number(old) - value) > 0.00051):
            differences.append(f"{field}: CSV={old or 'blank'}, recomputed={value:.6f}")
        elif value is None and number(old) is not None:
            differences.append(f"{field}: CSV={old}, recomputed=unavailable")
    return differences


def write_csv(path, rows):
    if not rows:
        path.write_text("No records\n", encoding="utf-8")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k, v in row.items()})


def clean_json(value):
    if isinstance(value, dict):
        return {k: clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    return value


def diagnose(args, model_loader=read_model_poses):
    base = Path(args.base_dir).expanduser().resolve()
    if not base.is_dir():
        raise ValueError(f"Base directory does not exist: {base}")
    audit_path = Path(args.audit_csv).expanduser().resolve() if args.audit_csv else base / "ibvs_audit.csv"
    audit, duplicates = load_audit(audit_path)
    suspicious = {k[:3] for k, rows in audit.items() if k[3] == "3DGS" for r in rows
                  if r.get("status") == "converged" and ((number(r.get("final_R_error_deg")) or 0) > 3 or (number(r.get("final_t_error_norm")) or 0) > .2)}
    if args.only_suspicious and not audit:
        raise ValueError("--only-suspicious requires an existing --audit-csv")
    output = Path(args.output_dir).expanduser().resolve() if args.output_dir else base / "pose_diagnostics" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    if output.exists():
        raise ValueError(f"Output directory already exists; choose a new directory: {output}")
    if len(args.parents) > 1 and audit:
        print("NOTE: audit CSV has no parent-case key; comparisons will be disabled for multiple parents.")
    lines, summaries, comparisons, models_cache = [], [], [], {}

    def log(message=""):
        lines.append(str(message))
        print(message, flush=True)

    def models(parent):
        if parent not in models_cache:
            result = []
            for root, folder in find_models(parent):
                try:
                    poses = {name: pose_array(pose) for name, pose in model_loader(folder).items()}
                    result.append((root, folder, poses))
                except Exception as exc:
                    log(f"  [MODEL ERROR] {folder}: {exc}")
            models_cache[parent] = result
        return models_cache[parent]

    log("IBVS DIAGNOSTIC: input files are never modified.")
    log(f"Audit: {audit_path} | requested rule: {args.hits} below {args.threshold} in {args.window} consecutive records")
    log("Stored error/image precedes the stored post-update pose. Target versions are absent, so cross-target convergence cannot be validated.")
    log("World-to-camera hypotheses are convention checks only. Initial-pose evidence is approximate because the first record follows one update.")
    if duplicates:
        log(f"[AUDIT WARNING] Duplicate case keys: {duplicates}")
    tasks = list(product(args.scenes, args.parents, args.levels, args.cases, args.variants))
    tasks.sort(key=lambda x: (x[0], x[2], x[3]) not in suspicious)
    for scene, parent_number, level, case, variant in tasks:
        if args.only_suspicious and (scene, level, case) not in suspicious:
            continue
        parent = base / scene / f"{scene}_case{parent_number}"
        case_path = parent / f"level_{level}" / f"case_{case}_{variant}"
        context = {"scene": scene, "parent_case": parent_number, "level": level, "case": case, "representation": NAMES[variant]}
        if not case_path.is_dir():
            summaries.append({**context, "diagnostic": "missing_folder", "file": str(case_path)})
            continue
        paths = [case_path / n for n in ("des0_ibvs_infos.npy", "ibvs_infos.npy") if (case_path / n).is_file()]
        if not paths:
            summaries.append({**context, "diagnostic": "missing_file", "file": str(case_path)})
            continue
        log(f"\n{'='*76}\n{scene} | parent {parent_number} | level {level} | case {case} | {NAMES[variant]}")
        try:
            init_name = init_image_name(case_path, args.init_image)
            gt_id = LEVEL4[scene][case] if level == 4 else case
            gt_name = f"level_{level}_{gt_id}_des0.png"
            log(f"Initial={init_name}; GT={gt_name}; scene factor={SCALES[scene]:.9f}")
            available = models(parent)
            pairs = [(root, folder, poses[init_name], poses[gt_name]) for root, folder, poses in available if init_name in poses and gt_name in poses]
            for root, folder, poses in available:
                log(f"  Model {folder}: init registered={init_name in poses}, GT registered={gt_name in poses}, GT image on disk={(root/'images'/gt_name).is_file()}")
                if level == 4 and gt_id != case and f"level_4_{case}_des0.png" in poses:
                    log(f"    NOTE: unmapped level_4_{case}_des0.png also exists; using requested mapped ID {gt_id}.")
            for a, b in combinations(available, 2):
                for name in (init_name, gt_name):
                    if name not in a[2] or name not in b[2]:
                        continue
                    d, r = position_distance(a[2][name], b[2][name]), angle(a[2][name], b[2][name])
                    comparisons.append({**context, "type": "reconstruction_comparison", "image": name, "model": str(a[1]), "other_model": str(b[1]), "raw_position_difference": d, "rotation_difference_deg": r})
                    log(f"  [RECON CHECK] {name}: position difference={d:.6f}, rotation={r:.6f} deg ({a[1]} / {b[1]})")
        except Exception as exc:
            init_name = gt_name = "unknown"
            pairs = []
            log(f"  [REFERENCE ERROR] {exc}")
        for error_file in sorted(case_path.glob("*.txt")):
            if error_file.stem.lower() in {"error", "errors", "erorr"}:
                try:
                    log(f"  Failure log {error_file.name}: {error_file.read_text(errors='replace')[:1200]}")
                except OSError as exc:
                    log(f"  Failure log unreadable: {exc}")

        signatures = []
        for path in paths:
            summary = {**context, "file": str(path), "init_image": init_name, "GT_image": gt_name, "flags": []}
            summaries.append(summary)
            flags = summary["flags"]
            log(f"\n  FILE {path.name}")
            try:
                records, malformed = load_records(path)
            except Exception as exc:
                summary.update(diagnostic="unreadable_file", reason=str(exc))
                log(f"  [FILE ERROR] {exc}")
                continue
            flags.extend(malformed[:5])
            if malformed:
                flags.append(f"malformed_fields={len(malformed)}")
            gaps = [(a["iteration"], b["iteration"]) for a, b in zip(records, records[1:]) if b["iteration"] != a["iteration"]+1]
            invalid = [r["iteration"] for r in records if r["pose"] is None or r["pose_issues"]]
            if gaps:
                flags.append(f"iteration_gaps={gaps[:5]}")
            if invalid:
                flags.append(f"invalid_poses={invalid[:10]}")
            if any(not np.isfinite(r["error"]) for r in records):
                flags.append("nonfinite_2D_errors")
            if any(not r["velocity_valid"] for r in records):
                flags.append("invalid_or_nonfinite_velocities")
            status, stop = stopping_rule(records, args.threshold, args.window, args.hits)
            summary.update(diagnostic="checked", status=status, total_iterations=len(records), stop_itr=records[stop]["iteration"], last_itr=records[-1]["iteration"], time_s=elapsed(records, stop), final_2d_error=number(records[stop]["error"]))
            if elapsed(records, len(records)-1) is None:
                flags.append("missing_or_nonmonotonic_timestamps")
            log(f"  {len(records)} records; first={records[0]['iteration']}, stop={summary['stop_itr']} ({status}), last={summary['last_itr']}; elapsed={summary['time_s']}")
            rule_results = {}
            for threshold, width, hits in ((.02, 5, 2), (.02, 10, 2), (.02, 2, 2), (.03, 10, 2)):
                label = f"{hits}_below_{threshold}_in_{width}"
                outcome, index = stopping_rule(records, threshold, width, hits)
                rule_results[label] = {"status": outcome, "iteration": records[index]["iteration"], "time_s": elapsed(records, index)}
            log(f"  Stopping-rule comparison: {json.dumps(rule_results)}")
            summary["rule_comparison"] = rule_results
            if len({(r["status"], r["iteration"]) for r in rule_results.values()}) > 1:
                flags.append("stopping_rules_select_different_records")
            match_counts = [r["matches"] for r in records[:stop+1] if r["matches"] is not None]
            if match_counts:
                summary["match_count_min"], summary["match_count_max"] = min(match_counts), max(match_counts)
                if min(match_counts) != max(match_counts):
                    flags.append("match_count_varies_L2_threshold_depends_on_count")
            if records[stop]["matches"]:
                summary["stop_match_count"] = records[stop]["matches"]
                summary["stop_error_RMS_per_point"] = number(records[stop]["error"] / np.sqrt(records[stop]["matches"]))

            poses = [(i, r["pose"]) for i, r in enumerate(records) if r["pose"] is not None and not r["pose_issues"]]
            if poses:
                steps = [(i, position_distance(a, b), angle(a, b)) for (j, a), (i, b) in zip(poses, poses[1:]) if i == j+1]
                if steps:
                    biggest = max(steps, key=lambda v: v[1])
                    summary.update(max_position_step=biggest[1], max_position_step_itr=records[biggest[0]]["iteration"], max_rotation_step_deg=max(v[2] for v in steps))
                    median_step = float(np.median([v[1] for v in steps]))
                    if biggest[1] > max(1e-8, median_step*50):
                        flags.append("position_step_over_50x_median_inspect_not_proof_of_corruption")
                    if all(d < 1e-12 and r < 1e-5 for _, d, r in steps) and any(np.linalg.norm(np.asarray(record["entry"][3], dtype=float)) > 1e-6 for record in records if record["velocity_valid"]):
                        flags.append("all_saved_poses_identical_despite_nonzero_commands_check_logging")
                signatures.append((path.name, [r["iteration"] for r in records], np.array([r["error"] for r in records]), [(i, p.copy()) for i, p in poses]))
            first = records[0]["pose"]
            if first is None or records[0]["pose_issues"]:
                flags.append("first_pose_invalid_scale_check_unavailable")
            candidate_rows = []
            for root, folder, raw_init, raw_gt in pairs:
                if rigid_issues(raw_init) or rigid_issues(raw_gt):
                    flags.append(f"invalid_reference_pose:{folder}")
                    continue
                for label, initial, gt in hypotheses(raw_init, raw_gt, SCALES[scene]):
                    d = position_distance(first, initial) if first is not None else None
                    r = angle(first, initial) if first is not None else None
                    log(f"    [{folder.name} / {label}] first-init position={d}, rotation={r}")
                    candidate_rows.append({"label": label, "model": str(folder), "d": d, "angle": r, "initial": initial, "gt": gt})
                    for checkpoint, index in (("first", 0), ("stop", stop), ("last", len(records)-1)):
                        pose = records[index]["pose"]
                        if pose is None or records[index]["pose_issues"]:
                            continue
                        metrics = errors_at(pose, initial, gt)
                        comparisons.append({**context, "file": str(path), "type": "pose_hypothesis", "model": str(folder), "hypothesis": label, "checkpoint": checkpoint, "iteration": records[index]["iteration"], "first_init_distance": d, "first_init_rotation_deg": r, **metrics})
                        if label in {"raw", "scaled_once", "raw_equals_scaled"}:
                            log(f"      {checkpoint}: R={metrics['R_deg']:.6f} deg, t_abs={metrics['t_abs']:.6f}, denominator={metrics['t_denominator']:.6f}, t_norm={metrics['t_norm']}")

            # Identify scale evidence without selecting a GT by final-pose proximity.
            scale_candidates = [c for c in candidate_rows if not c["label"].startswith("world_to_camera") and c["d"] is not None]
            reference_disagreement = any(not np.allclose(a[2], b[2], atol=1e-5, rtol=0) or not np.allclose(a[3], b[3], atol=1e-5, rtol=0) for a, b in combinations(pairs, 2))
            if scale_candidates and first is not None and not records[0]["pose_issues"]:
                ranked = sorted(scale_candidates, key=lambda c: c["d"])
                best = ranked[0]
                other_scales = [c for c in ranked if c["label"] != best["label"]]
                separated = not other_scales or best["d"] < .1 * max(other_scales[0]["d"], 1e-12)
                separation = position_distance(best["initial"], other_scales[0]["initial"]) if other_scales else None
                small_step = best["d"] < max(1e-8, .05*position_distance(best["initial"], best["gt"])) if separation is None else (separation > 1e-8 and best["d"] < .05 * separation)
                supported = separated and small_step and best["angle"] < 5 and not reference_disagreement
                summary["scale_evidence"] = "ambiguous_reference_frames" if reference_disagreement else best["label"] if supported else "ambiguous"
                log(f"  SCALE EVIDENCE: {summary['scale_evidence']} (first-pose comparison only)")
                if supported and best["label"] not in {"scaled_once", "raw_equals_scaled"}:
                    flags.append(f"trajectory_not_in_expected_scale:{best['label']}")
                if not supported:
                    flags.append("scale_evidence_ambiguous")
                inverse = [c for c in candidate_rows if c["label"].startswith("world_to_camera") and c["d"] is not None]
                if inverse and min(c["d"] for c in inverse) < best["d"]*.1:
                    flags.append("inverse_pose_convention_fits_initial_position_better_inspect")

            # Recompute audit metrics ONLY with the expected scale and first complete model.
            expected = {"status": status, "stop_itr": summary["stop_itr"], "total_iterations": len(records), "considered_iterations": stop+1, "time_s": summary["time_s"], "final_2d_error": summary["final_2d_error"]}
            if pairs:
                _, chosen_folder, init_raw, gt_raw = pairs[0]
                initial, gt = scale_pose(init_raw, SCALES[scene]), scale_pose(gt_raw, SCALES[scene])
                summary["audit_reconstruction"] = str(chosen_folder)
                valid_refs = not rigid_issues(initial) and not rigid_issues(gt)
                if first is not None:
                    reference_separation = position_distance(initial, gt)
                    if position_distance(first, initial) > max(1e-6, reference_separation*.1):
                        flags.append("saved_start_far_from_scaled_initial_check_scale_frame_or_config")
                if not valid_refs:
                    flags.append("audit_reference_invalid")
                if valid_refs and records[stop]["pose"] is not None and not records[stop]["pose_issues"]:
                    metric = errors_at(records[stop]["pose"], initial, gt)
                    summary.update(final_R_error_deg=metric["R_deg"], final_t_error_norm=metric["t_norm"], t_abs=metric["t_abs"], t_denominator=metric["t_denominator"])
                    expected.update(final_R_error_deg=metric["R_deg"], final_t_error_norm=metric["t_norm"])
                    if metric["t_denominator"] <= 1e-8:
                        flags.append("zero_or_tiny_normalization_denominator")
                    if status == "converged" and (metric["R_deg"] > 3 or (metric["t_norm"] is not None and metric["t_norm"] > .2)):
                        flags.append("image_converged_but_pose_error_large")
                    # Compare pre-update logging vs later post-update correction scripts.
                    current_diffs, previous_diffs = [], []
                    for i, record in enumerate(records):
                        if record["stored_error"] is None:
                            continue
                        if record["pose"] is not None:
                            current_diffs.append(abs(record["stored_error"] - np.linalg.norm(record["pose"] - gt)))
                        if i and records[i-1]["pose"] is not None and record["iteration"] == records[i-1]["iteration"]+1:
                            previous_diffs.append(abs(record["stored_error"] - np.linalg.norm(records[i-1]["pose"] - gt)))
                    summary["stored_error_median_abs_diff_current_pose"] = float(np.median(current_diffs)) if current_diffs else None
                    summary["stored_error_median_abs_diff_previous_pose"] = float(np.median(previous_diffs)) if previous_diffs else None
                    log(f"  Stored index-1 error mismatch (median absolute): current pose={summary['stored_error_median_abs_diff_current_pose']}, previous pose={summary['stored_error_median_abs_diff_previous_pose']}")
                    log("  Index 1 is a full-matrix norm, NOT normalized translation or rotation error.")
                for other in pairs[1:]:
                    if not np.allclose(init_raw, other[2], atol=1e-5, rtol=0) or not np.allclose(gt_raw, other[3], atol=1e-5, rtol=0):
                        flags.append("reference_reconstructions_disagree_do_not_choose_by_final_error")
            else:
                flags.append("no_complete_initial_GT_reference_pair")
            audit_key = (scene, level, case, NAMES[variant])
            if len(args.parents) == 1 and len(audit.get(audit_key, [])) == 1:
                row = audit[audit_key][0]
                differences = csv_differences(row, expected)
                summary["CSV_differences"] = differences
                for difference in differences:
                    log(f"  [CSV DIFFERENCE] {difference}")
                if differences:
                    flags.append("CSV_differs_from_recomputed_values_or_requested_rule")
            summary["flags"] = list(dict.fromkeys(flags))
            log(f"  FLAGS: {'; '.join(summary['flags']) or 'No listed inconsistency found; this does not validate the target images or the controller.'}")

        if len(signatures) == 2:
            a, b = signatures
            identical = a[1] == b[1] and np.array_equal(a[2], b[2], equal_nan=True) and len(a[3]) == len(b[3]) and all(i == j and np.array_equal(pa, pb) for (i, pa), (j, pb) in zip(a[3], b[3]))
            log(f"  [BOTH FILES] {a[0]} and {b[0]}: {'identical pose/error records' if identical else 'different records; verify which file is intended'}")
            if not identical:
                for row in summaries:
                    if row.get("file") in {str(case_path/a[0]), str(case_path/b[0])}:
                        row.setdefault("flags", []).append("both_IBVS_filenames_differ_verify_file_provenance")

    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "summary.csv", summaries)
    write_csv(output / "comparisons.csv", comparisons)
    counts = dict(Counter(row["diagnostic"] for row in summaries))
    log(f"\nFinished. Diagnostic counts: {counts}\nReports: {output}")
    (output / "report.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
    (output / "report.json").write_text(json.dumps(clean_json({"settings": vars(args), "summary": summaries, "comparisons": comparisons}), indent=2, allow_nan=False), encoding="utf-8")
    return output, summaries


def parser():
    result = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    result.add_argument("--base-dir", default=BASE)
    result.add_argument("--audit-csv", help="Current audit CSV; default BASE_DIR/ibvs_audit.csv")
    result.add_argument("--output-dir", help="New, nonexistent report directory; default a unique diagnostics subfolder")
    result.add_argument("--scenes", nargs="+", choices=list(SCALES), default=list(SCALES))
    result.add_argument("--parents", nargs="+", type=int, default=[1])
    result.add_argument("--levels", nargs="+", type=int, choices=[1, 2, 3, 4], default=[1, 2, 3, 4])
    result.add_argument("--cases", nargs="+", type=int, choices=[1, 2], default=[1, 2])
    result.add_argument("--variants", nargs="+", choices=list(NAMES), default=list(NAMES))
    result.add_argument("--threshold", type=float, default=.02)
    result.add_argument("--window", type=int, default=10)
    result.add_argument("--hits", type=int, default=2)
    result.add_argument("--only-suspicious", action="store_true", help="Only scene/level/case keys flagged by the supplied audit: converged 3DGS, R>3 or t_norm>0.2")
    result.add_argument("--init-image", help="Override initial image name if configs.txt uses another format")
    return result


def main():
    args = parser().parse_args()
    if not np.isfinite(args.threshold) or args.threshold <= 0 or not 1 <= args.hits <= args.window:
        raise SystemExit("Require threshold > 0 and 1 <= hits <= window")
    diagnose(args)


if __name__ == "__main__":
    main()
