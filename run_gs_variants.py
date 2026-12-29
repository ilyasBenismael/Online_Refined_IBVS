"""Run configured copies of scripts/main.py without changing its workers."""
import hashlib
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
BASE = SCRIPTS.parent / "my_results/online_ibvs_test"
CAMERAS = {
    "playroom": (1264, 832, "DSC05576.jpg", 2.65,
                 (1040.0290120583456, 1040.2378644416935), (727.6869659423828, 727.6869812011719)),
    "thehouse": (1332, 876, "IMG_6377.jpg", 1.,
                 (1035.44232036451, 1035.4423742294312), (913.4813339710236, 913.4813733100891)),
    "livingroom": (1557, 1038, "DSCF4956.JPG", 2.12,
                   (1586.4139278970772, 1588.1052572089864), (1586.4139278970772, 1588.1052572089864)),
}
V2_ONLY = os.environ.get("IBVS_VARIANT") == "fixed_features_v2"
VARIANTS = ("fixed_features_v2",) if V2_ONLY else ("fixed_depth", "fixed_features")
V2_CASES = {
    "playroom": {(2, 1), (2, 2), (3, 1)},
    "thehouse": {(2, 1), (2, 2), (3, 1), (3, 2), (4, 1)},
}
INPUTS = ("desired_imgs/des0.png", "desired_imgs/des_masks.npy",
          "desired_imgs/gt_des.png", "init_des_trans.npy")


def case_inputs(parent, levels, initial_name):
    """Find archived GS cases and registered goal images with identical input pixels."""
    import pycolmap
    registered = {}
    initial = pycolmap.Reconstruction(str(parent.parent / "real_scene" /
                                            f"sfm_{parent.parent.name}/sparse/0"))
    initial_pose = initial.find_image_with_name(initial_name).cam_from_world().matrix()
    import numpy as np
    for model in sorted(parent.glob("gs1_sfm_aligned*")):
        if not (model/"sparse/0").is_dir():
            continue
        recon = pycolmap.Reconstruction(str(model/"sparse/0"))
        image = recon.find_image_with_name(initial_name)
        if image is None or not np.allclose(image.cam_from_world().matrix(), initial_pose, atol=1e-6, rtol=0):
            continue
        for selected_level in levels:
            for path in (model/"images").glob(f"level_{selected_level}_*_des0.png"):
                target = recon.find_image_with_name(path.name)
                if target is not None and target.has_pose:
                    registered.setdefault((selected_level, digest(path)), (str(model), path.name))
    cases = []
    for selected_level in levels:
        for archived in sorted((parent/f"level_{selected_level}").glob("case_*_gs"),
                               key=lambda path: int(path.name.split("_")[1])):
            desired = archived/"desired_imgs/des0.png"
            match = registered.get((selected_level, digest(desired))) if desired.is_file() else None
            cases.append((str(archived), selected_level, int(archived.name.split("_")[1]), match))
    return cases


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_outcome(case, ibvs_exit, gs_exit, threshold):
    """Write the end state using worker exits and the saved stop information."""
    from collections import deque
    import numpy as np

    errors = case/"errors.txt"
    messages = errors.read_text().splitlines() if errors.is_file() else []
    failure = next((line.strip() for line in reversed(messages)
                    if re.match(r"^(?:\w*Error|Exception):", line.strip())), "")
    if ibvs_exit or gs_exit:
        status = f"FAILED\n{failure or 'See errors.txt for the worker failure.'}"
    elif any("IBVS Stagnation detected" in line for line in messages):
        status = "FAILED\nIBVS stopped for stagnation."
    else:
        trace = case/"ibvs_infos.npy"
        infos = np.load(trace, allow_pickle=True).item() if trace.is_file() else {}
        tail = deque(infos.values(), maxlen=2)
        if len(tail) == 2 and all(row[0] < threshold for row in tail):
            status = "SUCCESS\nIBVS reached its convergence threshold on two consecutive updates."
        else:
            status = "FAILED\nWorkers stopped without recording IBVS convergence."
    (case/"outcome.txt").write_text(f"{status}\nIBVS exit code: {ibvs_exit}\nGS exit code: {gs_exit}\n")


def finished(case):
    outcome = case/"outcome.txt"
    if not outcome.is_file():
        return False
    text = outcome.read_text()
    if text.startswith("FAILED\nScene process exited"):
        return False
    if case.name.endswith("_fixed_depth"):
        return all((case/name).is_file() and (case/name).stat().st_size
                   for name in ("ibvs_infos.npy", "results.txt"))
    return True


def configured_source(source, scene, parent_case, high, cases):
    """Replace only configuration and case setup in a temporary main.py copy."""
    width, height, initial, divisor, lower, upper = CAMERAS[scene]
    fx, fy = upper if high else lower
    source = source.replace('scene_name = "playroom"\ncase_nbr = 1\nCAM_W, CAM_H = 1264, 832\n'
                            'init_img_gs1_name = init_img_name_sfm1 = "DSC05576.jpg"',
                            f'scene_name = {scene!r}\ncase_nbr = {parent_case}\nCAM_W, CAM_H = {width}, {height}\n'
                            f'init_img_gs1_name = init_img_name_sfm1 = {initial!r}', 1)
    position = source.index("    # Get fovx", source.index("def main()"))
    source = source[:position] + (
        f"    fx_moge, fy_moge = {fx}, {fy}\n"
        f"    cx_moge, cy_moge = {width/2}, {height/2}\n"
        f"    gs_scaling_factor = 1.0 / {divisor}\n\n") + source[position:]
    start = source.index("    des_imgs_paths = get_lvl_des_paths(case_test_path, levels=[2, 3]")
    end = source.index("            # Adding intrs to text", start)
    source = source[:start] + f'''    from run_gs_variants import INPUTS, VARIANTS, finished, write_outcome
    from contextlib import redirect_stdout

    for archived, diff_lvl, case_nbr, reference in {cases!r}:
      for variant in VARIANTS:
        new_case_test_path = Path(f"{{archived}}_{{variant}}")
        if finished(new_case_test_path):
            continue
        if new_case_test_path.exists():
            attempt = 1
            while (backup := new_case_test_path.with_name(f"{{new_case_test_path.name}}_partial_{{attempt:02d}}")).exists():
                attempt += 1
            new_case_test_path.rename(backup)
        new_case_test_path.mkdir()
        print(f"[case] Starting {{scene_name}} level {{diff_lvl}}, case {{case_nbr}}, {{variant}}", flush=True)
        manager = None
        p1 = p2 = None
        try:
            if reference is None:
                raise LookupError("No aligned SfM pose matches the archived desired image.")
            for subfolder in ("desired_imgs", "gs2s", "ibvs_frames", "sfm/images", "sfm/sparse/0"):
                (new_case_test_path / subfolder).mkdir(parents=True)
            for name in INPUTS:
                shutil.copy2(Path(archived)/name, new_case_test_path/name)
            update_case_paths(new_case_test_path)
            type_configs_on_txt(configs_path)
            MyUtils.add_line_to_text(configs_path, f"Worker = {{variant}}")
            MyUtils.add_line_to_text(configs_path, f"Aligned pose = {{reference[0]}} / {{reference[1]}}")
            MyUtils.add_line_to_text(configs_path, f"Scene scale = {{gs_scaling_factor}}")

''' + source[end:]
    start = source.index("            gs1_recon_align = PosesHandling.get_recons(gs1_sfm_aligned_path)", start)
    end = source.index("            gt_des_pose_gs1 = GaussiansHandling.scale_pose", start)
    source = source[:start] + '''            gs1_recon_align = PosesHandling.get_recons(reference[0])
            gt_des_pose_gs1 = PosesHandling.get_img_sfm_pose(gs1_recon_align, reference[1])
''' + source[end:]
    start = source.index("            p1 = ctx.Process(target=dyna_ibvs_loop,", start)
    source = source[:start] + source[start:].replace("target=dyna_ibvs_loop,",
        'target=dyna_ibvs_loop_fixed_depth if variant == "fixed_depth" else dyna_ibvs_loop_fixed_features,', 1)
    start = source.index('            print(f"Completed level', start)
    end = source.index("    return\n", source.index('                manager.shutdown()', start))
    source = source[:start] + '''            write_outcome(new_case_test_path, p1.exitcode, p2.exitcode, ibvs_pxl_error_conv)
        except KeyboardInterrupt:
            for child in (p1, p2):
                if child is not None and child.is_alive():
                    child.terminate()
                    child.join()
            raise
        except Exception as error:
            save_case_error(new_case_test_path, "main iteration", traceback.format_exc())
            (new_case_test_path/"outcome.txt").write_text(f"FAILED\\n{type(error).__name__}: {error}\\n")
        finally:
            if manager is not None:
                manager.shutdown()
            outcome = new_case_test_path / "outcome.txt"
            if outcome.is_file():
                lines = outcome.read_text().splitlines()
                print(f"[case] {scene_name} level {diff_lvl}, case {case_nbr}, {variant}. {lines[0]}. {lines[1]}", flush=True)

''' + source[end:]
    if V2_ONLY:
        # The offline desired-image tracker is unused by both v2 workers.
        if not (SCRIPTS/"utils/des0/des0_tracker.py").is_file():
            source = source.replace("import scripts.utils.des0.des0_tracker as tracker\n", "", 1)
        matching_call = "ibvs_tools.fixed_feature_matching(\n                cur_gs1_img, des_img, tracks,"
        assert source.count(matching_call) == 1
        source = source.replace(matching_call, matching_call + " v2=True,", 1)
    compile(source, "configured main.py", "exec")
    return source


def main():
    source = (SCRIPTS/"main.py").read_text()
    selected = tuple(os.environ.get("IBVS_SCENES", ",".join(CAMERAS)).split(","))
    if not set(selected) <= CAMERAS.keys():
        raise ValueError(f"Unknown scene selection: {selected}")
    log = BASE/("gs_fixed_features_v2.log" if V2_ONLY else "gs_variant_batch_" + "_".join(selected) + ".log")
    for scene in selected:
        initial = CAMERAS[scene][2]
        for parent in sorted((BASE/scene).glob(f"{scene}_case*")):
            suffix = parent.name.rsplit("case", 1)[-1]
            if not suffix.isdecimal() or not parent.is_dir():
                continue
            for levels in ((2, 3), (4,)):
                cases = case_inputs(parent, levels, initial)
                if V2_ONLY:
                    cases = [case for case in cases if (case[1], case[2]) in V2_CASES.get(scene, set())
                             and suffix == "1"]
                if not cases or all(finished(Path(f"{case[0]}_{v}"))
                                    for case in cases for v in VARIANTS):
                    continue
                print(f"Running {parent.name} levels {levels}, {len(cases) * len(VARIANTS)} runs", flush=True)
                with tempfile.NamedTemporaryFile(mode="w", suffix=".py", prefix=".gs_variants_",
                                                 dir=SCRIPTS) as script, log.open("a") as output:
                    script.write(configured_source(source, scene, int(suffix), levels == (4,), cases))
                    script.flush()
                    python_path = os.pathsep.join(filter(None, [str(SCRIPTS.parent), os.environ.get("PYTHONPATH")]))
                    env = dict(os.environ, PYTHONPATH=python_path)
                    with subprocess.Popen([sys.executable, "-u", script.name], cwd=SCRIPTS.parent,
                                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                          env=env, text=True, errors="replace") as process:
                        for line in process.stdout:
                            output.write(line)
                            if line.startswith("[case] "):
                                output.flush()
                                print(line.removeprefix("[case] ").rstrip(), flush=True)
                        exit_code = process.wait()
                if exit_code:
                    for archived, _, _, _ in cases:
                        for variant in VARIANTS:
                            case = Path(f"{archived}_{variant}")
                            if not (case/"outcome.txt").exists():
                                case.mkdir(exist_ok=True)
                                (case/"outcome.txt").write_text(
                                    f"FAILED\nScene process exited with {exit_code}. See {log}.\n")


if __name__ == "__main__":
    main()
