import os
import numpy as np
import matplotlib.pyplot as plt
from utils.lin_algeb import LinAlgeb
from utils.image_handling import ImageHandling
from utils.gaussians_handling import GaussiansHandling
from utils.poses_handling import PosesHandling
from utils.my_utils import MyUtils
from utils.mesh_handling import MeshHandling
import os
import glob
import re
import cv2
from datetime import datetime
from matplotlib.patches import Rectangle
from pathlib import Path
import open3d as o3d
from collections import deque
import traceback
import csv
import tempfile



# Scenarios
BASE_DIR = "/home/user/Bureau/visual_navigation/IBVS_CODE/my_results/online_ibvs_test"
SCENE_NAMES = ["playroom", "thehouse", "woodroom", "livingroom"]
CASE_NBRS = [1, 2, 3]

# Some results files infos 
CONFIGS_FILENAME = "configs.txt"
IBVS_INFOS_FILENAME = "ibvs_infos.npy"
RESULTS_FOLDER_NAME = "results"
RESULTS_TXT_NAME = "results.txt"
INIT_IMG_KEY = "init_img_gs1_name"

# Indices of ibvs_infos elements
PXL_ERROR_IDX = 0
POSE_ERROR_IDX = 1
COND_NBR_IDX = 2
V_IDX = 3
MATCHES_IDX = 4
POSE_GS1_IDX = 5

DVS_INFOS_FILENAME = "dvs_infos.npy"
DVS_COST_IDX = 0
DVS_CUR_POSE_IDX = 1
DVS_TIME_IDX = 2

DES0_IBVS_INFOS_FILENAME = "des0_ibvs_infos.npy"

# des0_ibvs_infos indices — [norm_of_error, condit_nbr, V, [matches_cur, matches_des], cur_pose_gs1]
DES0_NORM_ERROR_IDX = 0
DES0_COND_NBR_IDX = 1
DES0_V_IDX = 2
DES0_MATCHES_IDX = 3
DES0_POSE_GS1_IDX = 4


FINAL_RESULTS_PATH = "/home/user/Bureau/visual_navigation/IBVS_CODE/my_results/online_ibvs_test/final_results.txt"

METRICS = [
    # Desired-image quality
    "initdes_GTdes_ssim",
    "initdes_GTdes_psnr",
    "initdes_GTdes_lpips",
    "finaldes_GTdes_ssim",
    "finaldes_GTdes_psnr",
    "finaldes_GTdes_lpips",

    # IBVS results
    "nbr_des",
    "nbr_kfs",
    "total_time",
    "R_diff_gt_init_deg",
    "t_diff_gt_init",
    "total_nbr_itrs",
    "avrg_condit_nbr",
    "R_diff_last_itr_deg",
    "t_diff_last_itr_norm",
]

DES_QUALITY_METRICS = [
    "initdes_GTdes_ssim",
    "initdes_GTdes_psnr",
    "initdes_GTdes_lpips",
    "finaldes_GTdes_ssim",
    "finaldes_GTdes_psnr",
    "finaldes_GTdes_lpips",
]

scene_name = "livingroom"
case_nbr = 1
CAM_W, CAM_H = 1557, 1038 
main_test_path = "/home/user/Bureau/visual_navigation/IBVS_CODE/my_results/online_ibvs_test"
parent_case_test_path = f"{main_test_path}/{scene_name}/{scene_name}_case{case_nbr}"







def load_results(txt_path, metrics_list=METRICS):
    metrics = {}

    with open(txt_path, "r") as f:
        for line in f:
            if "=" not in line:
                continue

            key, value = line.split("=", 1)
            key = key.strip()

            if key not in metrics_list:
                continue

            try:
                number = float(value.strip())
            except ValueError:
                continue

            if np.isfinite(number):
                metrics[key] = number

    return metrics






# Handling text files __________________________________________________________________

def add_line_to_text(txt_file: str, line: str):
    """Append one line to a text file."""
    with open(txt_file, "a") as f:
        f.write(line + "\n")


def make_results_fldr_nd_txt_file(case_path: str):
    """Create <case_path>/results/ and an empty results.txt inside it."""
    results_dir = os.path.join(case_path, RESULTS_FOLDER_NAME)
    os.makedirs(results_dir, exist_ok=True)
    txt_path = os.path.join(results_dir, RESULTS_TXT_NAME)
    open(txt_path, "w").close()  # start fresh each run
    return results_dir, txt_path



def get_init_img_name_frm_txt(txt_path: str) -> str:
    with open(txt_path, "r") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.split("=")[0].strip() == INIT_IMG_KEY:
                value = line.split("=", 1)[1].strip()
                value = value.strip("'\"")
                return value
    raise ValueError(f"Key '{INIT_IMG_KEY}' not found in {txt_path}")









# Getting infos from IBVS_INFOS file  ===========================================

def _sorted_iters(ibvs_infos: dict, until_iter=None):
    iters = sorted(ibvs_infos.keys())
    if until_iter is not None:
        iters = [it for it in iters if it <= until_iter]
    return iters


def get_total_nbr_of_itrs(ibvs_infos: dict, until_iter=None) -> int:
    return len(_sorted_iters(ibvs_infos, until_iter))


def get_avrg_condit_nbr(ibvs_infos: dict, until_iter=None, cond_idx=COND_NBR_IDX) -> float:
    iters = _sorted_iters(ibvs_infos, until_iter)
    cond_nbrs = [ibvs_infos[it][cond_idx] for it in iters]
    return float(np.mean(cond_nbrs))


def compute_pose_errors_per_iter(ibvs_infos: dict, R_gt, t_gt, t_norm, until_iter=None, pose_idx=POSE_GS1_IDX):
    iters = _sorted_iters(ibvs_infos, until_iter)
    R_diffs, t_diffs = {}, {}
    for it in iters:
        pose = ibvs_infos[it][pose_idx]
        R_it, t_it = LinAlgeb.get_Rt_from_homog_matrix(pose)
        r_d = LinAlgeb.rotation_diff(R_gt, R_it)
        t_d = LinAlgeb.pose_distance(t_gt, t_it)
        t_diffs[it] = LinAlgeb.normalize_t(t_d, t_norm)
        R_diffs[it] = r_d
    return iters, R_diffs, t_diffs


def get_values_per_iter(infos: dict, idx: int, until_iter=None) -> dict:
    iters = _sorted_iters(infos, until_iter)
    return {it: infos[it][idx] for it in iters}


# Plots ____________________________________________________________

def plot_error_vs_iter(iters, values_dict, ylabel, title, save_path):
    values = [values_dict[it] for it in iters]
    plt.figure(figsize=(10, 6))
    plt.plot(iters, values, marker="o", markersize=2, linewidth=0.6)
    plt.xlabel("Iteration")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_comparison_vs_iter(series, ylabel, title, save_path):
    """series: list of (iters, values_dict, label, color) tuples."""
    plt.figure(figsize=(10, 6))
    for iters, values_dict, label, color in series:
        values = [values_dict[it] for it in iters]
        plt.plot(iters, values, marker="o", markersize=2, linewidth=0.6,
                  label=label, color=color)
    plt.xlabel("Iteration")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()






#_________________________________________




def get_img_pose_gs1(img_name, gs1_sfm_path):
    recons1 = PosesHandling.get_recons(gs1_sfm_path)
    return PosesHandling.get_img_sfm_pose(recons1, img_name)




def get_itr_X(ibvs_infos, threshold = 0.1):

    data = ibvs_infos
    iterations = sorted(data.keys())

    for k in range(len(iterations) - 2):
        i1, i2, i3 = iterations[k:k+3]

        e1 = data[i1][0]
        e2 = data[i2][0]
        e3 = data[i3][0]

        if e1 < threshold and e2 < threshold and e3 < threshold:
            print("Selected iteration:", i1)
            print(f"for Pixel errors: {e1:.3f}, {e2:.3f}, {e3:.3f}")
            return i1








def load_last_des_img(desimg_folder):
    candidates = []

    for f in glob.glob(os.path.join(desimg_folder, "des*.png")):
        name = os.path.basename(f)
        m = re.fullmatch(r"des(\d+)\.png", name)
        if m:
            candidates.append((int(m.group(1)), f))

    if not candidates:
        raise FileNotFoundError("No des<number>.png images found.")

    _, last_img_path = max(candidates)
    return cv2.imread(last_img_path)





def get_last_des(folder_path):
    pattern = re.compile(r"des(\d+)\.png$")

    des_files = []

    for filename in os.listdir(folder_path):
        m = pattern.match(filename)
        if m:
            des_files.append((int(m.group(1)), filename))

    if not des_files:
        raise FileNotFoundError(f"No des_<nbr>.png images found in {folder_path}")

    _, last_filename = max(des_files, key=lambda x: x[0])

    img = cv2.imread(os.path.join(folder_path, last_filename), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Failed to read {last_filename}")

    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)



"""
def get_mid_des(des_path) -> np.ndarray:
    pattern = re.compile(r"des(\d+)_plus\.png$")

    plus_files = []

    for filename in os.listdir(des_path):
        m = pattern.match(filename)
        if m:
            plus_files.append((int(m.group(1)), filename))

    if not plus_files:
        raise FileNotFoundError(f"No des*_plus.png files found in {des_path}")

    # Sort by the image number to recover the sequence
    plus_files.sort(key=lambda x: x[0])

    # Middle element (for even count, take the second middle)
    mid_idx = len(plus_files) // 2

    mid_number = plus_files[mid_idx][0]

    target_path = os.path.join(des_path, f"des{mid_number + 2}.png")

    img = cv2.imread(target_path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Image not found: {target_path}")

    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
"""


def get_mid_des(gs2_path, des_path) -> np.ndarray:
    # Match only gs2_<number>_pre.ply
    pattern = re.compile(r"gs2_(\d+)_pre\.ply$")

    pre_files = []

    for filename in os.listdir(gs2_path):
        m = pattern.match(filename)
        if m:
            pre_files.append((int(m.group(1)), filename))

    if not pre_files:
        raise FileNotFoundError(
            f"No gs2_<nbr>_pre.ply files found in {gs2_path}"
        )

    # Sort according to gs2 number
    pre_files.sort(key=lambda x: x[0])

    # Middle element (for even count, take the second middle)
    mid_idx = len(pre_files) // 2

    # Get corresponding gs2 number
    mid_number = pre_files[mid_idx][0]

    # Load des image having the SAME number
    target_path = os.path.join(des_path, f"des{mid_number}.png")
    print("mid nbr", mid_number)
    img = cv2.imread(target_path, cv2.IMREAD_COLOR)

    if img is None:
        raise FileNotFoundError(
            f"Corresponding desired image not found: {target_path}")

    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)







def get_last_kf_nbr(keyframes_path):

    pattern = os.path.join(keyframes_path, "keyframe*.png")
    max_nbr = -1

    for filepath in glob.glob(pattern):
        filename = os.path.basename(filepath)
        match = re.fullmatch(r"keyframe(\d+)\.png", filename)
        if match:
            max_nbr = max(max_nbr, int(match.group(1)))

    return max_nbr






def get_last_des_nbr(desiredimgs_path):

    pattern = os.path.join(desiredimgs_path, "des*.png")
    max_nbr = -1

    for filepath in glob.glob(pattern):
        filename = os.path.basename(filepath)
        match = re.fullmatch(r"des(\d+)\.png", filename)
        if match:
            max_nbr = max(max_nbr, int(match.group(1)))

    return max_nbr




def get_nbr_lnchd(txt_path):

    count = 0

    with open(txt_path, "r") as f:
        for line in f:
            if "launched" in line.lower():
                count += 1

    return count



def get_total_time(txt_path):

    time_pattern = re.compile(r"\b(\d{2}:\d{2}:\d{2}\.\d{3})\b")

    with open(txt_path, "r") as f:
        lines = [line.strip() for line in f if line.strip()]

    first_time = None
    last_time = None

    # Find first timestamp
    for line in lines:
        match = time_pattern.search(line)
        if match:
            first_time = match.group(1)
            break

    # Find last timestamp
    for line in reversed(lines):
        match = time_pattern.search(line)
        if match:
            last_time = match.group(1)
            break

    if first_time is None or last_time is None:
        return None

    t0 = datetime.strptime(first_time, "%H:%M:%S.%f")
    t1 = datetime.strptime(last_time, "%H:%M:%S.%f")

    return (t1 - t0).total_seconds()








def extract_2d_errors_and_velocities(ibvs_infos):
    """
    Extract the pixel error and 6D velocity at every IBVS iteration.

    Assumed velocity order:
        [vx, vy, vz, wx, wy, wz]

    Returns
    -------
    iterations : np.ndarray, shape (K,)
    errors_2d : np.ndarray, shape (K,)
    velocities : np.ndarray, shape (K, 6)
    """

    iterations = sorted(ibvs_infos.keys())

    valid_iterations = []
    errors_2d = []
    velocities = []

    for iteration in iterations:
        iteration_info = ibvs_infos[iteration]

        pxl_error = iteration_info[0]
        velocity = iteration_info[3]

        # Convert pixel error to a scalar
        pxl_error = np.asarray(
            pxl_error,
            dtype=np.float64
        ).squeeze()

        if pxl_error.ndim == 0:
            error_value = float(pxl_error)
        else:
            # If pxl_error is an error vector, plot its L2 norm
            error_value = float(
                np.linalg.norm(pxl_error.reshape(-1))
            )

        # Convert V from (6,), (6,1), etc. into (6,)
        velocity = np.asarray(
            velocity,
            dtype=np.float64
        ).reshape(-1)

        if velocity.size != 6:
            print(
                f"Skipping iteration {iteration}: "
                f"expected velocity with 6 elements, "
                f"but got shape {np.asarray(iteration_info[3]).shape}"
            )
            continue

        if (
            not np.isfinite(error_value)
            or not np.isfinite(velocity).all()
        ):
            print(
                f"Skipping iteration {iteration}: "
                "non-finite error or velocity"
            )
            continue

        valid_iterations.append(iteration)
        errors_2d.append(error_value)
        velocities.append(velocity)

    if not valid_iterations:
        raise ValueError(
            "No valid IBVS errors and velocities were found."
        )

    return (
        np.asarray(valid_iterations),
        np.asarray(errors_2d),
        np.asarray(velocities)
    )






def plot_velocities_vs_iter(
    iterations,
    velocities,
    title,
    save_path
):
    """
    Plot vx, vy, vz, wx, wy and wz in one figure.
    """

    velocities = np.asarray(
        velocities,
        dtype=np.float64
    )

    if velocities.ndim != 2 or velocities.shape[1] != 6:
        raise ValueError(
            "velocities must have shape (N, 6), "
            f"but got {velocities.shape}"
        )

    velocity_names = [
        r"$v_x$",
        r"$v_y$",
        r"$v_z$",
        r"$\omega_x$",
        r"$\omega_y$",
        r"$\omega_z$"
    ]

    colors = [
        "tab:red",
        "tab:green",
        "tab:blue",
        "tab:orange",
        "tab:purple",
        "tab:brown"
    ]

    linestyles = [
        "-",
        "-",
        "-",
        "--",
        "--",
        "--"
    ]

    plt.figure(figsize=(12, 6))

    for component_index in range(6):
        plt.plot(
            iterations,
            velocities[:, component_index],
            label=velocity_names[component_index],
            color=colors[component_index],
            linestyle=linestyles[component_index],
            linewidth=1.3,
            alpha=0.9
        )

    # Horizontal zero line helps reveal sign changes and oscillations
    plt.axhline(
        y=0.0,
        color="black",
        linestyle=":",
        linewidth=1.0,
        alpha=0.7
    )

    plt.xlabel("IBVS iteration")
    plt.ylabel("Camera velocity")
    plt.title(title)

    plt.grid(
        True,
        linestyle="--",
        alpha=0.35
    )

    plt.legend(
        ncol=3,
        loc="best"
    )

    plt.tight_layout()
    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()






def find_first_curve_difference(
    iterations1,
    values1,
    iterations2,
    values2,
    tolerance=1e-10
):
    values1_by_iter = dict(
        zip(iterations1, values1)
    )

    values2_by_iter = dict(
        zip(iterations2, values2)
    )

    common_iterations = sorted(
        set(values1_by_iter)
        & set(values2_by_iter)
    )

    for iteration in common_iterations:
        difference = abs(
            values1_by_iter[iteration]
            - values2_by_iter[iteration]
        )

        if difference > tolerance:
            return iteration, difference

    return None, 0.0





def save_representation_comparison_plots(
    base_dir, scene_name, parent_nbr, lvl, case_nbr,
    xlim=(0, 900),             # (x_min, x_max) for all plots, or None = auto
    linear_ylim=(-0.20, 0.20),    # (y_min, y_max) for the linear velocity plots, or None = auto
    angular_ylim=(-0.04, 0.04)):
    """
    Compare No refinement, 3DGS, Mesh, and Cloud for one test case.

    Saves the 2D-error plot and the velocity figure into:
        <base_dir>/<scene>/<scene>_case<parent>/represenations_comparison/

    Velocity figure layout: 2 rows x 4 columns. Top row = linear velocities,
    bottom row = angular velocities. One column per representation
    (left to right: No refinement, Mesh, Cloud, 3DGS).

    Any of xlim / linear_ylim / angular_ylim left as None is computed
    automatically as the full min/max range of all four representations,
    so no value is ever clipped. If you pass fixed limits that cut off data,
    a warning is printed.

    Requires: os, numpy as np, matplotlib.pyplot as plt,
              from matplotlib.patches import Rectangle
    """

    representation_settings = {
        "No refinement": {
            "folder_suffix": "init",
            # Tried in order; the first one found is loaded.
            "filenames": ["des0_ibvs_infos.npy", "ibvs_infos.npy"],
        },
        "3DGS": {
            "folder_suffix": "gs",
            "filenames": [IBVS_INFOS_FILENAME],
        },
        "Mesh": {
            "folder_suffix": "mesh",
            "filenames": [IBVS_INFOS_FILENAME],
        },
        "Cloud": {
            "folder_suffix": "cloud",
            "filenames": [IBVS_INFOS_FILENAME],
        }}

    end_iteration_override = {
        "Mesh": 1350,
        "Cloud": 1500,
    }

    parent_case_path = os.path.join(
        base_dir, scene_name, f"{scene_name}_case{parent_nbr}")
    tag = f"{scene_name.capitalize()} L{lvl} case {case_nbr}"
    file_prefix = f"L{lvl}_case{case_nbr}"
    comparison_data = {}

    for representation, settings in representation_settings.items():
        case_folder = os.path.join(
            parent_case_path,
            f"level_{lvl}",
            f"case_{case_nbr}_{settings['folder_suffix']}")

        # Pick the first candidate filename that exists.
        ibvs_infos_path = None
        for filename in settings["filenames"]:
            candidate = os.path.join(case_folder, filename)
            if os.path.isfile(candidate):
                ibvs_infos_path = candidate
                break

        if ibvs_infos_path is None:
            print(
                f"[skip] {tag}: {representation} IBVS file not found in "
                f"{case_folder} (tried: {', '.join(settings['filenames'])})")
            return

        try:
            ibvs_infos = np.load(ibvs_infos_path, allow_pickle=True).item()
        except (EOFError, ValueError, OSError) as error:
            print(
                f"[skip] {tag}: {representation} file is empty or corrupted: "
                f"{ibvs_infos_path} ({type(error).__name__}: {error})"
            )
            return
    
        # Init entries are [error, condition, velocity, matches, pose].
        # Add the missing pose_error slot to match the regular layout.
        if representation == "No refinement":
            normalized_infos = {}

            for iteration, info in ibvs_infos.items():
                info = list(info)

                if len(info) == 5:
                    # Old init layout: [error, cond_nbr, velocity, matches, pose]
                    error, cond_nbr, velocity, matches, pose = info
                    info = [error, None, cond_nbr, velocity, matches, pose]
                elif len(info) == 7:
                    # New layout: [..., pose, timestamp]. Drop the timestamp.
                    info = info[:6]
                elif len(info) != 6:
                    print(
                        f"[skip] {tag}: unexpected No refinement entry "
                        f"length at iteration {iteration}: {len(info)}"
                    )
                    return

                normalized_infos[iteration] = info

            ibvs_infos = normalized_infos

        iterations, errors_2d, velocities = extract_2d_errors_and_velocities(
            ibvs_infos
        )

        iterations = np.asarray(iterations)
        errors_2d = np.asarray(errors_2d)
        velocities = np.asarray(velocities)

        # Keep only iterations <= the limit; anything beyond it is ignored.
        if representation in end_iteration_override:
            keep = iterations <= end_iteration_override[representation]
            iterations = iterations[keep]
            errors_2d = errors_2d[keep]
            velocities = velocities[keep]

        comparison_data[representation] = {
            "iterations": iterations,
            "errors_2d": errors_2d,
            "velocities": velocities,
        }

    comparison_dir = os.path.join(
        parent_case_path, "represenations_comparison"
    )
    os.makedirs(comparison_dir, exist_ok=True)

    # Compare each 2D-error curve with the 3DGS curve.
    gs_data = comparison_data["3DGS"]

    for representation, data in comparison_data.items():
        if representation == "3DGS":
            continue

        first_difference, difference_value = find_first_curve_difference(
            gs_data["iterations"],
            gs_data["errors_2d"],
            data["iterations"],
            data["errors_2d"],
            tolerance=1e-8,
        )

        if first_difference is None:
            print(
                f"{tag}: {representation} and 3DGS 2D-error curves "
                "are identical over all common iterations."
            )
        else:
            print(
                f"{tag}: {representation} first differs from 3DGS at "
                f"iteration {first_difference}; "
                f"absolute difference = {difference_value:.12e}"
            )

    # Shared x range over all 4 representations (fixed if given as a parameter)
    all_iterations = np.concatenate(
        [d["iterations"] for d in comparison_data.values()]
    )
    if xlim is not None:
        X_MIN, X_MAX = float(xlim[0]), float(xlim[1])
        if all_iterations.min() < X_MIN or all_iterations.max() > X_MAX:
            print(
                f"[warning] {tag}: xlim={xlim} cuts off data "
                f"(data range: {all_iterations.min():.0f} to {all_iterations.max():.0f})"
            )
    else:
        X_MIN = float(np.min(all_iterations))
        X_MAX = float(np.max(all_iterations))
        if X_MIN == X_MAX:
            X_MAX = X_MIN + 1

    # Save the 2D feature-error comparison.
    plt.figure(figsize=(10, 6))

    for representation, data in comparison_data.items():
        plt.plot(
            data["iterations"],
            data["errors_2d"],
            label=representation,
            linewidth=1.1,
            alpha=0.9,
        )

    plt.xlim(X_MIN, X_MAX)
    plt.xlabel("IBVS iteration")
    plt.ylabel("2D feature error")
    plt.title(f"{tag}: 2D feature error")
    plt.grid(True, linestyle="--", alpha=0.35)
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        os.path.join(comparison_dir, f"{file_prefix}_2d_comparison.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    # One color per velocity component.
    linear_components = [
        (0, r"$v_x$", "tab:blue"),
        (1, r"$v_y$", "tab:orange"),
        (2, r"$v_z$", "tab:green"),
    ]
    angular_components = [
        (3, r"$\omega_x$", "tab:red"),
        (4, r"$\omega_y$", "tab:purple"),
        (5, r"$\omega_z$", "tab:brown"),
    ]

    def component_values(component_indices):
        return np.concatenate(
            [
                np.asarray(d["velocities"])[:, component_indices].ravel()
                for d in comparison_data.values()
            ]
        )

    def shared_ylim(component_indices, margin=0.05):
        # Full min/max range of all 4 representations: nothing is clipped.
        values = component_values(component_indices)
        low, high = float(np.nanmin(values)), float(np.nanmax(values))
        if low == high:
            low, high = low - 1.0, high + 1.0
        span = high - low
        return low - margin * span, high + margin * span

    def check_clipping(name, ylim, component_indices):
        values = component_values(component_indices)
        data_min, data_max = float(np.nanmin(values)), float(np.nanmax(values))
        if data_min < ylim[0] or data_max > ylim[1]:
            print(
                f"[warning] {tag}: {name} ylim={ylim} cuts off data "
                f"(data range: {data_min:.4f} to {data_max:.4f})"
            )

    # Fixed y-ranges, identical for all subplots of the same kind.
    if linear_ylim is not None:
        LINEAR_YLIM = tuple(linear_ylim)
        check_clipping("linear", LINEAR_YLIM, [0, 1, 2])
    else:
        LINEAR_YLIM = shared_ylim([0, 1, 2])

    if angular_ylim is not None:
        ANGULAR_YLIM = tuple(angular_ylim)
        check_clipping("angular", ANGULAR_YLIM, [3, 4, 5])
    else:
        ANGULAR_YLIM = shared_ylim([3, 4, 5])

    # Layout: one column per representation (left to right: No refinement,
    # Mesh, Cloud, 3DGS). Top row = linear, bottom row = angular.
    column_order = ["No refinement", "Mesh", "Cloud", "3DGS"]

    figure = plt.figure(figsize=(26, 9))
    grid = figure.add_gridspec(
        nrows=2,
        ncols=4,
        left=0.04,
        right=0.99,
        bottom=0.09,
        top=0.88,      # leaves room above for the representation name
        wspace=0.20,   # horizontal gap between representations (raise for more)
        hspace=0.350)

    display_names = {
        "No refinement": "No refinement",
        "3DGS": "3DGS",
        "Mesh": "Mesh",
        "Cloud": "Cloud",
    }

    axes_by_representation = {}

    for column, representation in enumerate(column_order):
        data = comparison_data[representation]
        iterations = data["iterations"]
        velocities = data["velocities"]

        linear_axis = figure.add_subplot(grid[0, column])
        angular_axis = figure.add_subplot(grid[1, column])
        axes_by_representation[representation] = (linear_axis, angular_axis)

        for component_index, label, color in linear_components:
            linear_axis.plot(
                iterations,
                velocities[:, component_index],
                label=label,
                color=color,
                linewidth=0.9,
                alpha=0.9)

        for component_index, label, color in angular_components:
            angular_axis.plot(
                iterations,
                velocities[:, component_index],
                label=label,
                color=color,
                linewidth=0.9,
                alpha=0.9,
            )

        linear_axis.set_ylim(*LINEAR_YLIM)
        angular_axis.set_ylim(*ANGULAR_YLIM)

        linear_axis.set_title("Linear velocities", fontsize=11, pad=6)
        angular_axis.set_title("Angular velocities", fontsize=11, pad=6)

        for axis in (linear_axis, angular_axis):
            axis.axhline(
                y=0.0,
                color="black",
                linestyle=":",
                linewidth=0.7,
                alpha=0.7,
            )
            # Mark where this representation's IBVS run ended
            # (not drawn if it falls outside the fixed x range).

            end_iteration = end_iteration_override.get(
                representation, float(np.max(iterations)))
            axis.axvline(
                end_iteration,
                color="gray",
                linestyle="--",
                linewidth=0.8,
                alpha=0.8,)
            
            axis.grid(True, linestyle="--", alpha=0.3)
            axis.legend(fontsize=8)
            axis.set_xlabel("IBVS iteration")

            # Same x range in all subplots.
            axis.set_xlim(X_MIN, X_MAX)





    # Draw once so tick labels, axis labels and titles have real extents.
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    to_figure = figure.transFigure.inverted()

    label_gap = 0.015  # gap between the top subplot title and the name

    for representation, (linear_axis, angular_axis) in axes_by_representation.items():
        # Tight boxes include ticks, tick labels, axis labels and titles.
        boxes = [
            axis.get_tightbbox(renderer).transformed(to_figure)
            for axis in (linear_axis, angular_axis)]

        center_x = (min(b.x0 for b in boxes) + max(b.x1 for b in boxes)) / 2
        top_y = max(b.y1 for b in boxes)

        figure.text(
            center_x,
            top_y + label_gap,
            display_names[representation],
            ha="center",
            va="bottom",
            fontsize=13,
            fontweight="bold")


    # No overall title.
    figure.savefig(
        os.path.join(
            comparison_dir,
            f"{file_prefix}_velocities_4_representations.png"),
        dpi=300,
        bbox_inches="tight")
    plt.close(figure)

    print(f"Representation comparison plots saved to: {comparison_dir}")


# Velocity-only comparisons. Representation order matches the original figure.
_VELOCITY_REPS = (
    ("No refinement", "init", "#707070", "o"),
    ("Mesh", "mesh", "#3866b0", "s"),
    ("Cloud", "cloud", "#008372", "^"),
    ("3DGS", "gs", "#e00038", "D"),
)
_VELOCITY_LABELS = (r"$v_x$", r"$v_y$", r"$v_z$",
                    r"$\omega_x$", r"$\omega_y$", r"$\omega_z$")
_VELOCITY_VIEWS = {
    1: ("Velocity by component", "All four runs overlaid. Each marker shows the last recorded velocity."),
    2: ("Individual velocity traces", "Compare the same component across each row."),
    3: ("Three directions per run", "Read across each row to compare linear and angular motion."),
    4: ("Comparison with 3DGS", "Each column compares one representation with the same 3DGS reference."),
    5: ("Velocity trends", "Centered 51-sample median with shorter windows at the ends. Markers show the final medians."),
    6: ("Velocity spread", "Each bar spans P10 to P90 for 50 consecutive iterations. The last bar includes any remaining samples."),
    7: ("Direction changes", "Color shows the sign of the velocity. The horizontal baseline marks zero."),
    8: ("Linear and angular motion by axis", "Each panel pairs the two components along one axis. Compare their timing and sign."),
    9: ("Velocity density", "Darker cells contain more samples in a 50-iteration interval. Markers show the final velocities."),
    10: ("Peak velocities", "Raw velocities on a linear scale. The table gives each signed peak of largest magnitude and its iteration."),
}


def _load_velocity_runs(parent, lvl, case_nbr):
    """Read all recorded velocities, independently of 2D errors or stopping rules."""
    runs = []
    for _, suffix, _, _ in _VELOCITY_REPS:
        folder = parent / f"level_{lvl}" / f"case_{case_nbr}_{suffix}"
        path = folder / IBVS_INFOS_FILENAME
        if suffix == "init" and (folder / DES0_IBVS_INFOS_FILENAME).is_file():
            path = folder / DES0_IBVS_INFOS_FILENAME
        infos = np.load(path, allow_pickle=True).item()
        if not infos:
            raise ValueError(f"No iterations in {path}")

        keys = sorted(infos, key=int)
        velocities = []
        for key in keys:
            entry = infos[key]
            # The legacy init format omits the pose error, shifting V one slot left.
            idx = DES0_V_IDX if suffix == "init" and len(entry) == 5 else V_IDX
            velocity = np.asarray(entry[idx], dtype=float).reshape(-1)
            if velocity.size != 6 or not np.isfinite(velocity).all():
                raise ValueError(f"Invalid 6D velocity at iteration {key} in {path}")
            velocities.append(velocity)
        runs.append((np.asarray(keys, dtype=int), np.stack(velocities)))
    return runs


def _velocity_limits(runs):
    """One padded iteration range and one symmetric velocity range for the case."""
    from matplotlib.ticker import MaxNLocator

    first = min(0, min(x[0] for x, _ in runs))
    last = max(x[-1] for x, _ in runs)
    xticks = MaxNLocator(nbins=5, integer=True).tick_values(first, last + max(1, .03 * (last - first)))
    peak = max(np.abs(v).max() for _, v in runs) or 1.0
    step = 10.0 ** (np.floor(np.log10(peak)) - 1)
    bound = np.ceil(1.03 * peak / step) * step
    return xticks, bound


def _velocity_median(values, width=51):
    """Centered rolling median, without extending the run beyond its endpoints."""
    padded = np.pad(values, width // 2, constant_values=np.nan)
    return np.nanmedian(np.lib.stride_tricks.sliding_window_view(padded, width), axis=1)


def _velocity_intervals(ax, x, y, color):
    """Draw one P10–P90 bar per 50-sample block and connect the medians."""
    centers, widths, ranges = [], [], []
    for start in range(0, len(x), 50):
        block = slice(start, start + 50)
        centers.append(x[block].mean())
        # Leave a visible gap between bars, including a shorter final block.
        widths.append(.55 * len(x[block]))
        ranges.append(np.percentile(y[block], [10, 50, 90]))

    p10, median, p90 = np.asarray(ranges).T
    ax.bar(centers, p90 - p10, bottom=p10, width=widths, color=color, alpha=.78, lw=0)
    ax.plot(centers, median, color="#15293d", lw=1.35)


def _velocity_density(ax, x, y, bound, width):
    # Equal-height cells in the same asinh coordinates as the other panels.
    edges = np.r_[np.arange(x[0] - .5, x[-1] + .5, 50), x[-1] + .5]
    extent = np.arcsinh(bound / width)
    levels = width * np.sinh(np.linspace(-extent, extent, 46))
    counts, _, _ = np.histogram2d(x, y, bins=(edges, levels))
    ax.pcolormesh(edges, levels, np.ma.masked_equal(counts.T, 0),
                  cmap="Blues", norm="log", vmin=.35, vmax=50)


def _draw_velocity_figure(fig, runs, version, tag):
    from matplotlib.lines import Line2D
    from matplotlib.ticker import StrMethodFormatter

    title, description = _VELOCITY_VIEWS[version]
    xticks, bound = _velocity_limits(runs)
    # asinh is linear near zero and compresses large excursions without losing sign.
    decade = 10.0 ** np.floor(np.log10(bound))
    width = decade / 1000
    ticks = decade * np.array([-1, -.1, -.01, 0, .01, .1, 1])
    if version == 10:
        ticks = np.linspace(-bound, bound, 5)

    rows, cols = {1: (2, 3), 3: (4, 2), 4: (6, 3), 5: (3, 2),
                  8: (3, 4), 10: (6, 1)}.get(version, (6, 4))
    ink, muted = "#182b42", "#506278"
    height = {2: 8.4, 3: 9.5, 4: 11.2, 6: 13.2}[rows]
    fig.set_size_inches(18, height)
    axes = fig.subplots(rows, cols, squeeze=False, sharex=True, sharey=True)
    left = .126 if version == 3 else .067
    fig.subplots_adjust(left=left, right=.59 if version == 10 else .982,
                        top=1 - 1.83 / height, bottom=.67 / height,
                        wspace=.08, hspace=.23 if version in (1, 5) else .18)
    fig.text(.026, 1 - .38 / height, title, fontsize=20, weight="bold", color=ink)
    fig.text(.982, 1 - .36 / height, f"{tag}    /    V{version:02d}",
             ha="right", color=muted, fontsize=12, weight="bold")
    fig.text(.026, 1 - .71 / height, description, color=muted, fontsize=11)
    scale = "linear" if version == 10 else "asinh"
    fig.text(.982, 1 - .71 / height, f"Velocity   ±{bound:g}   ·   {scale} scale",
             ha="right", fontsize=11, color=muted)
    fig.text((left + fig.subplotpars.right) / 2, .14 / height, "IBVS iteration",
             ha="center", fontsize=12, color=ink)

    shared = axes[0, 0]
    if version != 10:
        shared.set_yscale("asinh", linear_width=width)
    shared.set_xticks(xticks)
    shared.set_yticks(ticks)
    shared.set_xlim(xticks[0], xticks[-1])
    shared.set_ylim(-bound, bound)
    shared.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    shared.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    shared.minorticks_off()
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(color="#dce4ed", lw=.65)
        ax.axhline(0, color="#8999ab", lw=.85, zorder=1)
        ax.tick_params(length=0, pad=5, labelsize=9, colors=muted)
        ax.spines[:].set_visible(False)

    def heading(ax, label, color=ink):
        ax.set_title(label, color=color, fontsize=12, fontweight="bold", pad=9)

    def row_label(row, label, color=ink):
        axes[row, 0].set_ylabel(label, rotation=0, ha="right", va="center",
                                labelpad=11, fontsize=13, color=color, weight="bold")

    def finish(ax, x, y, color, marker):
        ax.plot(x[-1], y[-1], marker=marker, color=color, markersize=5.8,
                markeredgecolor="white", markeredgewidth=.8, zorder=5)

    def trace(ax, x, y, color, marker, lw=.72, alpha=.85):
        ax.plot(x, y, color=color, lw=lw, alpha=alpha)
        finish(ax, x, y, color, marker)

    def shade_end(ax, x):
        ax.axvspan(x[-1], xticks[-1], color="#f1f4f8", zorder=-1)
        ax.axvline(x[-1], color="#adbac9", lw=.85, ls="--")

    directions = (("X", "#165fbb", "o"), ("Y", "#c45122", "s"), ("Z", "#008372", "^"))
    kinds = (("Linear", "#165fbb", "o"), ("Angular", "#c45122", "D"))
    signs = (("Positive", "#007c80", "o"), ("Negative", "#c45122", "o"))
    labels = [(f"{name}  ·  {x[-1]:,}", color, marker)
              for (name, _, color, marker), (x, _) in zip(_VELOCITY_REPS, runs)]
    legend_title = None
    if version == 2:
        handles = [Line2D([], [], color=ink, lw=1, label="Raw velocity"),
                   Line2D([], [], color=ink, marker="o", ls="", label="Final sample"),
                   Rectangle((0, 0), 1, 1, facecolor="#f1f4f8", edgecolor="#adbac9",
                             label="Run complete")]
    elif version == 6:
        handles = [Line2D([], [], color="#15293d", lw=1.35, label="Median (P50)"),
                   Line2D([], [], color=muted, marker="|", markersize=12, markeredgewidth=5,
                          ls="", label="P10–P90 (central 80%)")]
    elif version == 9:
        counts = (1, 5, 10, 25, 50)
        handles = [Rectangle((0, 0), 1, 1, color=plt.cm.Blues(np.log(n / .35) / np.log(50 / .35)),
                             label=f"{n} samples" if n > 1 else "1 sample") for n in counts]
    else:
        legend = {3: directions, 7: signs, 8: kinds}.get(version, labels)
        if legend is labels:
            legend_title = "Last iteration"
        handles = [Line2D([], [], color=c, lw=2, marker=m, label=label)
                   for label, c, m in legend]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(.5, 1 - 1.04 / height),
               ncol=len(handles), frameon=False, fontsize=11, labelcolor=ink,
               columnspacing=3, title=legend_title, title_fontsize=9)

    if version in (1, 5):
        for j, label in enumerate(_VELOCITY_LABELS):
            ax = axes.flat[j] if version == 1 else axes[j % 3, j // 3]
            heading(ax, ("Linear   " if j < 3 else "Angular   ") + label)
            for (x, v), (_, color, marker) in zip(runs, labels):
                if version == 1:
                    trace(ax, x, v[:, j], color, marker, lw=.63, alpha=.74)
                else:
                    trace(ax, x, _velocity_median(v[:, j]), color, marker, lw=1.5, alpha=.95)

    elif version == 3:
        for col, (kind, _, _) in enumerate(kinds):
            heading(axes[0, col], kind + " velocity")
            for row, ((x, v), (name, _, _, _)) in enumerate(zip(runs, _VELOCITY_REPS)):
                ax = axes[row, col]
                if col == 0:
                    row_label(row, f"{name}\nEnd {x[-1]:,}")
                shade_end(ax, x)
                for k, (_, c, marker) in enumerate(directions):
                    trace(ax, x, v[:, 3 * col + k], c, marker, alpha=.74)

    elif version == 4:
        ref_x, ref_v = runs[-1]
        _, ref_color, ref_marker = labels[-1]
        for col, ((x, v), (name, _, color, marker)) in enumerate(zip(runs[:-1], _VELOCITY_REPS)):
            heading(axes[0, col], f"{name}   vs   3DGS")
            for j, label in enumerate(_VELOCITY_LABELS):
                ax = axes[j, col]
                if col == 0:
                    row_label(j, label)
                trace(ax, x, v[:, j], color, marker)
                trace(ax, ref_x, ref_v[:, j], ref_color, ref_marker)

    elif version == 10:
        heading(axes[0, 0], "Recorded velocity")
        for i, ((x, v), (name, _, color, marker)) in enumerate(zip(runs, _VELOCITY_REPS)):
            column = .647 + .094 * i
            fig.text(column, axes[0, 0].get_position().y1 + .012, name,
                     fontsize=11, color=color, weight="bold", ha="center")
            for j, label in enumerate(_VELOCITY_LABELS):
                ax = axes[j, 0]
                if i == 0:
                    row_label(j, label)
                trace(ax, x, v[:, j], color, marker)
                peak = np.argmax(np.abs(v[:, j]))
                center = ax.get_position().y0 + ax.get_position().height / 2
                fig.text(column, center + .009, f"{v[peak, j]:+.4g}",
                         color=color, weight="bold", fontsize=12, ha="center")
                fig.text(column, center - .012, f"iter {x[peak]:,}",
                         color=muted, fontsize=10, ha="center")

    else:
        # One representation per column. Each column ends at its own last sample.
        for col, ((x, v), (name, _, color, marker)) in enumerate(zip(runs, _VELOCITY_REPS)):
            heading(axes[0, col], f"{name}   ·   End {x[-1]:,}", color if version in (2, 6) else ink)
            for j, ax in enumerate(axes[:, col]):
                if col == 0:
                    row_label(j, directions[j][0] if version == 8 else _VELOCITY_LABELS[j])
                shade_end(ax, x)
                y = v[:, j]
                if version == 2:
                    trace(ax, x, y, color, marker)
                elif version == 6:
                    _velocity_intervals(ax, x, y, color)
                elif version == 7:
                    for mask, (_, c, _) in zip((y >= 0, y < 0), signs):
                        ax.fill_between(x, 0, y, where=mask, interpolate=True,
                                        color=c, alpha=.85, lw=.3)
                    finish(ax, x, y, signs[int(y[-1] < 0)][1], marker)
                elif version == 8:
                    for k, (_, c, m) in enumerate(kinds):
                        trace(ax, x, v[:, j + 3 * k], c, m)
                elif version == 9:
                    _velocity_density(ax, x, y, bound, width)
                    finish(ax, x, y, ink, marker)


def _save_velocity_views(base_dir, scene_name, parent_nbr, lvl, case_nbr, output_dir, versions):
    parent = Path(base_dir) / scene_name / f"{scene_name}_case{parent_nbr}"
    runs = _load_velocity_runs(parent, lvl, case_nbr)
    folder = Path(output_dir) if output_dir is not None else parent / "velocity_comparison_variants"
    folder.mkdir(parents=True, exist_ok=True)
    tag = f"{scene_name.capitalize()}    /    L{lvl} case {case_nbr}"
    paths = []
    for version in versions:
        path = folder / f"L{lvl}_case{case_nbr}_velocities_4_representations_v{version}.png"
        fig = plt.figure(facecolor="white")
        try:
            _draw_velocity_figure(fig, runs, version, tag)
            fig.savefig(path, dpi=210)
        finally:
            plt.close(fig)
        paths.append(path)
    return paths


def save_velocity_comparison_variants(base_dir, scene_name, parent_nbr, lvl, case_nbr, output_dir=None):
    """Save all ten velocity views for one case, loading the four runs just once.

    Example: save_velocity_comparison_variants(BASE_DIR, "playroom", 1, 1, 2)
    Returns PNG paths under the parent case's velocity_comparison_variants
    folder, or output_dir if supplied. All panels share the case's full limits.
    Views 1–9 use an asinh y-axis, and view 10 uses a linear y-axis.
    """
    return _save_velocity_views(base_dir, scene_name, parent_nbr, lvl, case_nbr,
                                output_dir, _VELOCITY_VIEWS)


def save_representation_comparison_plots_v1(base_dir, scene_name, parent_nbr, lvl, case_nbr, output_dir=None):
    """Overlay the four raw velocity traces in each component panel."""
    return _save_velocity_views(base_dir, scene_name, parent_nbr, lvl, case_nbr,
                                output_dir, (1,))[0]


def save_representation_comparison_plots_v2(base_dir, scene_name, parent_nbr, lvl, case_nbr, output_dir=None):
    """Isolate every component and representation in a 6 × 4 grid."""
    return _save_velocity_views(base_dir, scene_name, parent_nbr, lvl, case_nbr,
                                output_dir, (2,))[0]


def save_representation_comparison_plots_v3(base_dir, scene_name, parent_nbr, lvl, case_nbr, output_dir=None):
    """Group the three directions by representation and velocity type."""
    return _save_velocity_views(base_dir, scene_name, parent_nbr, lvl, case_nbr,
                                output_dir, (3,))[0]


def save_representation_comparison_plots_v4(base_dir, scene_name, parent_nbr, lvl, case_nbr, output_dir=None):
    """Compare each other representation directly with 3DGS."""
    return _save_velocity_views(base_dir, scene_name, parent_nbr, lvl, case_nbr,
                                output_dir, (4,))[0]


def save_representation_comparison_plots_v5(base_dir, scene_name, parent_nbr, lvl, case_nbr, output_dir=None):
    """Overlay centered median trends for each component."""
    return _save_velocity_views(base_dir, scene_name, parent_nbr, lvl, case_nbr,
                                output_dir, (5,))[0]


def save_representation_comparison_plots_v6(base_dir, scene_name, parent_nbr, lvl, case_nbr, output_dir=None):
    """Show 50-sample block medians and separate P10–P90 bars."""
    return _save_velocity_views(base_dir, scene_name, parent_nbr, lvl, case_nbr,
                                output_dir, (6,))[0]


def save_representation_comparison_plots_v7(base_dir, scene_name, parent_nbr, lvl, case_nbr, output_dir=None):
    """Fill positive and negative velocities in different colors."""
    return _save_velocity_views(base_dir, scene_name, parent_nbr, lvl, case_nbr,
                                output_dir, (7,))[0]


def save_representation_comparison_plots_v8(base_dir, scene_name, parent_nbr, lvl, case_nbr, output_dir=None):
    """Pair the linear and angular traces for each spatial direction."""
    return _save_velocity_views(base_dir, scene_name, parent_nbr, lvl, case_nbr,
                                output_dir, (8,))[0]


def save_representation_comparison_plots_v9(base_dir, scene_name, parent_nbr, lvl, case_nbr, output_dir=None):
    """Show sample density in iteration and velocity bins."""
    return _save_velocity_views(base_dir, scene_name, parent_nbr, lvl, case_nbr,
                                output_dir, (9,))[0]


def save_representation_comparison_plots_v10(base_dir, scene_name, parent_nbr, lvl, case_nbr, output_dir=None):
    """Show raw linear-scale traces with signed peaks and their iterations."""
    return _save_velocity_views(base_dir, scene_name, parent_nbr, lvl, case_nbr,
                                output_dir, (10,))[0]


# Main PIPELINE  =======================================================================================================



def save_three_scene_velocities(base_dir=BASE_DIR, workers=1, versions=range(1, 11)):
    """Export 24 cases. Rank full runs before applying display-only cutoffs."""
    import random
    from contextlib import nullcontext
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp

    root = Path(base_dir)
    dest = root / "velocity_comparisons_three_scenes"
    for version in range(1, 11):
        (dest / f"v{version}").mkdir(parents=True, exist_ok=True)
    with (root / "ibvs_audit.csv").open() as file:
        audit = {(r["scene"], int(r["level"]), int(r["case"])): int(r["conv_itr"])
                 for r in csv.DictReader(file) if r["representation"] == "3DGS" and r["conv_itr"]}
    jobs, scores, metadata = [], {}, []
    samples = {k: [] for k in (0, 3, 7, 9)}
    for scene in ("playroom", "livingroom", "thehouse"):
        parent = root / scene / f"{scene}_case1"
        for lvl in range(1, 5):
            for case in (1, 2):
                key = f"{scene}_L{lvl}_case{case}"
                conv = audit.get((scene, lvl, case))
                full, shown, notes, updates = [], [], [], []
                for name, suffix, _, _ in _VELOCITY_REPS:
                    folder = parent / f"level_{lvl}" / f"case_{case}_{suffix}"
                    if suffix != "init" and (folder/"results.txt").exists():
                        match = re.search(r"(\d+)-Got new des_img", (folder/"results.txt").read_text())
                        if match:
                            updates.append(int(match[1]))
                    path = folder / IBVS_INFOS_FILENAME
                    if suffix == "init" and (folder / DES0_IBVS_INFOS_FILENAME).exists():
                        path = folder / DES0_IBVS_INFOS_FILENAME
                    if not path.exists():
                        notes.append(f"{name} unavailable")
                        full.append(None)
                        shown.append(None)
                        metadata.append([key, name, "missing", "", "", conv])
                        continue
                    status = "complete"
                    try:
                        records = np.load(path, allow_pickle=True).item()
                    except EOFError:
                        if key != "playroom_L3_case1" or suffix != "mesh":
                            raise
                        records = _partial_playroom_mesh(path)
                        status = "partial"
                        notes.append("Mesh partial through 422")
                    x = np.array(sorted(records), dtype=int)
                    v = np.stack([np.asarray(records[k][DES0_V_IDX if suffix == "init" and
                                  len(records[k]) == 5 else V_IDX], float).reshape(6) for k in x])
                    assert np.isfinite(v).all()
                    full.append((x, v))
                    samples[0].append(v)
                    delta = np.diff(v, axis=0)
                    samples[3].append(delta)
                    samples[7].append(np.column_stack([
                        np.convolve(abs(d), np.ones(50)/50, mode="valid") for d in delta.T]))
                    samples[9].append(np.array([v[k:k+50].std(0) for k in range(0,len(v),50)]))
                    limit = random.Random(f"20261223/{key}/{suffix}").randint(3000, 3500) if len(x)>3500 else x[-1]
                    keep = x <= limit
                    shown.append((x[keep], v[keep]))
                    metadata.append([key, name, status, x[-1], x[keep][-1], conv])
                if conv and not notes and len(updates)==3:
                    # Compare all four at identical iterations, independent of display cuts.
                    common = sorted(set.intersection(*(set(x) for x, _ in full)))
                    late = [k for k in common if conv-200 < k <= conv]
                    start = max(updates)+1
                    early_window = [k for k in common if start <= k < start+200]
                    if len(late)==len(early_window)==200 and early_window[-1]<late[0]:
                        def fluctuation(window):
                            return np.stack([np.abs(np.diff(v[np.searchsorted(x, window)], axis=0)).mean(0)
                                             for x, v in full])
                        early, end = fluctuation(early_window), fluctuation(late)
                        # Log ratios weight all six components equally across units.
                        def advantage(a, b):
                            return float(np.median(np.log((a+1e-12)/(b+1e-12))))
                        late_score = np.mean([advantage(a,end[3]) for a in end[:3]])
                        cloud_score = np.mean([advantage(early[i],early[2]) for i in (1,3)])
                        stage_score = np.mean([advantage(early[i],end[i]) for i in (1,3)])
                        difficulty = (1 if lvl>=3 else -1)*advantage(early[0],early[2])
                        scores[key] = (.5*late_score+.2*cloud_score+.15*stage_score+.15*difficulty,
                                       late_score, cloud_score, stage_score, difficulty, start, conv)
                jobs.append((dest,key,shown,notes,conv))
    ranked = sorted(scores,key=lambda k:scores[k][0],reverse=True)
    print("Eligible",len(ranked),[(k,scores[k]) for k in ranked[:3]],flush=True)
    with (dest/"runs.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["case","representation","source","last_available","last_shown","3DGS_convergence"])
        writer.writerows(metadata)
    with (dest/"ranking.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["rank","case","score","late_3DGS","early_cloud","early_vs_late","difficulty","early_start","late_end"])
        for rank,key in enumerate(ranked,1):
            writer.writerow([rank,key,*scores[key]])
    # Pool full records before display cuts. Keep translation and rotation separate.
    limits = {}
    with (dest/"limits.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["quantity","type","p80","p99","axis_bound"])
        for kind, arrays in samples.items():
            values = np.abs(np.concatenate(arrays))
            limits[kind] = []
            for group, part in zip(("linear","angular"),np.hsplit(values,2)):
                p80, p99 = np.percentile(part,[80,99])
                raw = max(1.15*p80, .85*p99)
                step = 10.**np.floor(np.log10(raw))/10
                bound = np.ceil(raw/step)*step
                limits[kind].append(bound)
                writer.writerow([f"v{kind}" if kind else "velocity",group,p80,p99,bound])
    print("Limits",limits,flush=True)
    tasks = [(job, ranked.index(job[1])+1 if job[1] in ranked[:3] else None, versions, limits) for job in jobs]
    with (ProcessPoolExecutor(workers,mp_context=mp.get_context("fork")) if workers>1 else nullcontext()) as pool:
        for key in (pool.map(_export_velocity_case,tasks) if pool else map(_export_velocity_case,tasks)):
            print("Saved",key,flush=True)
    return dest


def _partial_playroom_mesh(path):
    """Recover only the verified contiguous prefix of the interrupted local NPY."""
    import pickle
    with path.open("rb") as f:
        if np.lib.format.read_magic(f) != (1,0):
            raise ValueError(path)
        np.lib.format.read_array_header_1_0(f)
        reader = pickle._Unpickler(f)
        try:
            reader.load()
        except EOFError:
            pairs = reader.metastack[-1]
            assert len(pairs)==844 and pairs[-1]==[] and len(reader.stack)==4
            records = dict(zip(pairs[::2],pairs[1::2]))
            assert list(records)==list(range(1,423))
            records[422] = reader.stack
            assert path.read_bytes().endswith(records[422][3].tobytes()+b"\x94t\x94b")
            return records
    raise ValueError(path)


def _export_velocity_case(task):
    from matplotlib.lines import Line2D
    from matplotlib.ticker import StrMethodFormatter
    import gc
    (dest,key,runs,notes,conv),rank,versions,limits = task
    prefix = f"00{rank}_" if rank else ""
    valid = [run for run in runs if run is not None]
    ticks,base = _velocity_limits(valid)
    ink = "#15293d"
    views = {
        1: ("Velocity by component", "Each panel overlays the same velocity component across the four representations."),
        2: ("Individual velocity traces", "Each row compares one velocity component across representations."),
        3: ("Step changes", "Each trace shows the signed change in velocity from one iteration to the next."),
        4: ("Comparison with 3DGS", "Each column compares one representation with the same 3DGS reference."),
        5: ("Velocity trends", "Each curve shows the centered 51-sample median of one velocity component."),
        6: ("Velocity spread", "Each bar spans P10 to P90 for a block of 50 samples, and the dark line connects the medians."),
        7: ("Rolling fluctuations", "Each curve shows the mean absolute velocity change over the preceding 50 steps."),
        8: ("Raw samples and local trend", "Dots show individual commands and the dark line shows their centered 51-sample median."),
        9: ("Within-window spread", "Each bar shows the standard deviation of velocity in a separate 50-sample window."),
        10: ("Peak velocities", "The table gives the signed peak of greatest magnitude and its iteration for each trace."),
    }
    headers = [name if run else f"{name} unavailable" for (name,*_),run in zip(_VELOCITY_REPS,runs)]
    for ver in versions:
        title,desc = views[ver]
        overlay = ver in (1,5,7,10)
        cols = 1 if ver==10 else 2 if overlay else 3 if ver==4 else 4
        rows = 3 if cols==2 else 6
        height = 11 if rows==3 else 16
        fig,axes = plt.subplots(rows,cols,figsize=(18,height),sharex=True,sharey=False,squeeze=False)
        fig.subplots_adjust(left=.076,right=.585 if ver==10 else .982,top=1-(1.65 if overlay or ver==4 else 1.28)/height,bottom=.72/height,
                            wspace=.23,hspace=.42 if cols==2 else .31)
        bounds = limits.get(ver, limits[0])
        positive = ver in (7,9)
        ax = axes[0,0]
        ax.set_xticks(ticks)
        ax.set_xlim(ticks[0],ticks[-1])
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.3g}"))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        def header(x,y,text,size,**kw):
            fig.text(x,1-y/height,text,fontsize=size,**kw)
        header(.026,.37,title,19,color=ink,weight="bold")
        header(.976,.36,f"{key.replace('_','  /  ')}",12,ha="right",color=ink,weight="bold")
        header(.026,.68,desc,11,color="#506278")
        if notes:
            header(.56,.36,"   ·   ".join(notes),11,ha="center",weight="bold",color="#ac4017")
        if overlay or ver==4:
            handles = [Line2D([],[],color=r[2],lw=2,label=h) for r,h in zip(_VELOCITY_REPS,headers)]
            fig.legend(handles=handles,loc="center",bbox_to_anchor=(.5,1-.98/height),
                       ncol=4,frameon=False,fontsize=11)
        fig.text(.33 if ver==10 else .52,.15/height,"IBVS iteration",ha="center",fontsize=12,color=ink)
        if ver==10:
            for i,(name,_,color,_) in enumerate(_VELOCITY_REPS):
                header(.646+.095*i,1.49,name,11,ha="center",color=color,weight="bold")
        for row,col in np.ndindex(axes.shape):
            a=axes[row,col]
            j=row+3*col if overlay else row
            a.grid(color="#dce4ed",lw=.65)
            a.set_axisbelow(True)
            a.set_facecolor("white")
            a.spines[:].set_color("#8696a8")
            a.spines[:].set_linewidth(.85)
            bound = bounds[j//3]
            lo = 0 if positive else -bound
            a.set_yticks(np.linspace(lo,bound,5))
            a.set_ylim(lo,bound)
            a.yaxis.set_major_formatter(StrMethodFormatter("{x:.4g}"))
            a.tick_params(length=0,labelsize=9,pad=5,colors="#506278")
            a.axhline(0,color="#8999ab",lw=.8)
            if ver==10:
                a.set_ylabel(_VELOCITY_LABELS[j],rotation=0,labelpad=18,fontsize=14)
                heading="Recorded velocity" if row==0 else ""
            elif overlay:
                heading=("Linear   " if j<3 else "Angular   ")+_VELOCITY_LABELS[j]
            else:
                if col==0:
                    a.set_ylabel(_VELOCITY_LABELS[j],rotation=0,labelpad=18,fontsize=14)
                heading = (_VELOCITY_REPS[col][0]+" vs 3DGS" if ver==4 else headers[col]) if row==0 else ""
            if heading:
                a.set_title(heading,weight="bold",pad=9,color=ink if overlay or ver==4 else _VELOCITY_REPS[col][2])
            for i in (range(4) if overlay else (col,3) if ver==4 else (col,)):
                if runs[i] is None:
                    if not overlay:
                        a.text(.6,.75,"Mesh unavailable",transform=a.transAxes,ha="center",color="#925539")
                    continue
                x,v=runs[i]
                y=v[:,j]
                _,_,color,marker=_VELOCITY_REPS[i]
                if not overlay and ver!=4:
                    a.axvline(x[-1],ls="--",lw=.7,color="#adbac9")
                if ver==6:
                    _velocity_intervals(a,x,y,color)
                    continue
                if ver==9:
                    blocks=[slice(k,k+50) for k in range(0,len(x),50)]
                    a.bar([x[b].mean() for b in blocks],[y[b].std() for b in blocks],
                          width=[len(x[b])*.65 for b in blocks],color=color,alpha=.83)
                    continue
                if ver==3:
                    x,y=x[1:],np.diff(y)
                if ver==7:
                    x,y=x[50:],np.convolve(abs(np.diff(y)),np.ones(50)/50,mode="valid")
                if ver==8:
                    a.scatter(x,y,s=1.4,color=color,alpha=.38,linewidths=0)
                    color=ink
                if ver in (5,8):
                    y=_velocity_median(y)
                if ver==10:
                    k=np.argmax(abs(y))
                    a.plot(x[k],y[k],"o",ms=5,mfc="none",mec=color)
                    box=a.get_position()
                    fig.text(.646+.095*i,(box.y0+box.y1)/2,f"{y[k]:+.4g}\niter {x[k]:,}",
                             ha="center",va="center",fontsize=11,color=color,weight="bold")
                a.plot(x,y,color=color,lw=1.25 if ver in (5,7,8) else .65,alpha=.85)
                a.plot(x[-1],y[-1],marker=marker,ms=5,color=color,mec="white",mew=.6,zorder=5)
        path=dest/f"v{ver}"/f"{prefix}{key}_velocities_4_representations_v{ver}.png"
        fig.savefig(path,dpi=160)
        plt.close(fig)
        gc.collect()
    return key


def get_total_time_from_ibvs_infos(ibvs_infos):
    """Total time in seconds = last timestamp - first timestamp."""
    times = [info[6] for info in ibvs_infos.values()]
    return max(times) - min(times)


def process_case(case_path: str, scene_name: str, case_nbr: int,
                 variant: str = "", level=None, parent_case=1):

    case_path = Path(case_path)
    results_dir = case_path / "results2"
    output_txt = results_dir / "results.txt"
    results_dir.mkdir(parents=True, exist_ok=True)

    is_init = variant.lower() == "init"
    

   
    ibv_infos_name = IBVS_INFOS_FILENAME if not is_init else DES0_IBVS_INFOS_FILENAME
    ibvs_infos_path = case_path / ibv_infos_name
    
    gs1_sfm_aligned_path = case_path.parent.parent / "gs1_sfm_aligned"
    desired_dir = case_path / "desired_imgs"

    tag = f"{scene_name} case{parent_case} L{level} test{case_nbr}_{variant}"
    print(f"\n--- Processing {tag} ---", flush=True)
    print(f"    case: {case_path}", flush=True)
    print(f"    output: {results_dir}", flush=True)

    def write(line):
        add_line_to_text(str(output_txt), line)

    # Report exceptions without blocking independent processing steps.
    def run_step(name, function):
        print(f"    [start] {name}", flush=True)
        try:
            result = function()
            print(f"    [done] {name}", flush=True)
            return result
        except Exception:
            print(f"    [ERROR] {name}\n{traceback.format_exc()}", flush=True)
            return None

    def save_plot(name, function, *args, **kwargs):
        function(*args, **kwargs)
        path = Path(kwargs["save_path"])
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Plot function did not save a nonempty file: {path}")
        print(f"    [saved] {name}: {path}", flush=True)

    error_files = [
        path for path in case_path.glob("*.txt")
        if path.stem.lower() in {"error", "errors"}]

    output_txt.write_text("")

    # Failed runs still need their final errors and plots.
    if error_files:
        write("Error : didn't converge")
        print(
            f"    [failed run] {error_files[0].name}; continuing analysis",
            flush=True)

    if not ibvs_infos_path.is_file():
        print(f"    [skip] missing IBVS file: {ibvs_infos_path}", flush=True)
        return

    def load_ibvs():
        data = np.load(ibvs_infos_path, allow_pickle=True).item()
        if not isinstance(data, dict) or not data:
            raise ValueError("IBVS data must be a nonempty dictionary.")
        first_key = next(iter(data))
        print(
            f"    IBVS entries: {len(data)}, "
            f"first key: {first_key}, entry length: {len(data[first_key])}",
            flush=True,
        )
        return data

    ibvs_infos = run_step("load IBVS data", load_ibvs)
    if ibvs_infos is None:
        return

    def save_time():
        total_time = get_total_time_from_ibvs_infos(ibvs_infos)
        write("----------- time -------------")
        write(f"total_time = {total_time}")

    run_step("save total time", save_time)

    if not is_init:
        def save_counts():
            write(f"nbr_des = {get_last_des_nbr(str(desired_dir))}")
            write(f"nbr_kfs = {get_last_kf_nbr(str(case_path / 'sfm' / 'images'))}")

        run_step("save desired-image and keyframe counts", save_counts)

        def save_similarity():
            gt_des = ImageHandling.load_np_img(str(desired_dir / "gt_des.png"))
            des0 = ImageHandling.load_np_img(str(desired_dir / "des0.png"))

            def save_metrics(prefix, image1, image2, mode):
                ssim_val, psnr_val, lpips_val = (
                    ImageHandling.calc_imgs_sim_metrics(image1, image2, mode)
                )
                write(f"{prefix}_ssim = {ssim_val}")
                write(f"{prefix}_psnr = {psnr_val}")
                write(f"{prefix}_lpips = {lpips_val}")

            write("----------- imgs similarity -------------")

            def save_masked():
                mask = MyUtils.load_frst_dict_np_elmnt(
                    str(desired_dir / "des_masks.npy")
                )
                gt_des_masked = ImageHandling.apply_mask_on_img(gt_des, mask)
                save_metrics("des0_GTmasked", des0, gt_des_masked, 1)

            run_step("initial image vs masked GT", save_masked)
            run_step(
                "initial image vs GT",
                lambda: save_metrics("initdes_GTdes", des0, gt_des, 1),
            )
            run_step(
                "final desired image vs GT",
                lambda: save_metrics(
                    "finaldes_GTdes", get_last_des(str(desired_dir)), gt_des, 3
                ),
            )

        #run_step("desired-image similarity", save_similarity)

    write("----------- ibvs infos -------------")

    # These metrics do not depend on loading the GT pose.
    run_step(
        "save iteration count", lambda: write(f"total_nbr_itrs = {get_total_nbr_of_itrs(ibvs_infos)}"))
    run_step("save average condition number", lambda: write(f"avrg_condit_nbr = {get_avrg_condit_nbr(ibvs_infos)}"))


    def save_pose_results():
        configs_path = case_path / CONFIGS_FILENAME

        if not configs_path.is_file():
            raise FileNotFoundError(f"Missing config: {configs_path}")
        if not gs1_sfm_aligned_path.is_dir():
            raise FileNotFoundError(
                f"Missing aligned reconstruction: {gs1_sfm_aligned_path}"
            )

        init_img_name = get_init_img_name_frm_txt(str(configs_path))
        gt_img_name = f"level_{level}_{case_nbr}_des0.png"

        print(f"    config: {configs_path}", flush=True)
        print(f"    reconstruction: {gs1_sfm_aligned_path}", flush=True)
        print(f"    initial image: {init_img_name}", flush=True)
        print(f"    GT image: {gt_img_name}", flush=True)

        T_init = get_img_pose_gs1(init_img_name, str(gs1_sfm_aligned_path))
        T_gt = get_img_pose_gs1(gt_img_name, str(gs1_sfm_aligned_path))

        if T_init is None or T_gt is None:
            raise ValueError("Initial or GT pose lookup returned None.")

        R_init, t_init = LinAlgeb.get_Rt_from_homog_matrix(T_init)
        R_gt, t_gt = LinAlgeb.get_Rt_from_homog_matrix(T_gt)

        R_diff_gt_init = LinAlgeb.rotation_diff(R_gt, R_init)
        t_diff_gt_init = LinAlgeb.pose_distance(t_gt, t_init)

        write(f"init_img_gs1_name = {init_img_name}")
        write(f"R_diff_gt_init_deg = {R_diff_gt_init}")
        write(f"t_diff_gt_init = {t_diff_gt_init}")

        if not np.isfinite(t_diff_gt_init) or t_diff_gt_init <= 0:
            raise ValueError(
                f"Cannot normalize translation error: initial distance = {t_diff_gt_init}"
            )

        iters_full, R_diffs_full, t_diffs_full = compute_pose_errors_per_iter(
            ibvs_infos, R_gt, t_gt, t_diff_gt_init
        )

        if len(iters_full) == 0:
            raise ValueError("compute_pose_errors_per_iter returned no iterations.")

        np.save(results_dir / "R_diff_all.npy", R_diffs_full)
        np.save(results_dir / "t_diff_all.npy", t_diffs_full)
        print("    [saved] R_diff_all.npy and t_diff_all.npy", flush=True)

        # Dictionaries use iteration keys; arrays use positional indices.
        last_iter_full = iters_full[-1]
        last_R = (
            R_diffs_full[last_iter_full]
            if isinstance(R_diffs_full, dict) else R_diffs_full[-1]
        )
        last_t = (
            t_diffs_full[last_iter_full]
            if isinstance(t_diffs_full, dict) else t_diffs_full[-1]
        )

        write(f"last_itr = {last_iter_full}")
        write(f"R_diff_last_itr_deg = {last_R}")
        write(f"t_diff_last_itr_norm = {last_t}")

        return iters_full, R_diffs_full, t_diffs_full

    pose_results = run_step("compute and save pose errors", save_pose_results)

    # These plots can be generated even if GT pose processing fails.
    def save_ibvs_plots():
        iters_ibvs, errors_2d, velocities_6d = extract_2d_errors_and_velocities(
            ibvs_infos
        )
        if len(iters_ibvs) == 0:
            raise ValueError("No iterations available for 2D/velocity plots.")

        errors_2d_dict = dict(zip(
            np.asarray(iters_ibvs).tolist(),
            np.asarray(errors_2d).tolist(),
        ))

        run_step(
            "2D feature-error plot",
            lambda: save_plot(
                "2D feature error", plot_error_vs_iter,
                iters_ibvs, errors_2d_dict,
                ylabel="2D feature error",
                title=f"{tag} - 2D feature error vs iteration",
                save_path=str(results_dir / "error_2d_vs_iter.png"),
            ),
        )
        run_step(
            "velocity plot",
            lambda: save_plot(
                "6D velocity", plot_velocities_vs_iter,
                iters_ibvs, velocities_6d,
                title=f"{tag} - 6D camera velocity vs iteration",
                save_path=str(results_dir / "velocity_6d_vs_iter.png"),
            ),
        )

    run_step("extract IBVS data and generate plots", save_ibvs_plots)

    if pose_results is not None:
        iters_full, R_diffs_full, t_diffs_full = pose_results

        run_step(
            "rotation-error plot",
            lambda: save_plot(
                "rotation error", plot_error_vs_iter,
                iters_full, R_diffs_full,
                ylabel="R diff (deg)",
                title=f"{tag} - R diff vs iter (full run)",
                save_path=str(results_dir / "R_diff_full.png"),
            ),
        )
        run_step(
            "translation-error plot",
            lambda: save_plot(
                "translation error", plot_error_vs_iter,
                iters_full, t_diffs_full,
                ylabel="Normalized t diff",
                title=f"{tag} - t diff vs iter (full run)",
                save_path=str(results_dir / "t_diff_full.png"),
            ),
        )
    else:
        print("    [skip] pose plots: pose processing failed", flush=True)

    print(
        f"    -> Finished {tag}. Files present: "
        f"{', '.join(sorted(path.name for path in results_dir.iterdir()))}",
        flush=True,
    )











def get_lvl_des_paths(case_path, levels=None, tst_nbrs=None, des_type="des0"):
    
    """
    Return selected desired-image paths.

    Examples
    --------
    levels=1, tst_nbrs=3, des_type="gt_des"
    levels=[1, 2], tst_nbrs=[1, 4, 7], des_type="des0"
    levels=None, tst_nbrs=None -> get everything from levels 1, 2 and 3
    """
    if des_type not in ("des0", "gt_des"):
        raise ValueError("des_type must be 'des0' or 'gt_des'.")

    if levels is None:
        levels = [1, 2, 3]
    elif isinstance(levels, int):
        levels = [levels]

    if isinstance(tst_nbrs, int):
        tst_nbrs = [tst_nbrs]

    des_paths = []

    for diff_lvl in levels:
        level_path = Path(f"{case_path}/all_lvl_des") / f"level_{diff_lvl}"

        if tst_nbrs is None:
            level_paths = sorted(
                level_path.glob(f"*_{des_type}.png"),
                key=lambda path: int(path.stem.split("_")[0])
            )
        else:
            level_paths = [
                level_path / f"{tst_nbr}_{des_type}.png"
                for tst_nbr in tst_nbrs
            ]

        for path in level_paths:
            if path.exists():
                des_paths.append(str(path))
            else:
                print(f"Image not found: {path}")

    return des_paths














def get_level_and_case(img_path):
    img_path = Path(img_path)

    diff_lvl = int(img_path.parent.name.split("_")[-1])
    case_nbr = int(img_path.stem.split("_")[0])

    return diff_lvl, case_nbr













# ----------------------------------------------------------------------
# find the 3 plys in gs2s: '0' -> gs2_0_pre.ply, '150' -> gs2_1.ply, last -> highest gs2_<nbr>.ply
# ----------------------------------------------------------------------
def find_gs2_plys(gs2s_dir):
    gs2s_dir = Path(gs2s_dir)

    ply_0 = gs2s_dir / "gs2_0_pre.ply"
    ply_150 = gs2s_dir / "gs2_1.ply"

    numbered = {}
    for p in gs2s_dir.glob("gs2_*.ply"):
        m = re.fullmatch(r"gs2_(\d+)\.ply", p.name)   # only 'nbr.ply', excludes *_pre.ply
        if m:
            numbered[int(m.group(1))] = p
    ply_last = numbered[max(numbered)] if numbered else None

    return {"0": ply_0, "150": ply_150, "last": ply_last}


# ----------------------------------------------------------------------
# save helper (handles torch tensors / float imgs). Set rgb=True if your imgs are RGB
# ----------------------------------------------------------------------
def save_img(img, path, rgb=True):
    if hasattr(img, "detach"):
        img = img.detach().cpu().numpy()
    img = np.asarray(img)
    if img.dtype != np.uint8:
        img = (np.clip(img, 0, 1) * 255).astype(np.uint8) if img.max() <= 1.0 else img.astype(np.uint8)
    if rgb and img.ndim == 3 and img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), img)




# ----------------------------------------------------------------------
# Everything one variant needs, loaded only from its own case folder
# ----------------------------------------------------------------------

def load_variant_data(case_path):
    case_path = Path(case_path)

    # getting intrins_gs2
    gs2_recon = PosesHandling.get_recons(f"{case_path}/sfm/")
    gs2_sfm_K= PosesHandling.get_cam_matrix(gs2_recon)
    gs2_intrins = GaussiansHandling.turn_cam_matrix_to_gsplat_format(gs2_sfm_K)

    # getting init and des0 pose
    init_pose_gs2 = PosesHandling.get_img_sfm_pose(gs2_recon, "init_img.png")
    init_des_trans = MyUtils.load_frst_dict_np_elmnt(f"{case_path}/init_des_trans.npy")
    des_pose_gs2 = LinAlgeb.transform_pose(init_des_trans, init_pose_gs2)
    # load the transf, load the init pose from sfm and apply the transfo on it

    plys = find_gs2_plys(case_path / "gs2s")
    for stage, p in plys.items():
        if p is None or not Path(p).is_file():
            print(f"[skip] missing ply ({stage}) in {case_path}: {p}")
            return None

    return {
        "gaussians": {s: GaussiansHandling.load_gaussians_from_ply(str(plys[s]))
                      for s in ("0", "150", "last")},
        "intrins": gs2_intrins,
        "views": {
            "des":  {"pose": des_pose_gs2,
                     "gt": ImageHandling.load_np_img(f"{case_path}/desired_imgs/gt_des.png")},
            "init": {"pose": init_pose_gs2 ,
                     "gt": ImageHandling.load_np_img(f"{case_path}/sfm/images/init_img.png")}}}






# ----------------------------------------------------------------------
# render + save for one (scene, parent, level, test case)
# ----------------------------------------------------------------------

def save_gs2_renders_comparison(base_dir, out_dir, scene_name, parent_nbr, lvl, case_nbr,
                                variants=("old", "gs")):
    base_dir, out_dir = Path(base_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    parent_case_path = base_dir / scene_name / f"{scene_name}_case{parent_nbr}"
    tag = f"{scene_name}_{lvl}_{case_nbr}"

    # load anyimg from the case to get H,W
    img = ImageHandling.load_np_img(f"{parent_case_path}/level_1/case_1_gs/desired_imgs/des0.png")
    CAM_H, CAM_W = ImageHandling.get_hw_of_img(img)

    # each variant loads its own data, nothing is shared
    data = {}
    for v in variants:
        case_path = parent_case_path / f"level_{lvl}" / f"case_{case_nbr}_{v}"
        d = load_variant_data(case_path)
        if d is None:
            print(f"[skip] {tag}: variant '{v}' incomplete")
            return
        data[v] = d

    # order: [des | init] -> [0 | 150 | last] -> renders (old, gs) then GTs (old, gs)
    idx = 1
    for view_name in ("des", "init"):
        for stage in ("0", "150", "last"):

            for v in variants:
                d = data[v]
                img, _ = GaussiansHandling.render_gs_pic(
                    *d["gaussians"][stage], d["views"][view_name]["pose"],
                    d["intrins"], CAM_W, CAM_H)
                save_img(img, out_dir / f"{tag}_{idx:02d}_{view_name}_render{stage}_{v}.png")
                idx += 1

            for v in variants:
                save_img(data[v]["views"][view_name]["gt"],
                         out_dir / f"{tag}_{idx:02d}_{view_name}_GT_render{stage}_{v}.png")
                idx += 1

    print(f"[ok] {tag} -> {out_dir}")






def compute_renders_metrics(out_dir, scene_names, parent_nbrs, levels, test_nbrs,
                            variants=("old", "gs"), out_txt=None):
    """
    Reads the saved renders + GT imgs from out_dir, computes ssim/psnr/lpips per case,
    averages over all cases and scenes, and writes one txt.
    Must use the same variants order as save_gs2_renders_comparison (it defines the file indices).
    """
    out_dir = Path(out_dir)
    out_txt = Path(out_txt) if out_txt else out_dir / "renders_metrics.txt"
    names = ["ssim", "psnr", "lpips"]

    # rebuild the index of each file: same loop order as save_gs2_renders_comparison
    def file_index(view_name, stage, kind, v):
        idx = 1
        for vw in ("des", "init"):
            for st in ("0", "150", "last"):
                for vv in variants:               # renders
                    if (vw, st, "render", vv) == (view_name, stage, kind, v):
                        return idx
                    idx += 1
                for vv in variants:               # GTs
                    if (vw, st, "GT", vv) == (view_name, stage, kind, v):
                        return idx
                    idx += 1

    per_case = []   # one dict per case: {(view, stage, variant): (ssim, psnr, lpips)}

    for scene_name in scene_names:
        for parent_nbr in parent_nbrs:
            for lvl in levels:
                for case_nbr in test_nbrs:
                    tag = f"{scene_name}_{lvl}_{case_nbr}"
                    case_metrics = {}
                    try:
                        for view_name in ("des", "init"):
                            for stage in ("0", "150", "last"):
                                for v in variants:
                                    r_idx = file_index(view_name, stage, "render", v)
                                    g_idx = file_index(view_name, stage, "GT", v)
                                    r_path = out_dir / f"{tag}_{r_idx:02d}_{view_name}_render{stage}_{v}.png"
                                    g_path = out_dir / f"{tag}_{g_idx:02d}_{view_name}_GT_render{stage}_{v}.png"

                                    render_np = ImageHandling.load_np_img(str(r_path))
                                    gt_np = ImageHandling.load_np_img(str(g_path))
                                    s, p, l = ImageHandling.calc_imgs_sim_metrics(render_np, gt_np, 1)
                                    case_metrics[(view_name, stage, v)] = (float(s), float(p), float(l))
                        per_case.append(case_metrics)
                    except Exception as e:
                        print(f"[skip] {tag}: {e}")

    with open(out_txt, "w") as f:
        f.write(f"nbr of cases used: {len(per_case)}\n\n")
        for view_name in ("init", "des"):
            for stage in ("0", "150", "last"):
                for i, name in enumerate(names):
                    cells = []
                    for v in ("gs", "old"):
                        arr = [m[(view_name, stage, v)][i] for m in per_case
                               if (view_name, stage, v) in m]
                        cells.append(f"{np.mean(arr):.4f} ({v})" if arr else f"nan ({v})")
                    f.write(f"{name} render {view_name} {stage} : " + " | ".join(cells) + "\n")
                f.write("\n")

    print(f"metrics saved to {out_txt}")




LEVEL_COLORS = {
    1: {"ibvs": (0.10, 0.35, 0.90), "gt": (0.55, 0.70, 1.00)},
    2: {"ibvs": (0.10, 0.65, 0.25), "gt": (0.55, 0.85, 0.60)},
    3: {"ibvs": (0.90, 0.25, 0.10), "gt": (1.00, 0.60, 0.45)}}








def show_all_scenes_trajectories(
    base_dir,
    scene_names,
    parent_nbr=1,
    levels=(1, 2, 3, 4),
    test_nbrs=(1, 2),
    align="translate",
    normalize=False,
):
    """
    Show up to two converged GS trajectories per level, per scene.

    align="translate": move each initial pose to the origin; keep its orientation.
    align="relative": express each trajectory in its initial camera frame.
    normalize=True: scale each case so its initial-to-GT distance is 1.
    """
    from pathlib import Path
    import numpy as np
    import open3d as o3d

    colors = {
        1: {"ibvs": (0.10, 0.35, 0.90), "gt": (0.55, 0.70, 1.00)},
        2: {"ibvs": (0.10, 0.65, 0.25), "gt": (0.55, 0.85, 0.60)},
        3: {"ibvs": (0.90, 0.25, 0.10), "gt": (1.00, 0.60, 0.45)},
        4: {"ibvs": (0.60, 0.20, 0.75), "gt": (0.82, 0.60, 0.92)},
    }

    GT_CASE_IDS = {
    ("livingroom", 4, 1): 5,
    ("livingroom", 4, 2): 21,
    ("playroom", 4, 1): 3,
    ("playroom", 4, 2): 4,
    ("thehouse", 4, 1): 1,
    ("thehouse", 4, 2): 12,
}

    geometries = []
    all_positions = [np.zeros(3)]
    gt_markers = []
    gt_poses = []
    last_poses = []
    miss_segments = []

    # At most two test cases per level, per scene.
    selected_test_nbrs = list(test_nbrs)[:2]

    for scene_name in scene_names:
        parent_case_path = (
            Path(base_dir) / scene_name / f"{scene_name}_case{parent_nbr}"
        )

        # Try the primary aligned reconstruction, then the fallback.
        aligned_paths = [
            str(parent_case_path / "gs1_sfm_aligned"),
            str(parent_case_path / "gs1_sfm_aligned_2"),
        ]

        for lvl in levels:
            if lvl not in colors:
                print(f"[skip] unsupported level {lvl}")
                continue

            for case_nbr in selected_test_nbrs:
                case_path = (
                    parent_case_path
                    / f"level_{lvl}"
                    / f"case_{case_nbr}_gs"
                )
                tag = f"{scene_name} L{lvl} case{case_nbr} (gs)"
                npy_path = case_path / IBVS_INFOS_FILENAME
                results_dir = case_path / "results"

                # Skip cases with missing or empty results folders.
                if not results_dir.is_dir():
                    print(f"[skip] {tag}: missing results folder")
                    continue

                result_entries = list(results_dir.iterdir())

                if not result_entries:
                    print(f"[skip] {tag}: empty results folder")
                    continue

                # A results folder containing only results.txt means failure.
                if (
                    len(result_entries) == 1
                    and result_entries[0].is_file()
                    and result_entries[0].name == "results.txt"
                ):
                    print(f"[skip] {tag}: did not converge")
                    continue

                if not npy_path.is_file():
                    print(f"[skip] {tag}: missing {npy_path}")
                    continue

                try:
                    data = np.load(npy_path, allow_pickle=True).item()
                except Exception as exc:
                    print(f"[skip] {tag}: could not load IBVS data: {exc}")
                    continue

                # Get the GT pose from the first reconstruction containing it.
                gt_pose = None
                pose_errors = []

                for aligned_path in aligned_paths:
                    gt_case_id = GT_CASE_IDS.get((scene_name, lvl, case_nbr), case_nbr)
                    gt_img_name = f"level_{lvl}_{gt_case_id}_des0.png"
                    try:
                        candidate_pose = np.asarray(
                            get_img_pose_gs1(
                                gt_img_name,
                                aligned_path,
                            ),
                            dtype=float,
                        )

                        if candidate_pose.shape == (4, 4):
                            gt_pose = candidate_pose
                            break

                        pose_errors.append(
                            f"{aligned_path}: returned shape "
                            f"{candidate_pose.shape}"
                        )

                    except Exception as exc:
                        pose_errors.append(f"{aligned_path}: {exc}")

                if gt_pose is None:
                    print(
                        f"[skip] {tag}: GT pose not found; "
                        + " | ".join(pose_errors)
                    )
                    continue

                poses = []

                for iteration in sorted(data.keys(), key=lambda key: int(key)):
                    try:
                        pose = np.asarray(
                            data[iteration][POSE_GS1_IDX],
                            dtype=float,
                        )
                    except (IndexError, TypeError, ValueError) as exc:
                        print(
                            f"[skip] {tag}: invalid pose at iteration "
                            f"{iteration}: {exc}"
                        )
                        continue

                    if pose.shape == (4, 4):
                        poses.append(pose)

                if not poses:
                    print(f"[skip] {tag}: no valid IBVS poses")
                    continue

                # Move the initial camera pose to the origin.
                T0 = poses[0]

                if align == "relative":
                    T_align = np.linalg.inv(T0)
                elif align == "translate":
                    T_align = np.eye(4)
                    T_align[:3, 3] = -T0[:3, 3]
                else:
                    raise ValueError(
                        "align must be either 'translate' or 'relative'"
                    )

                poses = [T_align @ pose for pose in poses]
                gt_pose = T_align @ gt_pose

                if normalize:
                    scale = np.linalg.norm(gt_pose[:3, 3])
                    if scale > 1e-12:
                        for pose in poses:
                            pose[:3, 3] /= scale
                        gt_pose[:3, 3] /= scale

                positions = np.array([pose[:3, 3] for pose in poses])
                gt_position = gt_pose[:3, 3]

                all_positions.extend(positions)
                all_positions.append(gt_position)

                color = colors[lvl]["ibvs"]

                # Draw the connected trajectory.
                if len(positions) >= 2:
                    lines = [
                        [i, i + 1]
                        for i in range(len(positions) - 1)
                    ]

                    trajectory = o3d.geometry.LineSet()
                    trajectory.points = o3d.utility.Vector3dVector(positions)
                    trajectory.lines = o3d.utility.Vector2iVector(lines)
                    trajectory.colors = o3d.utility.Vector3dVector(
                        np.tile(color, (len(lines), 1))
                    )
                    geometries.append(trajectory)

                # Draw the individual camera positions.
                trajectory_points = o3d.geometry.PointCloud()
                trajectory_points.points = o3d.utility.Vector3dVector(
                    positions
                )
                trajectory_points.paint_uniform_color(color)
                geometries.append(trajectory_points)

                last_poses.append(poses[-1])
                gt_poses.append(gt_pose)
                gt_markers.append((gt_position, colors[lvl]["gt"]))
                miss_segments.append((positions[-1], gt_position))

                init_to_gt = np.linalg.norm(gt_position)
                end_to_gt = np.linalg.norm(positions[-1] - gt_position)
                remaining = 100 * end_to_gt / max(init_to_gt, 1e-12)

                print(
                    f"{tag}: init->GT {init_to_gt:.4f} | "
                    f"end->GT {end_to_gt:.4f} | "
                    f"remaining {remaining:.1f}%"
                )

    if not geometries:
        print("No converged GS trajectories to display.")
        return

    # Scale markers and axes based on the full scene extent.
    points = np.asarray(all_positions)
    span = np.linalg.norm(points.max(axis=0) - points.min(axis=0))
    radius = max(span * 0.008, 0.001)
    axis_size = max(span * 0.03, 0.02)

    def make_sphere(position, color, sphere_radius):
        sphere = o3d.geometry.TriangleMesh.create_sphere(
            radius=sphere_radius
        )
        sphere.translate(position)
        sphere.paint_uniform_color(color)
        sphere.compute_vertex_normals()
        return sphere

    # Shared initial point at the origin.
    geometries.append(
        make_sphere(np.zeros(3), (0.0, 0.0, 0.0), radius * 2)
    )

    # GT positions use lighter shades of their level colors.
    for position, color in gt_markers:
        geometries.append(make_sphere(position, color, radius))

    # Connect each final pose to its GT position.
    if miss_segments:
        segment_points = np.array(
            [point for segment in miss_segments for point in segment]
        )
        segment_lines = [
            [2 * i, 2 * i + 1]
            for i in range(len(miss_segments))
        ]

        missing_segments = o3d.geometry.LineSet()
        missing_segments.points = o3d.utility.Vector3dVector(segment_points)
        missing_segments.lines = o3d.utility.Vector2iVector(segment_lines)
        missing_segments.colors = o3d.utility.Vector3dVector(
            np.tile((0.5, 0.5, 0.5), (len(segment_lines), 1))
        )
        geometries.append(missing_segments)

    # Show world, GT, and final camera pose axes.
    geometries.append(
        MeshHandling.get_pose_axis(np.eye(4), size=axis_size)
    )

    for gt_pose in gt_poses:
        geometries.append(
            MeshHandling.get_pose_axis(gt_pose, size=axis_size)
        )

    for last_pose in last_poses:
        geometries.append(
            MeshHandling.get_pose_axis(last_pose, size=axis_size * 0.8)
        )

    o3d.visualization.draw_geometries(
        geometries,
        window_name="Converged GS trajectories by level",
        width=1400,
        height=900,
    )













def compute_semi_final_results(
    base_dir,
    scene_names,
    parent_case_nbrs,
    levels,
    test_nbrs,
    variants,
    metrics_list=METRICS,
    out_dir=None,
):
    base_dir = Path(base_dir)
    out_dir = Path(out_dir) if out_dir else base_dir

    for scene_name in scene_names:
        for variant in variants:
            # Keep counts and metric values separately for each level.
            level_data = {
                lvl: {
                    "converged": 0,
                    "failed": 0,
                    "metrics": {key: [] for key in metrics_list},
                }
                for lvl in levels
            }

            for parent_nbr in parent_case_nbrs:
                parent_case_path = (
                    base_dir / scene_name / f"{scene_name}_case{parent_nbr}"
                )

                for lvl in levels:
                    for case_nbr in test_nbrs:
                        case_path = (
                            parent_case_path
                            / f"level_{lvl}"
                            / f"case_{case_nbr}_{variant}"
                        )

                        # Ignore cases that do not exist.
                        if not case_path.is_dir():
                            print(f"[ignore] missing case: {case_path}")
                            continue

                        results_dir = case_path / "results"

                        # Ignore cases without a results folder.
                        if not results_dir.is_dir():
                            print(f"[ignore] missing results folder: {results_dir}")
                            continue

                        entries = list(results_dir.iterdir())

                        # Ignore an existing but empty results folder.
                        if not entries:
                            print(f"[ignore] empty results folder: {results_dir}")
                            continue

                        results_txt = results_dir / "results.txt"

                        # A results folder containing only results.txt means failure.
                        if (
                            len(entries) == 1
                            and entries[0].is_file()
                            and entries[0].name == "results.txt"
                        ):
                            level_data[lvl]["failed"] += 1
                            print(f"[failed] {case_path}")
                            continue

                        # Any other nonempty results folder means convergence.
                        level_data[lvl]["converged"] += 1
                        print(f"[converged] {case_path}")

                        # Count the case as converged even if its metrics file is absent.
                        if not results_txt.is_file():
                            print(f"[skip metrics] missing {results_txt}")
                            continue

                        case_metrics = load_results(
                            results_txt,
                            metrics_list=metrics_list,
                        )

                        for key, value in case_metrics.items():
                            level_data[lvl]["metrics"][key].append(value)

            # Combine the level results to get scene-wide counts and averages.
            overall = {
                "converged": sum(level_data[lvl]["converged"] for lvl in levels),
                "failed": sum(level_data[lvl]["failed"] for lvl in levels),
                "metrics": {key: [] for key in metrics_list},
            }

            for lvl in levels:
                for key in metrics_list:
                    overall["metrics"][key].extend(
                        level_data[lvl]["metrics"][key]
                    )

            # Store each scene's summaries outside its level folders.
            scene_out_dir = out_dir / scene_name
            scene_out_dir.mkdir(parents=True, exist_ok=True)

            out_path = scene_out_dir / f"{variant}_results_{scene_name}.txt"

            with open(out_path, "w") as f:
                f.write(f"============== {variant.upper()} RESULTS: {scene_name} ==============\n")
                self_write_group(f, "all levels", overall, metrics_list)

                for lvl in levels:
                    f.write(f"\n\n============== LEVEL {lvl} ==============\n")
                    self_write_group(
                        f,
                        f"level_{lvl}",
                        level_data[lvl],
                        metrics_list,
                    )

            print(
                f"[{scene_name} / {variant}] "
                f"{overall['converged']} converged, "
                f"{overall['failed']} failed -> {out_path}"
            )


def self_write_group(file_obj, label, group, metrics_list):
    file_obj.write(f"\n----------- {label} -------------\n")
    file_obj.write(f"number_converged_cases = {group['converged']}\n")
    file_obj.write(f"number_failed_cases = {group['failed']}\n")

    file_obj.write("\n----------- des quality -------------\n")
    for key in DES_QUALITY_METRICS:
        if key not in metrics_list:
            continue

        values = group["metrics"][key]
        if values:
            mean = np.mean(values)
            std = np.std(values)
            file_obj.write(f"{key} = {mean:.3f} ± {std:.3f}\n")

    file_obj.write("\n----------- ibvs infos -------------\n")
    for key in metrics_list:
        if key in DES_QUALITY_METRICS:
            continue

        values = group["metrics"][key]
        if values:
            mean = np.mean(values)
            std = np.std(values)
            file_obj.write(f"{key} = {mean:.3f} ± {std:.3f}\n")









# _________________________________________ this only for the final results ______________________________________________




METRICS = [
    "initdes_GTdes_ssim",
    "initdes_GTdes_psnr",
    "initdes_GTdes_lpips",
    "finaldes_GTdes_ssim",
    "finaldes_GTdes_psnr",
    "finaldes_GTdes_lpips",
    "nbr_des",
    "nbr_kfs",
    "total_time",
    "R_diff_gt_init_deg",
    "t_diff_gt_init",
    "total_nbr_itrs",
    "avrg_condit_nbr",
    "R_diff_last_itr_deg",
    "t_diff_last_itr_norm",
]

DES_QUALITY_METRICS = [
    "initdes_GTdes_ssim",
    "initdes_GTdes_psnr",
    "initdes_GTdes_lpips",
    "finaldes_GTdes_ssim",
    "finaldes_GTdes_psnr",
    "finaldes_GTdes_lpips",
]


def load_results(txt_path, metrics_list=METRICS):
    metrics = {}

    with open(txt_path, "r") as file:
        for line in file:
            if "=" not in line:
                continue

            key, value = line.split("=", 1)
            key = key.strip()

            if key not in metrics_list:
                continue

            try:
                number = float(value.strip())
            except ValueError:
                continue

            if np.isfinite(number):
                metrics[key] = number

    return metrics


def _new_result_group(metrics_list):
    return {
        "converged": 0,
        "failed": 0,
        "metrics": {key: [] for key in metrics_list},
    }


def _write_result_group(file, title, group, metrics_list):
    file.write(f"\n----------- {title} -------------\n")
    file.write(f"number_converged_cases = {group['converged']}\n")
    file.write(f"number_failed_cases = {group['failed']}\n")

    total_cases = group["converged"] + group["failed"]
    success_percentage = (
        100.0 * group["converged"] / total_cases
        if total_cases > 0
        else 0.0
    )
    file.write(f"success_percentage = {success_percentage:.3f}%\n")

    file.write("\n----------- des quality -------------\n")
    for key in DES_QUALITY_METRICS:
        if key not in metrics_list:
            continue

        values = group["metrics"][key]
        if values:
            mean = np.mean(values)
            std = np.std(values)
            median = np.median(values)
            file.write(f"{key} = {mean:.3f} ± {std:.3f}\n")
            file.write(f"{key}_median = {median:.3f}\n")

    file.write("\n----------- ibvs infos -------------\n")
    for key in metrics_list:
        if key in DES_QUALITY_METRICS:
            continue

        values = group["metrics"][key]
        if values:
            mean = np.mean(values)
            std = np.std(values)
            median = np.median(values)
            file.write(f"{key} = {mean:.3f} ± {std:.3f}\n")
            file.write(f"{key}_median = {median:.3f}\n")




# Saving a text with 2 columns for ibvs infos gs and init

def save_gs_init_comparison(
    base_dir,
    scene_names,
    parent_case_nbrs,
    levels,
    test_nbrs,
    filename="gs_init_comparison.txt",
):
    base_dir = Path(base_dir)
    output_path = base_dir / filename

    metrics = {
        "R_error": "R_diff_last_itr_deg",
        "t_error": "t_diff_last_itr_norm",
        "cond_nbr": "avrg_condit_nbr",
        "ibvs_itrs": "total_nbr_itrs",
    }

    def read_metrics(results_path):
        if not results_path.is_file():
            print(f"[missing] {results_path}")
            return {}

        values = {}
        for line in results_path.read_text().splitlines():
            key, separator, value = line.partition("=")
            if separator:
                values[key.strip()] = value.strip()

        for key in metrics.values():
            if key not in values:
                print(f"[missing metric] {key}: {results_path}")

        return values

    def format_value(value, label):
        if value is None:
            return "N/A"
        try:
            number = float(value)
            return f"{number:.0f}" if label == "ibvs_itrs" else f"{number:.6f}"
        except ValueError:
            return value

    width = 36
    separator = "-" * (2 * width + 3)
    count = 0

    with output_path.open("w") as file:
        file.write(f"{'GS':<{width}} | {'init':<{width}}\n")
        file.write(separator + "\n")

        for scene_name in scene_names:
            for parent_nbr in parent_case_nbrs:
                parent_path = (
                    base_dir / scene_name / f"{scene_name}_case{parent_nbr}"
                )

                for level in levels:
                    for case_nbr in test_nbrs:
                        level_path = parent_path / f"level_{level}"
                        gs_path = level_path / f"case_{case_nbr}_gs"
                        init_path = level_path / f"case_{case_nbr}_init"

                        if not gs_path.is_dir() and not init_path.is_dir():
                            print(
                                f"[skip] neither variant exists: "
                                f"{scene_name} case{parent_nbr} L{level} test{case_nbr}"
                            )
                            continue

                        gs_values = read_metrics(gs_path / "results2" / "results.txt")
                        init_values = read_metrics(init_path / "results2" / "results.txt")

                        count += 1
                        title = (
                            f"{count}. {scene_name} case{parent_nbr} "
                            f"L{level} test{case_nbr}"
                        )
                        file.write(f"\n{title}\n")

                        for label, key in metrics.items():
                            gs_cell = (
                                f"{label} = {format_value(gs_values.get(key), label)}"
                            )
                            init_cell = (
                                f"{label} = {format_value(init_values.get(key), label)}"
                            )
                            file.write(
                                f"{gs_cell:<{width}} | {init_cell:<{width}}\n"
                            )

                        file.write(separator + "\n")

    print(f"[saved] {count} cases -> {output_path}")
    return output_path


def save_mesh_cloud_comparison(
    base_dir,
    scene_names,
    parent_case_nbrs,
    levels,
    test_nbrs,
    filename="mesh_cloud_comparison.txt",
):
    from pathlib import Path

    base_dir = Path(base_dir)
    output_path = base_dir / filename

    metrics = {
        "R_error": "R_diff_last_itr_deg",
        "t_error": "t_diff_last_itr_norm",
        "cond_nbr": "avrg_condit_nbr",
        "ibvs_itrs": "total_nbr_itrs",
    }

    def read_metrics(results_path):
        if not results_path.is_file():
            print(f"[missing] {results_path}")
            return {}

        values = {}
        for line in results_path.read_text().splitlines():
            key, separator, value = line.partition("=")
            if separator:
                values[key.strip()] = value.strip()

        for key in metrics.values():
            if key not in values:
                print(f"[missing metric] {key}: {results_path}")

        return values

    def format_value(value, label):
        if value is None:
            return "N/A"
        try:
            number = float(value)
            return f"{number:.0f}" if label == "ibvs_itrs" else f"{number:.6f}"
        except ValueError:
            return value

    width = 36
    separator = "-" * (2 * width + 3)
    count = 0

    with output_path.open("w") as file:
        file.write(f"{'Mesh':<{width}} | {'Cloud':<{width}}\n")
        file.write(separator + "\n")

        for scene_name in scene_names:
            for parent_nbr in parent_case_nbrs:
                parent_path = base_dir / scene_name / f"{scene_name}_case{parent_nbr}"

                for level in levels:
                    for case_nbr in test_nbrs:
                        level_path = parent_path / f"level_{level}"
                        mesh_path = level_path / f"case_{case_nbr}_mesh"
                        cloud_path = level_path / f"case_{case_nbr}_cloud"

                        if not mesh_path.is_dir() and not cloud_path.is_dir():
                            print(
                                f"[skip] neither variant exists: "
                                f"{scene_name} case{parent_nbr} L{level} test{case_nbr}"
                            )
                            continue

                        mesh_values = read_metrics(mesh_path / "results2" / "results.txt")
                        cloud_values = read_metrics(cloud_path / "results2" / "results.txt")

                        count += 1
                        title = f"{count}. {scene_name} case{parent_nbr} L{level} test{case_nbr}"
                        file.write(f"\n{title}\n")

                        for label, key in metrics.items():
                            mesh_cell = f"{label} = {format_value(mesh_values.get(key), label)}"
                            cloud_cell = f"{label} = {format_value(cloud_values.get(key), label)}"
                            file.write(f"{mesh_cell:<{width}} | {cloud_cell:<{width}}\n")

                        file.write(separator + "\n")

    print(f"[saved] {count} cases -> {output_path}")
    return output_path










def check_case_errors(
    base_dir,
    scene_names,
    parent_case_nbrs,
    levels,
    test_nbrs,
    variants,
    R_err_tresh,
    t_err_tresh,
    metrics_list=METRICS,
    out_dir=None,
):
    base_dir = Path(base_dir)

    # Always load these two metrics, regardless of metrics_list.
    error_metrics = [
        "R_diff_last_itr_deg",
        "t_diff_last_itr_norm",
    ]

    for variant in variants:
        for scene_name in scene_names:
            for parent_nbr in parent_case_nbrs:
                parent_case_path = (
                    base_dir
                    / scene_name
                    / f"{scene_name}_case{parent_nbr}"
                )

                for lvl in levels:
                    for case_nbr in test_nbrs:
                        case_path = (
                            parent_case_path
                            / f"level_{lvl}"
                            / f"case_{case_nbr}_{variant}"
                        )

                        if not case_path.is_dir():
                            continue

                        results_dir = case_path / "results2"
                        if not results_dir.is_dir():
                            results_dir = case_path / "results"

                        results_txt = results_dir / "results.txt"
                        if not results_txt.is_file():
                            continue

                        case_metrics = load_results(
                            results_txt,
                            metrics_list=error_metrics,
                        )

                        R = case_metrics.get("R_diff_last_itr_deg")
                        t = case_metrics.get("t_diff_last_itr_norm")

                        if R is None or t is None:
                            print(f"[skip] missing R or t: {results_txt.resolve()}")
                            continue

                        if R > R_err_tresh or t > t_err_tresh:
                            print(
                                f"{results_txt.resolve()}\n"
                                f"    R = {R:.6f} deg | t = {t:.6f}"
                            )




def check_case_ibvs_errors(
    base_dir,
    scene_names,
    parent_case_nbrs,
    levels,
    test_nbrs,
    variants,
    ibvs_err_tresh,
    ibvs_infos_filename="ibvs_infos.npy",
):
    base_dir = Path(base_dir)
    matching_cases = []

    for variant in variants:
        for scene_name in scene_names:
            for parent_nbr in parent_case_nbrs:
                parent_case_path = (
                    base_dir
                    / scene_name
                    / f"{scene_name}_case{parent_nbr}"
                )

                for lvl in levels:
                    for case_nbr in test_nbrs:
                        case_path = (
                            parent_case_path
                            / f"level_{lvl}"
                            / f"case_{case_nbr}_{variant}"
                        )

                        if not case_path.is_dir():
                            continue

                        results_dir = case_path

                        infos_path = results_dir / ibvs_infos_filename

                        if not infos_path.is_file():
                            print(f"[skip] missing: {infos_path.resolve()}")
                            continue

                        ibvs_infos_storage = np.load(
                            infos_path,
                            allow_pickle=True,
                        ).item()

                        if not ibvs_infos_storage:
                            print(f"[skip] empty storage: {infos_path.resolve()}")
                            continue

                        # Find the last iteration numerically.
                        last_iteration = max(ibvs_infos_storage, key=int)

                        # ibvs_infos[0] is pxl_error.
                        final_ibvs_error = float(
                            ibvs_infos_storage[last_iteration][0]
                        )

                        if not (final_ibvs_error < ibvs_err_tresh):
                            full_path = str(case_path.resolve())
                            matching_cases.append(full_path)

                            print(
                                f"{full_path}\n"
                                f"    final IBVS 2D error = "
                                f"{final_ibvs_error:.6f}"
                            )


















def create_ibvs_audit_csv(base_dir, scene_names=("playroom", "livingroom", "thehouse"), parent_case_nbrs=(1,), levels=(1, 2, 3, 4), test_nbrs=(1, 2), variants=("init", "gs", "mesh", "cloud"), output_csv=None):
    """
    Audit IBVS files and save a CSV ordered by converged, stagnation, then other cases.
    Convergence: two errors < 0.03 within 10 consecutive iterations.
    Stagnation: every 50 iterations, require >2% improvement of the last-50 median;
    detect stagnation after 1,500 iterations without such improvement.
    Use the first detected stopping event; convergence wins ties. Otherwise use the last record.
    Final errors and elapsed time use that stopping iteration; minima include only records up to it.
    Scale reconstruction initial/GT poses; saved trajectories are already scaled.
    Time is stopping timestamp minus first saved timestamp, excluding earlier initialization.
    Returns row dictionaries and saves floating-point values with three decimal places.
    """
    base_dir = Path(base_dir)
    output_csv = Path(output_csv) if output_csv is not None else base_dir / "ibvs_audit.csv"
    fields = ["scene", "level", "case", "representation", "status", "conv_itr", "stag_itr", "stop_itr", "total_iterations", "considered_iterations", "time_s", "final_2d_error", "min_2d_error", "final_R_error_deg", "min_R_error_deg", "final_t_error_norm", "min_t_error_norm"]
    names = {"init": "No refinement", "gs": "3DGS", "mesh": "Mesh", "cloud": "Cloud"}
    scales = {"playroom": 1.0 / 2.65, "livingroom": 1.0 / 2.12, "thehouse": 1.0}
    level4_ids = {"playroom": {1: 4, 2: 19}, "livingroom": {1: 6, 2: 18}, "thehouse": {1: 1, 2: 34}}
    recon_cache, reference_cache, rows = {}, {}, []

    def valid_pose(value):
        pose = np.array(value, dtype=float, copy=True)
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError("Expected a finite 4x4 pose.")
        return pose

    def scale_pose(pose, factor):
        pose = valid_pose(pose)
        return valid_pose(GaussiansHandling.scale_pose(pose, factor)) if factor != 1.0 else pose

    def load_infos(case_path, variant):
        filenames = ("des0_ibvs_infos.npy", "ibvs_infos.npy") if variant == "init" else ("ibvs_infos.npy",)
        existing = [case_path / name for name in filenames if (case_path / name).is_file()]
        if not existing:
            return None, "missing_file"

        unreadable = False
        for path in existing:
            try:
                if path.stat().st_size == 0:
                    continue
                loaded = np.load(path, allow_pickle=True)
                if not isinstance(loaded, np.ndarray):
                    close = getattr(loaded, "close", None)
                    if close:
                        close()
                    raise ValueError("Expected an NPY array.")
                if loaded.size == 0:
                    continue
                infos = loaded.item()
                if not isinstance(infos, dict):
                    raise ValueError("Expected an IBVS dictionary.")
                if not infos:
                    continue
                return infos, None
            except Exception as exc:
                unreadable = True
                print(f"[unreadable] {path}: {exc}", flush=True)

        return None, "unreadable_file" if unreadable else "empty_file"

    def extract_records(infos):
        records = []
        for key, entry in infos.items():
            iteration = int(key)
            if float(key) != iteration:
                raise ValueError(f"Non-integer iteration key: {key!r}")
            error = np.asarray(entry[0], dtype=float).squeeze()
            if error.size == 0:
                raise ValueError(f"Empty error at iteration {iteration}")
            error = float(error) if error.ndim == 0 else float(np.linalg.norm(error.reshape(-1)))
            records.append((iteration, key, error))

        records.sort(key=lambda record: record[0])
        if len({record[0] for record in records}) != len(records):
            raise ValueError("Duplicate numeric iteration keys.")
        if not any(np.isfinite(record[2]) for record in records):
            raise ValueError("No finite 2D errors.")
        return records

    def detect_stop(records):
        window, previous, block = deque(maxlen=5), None, []
        best_median, last_progress = None, 0

        for position, (iteration, _, error) in enumerate(records):
            count = position + 1

            if previous is not None and iteration != previous + 1:
                window.clear()
                block.clear()
                best_median, last_progress = None, count
            previous = iteration

            if np.isfinite(error):
                window.append(error < 0.02)
            else:
                window.clear()

            # Check convergence first so it wins a simultaneous event.
            if sum(window) >= 2:
                return "converged", position

            block.append(error)
            if count % 50 != 0 or len(block) < 50:
                continue

            last_50 = np.asarray(block[-50:], dtype=float)
            if not np.isfinite(last_50).all():
                best_median, last_progress = None, count
                continue

            median_error = float(np.median(last_50))
            if best_median is None or median_error < best_median * 0.98:
                best_median, last_progress = median_error, count
            elif count - last_progress >= 1500:
                return "stagnation", position

        return "neither_conv_stag", len(records) - 1

    def load_scaled_references(parent_path, scene, init_name, gt_name):
        key = (str(parent_path), scene, init_name, gt_name)
        if key in reference_cache:
            return reference_cache[key]

        folders = sorted((folder for folder in parent_path.glob("gs1_sfm_aligned*") if folder.is_dir()), key=lambda folder: (folder.name != "gs1_sfm_aligned", folder.name))
        failures = []

        for folder in folders:
            try:
                if folder not in recon_cache:
                    recon_cache[folder] = PosesHandling.get_recons(str(folder))
                reconstruction = recon_cache[folder]

                # Load both references from the same reconstruction.
                T_init = PosesHandling.get_img_sfm_pose(reconstruction, init_name)
                T_gt = PosesHandling.get_img_sfm_pose(reconstruction, gt_name)
                T_init = scale_pose(T_init, scales[scene])
                T_gt = scale_pose(T_gt, scales[scene])

                reference_cache[key] = (T_init, T_gt)
                return T_init, T_gt
            except Exception as exc:
                failures.append(f"{folder.name}: {exc}")

        raise ValueError(f"No reconstruction contains both {init_name} and {gt_name}. {'; '.join(failures)}")

    def fill_metrics(row, values, final_column, min_column):
        values = np.asarray(values, dtype=float)
        if values.size and np.isfinite(values[-1]):
            row[final_column] = float(values[-1])
        finite = values[np.isfinite(values)]
        if finite.size:
            row[min_column] = float(np.min(finite))

    def fill_time(row, infos, considered):
        timestamps = np.asarray([float(infos[key][6]) for _, key, _ in considered], dtype=float)
        if not np.isfinite(timestamps).all():
            raise ValueError("Non-finite timestamps.")
        if np.any(np.diff(timestamps) < 0):
            raise ValueError("Timestamps decrease within the considered run.")
        row["time_s"] = float(timestamps[-1] - timestamps[0])

    def fill_pose_errors(row, infos, considered, case_path, parent_path, scene, level, test):
        init_name = get_init_img_name_frm_txt(str(case_path / "configs.txt"))
        gt_id = level4_ids[scene][test] if level == 4 else test
        gt_name = f"level_{level}_{gt_id}_des0.png"
        T_init, T_gt = load_scaled_references(parent_path, scene, init_name, gt_name)

        _, t_init = LinAlgeb.get_Rt_from_homog_matrix(T_init)
        R_gt, t_gt = LinAlgeb.get_Rt_from_homog_matrix(T_gt)
        t_norm = float(LinAlgeb.pose_distance(t_gt, t_init))
        valid_norm = np.isfinite(t_norm) and t_norm > 0

        if not valid_norm:
            print(f"[normalization warning] {case_path}: initial-to-GT distance={t_norm}", flush=True)

        rotations, translations = [], []
        for iteration, key, _ in considered:
            rotation, translation = np.nan, np.nan
            try:
                # Trajectories have already been standardized: no scaling here.
                pose = valid_pose(infos[key][5])
                R_it, t_it = LinAlgeb.get_Rt_from_homog_matrix(pose)
                rotation = float(LinAlgeb.rotation_diff(R_gt, R_it))
                if valid_norm:
                    t_diff = float(LinAlgeb.pose_distance(t_gt, t_it))
                    translation = float(LinAlgeb.normalize_t(t_diff, t_norm))
            except Exception as exc:
                print(f"[pose warning] {case_path}, iteration {iteration}: {exc}", flush=True)
            rotations.append(rotation)
            translations.append(translation)

        fill_metrics(row, rotations, "final_R_error_deg", "min_R_error_deg")
        fill_metrics(row, translations, "final_t_error_norm", "min_t_error_norm")

    for scene in scene_names:
        if scene not in scales:
            raise ValueError(f"No scale configured for {scene}")

        for parent in parent_case_nbrs:
            parent_path = base_dir / scene / f"{scene}_case{parent}"
            for level in levels:
                for test in test_nbrs:
                    for variant in variants:
                        variant = variant.lower()
                        case_path = parent_path / f"level_{level}" / f"case_{test}_{variant}"
                        row = dict.fromkeys(fields, "")
                        row.update({"scene": scene, "level": level, "case": test, "representation": names.get(variant, variant)})
                        rows.append(row)

                        if not case_path.is_dir():
                            row["status"] = "missing_folder"
                            continue

                        infos, status = load_infos(case_path, variant)
                        if status is not None:
                            row["status"] = status
                            continue

                        row["total_iterations"] = len(infos)
                        try:
                            records = extract_records(infos)
                        except Exception as exc:
                            row["status"] = "unreadable_file"
                            print(f"[invalid IBVS data] {case_path}: {exc}", flush=True)
                            continue

                        status, stop_position = detect_stop(records)
                        considered = records[:stop_position + 1]
                        stop_itr = considered[-1][0]
                        row.update({"status": status, "stop_itr": stop_itr, "considered_iterations": len(considered)})

                        if status == "converged":
                            row["conv_itr"] = stop_itr
                        elif status == "stagnation":
                            row["stag_itr"] = stop_itr

                        fill_metrics(row, [record[2] for record in considered], "final_2d_error", "min_2d_error")

                        try:
                            fill_time(row, infos, considered)
                        except Exception as exc:
                            print(f"[time warning] {case_path}: {exc}", flush=True)

                        try:
                            fill_pose_errors(row, infos, considered, case_path, parent_path, scene, level, test)
                        except Exception as exc:
                            print(f"[pose warning] {case_path}: {exc}", flush=True)

                        time_text = f"{row['time_s']:.3f}s" if row["time_s"] != "" else "unavailable"
                        print(f"[{status}] {scene} L{level} case_{test}_{variant} | stop={stop_itr} | time={time_text}", flush=True)

    rows.sort(key=lambda row: {"converged": 0, "stagnation": 1}.get(row["status"], 2))
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    with output_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: f"{value:.3f}" if isinstance(value, (float, np.floating)) else value for key, value in row.items()})

    print(f"\nSaved {len(rows)} rows to: {output_csv}", flush=True)
    return rows













def process_case(case_path, scene_name, case_nbr, variant="", level=None, parent_case=1):
    """
    Save/return R error, normalized t error and time at the first stopping event.
    Convergence: two errors < 0.02 within 10 consecutive iterations.
    Stagnation: last-50 median checked every 50 iterations; >2% improvement
    required within 1,500 iterations. Otherwise use the last saved iteration.
    Scale initial/GT reference poses only; saved robot poses are already scaled.
    """
    case_path = Path(case_path)
    scales = {"playroom": 1 / 2.65, "livingroom": 1 / 2.12, "thehouse": 1.0}
    level4_ids = {"playroom": {1: 4, 2: 19}, "livingroom": {1: 6, 2: 18}, "thehouse": {1: 1, 2: 34}}

    # Load IBVS data; init may use either filename.
    filenames = ("des0_ibvs_infos.npy", "ibvs_infos.npy") if variant.lower() == "init" else ("ibvs_infos.npy",)
    infos = None
    for name in filenames:
        try:
            data = np.load(case_path / name, allow_pickle=True).item()
            if not isinstance(data, dict) or not data:
                raise ValueError("Empty or invalid IBVS dictionary.")
            normalized = {}
            for key, entry in data.items():
                iteration = int(key)
                if float(key) != iteration or iteration in normalized:
                    raise ValueError(f"Invalid iteration key: {key}")
                normalized[iteration] = entry
            infos = dict(sorted(normalized.items()))
            break
        except Exception as exc:
            print(f"[skip file] {case_path / name}: {exc}")

    if infos is None:
        return None

    # Select the first convergence/stagnation event.
    iterations = list(infos)
    window, errors = deque(maxlen=10), []
    best_median, last_progress, previous = None, 0, None
    status, stop_position = "neither_conv_stag", len(iterations) - 1

    for position, iteration in enumerate(iterations):
        count = position + 1
        error = np.asarray(infos[iteration][0], dtype=float).squeeze()
        if error.size == 0:
            raise ValueError(f"Empty error at iteration {iteration}")
        error = float(error) if error.ndim == 0 else float(np.linalg.norm(error.reshape(-1)))

        if previous is not None and iteration != previous + 1:
            window.clear()
            errors.clear()
            best_median, last_progress = None, count
        previous = iteration

        if not np.isfinite(error) or error < 0:
            window.clear()
            errors.clear()
            best_median, last_progress = None, count
            continue

        window.append(error < 0.02)
        if sum(window) >= 2:
            status, stop_position = "converged", position
            break

        errors.append(error)
        if count % 50 == 0 and len(errors) >= 50:
            median = float(np.median(errors[-50:]))
            if best_median is None or median < best_median * 0.98:
                best_median, last_progress = median, count
            elif count - last_progress >= 1500:
                status, stop_position = "stagnation", position
                break

    stop_itr = iterations[stop_position]

    # Find initial and GT poses in the same aligned reconstruction.
    init_name = get_init_img_name_frm_txt(str(case_path / "configs.txt"))
    gt_id = level4_ids[scene_name][case_nbr] if level == 4 else case_nbr
    gt_name = f"level_{level}_{gt_id}_des0.png"
    parent_path = case_path.parent.parent
    folders = sorted((p for p in parent_path.glob("gs1_sfm_aligned*") if p.is_dir()),
                     key=lambda p: (p.name != "gs1_sfm_aligned", p.name))
    T_init = T_gt = None

    for folder in folders:
        try:
            reconstruction = PosesHandling.get_recons(str(folder))
            initial = np.array(PosesHandling.get_img_sfm_pose(reconstruction, init_name), dtype=float, copy=True)
            desired = np.array(PosesHandling.get_img_sfm_pose(reconstruction, gt_name), dtype=float, copy=True)
            if initial.shape != (4, 4) or desired.shape != (4, 4):
                raise ValueError("Invalid reference pose shape.")
            if not np.isfinite(initial).all() or not np.isfinite(desired).all():
                raise ValueError("Non-finite reference pose.")
            T_init, T_gt = initial, desired
            break
        except Exception as exc:
            print(f"[skip reconstruction] {folder.name}: {exc}")

    if T_init is None:
        raise ValueError(f"No reconstruction contains both {init_name} and {gt_name}")

    # Scale references once. Do not scale the recorded robot pose.
    T_init = GaussiansHandling.scale_pose(T_init, scales[scene_name])
    T_gt = GaussiansHandling.scale_pose(T_gt, scales[scene_name])
    T_stop = np.asarray(infos[stop_itr][5], dtype=float)
    if T_stop.shape != (4, 4) or not np.isfinite(T_stop).all():
        raise ValueError(f"Invalid saved pose at iteration {stop_itr}")

    _, t_init = LinAlgeb.get_Rt_from_homog_matrix(T_init)
    R_gt, t_gt = LinAlgeb.get_Rt_from_homog_matrix(T_gt)
    R_stop, t_stop = LinAlgeb.get_Rt_from_homog_matrix(T_stop)
    t_norm = float(LinAlgeb.pose_distance(t_gt, t_init))
    R_error = float(LinAlgeb.rotation_diff(R_gt, R_stop))
    t_error = float(LinAlgeb.normalize_t(LinAlgeb.pose_distance(t_gt, t_stop), t_norm)) if np.isfinite(t_norm) and t_norm > 0 else np.nan

    # Time from first saved timestamp to the same stopping iteration.
    timestamps = np.asarray([infos[it][6] for it in iterations[:stop_position + 1]], dtype=float)
    elapsed = float(timestamps[-1] - timestamps[0]) if np.isfinite(timestamps).all() and np.all(np.diff(timestamps) >= 0) else np.nan

    result = {"status": status, "stop_itr": stop_itr, "R_diff_last_itr_deg": R_error,
              "t_diff_last_itr_norm": t_error, "total_time": elapsed}
    text = "\n".join(f"{key} = {value}" for key, value in result.items())
    output_dir = case_path / "results2"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.txt").write_text(text + "\n", encoding="utf-8")
    print(f"\n{scene_name} L{level} case{case_nbr}_{variant}\n{text}")
    return result







"""
def compute_final_results(
    base_dir,
    scene_names,
    parent_case_nbrs,
    levels,
    test_nbrs,
    variants,
    metrics_list=METRICS,
    out_dir=None,
    ignore_specific_cases=False,
):
    base_dir = Path(base_dir)
    out_dir = Path(out_dir) if out_dir else base_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    excluded_cases = {
        ("livingroom", 4, 1),
        ("livingroom", 4, 2),
        ("thehouse", 3, 2),
        ("thehouse", 4, 2),
    }

    for variant in variants:
        # Init has no timing information.
        variant_metrics = [
            key
            for key in metrics_list
            if not (
                variant.casefold() == "init"
                and any(
                    word in key.casefold()
                    for word in ("time", "duration", "elapsed")
                )
            )
        ]

        level_groups = {
            lvl: _new_result_group(variant_metrics)
            for lvl in levels
        }

        for scene_name in scene_names:
            for parent_nbr in parent_case_nbrs:
                parent_case_path = (
                    base_dir
                    / scene_name
                    / f"{scene_name}_case{parent_nbr}"
                )

                for lvl in levels:
                    for case_nbr in test_nbrs:
                        case_path = (
                            parent_case_path
                            / f"level_{lvl}"
                            / f"case_{case_nbr}_{variant}"
                        )

                        case_id = (
                            scene_name.casefold(),
                            int(lvl),
                            int(case_nbr),
                        )

                        if (
                            ignore_specific_cases
                            and case_id in excluded_cases
                        ):
                            print(f"[ignore] excluded case: {case_path}")
                            continue

                        if not case_path.is_dir():
                            print(f"[ignore] missing case: {case_path}")
                            continue

                        results_dir = case_path / "results2"
                        if not results_dir.is_dir():
                            results_dir = case_path / "results"

                        if not results_dir.is_dir():
                            print(
                                f"[ignore] missing results folder: "
                                f"{results_dir}"
                            )
                            continue

                        # errors.txt has no effect on classification.
                        entries = [
                            entry
                            for entry in results_dir.iterdir()
                            if entry.name != "errors.txt"
                        ]

                        if not entries:
                            print(
                                f"[ignore] empty results folder: "
                                f"{results_dir}"
                            )
                            continue

                        results_txt = results_dir / "results.txt"

                        # Only results.txt (ignoring errors.txt) means failed.
                        if (
                            len(entries) == 1
                            and entries[0].is_file()
                            and entries[0].name == "results.txt"
                        ):
                            level_groups[lvl]["failed"] += 1
                            print(
                                f"[failed] {scene_name} L{lvl} "
                                f"case{case_nbr} {variant}"
                            )
                            continue

                        level_groups[lvl]["converged"] += 1
                        print(
                            f"[converged] {scene_name} L{lvl} "
                            f"case{case_nbr} {variant}"
                        )

                        if not results_txt.is_file():
                            print(f"[skip metrics] missing {results_txt}")
                            continue

                        case_metrics = load_results(
                            results_txt,
                            metrics_list=variant_metrics,
                        )

                        for key in variant_metrics:
                            if key in case_metrics:
                                level_groups[lvl]["metrics"][key].append(
                                    case_metrics[key]
                                )

        # Combine all included levels.
        all_levels = _new_result_group(variant_metrics)

        for lvl in levels:
            group = level_groups[lvl]
            all_levels["converged"] += group["converged"]
            all_levels["failed"] += group["failed"]

            for key in variant_metrics:
                all_levels["metrics"][key].extend(
                    group["metrics"][key]
                )

        out_path = out_dir / f"{variant}_results.txt"

        with open(out_path, "w") as file:
            file.write(
                f"============== {variant.upper()} RESULTS: "
                f"ALL SCENES ==============\n"
            )

            _write_result_group(
                file,
                "all levels",
                all_levels,
                variant_metrics,
            )

            for lvl in levels:
                file.write(
                    f"\n\n============== LEVEL {lvl} ==============\n"
                )
                _write_result_group(
                    file,
                    f"level_{lvl}",
                    level_groups[lvl],
                    variant_metrics,
                )

        print(
            f"[{variant}] "
            f"{all_levels['converged']} converged, "
            f"{all_levels['failed']} failed -> {out_path}"
        )
"""





def compute_final_results(base_dir, scene_names, parent_case_nbrs, levels, test_nbrs, variants, metrics_list=None, out_dir=None, ignore_specific_cases=False):
    """
    Aggregate mean, population standard deviation, and median across valid cases.
    Only explicit status='converged' counts as success; stagnation/neither count as failures.
    Metrics include successes and failures. Missing/nonfinite values are excluded per metric.
    Save one summary file per representation, containing overall and per-level results.
    Return the aggregated groups.
    """
    from pathlib import Path
    import numpy as np

    if metrics_list is None:
        metrics_list = ["total_time", "R_diff_last_itr_deg", "t_diff_last_itr_norm"]

    metrics_list = list(metrics_list)
    base_dir = Path(base_dir)
    out_dir = Path(out_dir) if out_dir is not None else base_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    scene_names, parent_case_nbrs = list(scene_names), list(parent_case_nbrs)
    levels, test_nbrs, variants = list(levels), list(test_nbrs), list(variants)

    excluded_cases = {("livingroom", 4, 1), ("livingroom", 4, 2), ("thehouse", 3, 2), ("thehouse", 4, 2)}
    valid_statuses = {"converged", "stagnation", "neither_conv_stag"}
    aggregated = {}

    def new_group():
        return {"converged": 0, "failed": 0, "metrics": {key: [] for key in metrics_list}}

    def write_group(file, title, group):
        converged, failed = group["converged"], group["failed"]
        total = converged + failed
        success = 100.0 * converged / total if total else None

        file.write(f"\n----------- {title} -------------\n")
        file.write(f"number_converged_cases = {converged}\n")
        file.write(f"number_failed_cases = {failed}\n")
        file.write(f"success_percentage = {success:.3f}%\n" if success is not None else "success_percentage = unavailable\n")
        file.write("\n----------- ibvs infos -------------\n")

        for key in metrics_list:
            values = np.asarray(group["metrics"][key], dtype=float)
            file.write(f"{key}_count = {values.size}\n")
            if values.size:
                file.write(f"{key} = {values.mean():.3f} ± {values.std(ddof=0):.3f}\n")
                file.write(f"{key}_median = {np.median(values):.3f}\n")
            else:
                file.write(f"{key} = unavailable\n")
                file.write(f"{key}_median = unavailable\n")

    for variant in variants:
        level_groups = {level: new_group() for level in levels}

        for scene_name in scene_names:
            for parent_nbr in parent_case_nbrs:
                parent_path = base_dir / scene_name / f"{scene_name}_case{parent_nbr}"

                for level in levels:
                    for case_nbr in test_nbrs:
                        case_path = parent_path / f"level_{level}" / f"case_{case_nbr}_{variant}"
                        case_id = (scene_name.casefold(), int(level), int(case_nbr))

                        if ignore_specific_cases and case_id in excluded_cases:
                            print(f"[ignore] excluded case: {case_path}")
                            continue

                        if not case_path.is_dir():
                            print(f"[ignore] missing case: {case_path}")
                            continue

                        # Prefer current results; fall back only if results2/results.txt is absent.
                        results_txt = case_path / "results2" / "results.txt"
                        if not results_txt.is_file():
                            results_txt = case_path / "results" / "results.txt"

                        if not results_txt.is_file():
                            print(f"[ignore] missing results.txt: {case_path}")
                            continue

                        try:
                            values = {}
                            for line in results_txt.read_text(encoding="utf-8").splitlines():
                                key, separator, value = line.partition("=")
                                if separator:
                                    values[key.strip()] = value.strip()
                        except Exception as exc:
                            print(f"[ignore] unreadable {results_txt}: {exc}")
                            continue

                        status = values.get("status")
                        if status not in valid_statuses:
                            print(f"[ignore] missing/unknown status in {results_txt}; reprocess this case")
                            continue

                        classification = "converged" if status == "converged" else "failed"
                        group = level_groups[level]
                        group[classification] += 1
                        print(f"[{classification}] {scene_name} L{level} case{case_nbr} {variant}")

                        # Collect metrics from both converged and failed cases, including init time.
                        for key in metrics_list:
                            try:
                                value = float(values[key])
                                if np.isfinite(value):
                                    group["metrics"][key].append(value)
                                else:
                                    print(f"[skip metric] nonfinite {key}: {case_path}")
                            except (KeyError, TypeError, ValueError):
                                print(f"[skip metric] missing/invalid {key}: {case_path}")

        # Pool individual case values, rather than averaging level averages.
        all_levels = new_group()
        for group in level_groups.values():
            all_levels["converged"] += group["converged"]
            all_levels["failed"] += group["failed"]
            for key in metrics_list:
                all_levels["metrics"][key].extend(group["metrics"][key])

        out_path = out_dir / f"{variant}_results.txt"
        with out_path.open("w", encoding="utf-8") as file:
            file.write(f"============== {variant.upper()} RESULTS: ALL SCENES ==============\n")
            file.write("Statistics include converged and failed runs; total_time is in seconds.\n")
            write_group(file, "all levels", all_levels)

            for level in levels:
                file.write(f"\n\n============== LEVEL {level} ==============\n")
                write_group(file, f"level_{level}", level_groups[level])

        aggregated[variant] = {"all_levels": all_levels, "levels": level_groups}
        print(f"[{variant}] {all_levels['converged']} converged, {all_levels['failed']} failed -> {out_path}")

    return aggregated



# =========================================================================
# MAIN LOOP
# =========================================================================


def main():
    
    from pathlib import Path

    BASE_DIR = Path("/home/user/Bureau/visual_navigation/IBVS_CODE/my_results/online_ibvs_test")
    SCENE_NAMES = ["playroom", "livingroom", "thehouse"] 
    PARENT_CASE_NBRS = [1]      # the 'scene_name'_case1 / case2 / case3 folders
    LEVELS = [1, 2, 3]
    TEST_NBRS = [1, 2]
    VARIANTS = ["init", "gs", "mesh", "cloud"] 

    #TEST_NBRS = [1, 4, 6, 12, 18, 19, 21, 25, 31, 32, 34, 38, 42, 46, 49]


    #create_ibvs_audit_csv(BASE_DIR)
    #return

    """
    save_mesh_cloud_comparison(
        BASE_DIR,
        SCENE_NAMES,
        PARENT_CASE_NBRS,
        LEVELS,
        TEST_NBRS)
    return
    """


    # IBVS nd des img results for each case_______________________________________________________
    """
    for scene_name in SCENE_NAMES:
        for parent_nbr in PARENT_CASE_NBRS:
            parent_case_path = BASE_DIR / scene_name / f"{scene_name}_case{parent_nbr}"

            if not parent_case_path.is_dir():
                print(f"[skip] missing parent case: {parent_case_path}")
                continue

            for lvl in LEVELS:
                for case_nbr in TEST_NBRS:
                    for variant in VARIANTS:
                        case_folder = f"case_{case_nbr}_{variant}"
                        case_path = parent_case_path / f"level_{lvl}" / case_folder

                        if not case_path.is_dir():
                            print(f"[skip] missing case: {case_path}")
                            continue

                        process_case(str(case_path), scene_name, case_nbr, variant=variant, level=lvl, parent_case=parent_nbr)    
    return
    """






    # Compa results for the 3 representations_________________________________________________________

    """
    # Cloud/Mesh/3DGS comparison plots
    for scene_name in SCENE_NAMES:
        for parent_nbr in PARENT_CASE_NBRS:
            for lvl in LEVELS:
                for case_nbr in TEST_NBRS:
                    save_representation_comparison_plots(
                        base_dir=BASE_DIR,
                        scene_name=scene_name,
                        parent_nbr=parent_nbr,
                        lvl=lvl,
                        case_nbr=case_nbr, 
                        xlim=(0, 1600), linear_ylim=(-0.35, 0.35), angular_ylim=(-0.065, 0.065))
    return            
    """



    # GS renderings compa_________________________________________________________
    
    """
    OUT_DIR = Path(BASE_DIR) / "gs2_renders_comparison"   # change to your output path
    for scene_name in SCENE_NAMES:
        for parent_nbr in PARENT_CASE_NBRS:
            for lvl in LEVELS:
                for case_nbr in TEST_NBRS:
                    save_gs2_renders_comparison(
                        BASE_DIR, OUT_DIR, scene_name, parent_nbr, lvl, case_nbr)
    """
    
    # step 2: metrics from the saved imgs (fast, rerun as often as you want)
    """
    compute_renders_metrics(OUT_DIR, SCENE_NAMES, PARENT_CASE_NBRS, LEVELS, TEST_NBRS, variants=("old", "gs"))
    return
    """



    # showing the 3D trajectories for GS !! __________________________________________________
    """
    show_all_scenes_trajectories(BASE_DIR, SCENE_NAMES, parent_nbr=1,
                         levels=[1, 2, 3, 4], test_nbrs=[1, 2],
                         align="translate", normalize=False)
    return
    """


    # Get final results across all lvls for the 4 representations  __________________________________________________
    """
    compute_final_results(
    BASE_DIR,
    SCENE_NAMES,
    PARENT_CASE_NBRS,
    LEVELS,
    TEST_NBRS,
    VARIANTS,
    ignore_specific_cases=True)
    
    return
    """

    #"""
    results = compute_final_results(
    base_dir="/home/user/Bureau/visual_navigation/IBVS_CODE/my_results/online_ibvs_test",
    scene_names=["playroom", "livingroom", "thehouse"],
    parent_case_nbrs=[1],
    levels=[1, 2, 3, 4],
    test_nbrs=[1, 2],
    variants=["init", "gs", "mesh", "cloud"],
    ignore_specific_cases=False)
    #"""

if __name__ == "__main__":
    main()











