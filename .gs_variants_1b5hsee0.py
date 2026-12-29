import math
import os
import re
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List
import multiprocessing as mp
import traceback 
import torch
import cv2
import emoji
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import queue  
import pycolmap
import gc, torch
from plyfile import PlyData
from skimage.metrics import structural_similarity as ssim
from wcwidth import wcswidth

from utils.gaussians_handling import GaussiansHandling
from utils.ibvs_tools import IbvsTools
from utils.image_handling import ImageHandling
from utils.lin_algeb import LinAlgeb
from utils.main_visualizer import MainVisualizer
from utils.scale_optimizer import ScaleOptimizer
from utils.mesh_handling import MeshHandling
from utils.my_utils import MyUtils
from utils.poses_handling import PosesHandling
from utils.incremental_tsdf import IncrementalTSDFMesher
import scripts.utils.des0.des0_tracker as tracker

from moge.model.v2 import MoGeModel as MoGeModelV2
from moge.model.v3 import MoGeModel as MoGeModelV3

# Add accelerated_features to our Python paths , so that when featx script gets executed it xill know where to find the modules
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(os.path.join(project_root, "accelerated_features"))
from modules.xfeat import XFeat 



#_________________________________________________________________________

# Main params

#"""
scene_name = 'playroom'
case_nbr = 1
CAM_W, CAM_H = 1264, 832
init_img_gs1_name = init_img_name_sfm1 = 'DSC05576.jpg'
#"""

"""
scene_name = "livingroom"
case_nbr = 1
CAM_W, CAM_H = 1557, 1038
init_img_gs1_name = init_img_name_sfm1 = "DSCF4956.JPG"
"""

"""
scene_name = "thehouse"
case_nbr = 1
CAM_W, CAM_H = 1332, 876
init_img_gs1_name = init_img_name_sfm1 = "IMG_6377.jpg"
"""

des_img_name_sfm1 = des_img_name_sfm_gs2 = gt_des_name = "des0.png"
diff_lvl = 1

# IBVS Vars
dt_ibvs = 0.03
max_ibvs_nbr_itrs_init = 10000 # stagnation detection is on
ibvs_pxl_error_conv = 0.02
lambda_gain = 0.1 
ibvs_nbr_features = 25
cossim_thresh = 0.83

# Kf vars
kf_motion_ratio = 0.03    # 3% of img_W
kf_motion_nbr_features = 100
pxl_err_to_morekf = 0.1 # ibvs err to make kf selection more frequent
new_kf_motion_ratio = 0.005 # 0.5% of img_W 


# GS Vars
gs_nbr_itrs = 300
gs_nbr_itrs2 = 100
pose_refi_itrs = 50
last_2_kfs_weight = 4
des_refi_itrs = 250
pxl_err_to_refi = 0.1 # ibvs err to apply des0 refinement


# Moge vars
moge_model_reso_lvl = 1
moge_depth_edge_threshold = 0.02

# Some configs
np.set_printoptions(precision=2, suppress=False)
xfeat = XFeat()
_xfeat = None


# Main paths
main_test_path = "/home/user/Bureau/visual_navigation/IBVS_CODE/my_results/online_ibvs_test"
case_test_path = f"{main_test_path}/{scene_name}/{scene_name}_case{case_nbr}"
parent_case_test_path = f"{main_test_path}/{scene_name}/{scene_name}_case{case_nbr}"
# GS1 paths
gs1_sfm_path = f"{main_test_path}/{scene_name}/real_scene/sfm_{scene_name}"
gs1_ply_path = f"{main_test_path}/{scene_name}/real_scene/{scene_name}.ply"
gs1_sfm_aligned_path = f"{parent_case_test_path}/gs1_sfm_aligned"
# Main paths
des_imgs_path = f"{case_test_path}/desired_imgs"
keyframes_path = f"{case_test_path}/keyframes"
sfm_path = f"{case_test_path}/sfm"
gs2s_dir_path = f"{case_test_path}/gs2s"
pre_matches_frames_path = f"{case_test_path}/pre_des_ibvs_matches"
matches_frames_path = f"{case_test_path}/ibvs_frames"
configs_path = f"{case_test_path}/configs.txt"
results_txt_file = f"{case_test_path}/results.txt"
# Saved elmnts path
moge_path = f"{case_test_path}/init_moges.ply"
init_des_trans_npy_path = f"{case_test_path}/init_des_trans.npy"
des_masks_path = f"{case_test_path}/desired_imgs/des_masks.npy"
# Saved results path
des0_ibvs_infos_npy_path = f"{case_test_path}/des0_ibvs_infos.npy"  
desGT_ibvs_infos_npy_path = f"{case_test_path}/desGT_ibvs_infos.npy"  
ibvs_infos_npy_path = f"{case_test_path}/ibvs_infos.npy"
des_depths_npy_path = f"{case_test_path}/des_depths.npy"
ibvs_frame_depths_npy_path = f"{case_test_path}/ibvs_frame_depths.npy"
# GS_inria_path for training
gs_inria_path = "gaussian_splatting2"
inria_saved_ply_path = f"{case_test_path}/gs2s/inria_output/point_cloud/iteration_{gs_nbr_itrs}/point_cloud.ply"




def get_xfeat_model():
    global _xfeat
    if _xfeat is None:
        _xfeat = XFeat()
    return _xfeat




def get_xfeat_kpts(img, xfeat_model, max_kpts=99999) :
    tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
    tensor = tensor.unsqueeze(0)  # (1,3,H,W)
    out = xfeat_model.detectAndCompute(tensor, top_k=max_kpts)[0]
    kpts = out['keypoints']
    desc = out['descriptors']
    return  kpts, desc









 
MSG_WIDTH  = 67
NUM_WIDTH  = 10
TIME_WIDTH = 14
 
def _display_width(text: str) -> int:
    """Return true terminal display width, correctly handling emojis and wide chars."""
    cleaned = emoji.replace_emoji(text, replace="__")  # each emoji -> 2-wide placeholder
    w = wcswidth(cleaned)
    return w if w >= 0 else len(cleaned)
 
 
def _pad(text: str, width: int) -> str:
    """Pad text to a fixed display width."""
    padding = width - _display_width(text)
    return text + " " * max(padding, 0)
 
 
def _fmt_time(t: float) -> str:
    """Convert a time.time() float to HH:MM:SS.mmm format."""
    dt = datetime.fromtimestamp(t)
    return dt.strftime("%H:%M:%S.") + f"{dt.microsecond // 1000:03d}"




 
def log_to_table(message: str, source: str, dt = 0, file_path = None):

    if file_path is None:
        file_path = results_txt_file


    MSG_WIDTH  = 55
    NUM_WIDTH  = 10
    TIME_WIDTH = 14
 
    SEP = ("+" + "-" * MSG_WIDTH
         + "+" + "-" * MSG_WIDTH
         + "+" + "-" * NUM_WIDTH
         + "+" + "-" * TIME_WIDTH + "+\n")
    BLANK = " " * MSG_WIDTH
 
    dt_str   = f"{dt:.3f}"
    time_str = _fmt_time(time.time())
 
    if not os.path.exists(file_path):
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(SEP)
            f.write(
                f"|{_pad('  IBVS', MSG_WIDTH)}"
                f"|{_pad('  GS', MSG_WIDTH)}"
                f"|{_pad('  DT', NUM_WIDTH)}"
                f"|{_pad('  TIME', TIME_WIDTH)}|\n"
            )
            f.write(SEP)
 
    src = source.strip().lower()
    if src == "ibvs":
        row = (f"|{_pad(' ' + message, MSG_WIDTH)}"
               f"|{BLANK}"
               f"|{_pad(' ' + dt_str, NUM_WIDTH)}"
               f"|{_pad(' ' + time_str, TIME_WIDTH)}|\n")
    elif src == "gs":
        row = (f"|{BLANK}"
               f"|{_pad(' ' + message, MSG_WIDTH)}"
               f"|{_pad(' ' + dt_str, NUM_WIDTH)}"
               f"|{_pad(' ' + time_str, TIME_WIDTH)}|\n")
    else:
        raise ValueError("source must be 'ibvs' or 'gs'")
 
    with open(file_path, "a", encoding="utf-8") as f:
        f.write(row)
        f.write(SEP)













def getposefrmibvs(ibvs_npy_path, itr_nbr):

    ibvs_dict = np.load(ibvs_npy_path, allow_pickle=True).item()

    if itr_nbr not in ibvs_dict:
        raise KeyError(f"Iteration {itr_nbr} not found in '{ibvs_npy_path}'.")

    ibvs_infos = ibvs_dict[itr_nbr]
    cur_pose_gs1 = ibvs_infos[-1]

    return cur_pose_gs1







def dyna_ibvs(gaussians, intrins_gs1, init_pose_gs1, des_img, des_img_mask, gt_des_pose_gs1, case_path) :

    try: 
        ibvs_tools = IbvsTools(CAM_W, CAM_H)    
        cur_pose_gs1 = init_pose_gs1
        norm_of_error = None

        best_median_error = None
        last_progress_count = 0
        pxl_errors = []
        convergence_count = 0

        # keyframe params
        cossim_thresh = 0.83
        lambda_gain = 0.1
        ibvs_nbr_features = 25
        i = 0

        ibvs_matches_path= f"{case_path}/ibvs_frames"
        des_ibvs_infos_npy_path = f"{case_path}/ibvs_infos.npy"


        # get des kpts once (des_img doesn't change in this loop)
        xfeat_model = get_xfeat_model()
        des_kpts, des_desc = get_xfeat_kpts(des_img, xfeat_model)
        dists_des = None

        for i in range(max_ibvs_nbr_itrs_init) :    

            # Render new cur_gs_pic and get its depthmap
            cur_gs1_img, cur_gs1_depth_map = GaussiansHandling.render_gs_pic(*gaussians, T=cur_pose_gs1, K=intrins_gs1, W=CAM_W, H=CAM_H)

            # 1 - Match cur_gs1_img with des_img, only each x iterations (reused in between)
            matches_cur, matches_des, _, dists_des = ibvs_tools.filtered_matching(cur_gs1_img, des_img, max_matches=ibvs_nbr_features, mask2=des_img_mask, min_cossim=cossim_thresh, img2_kpts=des_kpts, img2_desc=des_desc, img2_dist=dists_des)

            # Important: pixel indices must be integers before depth-map indexing.
            matches_cur = matches_cur.astype(np.int32)
            matches_des = matches_des.astype(np.int32)

            if len(matches_cur) < 4:
                raise Exception(
                    f"Only {len(matches_cur)} matches are available.")

            Ss_star = ibvs_tools.get_Ss_from_uv(matches_des)
            Ss_cur = ibvs_tools.get_Ss_from_uv(matches_cur)
            Ss_Z_cur = ibvs_tools.get_feats_depth(matches_cur, cur_gs1_depth_map)

            # 3 - Get the error
            errors = ibvs_tools.getting_errors(Ss_cur, Ss_star)
            errors = np.asarray(errors, dtype=float).reshape(-1)
            norm_of_error = np.linalg.norm(errors)
            pxl_error = norm_of_error
            pxl_errors.append(pxl_error)
            pose_error = LinAlgeb.pose_distance(cur_pose_gs1, gt_des_pose_gs1)  

            # 4 - Get the intr matrix & its pseudo_inv 
            L = ibvs_tools.get_interaction_matrix(len(matches_cur), Ss_cur, Ss_Z_cur, 1)
            L_psinv = ibvs_tools.get_inter_mat_pseudo_inverse(L)

            # 5 - Get V from control law
            V = - lambda_gain * (L_psinv @ errors)  
           
            # 6 - Update cur_cam_pose and update visualization
            cur_pose_gs1 = ibvs_tools.update_cam_pose(cur_pose_gs1, V, dt_ibvs)
 
            # Save the infos of each ibvs iteration : 2d_err, condit_nbr, V, matches, pose_in_glbl_gs
            ibvs_infos = [norm_of_error, pose_error, LinAlgeb.get_mat_condition_number(L), V, [matches_cur, matches_des],cur_pose_gs1, time.time()]
            MyUtils.save_arrays_to_npy(des_ibvs_infos_npy_path, i, ibvs_infos)

            
            if (i % 50) == 0 :
                print(f"IBVS iter {i} / 2D error : {norm_of_error}")
                cur_mtch_gs_img = ImageHandling.draw_matches(matches_cur, matches_des, cur_gs1_img, des_img)
                ImageHandling.save_img(cur_mtch_gs_img, i, ibvs_matches_path)   
                MyUtils.cleanup()


            # Check convergance if 3 successive itrs are below trshhld
            if pxl_error < ibvs_pxl_error_conv:
                convergence_count += 1
            else:
                convergence_count = 0
            if convergence_count >= 3:
                print("converged !!")
                return
            
            # Stop when the best median error has not improved by at least 2% over 1,500 iterations
            n_errors = len(pxl_errors)
            # we calculate the median error for every last 50 iters
            if n_errors >= 50 and n_errors % 50 == 0:
                median_error = float(np.median(pxl_errors[-50:]))
                print(f"median={median_error:.5f} best={best_median_error} since_progress={n_errors - last_progress_count}")

                # if this median is 2% better than last ier we set it as best median
                if (best_median_error is None
                        or median_error < best_median_error * 0.98):
                    best_median_error = median_error
                    last_progress_count = n_errors

                # if more 1K iterations executed without no median update we stop    
                elif n_errors - last_progress_count >= 1500:
                    msg = f"🔵{i}- IBVS Stagnation detected"
                    save_case_error(case_path, "ibvs_loop", msg)
                    print(msg)
                    return

    except KeyboardInterrupt:
            print("\nCtrl+C detected, exiting loop cleanly.")
            MyUtils.cleanup()

    


def type_configs_on_txt(config_txt_path):
    with open(config_txt_path, "a") as f:
        f.write("\n\n# Camera & init img\n")
        f.write(f"CAM_W = {CAM_W}\n")
        f.write(f"CAM_H = {CAM_H}\n")
        f.write(f'init_img_gs1_name = "{init_img_gs1_name}"\n')

        f.write("\n# IBVS Vars\n")
        f.write(f"lambda_gain = {lambda_gain}\n")
        f.write(f"dt_ibvs = {dt_ibvs}\n")
        f.write(f"ibvs_nbr_features = {ibvs_nbr_features}\n")
        f.write(f"max_ibvs_nbr_itrs_init = {max_ibvs_nbr_itrs_init}\n")
        f.write(f"ibvs_pxl_error_conv = {ibvs_pxl_error_conv}\n")
        f.write(f"cossim_thresh = {cossim_thresh}\n")

        f.write("\n# Kf vars\n")
        f.write(f"kf_motion_ratio = {kf_motion_ratio}\n")
        f.write(f"kf_motion_nbr_features = {kf_motion_nbr_features}\n")
        f.write(f"pxl_err_to_morekf = {pxl_err_to_morekf}\n")
        f.write(f"new_kf_motion_ratio = {new_kf_motion_ratio}\n")

        f.write("\n# GS vars\n")
        f.write(f"gs_nbr_itrs_refi1 = {gs_nbr_itrs}\n")
        f.write(f"gs_nbr_itrs = {gs_nbr_itrs2}\n")
        f.write(f"nbr_itrs_for_kf_pose_refi = {pose_refi_itrs}\n")
        f.write(f"last_2_kfs_weight = {last_2_kfs_weight}\n")
        f.write(f"nbr_itrs_during_des0_pose_refi = {des_refi_itrs}\n")
        f.write(f"ibvs_pxl_err_to_apply_des0_refi = {pxl_err_to_refi}\n")

        f.write("\n# Moge vars\n")
        f.write(f"moge_model_reso_lvl = {moge_model_reso_lvl}\n")
        f.write(f"moge_depth_edge_threshold = {moge_depth_edge_threshold}\n")






def get_matched_features(kpts_img1, desc_img1, kpts_img2, desc_img2) :
    idxs0, idxs1 = xfeat.match(desc_img1, desc_img2)
    matches_img1 = kpts_img1[idxs0].detach().cpu().numpy()
    matches_img2 = kpts_img2[idxs1].detach().cpu().numpy()    
    return matches_img1, matches_img2






def filter_points(points_3d, colors, mask) : 

    points_3d_flat = points_3d.reshape(-1, 3) # turning H,W,3 to H*W,3
    colors_flat = colors.reshape(-1, 3).astype(np.float64)
    mask_flat = mask.reshape(-1)  #turning H,W,1 to H*W,1

    filtered_moge_colors = colors_flat[mask_flat]
    filtered_moge_points = points_3d_flat[mask_flat]

    return filtered_moge_points, filtered_moge_colors






def get_inter_mat_pseudo_inverse(intr_mat):

    # make sure the intr matrix got N,2,6 shape
    intr_mat = np.asarray(intr_mat, dtype=float)
    if intr_mat.ndim != 3 or intr_mat.shape[1:] != (2, 6):
        raise ValueError(f"intr_mat must have shape (N,2,6), got {intr_mat.shape}")

    # Flatten to 2D (2N x 6), so we can calc pseudo inv
    N = intr_mat.shape[0]
    L_stack = intr_mat.reshape(2*N, 6)

    # Compute Moore-Penrose pseudo-inverse
    pseudo_intr_mat = np.linalg.pinv(L_stack)  # shape (6 x 2N)

    return pseudo_intr_mat







def validate_keyframe(last_kf_kpts, last_kf_desc, cur_kpts, cur_desc, xfeat, ibvs_itr_nbr, kf_motion_nbr_features=100, motion_thresh_ratio=0.03):
    """
    Decide whether the current frame is sufficiently far from the last keyframe.

    Current features are reused from the IBVS matching, avoiding another
    XFeat feature extraction.
    """

    # Match cached last-keyframe descriptors with current descriptors
    idxs_last, idxs_cur = xfeat.match(last_kf_desc, cur_desc, min_cossim=0.835)

    pts_last = last_kf_kpts[idxs_last].detach().cpu().numpy()
    pts_cur = cur_kpts[idxs_cur].detach().cpu().numpy()

    if len(pts_last) < 10:
        return False

    # The returned matches are not necessarily ordered by quality
    if len(pts_last) > kf_motion_nbr_features:
        selected = np.linspace(0, len(pts_last) - 1, kf_motion_nbr_features, dtype=np.int32)
        pts_last = pts_last[selected]
        pts_cur = pts_cur[selected]

    # Robust image-space displacement relative to the last keyframe
    displacements = np.linalg.norm(pts_cur - pts_last, axis=1)
    median_displacement = np.median(displacements)
    motion_ratio = median_displacement / CAM_W

    print(f"🔵-{ibvs_itr_nbr} KF motion: {motion_ratio:.3%}")

    return motion_ratio > motion_thresh_ratio













def local_cloud_loop(shared, stop_event, kf_queue, des_img_queue, des_img_event, moge_points1_cmfrm, masked_moge_points1_cmfrm, moge_colors1, masked_moge_colors1, moge_mask1, moge_des_trans, moge_intrins, init_img, new_case_test_path):
    import queue

    # Per-stage timing helper (same style as gs loop): prints/logs the time since t0 and returns a fresh timer
    def log_stage(msg, t0):
        dt = time.time() - t0
        print(f"{msg} || {dt:.3f} s"); log_to_table(msg, "gs", dt)
        return time.time()

    try:

        # Configs ___________________________________________________________

        # Update paths
        update_case_paths(new_case_test_path)

        # Initialize variables
        des_pose_gs2 = moge_des_trans # des pose gs2 is the relative init des trans since cam_init is origin!
        i = kf_vrsn = 0
        is_last_kf = False

        # Guards
        icp_max_rot_deg = 10.0       # ICP correction bigger than this is considered a failed ICP
        icp_max_trans_ratio = 0.25   # ICP translation bigger than this ratio of the scene depth is considered a failed ICP

        # Get intrinscs and make object classes
        fx_moge = moge_intrins[0, 0]; fy_moge = moge_intrins[1, 1]; cx_moge = moge_intrins[0, 2]; cy_moge = moge_intrins[1, 2]
        mesh_handling = MeshHandling(CAM_W, CAM_H, fx_moge, fy_moge, cx_moge, cy_moge)
        ibvs_tools = IbvsTools(CAM_W, CAM_H, fx_moge, fy_moge, cx_moge, cy_moge)
        # Get fovx
        fov_x_rad = 2 * np.arctan(CAM_W / (2 * fx_moge))
        fov_x_deg = np.rad2deg(fov_x_rad)

        # Load MoGe
        _t = time.time()
        moge_model3 = MoGeModelV3.from_pretrained("microsoft/moge-3-vitl").to("cuda")
        msg = f"🟢{i}-Just Loaded Moge model"; _t = log_stage(msg, _t)

        # Init img infos as last kf infos
        init_pose_gs2 = LinAlgeb.get_eye_matrix(4)
        last_kf_pose=init_pose_gs2; last_kf_cloud_cam=moge_points1_cmfrm; last_keyframe=init_img; last_kf_moge_mask=moge_mask1
        accumulated_moge_points = masked_moge_points1_cmfrm # cam frame is world frame since cam_init is origin !
        accumulated_moge_colors = masked_moge_colors1
        accum_moge_points_o3d = MeshHandling.turn_points_to_o3d(accumulated_moge_points, accumulated_moge_colors)
        last_kf_cloud_o3d = accum_moge_points_o3d # masked cloud of the last kf (we keep it masked at every iteration)




        # Launching the cloud loop___________________________________________________________________

        while not shared["stop"] and not stop_event.is_set():
            curr_keyframe = None

            # Get Last Keyframe _____________________________________________________________________

            while True:
                try:
                    curr_keyframe_list = kf_queue.get(timeout=0.2)
                except queue.Empty:
                    break
                curr_keyframe = curr_keyframe_list[0]
                is_last_kf = is_last_kf or curr_keyframe_list[2]
                kf_vrsn += 1; i += 1
                msg = f"🟢🟢{i}-Received KF{kf_vrsn}"; print(msg); log_to_table(msg, "gs")

            if curr_keyframe is None:
                continue

            # IBVS already ended (converged / stagnated / crashed), no need to do heavy work anymore
            if stop_event.is_set():
                break

            _t = time.time() # timer starts when we actually start working on this kf (not while waiting for it)



            # Estimating Keyframe pose via PnP _____________________________________

            ImageHandling.save_img(curr_keyframe, f"kf_{kf_vrsn}_1_kf", f"{new_case_test_path}/keyframes")

            # Getting 2D-3D pairs between this kf img and last kf's cloud
            matched_2ds_last_kf, matched_2ds_curr_kf, _, _ = ibvs_tools.filtered_matching(last_keyframe, curr_keyframe, max_matches= 80, mask1= last_kf_moge_mask) # we used last kf mask here so we good
            matched_img = ImageHandling.draw_matches(matched_2ds_last_kf, matched_2ds_curr_kf, last_keyframe, curr_keyframe)
            ImageHandling.save_img(matched_img, f"kf_{kf_vrsn}_3_matches", f"{new_case_test_path}/keyframes")

            # PnP always runs, even with only 4 (fallback) matches
            kf_valid = True

            if kf_valid:
                matched_3dpoints_lastkf_cam = MeshHandling.get_corresp_3d_points(matched_2ds_last_kf, last_kf_moge_mask, last_kf_cloud_cam)

                # Get the initial PnP (R,t)
                R, t, _ = PosesHandling.estimate_pose_pnp_ransac(matched_3dpoints_lastkf_cam, matched_2ds_curr_kf, moge_intrins)
                if R is None or t is None:
                    kf_valid = False
                    msg = f"🟢{i}-Skipping KF{kf_vrsn}, PnP failed"; _t = log_stage(msg, _t)

            if kf_valid:
                # Get the corresp world pose & render and save
                R_new = R.T; t_new = (-R.T @ np.asarray(t).reshape(3, 1)).ravel()
                pose_refined = LinAlgeb.get_homog_frm_rt(R_new, t_new)
                curr_kf_pose_gs2 = LinAlgeb.transform_pose(last_kf_pose, pose_refined)

                # One single render of the accum cloud at this pose: we use the image for saving and the depth for the new pixels mask
                kf_render_refined, kf_render_depth = mesh_handling.render_mesh_pic([accum_moge_points_o3d], curr_kf_pose_gs2)
                ImageHandling.save_img(kf_render_refined, f"kf_{kf_vrsn}_2_rndr_refined", f"{new_case_test_path}/keyframes")
                msg = f"🟢{i}-init pose of Kf_{kf_vrsn} via pnp + render"; _t = log_stage(msg, _t)


                # Get keyframe's Cloud ________________________________

                masked_moge_points_cam_kf, masked_moge_colors_kf, all_moge_points_cam_kf, all_moge_colors_kf, moge_mask_kf, _, _ = GaussiansHandling.get_moge_points(
                    curr_keyframe,fov_x=fov_x_deg, model_reso_lvl=moge_model_reso_lvl, depth_edge_threshold=moge_depth_edge_threshold, moge_model=moge_model3, use_fp16_bool=False)
                masked_moge_points_kf_world = LinAlgeb.transform_points_to_world(masked_moge_points_cam_kf, curr_kf_pose_gs2)
                all_moge_points_kf_world = LinAlgeb.transform_points_to_world(all_moge_points_cam_kf, curr_kf_pose_gs2)
                masked_moge_points_kf_world_o3d = MeshHandling.turn_points_to_o3d(masked_moge_points_kf_world, masked_moge_colors_kf)
                msg = f"🟢{i}-Got kf {kf_vrsn} moge cloud"; _t = log_stage(msg, _t)


                # Align it with old accum ones via ICP ____________________

                R_icp, t_icp = MeshHandling.align_clouds_icp(masked_moge_points_kf_world_o3d, last_kf_cloud_o3d)

                # Sanity check on the ICP correction: if it jumped too far we consider ICP failed and keep the PnP-based placement
                scene_depth = float(np.median(np.linalg.norm(np.asarray(masked_moge_points_cam_kf).reshape(-1, 3), axis=1)))
                rot_deg = float(np.rad2deg(np.arccos(np.clip((np.trace(np.asarray(R_icp)[:3, :3]) - 1) / 2, -1.0, 1.0))))
                trans_norm = float(np.linalg.norm(np.asarray(t_icp)[:3].ravel()))
                if rot_deg > icp_max_rot_deg or trans_norm > icp_max_trans_ratio * scene_depth:
                    print(f"!!!! ICP rejected for KF{kf_vrsn}: rot={rot_deg:.2f} deg, trans={trans_norm:.4f} (scene depth {scene_depth:.3f})")
                    R_icp = np.eye(np.asarray(R_icp).shape[0]); t_icp = np.zeros_like(np.asarray(t_icp))

                all_moge_points_kf_world = LinAlgeb.apply_rt_on_3dpoints(all_moge_points_kf_world, R_icp, t_icp)
                all_moge_points_kf_world_o3d = MeshHandling.turn_points_to_o3d(all_moge_points_kf_world, all_moge_colors_kf)
                MeshHandling.save_o3dpcd(all_moge_points_kf_world_o3d, f"{new_case_test_path}/keyframes/cloud{kf_vrsn}.ply")
                msg = f"🟢{i}-Aligned kf {kf_vrsn} cloud via ICP"; _t = log_stage(msg, _t)

                #MeshHandling.visualize_scene([accum_moge_points_o3d, all_moge_points_kf_world_o3d])

                # Get new pixels mask of the curr keyframe afte rendering accum cloud (depth rendered above) _________________________

                existing_region_mask = ImageHandling.get_mask_frm_depth(kf_render_depth)
                new_region_mask = moge_mask_kf & ~existing_region_mask

                # Get the new corresp cloud and add it to the accum cloud
                new_points_world = all_moge_points_kf_world[new_region_mask]
                new_colors = all_moge_colors_kf[new_region_mask]
                accumulated_moge_points = np.concatenate((accumulated_moge_points, new_points_world), axis=0)
                accumulated_moge_colors = np.concatenate((accumulated_moge_colors, new_colors), axis=0)
                accum_moge_points_o3d = MeshHandling.turn_points_to_o3d(accumulated_moge_points, accumulated_moge_colors)
                msg = f"🟢{i}-Added {len(new_points_world)} new points (accum: {len(accumulated_moge_points)})"; _t = log_stage(msg, _t)

                # Update last k infos for next kf pose estimation
                last_kf_cloud_cam = LinAlgeb.transform_points_to_world(all_moge_points_kf_world, np.linalg.inv(curr_kf_pose_gs2))
                last_kf_pose = curr_kf_pose_gs2
                last_keyframe = curr_keyframe
                last_kf_moge_mask = moge_mask_kf
                # keep the ICP target masked (same as the init one), edge/invalid pixels of the full cloud would pollute the next ICP
                last_kf_cloud_o3d = MeshHandling.turn_points_to_o3d(all_moge_points_kf_world[moge_mask_kf], all_moge_colors_kf[moge_mask_kf])


            # If this was the last kf we apply a DVS and update the des pose in gs2 (we always keep the dvs result)
            if is_last_kf and not stop_event.is_set():
                _t = time.time()
                des0_img = ImageHandling.load_np_img(f"{des_imgs_path}/des0.png")
                des0_mask = MyUtils.load_frst_dict_np_elmnt(des_masks_path)
                des_pose_gs2 = ibvs_tools.start_dvs_loop_o3d(accum_moge_points_o3d, mesh_handling, des_pose_gs2, des0_img, case_test_path, des0_mask, max_itrs=50)
                msg = f"🟢{i}-Applied DVS on des pose"; _t = log_stage(msg, _t)
                is_last_kf = False

            # render des img of the new accum cloud and send to servo loop
            des_img, des_depth = mesh_handling.render_mesh_pic([accum_moge_points_o3d], des_pose_gs2)
            des_mask = ImageHandling.get_mask_frm_depth(des_depth)
            ImageHandling.save_img(des_img, f"des{i}", des_imgs_path)
            des_img_queue.put([des_img, des_mask]); des_img_event.set()
            msg = f"🟢🟢{i}-Rendered new desired image"; _t = log_stage(msg, _t)

            MyUtils.save_arrays_to_npy(des_depths_npy_path, i, des_depth)
            MyUtils.cleanup()

            if stop_event.is_set():
                break

    except Exception as error:
        error_traceback = traceback.format_exc()
        print(f"Error in local_cloud_loop: {error}")
        print("[cloud] FULL TRACEBACK:")
        print(error_traceback)
        shared["stop"] = True
        stop_event.set() # the ibvs loop only listens to stop_event, so it must be set here
        save_case_error(new_case_test_path, "local_cloud_loop", error_traceback)
        MyUtils.cleanup()
        raise # so the main process sees a non-zero exit code

    finally:
        stop_event.set()
        des_img_queue.cancel_join_thread() # don't block exit on unread des images
        des_img_event.set()




def local_mesh_loop(shared, stop_event, kf_queue, des_img_queue, des_img_event, moge_points1_cmfrm, moge_colors1, moge_mask1, moge_des_trans, moge_intrins, init_img, new_case_test_path):

    import os
    import queue

    # Per-stage timing helper (same style as the other loops): prints/logs the time since t0 and returns a fresh timer
    def log_stage(msg, t0):
        dt = time.time() - t0
        print(f"{msg} || {dt:.3f} s"); log_to_table(msg, "gs", dt)
        return time.time()

    try:
        # update the paths inside this process
        # cuz this parallel process creates its own environement and didn't take into consid the changes that were done in the global_pahts (it's for an old envirnmnt)
        update_case_paths(new_case_test_path)

        curr_keyframe = None
        current_mesh = None
        init = True
        i = 0
        kf_vrsn = 0
        is_last_kf = False

        # Reject ICP corrections that are implausibly large for one keyframe.
        icp_max_rot_deg = 10.0
        icp_max_trans_ratio = 0.25

        # cam_init is the origin: the init pose is identity and the MoGe cam frame is the world frame
        init_pose_gs2 = LinAlgeb.get_eye_matrix(4)
        des_pose_gs2 = moge_des_trans

        # get the intrinsics and make the object classes
        fx_moge = moge_intrins[0, 0]; fy_moge = moge_intrins[1, 1]; cx_moge = moge_intrins[0, 2]; cy_moge = moge_intrins[1, 2]
        mesh_handling = MeshHandling(CAM_W, CAM_H, fx_moge, fy_moge, cx_moge, cy_moge)
        ibvs_tools = IbvsTools(CAM_W, CAM_H, fx_moge, fy_moge, cx_moge, cy_moge)

        # get fovx
        fov_x_rad = 2 * np.arctan(CAM_W / (2 * fx_moge))
        fov_x_deg = np.rad2deg(fov_x_rad)

        # init the last kf infos with the init img infos (used for the pose estimation of the next kf)
        last_kf_pose = init_pose_gs2
        last_kf_cloud_cam = moge_points1_cmfrm
        last_keyframe = init_img
        last_kf_moge_mask = moge_mask1
        last_kf_cloud_o3d = MeshHandling.turn_points_to_o3d(
            moge_points1_cmfrm[moge_mask1], moge_colors1[moge_mask1]
        )

        # loading moge model once in the beg
        _t = time.time()
        moge_model3 = MoGeModelV3.from_pretrained("microsoft/moge-3-vitl").to("cuda")
        msg = f"🟢{i}-Just Loaded Moge model"; _t = log_stage(msg, _t)

        # Initialize the TSD_mesher
        mesher = IncrementalTSDFMesher(
            intrinsic=moge_intrins,
            voxel_size=0.01,
            depth_min=0.05,
            depth_max=10.0, block_resolution=16, block_count=5000, device="CPU:0", pose_is_camera_to_world=True)


        while not shared["stop"] and not stop_event.is_set():
            curr_keyframe = None
            batch_last_flag = False

            # if kf_queue is empty we skip this block that loads keyframes
            while True:
                try:
                    curr_keyframe_list = kf_queue.get(timeout=0.2)
                except queue.Empty:
                    break

                curr_keyframe = curr_keyframe_list[0]
                batch_last_flag = batch_last_flag or bool(curr_keyframe_list[2])
                kf_vrsn += 1
                i += 1
                msg = f"🟢🟢{i}-Received KF{kf_vrsn}"; print(msg); log_to_table(msg, "gs")

            if curr_keyframe is None:
                continue

            is_last_kf = is_last_kf or batch_last_flag

            if stop_event.is_set():
                break

            # If this is the first keyframe, initialize the TSDF.
            if init:
                # Update vgb using init img (and extract its mesh once, it's the cached mesh used by the next steps)
                _t = time.time()
                mesher.integrate_frame(image_rgb=init_img, points_cam=moge_points1_cmfrm, moge_mask=moge_mask1, pose=init_pose_gs2)
                current_mesh = mesher.extract_mesh(extract_on_cpu=False)
                msg = f"🟢{i}-Initial TSDF integration"; _t = log_stage(msg, _t)
                init = False

            # Estimate the keyframe pose with PnP
            _t = time.time()
            ImageHandling.save_img(curr_keyframe, f"kf_{kf_vrsn}_1_kf", f"{new_case_test_path}/keyframes")

            # Do 2d matches between the last kf and the current kf and get the corresp 3ds
            matched_2ds_last_kf, matched_2ds_curr_kf, _, _ = ibvs_tools.filtered_matching(last_keyframe, curr_keyframe, max_matches=80, mask1=last_kf_moge_mask)
            matched_img = ImageHandling.draw_matches(matched_2ds_last_kf, matched_2ds_curr_kf, last_keyframe, curr_keyframe)
            ImageHandling.save_img(matched_img, f"kf_{kf_vrsn}_3_matches", f"{new_case_test_path}/keyframes")
            matched_3dpoints_lastkf_cam = MeshHandling.get_corresp_3d_points(matched_2ds_last_kf, last_kf_moge_mask, last_kf_cloud_cam)

            # Get the initial PnP (R,t) (it always runs, even with only 4 matches)
            R, t, inlier_indices = PosesHandling.estimate_pose_pnp_ransac(matched_3dpoints_lastkf_cam, matched_2ds_curr_kf, moge_intrins)
            kf_valid = R is not None and t is not None
            if not kf_valid:
                msg = f"🟢{i}-Skipping KF{kf_vrsn}, PnP failed"; _t = log_stage(msg, _t)

            if kf_valid:
                # Refine it using its inliers (only possible with enough inliers, otherwise we keep the ransac pose)
                R_refined, t_refined = R, t
                if inlier_indices is not None and len(inlier_indices) >= 6:
                    R_refined, t_refined = PosesHandling.refine_pose_pnp(matched_3dpoints_lastkf_cam, matched_2ds_curr_kf, moge_intrins, R, t, inlier_indices)
                else:
                    n_inl = 0 if inlier_indices is None else len(inlier_indices)
                    print(f"!!!! KF{kf_vrsn}: only {n_inl} PnP inliers, keeping the ransac pose without refinement")

                # Get the corresp world pose of the kf
                R_new = R_refined.T; t_new = (-R_refined.T @ np.asarray(t_refined).reshape(3, 1)).ravel()
                pose_refined = LinAlgeb.get_homog_frm_rt(R_new, t_new)
                curr_keyframe_pose_gs2 = LinAlgeb.transform_pose(last_kf_pose, pose_refined)
                msg = f"🟢{i}-PnP pose of KF{kf_vrsn}"; _t = log_stage(msg, _t)

                # Get the Kf's Pi and put it in frame
                masked_points, masked_colors, all_moge_points_cam, all_moge_colors, moge_mask, _, normals = GaussiansHandling.get_moge_points(
                    curr_keyframe, fov_x=fov_x_deg, model_reso_lvl=moge_model_reso_lvl, depth_edge_threshold=moge_depth_edge_threshold, moge_model=moge_model3, use_fp16_bool=False
                )
                all_moge_points = LinAlgeb.transform_points_to_world(all_moge_points_cam, curr_keyframe_pose_gs2)
                msg = f"🟢{i}-Got kf {kf_vrsn} moge cloud"; _t = log_stage(msg, _t)

                if stop_event.is_set():
                    break

                # Align the current cloud to the previous keyframe cloud using ICP.
                masked_points_world = LinAlgeb.transform_points_to_world(masked_points, curr_keyframe_pose_gs2)
                masked_points_world_o3d = MeshHandling.turn_points_to_o3d(masked_points_world, masked_colors)
                R_icp, t_icp = MeshHandling.align_clouds_icp(masked_points_world_o3d, last_kf_cloud_o3d)

                # Keep the PnP placement if ICP proposes an implausibly large correction.
                scene_depth = float(np.median(np.linalg.norm(np.asarray(masked_points).reshape(-1, 3), axis=1)))
                rot_deg = float(np.rad2deg(np.arccos(np.clip((np.trace(np.asarray(R_icp)[:3, :3]) - 1) / 2, -1.0, 1.0))))
                trans_norm = float(np.linalg.norm(np.asarray(t_icp)[:3].ravel()))
                if rot_deg > icp_max_rot_deg or trans_norm > icp_max_trans_ratio * scene_depth:
                    print(f"!!!! ICP rejected for KF{kf_vrsn}: rot={rot_deg:.2f} deg, trans={trans_norm:.4f} (scene depth {scene_depth:.3f})")
                    R_icp = np.eye(np.asarray(R_icp).shape[0])
                    t_icp = np.zeros_like(np.asarray(t_icp))

                all_moge_points = LinAlgeb.apply_rt_on_3dpoints(all_moge_points, R_icp, t_icp)
                all_moge_points_o3d = MeshHandling.turn_points_to_o3d(all_moge_points, all_moge_colors)
                MeshHandling.save_o3dpcd(all_moge_points_o3d, f"{new_case_test_path}/keyframes/cloud{kf_vrsn}.ply")
                all_moge_points_cam = LinAlgeb.transform_points_to_world(all_moge_points, np.linalg.inv(curr_keyframe_pose_gs2))
                msg = f"🟢{i}-Aligned KF{kf_vrsn} cloud via ICP"; _t = log_stage(msg, _t)

                # update the last kf infos for the next kf pose estimation
                last_kf_cloud_cam = all_moge_points_cam
                last_kf_pose = curr_keyframe_pose_gs2
                last_keyframe = curr_keyframe
                last_kf_moge_mask = moge_mask
                last_kf_cloud_o3d = MeshHandling.turn_points_to_o3d(
                    all_moge_points[moge_mask], all_moge_colors[moge_mask]
                )

                if stop_event.is_set():
                    break

                #_________________________ Update the vgb using the new KF + extract and update current mesh
                # current_mesh is the cached mesh extracted at the end of the previous cycle (nothing changed in the TSDF since), so no need to extract it again
                if len(current_mesh.vertices) > 0:
                    kf_render, kf_render_depth = mesh_handling.render_mesh_pic_withnoshad([current_mesh], curr_keyframe_pose_gs2)
                    existing_region_mask = ImageHandling.get_mask_frm_depth(kf_render_depth)
                else:
                    existing_region_mask = np.zeros_like(np.asarray(moge_mask, dtype=bool))

                # get mask of new txtr pixels
                new_region_mask = np.asarray(moge_mask, dtype=bool) & ~np.asarray(existing_region_mask, dtype=bool)

                mesher.integrate_frame(image_rgb=curr_keyframe, points_cam=all_moge_points_cam, moge_mask=new_region_mask, pose=curr_keyframe_pose_gs2)
                msg = f"🟢{i}-Integrated KF{kf_vrsn} in the TSDF"; _t = log_stage(msg, _t)

                current_mesh = mesher.extract_mesh(extract_on_cpu=False)
                msg = f"🟢{i}-Extracted the mesh ({len(current_mesh.vertices)} vertices)"; _t = log_stage(msg, _t)

                os.makedirs(keyframes_path, exist_ok=True)
                ply_path = f"{keyframes_path}/meshi.ply"
                o3d.io.write_triangle_mesh(ply_path, current_mesh, write_ascii=False, write_vertex_normals=True, write_vertex_colors=True)
                msg = f"🟢{i}-Saved the mesh"; _t = log_stage(msg, _t)

            # If we reached the last kf, i will update the des pose (dvs before rendering it), this only happens once with lastkf and then we set it again to false
            # (even if this kf was skipped, the mesh is still valid and the refinement kf is sent only once)
            if is_last_kf and not stop_event.is_set():
                _t = time.time()
                des0_img = ImageHandling.load_np_img(f"{des_imgs_path}/des0.png")
                des0_mask = MyUtils.load_frst_dict_np_elmnt(des_masks_path)
                des_pose_gs2 = ibvs_tools.start_dvs_loop_o3d(current_mesh, mesh_handling, des_pose_gs2, des0_img, case_test_path, des0_mask)
                is_last_kf = False
                msg = f"🟢{i}-DVS to update des pose"; _t = log_stage(msg, _t)

            # Render the new des img and send it to the servo loop (even if stop_event was set during DVS)
            if len(current_mesh.vertices) > 0:
                _t = time.time()
                des_img, des_depth = mesh_handling.render_mesh_pic_withnoshad([current_mesh], des_pose_gs2)
                des_mask = ImageHandling.get_mask_frm_depth(des_depth)
                ImageHandling.save_img(des_img, f"des{i}", des_imgs_path)
                des_img_queue.put([des_img, des_mask])
                des_img_event.set()
                MyUtils.save_arrays_to_npy(des_depths_npy_path, i, des_depth)
                msg = f"🟢🟢{i}-Rendered new desired image"; _t = log_stage(msg, _t)
            else:
                print(f"🟢{i}-Skipping desired render: extracted mesh is empty")

            MyUtils.cleanup()

            if stop_event.is_set():
                break

    except Exception as e:
        error_traceback = traceback.format_exc()
        print(f"Error in local_mesh_loop: {e} !!!!!!!!!!!!!!")
        print("[mesh] FULL TRACEBACK:")
        print(error_traceback)
        shared["stop"] = True
        stop_event.set() # the ibvs loop only listens to stop_event, so it must be set here
        save_case_error(new_case_test_path, "local_mesh_loop", error_traceback)
        MyUtils.cleanup()
        raise # so the main process sees a non-zero exit code

    finally:
        stop_event.set()
        des_img_queue.cancel_join_thread() # don't block exit on unread des images
        des_img_event.set()






def local_gs_loop(shared, stop_event, kf_queue, des_img_queue, des_img_event, moge_points1_cmfrm, moge_colors1, moge_mask1, moge_normals1, moge_des_trans, moge_intrins, init_img, new_case_test_path):
    import queue

    try:
        # Update the paths inside this process (a parallel process does not inherit later changes to the globals)
        update_case_paths(new_case_test_path)
        gs_results_path = f"{new_case_test_path}/results/"
        #gs_refi_path = f"{new_case_test_path}/results/gs_refi"

        # Init Vars
        gs_nbr_itrs = 300
        gs_nbr_itrs2 = 100
        pose_refi_itrs = 50
        last_2_kfs_weight = 4
        des_refi_itrs = 250

        i = kf_vrsn  = 0
        init = True
        is_last_kf = False
        poses_dict = {}; kf_names = []
        init_img_name = "init_img.png"
        des0_img = ImageHandling.load_np_img(f"{des_imgs_path}/des0.png")
        des0_mask = MyUtils.load_frst_dict_np_elmnt(des_masks_path)
                
        # cam_init is the origin, so the init pose is identity and the MoGe cam frame IS the world (gs2) frame.
        init_pose_gs2 = LinAlgeb.get_eye_matrix(4)
        des_pose_gs2 = moge_des_trans
        moge_points1 = moge_points1_cmfrm
        poses_dict[init_img_name] = init_pose_gs2
        ImageHandling.save_img(init_img, f"init_img", keyframes_path)
        #moge_points1_o3d = MeshHandling.turn_points_to_o3d(moge_points1, moge_colors1)

        # Intrinsics and helper objects
        fx_moge = moge_intrins[0, 0]; fy_moge = moge_intrins[1, 1]; cx_moge = moge_intrins[0, 2]; cy_moge = moge_intrins[1, 2]
        intrins_gs2 = GaussiansHandling.turn_cam_matrix_to_gsplat_format(moge_intrins)
        mesh_handling = MeshHandling(CAM_W, CAM_H, fx_moge, fy_moge, cx_moge, cy_moge)
        ibvs_tools = IbvsTools(CAM_W, CAM_H, fx_moge, fy_moge, cx_moge, cy_moge)
        fov_x_rad = 2 * np.arctan(CAM_W / (2 * fx_moge))
        fov_x_deg = np.rad2deg(fov_x_rad)

        # Load the MoGe model once at the beginning.
        _t = time.time()
        moge_model3 = MoGeModelV3.from_pretrained("microsoft/moge-3-vitl").to("cuda")        
        msg = f"🟢{i}-Just Loaded Moge model"; dt = time.time() - _t; print(f"{msg} || {dt:.3f} s"); log_to_table(msg, "gs", dt)

        # Last-kf infos used for PnP pose estimation (init image is the first "last kf")
        last_kf_pose = init_pose_gs2
        last_kf_cloud_cam = moge_points1_cmfrm
        last_keyframe = init_img
        last_kf_moge_mask = moge_mask1

        while not shared["stop"] and not stop_event.is_set():
            curr_keyframe = None

            # Get the latest keyframe (drain the queue, keep the newest)
            while True:
                try:
                    curr_keyframe_list = kf_queue.get(timeout=0.2)
                except queue.Empty:
                    break
                curr_keyframe = curr_keyframe_list[0]
                is_last_kf = is_last_kf or curr_keyframe_list[2]
                kf_vrsn += 1
                i += 1
                msg = f"🟢🟢{i}-Received KF{kf_vrsn}"; print(msg); log_to_table(msg, "gs"); _t = time.time()

            if curr_keyframe is None:
                continue


            # We init GS using P0 for the init keyframe____________________

            if init:
                # Turn img to gaussians based on txtr                    
                _, txtr_mask = ImageHandling.compute_texturemap_and_mask(init_img, threshold=0.08)
                local_gaussians = GaussiansHandling.turn_image_to_gaussians(init_img, moge_points1, moge_mask1, txtr_mask, moge_colors1)
                msg = f"🟢{i}-Init gaussians from P0"; dt = time.time() - _t; print(msg); log_to_table(msg, "gs", dt)   

            
            # Keyframe pose estimation with PnP ____________________________________

            # Init kf pose with Pnp (current keyframe X last keyframe's cloud)
            matched_2ds_last_kf, matched_2ds_curr_kf, _, _ = ibvs_tools.filtered_matching(last_keyframe, curr_keyframe, max_matches=80, mask1=last_kf_moge_mask) # 2D matches
            matched_3dpoints_lastkf_cam = MeshHandling.get_corresp_3d_points(matched_2ds_last_kf, last_kf_moge_mask, last_kf_cloud_cam) # corresp 3d points of last kf cloud
            R, t, _ = PosesHandling.estimate_pose_pnp_ransac(matched_3dpoints_lastkf_cam, matched_2ds_curr_kf, moge_intrins) # PnP R,t using the pairs
           
            # Get the kf pose in gs2 frame based on the R,t we got
            R_relative = R.T; t_relative = (-R.T @ np.asarray(t).reshape(3, 1)).ravel()
            pnp_pose_relative = LinAlgeb.get_homog_frm_rt(R_relative, t_relative)
            refined_pose_world = np.asarray(last_kf_pose, dtype=np.float64) @ pnp_pose_relative
            msg = f"🟢{i}-init pose of Kf_{kf_vrsn} via pnp"; dt = time.time() - _t; print(msg); log_to_table(msg, "gs", dt); _t = time.time()

            kf_render_pnp , _ = GaussiansHandling.render_gs_pic(*local_gaussians, refined_pose_world, intrins_gs2, CAM_W, CAM_H) # °°°°°°°
            

            # Keyframe pose refinement with diff_rendering ____________________________________
            if not init :
                refined_pose_world, _ = PosesHandling.optimize_keyframe_pose(
                initial_pose_np=refined_pose_world, frame=curr_keyframe, gaussians=local_gaussians, K=intrins_gs2, W=CAM_W, H=CAM_H, iterations=pose_refi_itrs)
                msg = f"🟢{i}-Refined pose of Kf_{kf_vrsn} via diff_rend"; dt = time.time() - _t; print(msg); log_to_table(msg, "gs", dt); _t = time.time()
                
            curr_keyframe_pose_gs2 = np.asarray(refined_pose_world, dtype=np.float64).reshape(4, 4)
            kf_name = f"keyframe{kf_vrsn}"; poses_dict[kf_name] = curr_keyframe_pose_gs2; kf_names.append(kf_name)
            kf_render_diffrntl , _ = GaussiansHandling.render_gs_pic(*local_gaussians, curr_keyframe_pose_gs2, intrins_gs2, CAM_W, CAM_H) # °°°°°°°
            ImageHandling.save_img(curr_keyframe, f"keyframe{kf_vrsn}", keyframes_path)
             

            # Get kf cloud and align it with z correction against init cloud _____________________________________
            
            # get kf moge cloud
            _, _, all_moge_points_cam, all_moge_colors, moge_mask, _, normals = GaussiansHandling.get_moge_points(
                curr_keyframe, fov_x=fov_x_deg, model_reso_lvl=moge_model_reso_lvl, depth_edge_threshold=moge_depth_edge_threshold, moge_model=moge_model3, use_fp16_bool=False)
            all_moge_points = LinAlgeb.transform_points_to_world(all_moge_points_cam, curr_keyframe_pose_gs2)


            # 2d matches between the initial image and the current keyframe, and their 3D correspondences
            matches_img1, matches_kf, _, _ = ibvs_tools.filtered_matching(init_img, curr_keyframe, max_matches=80, mask1=moge_mask1)
            matched_3d_points_img1, matched_3d_points_kf = MeshHandling.get_corresp_3d_point_matches(
                matches_img1, matches_kf, moge_mask1, moge_mask, moge_points1, all_moge_points)

            all_moge_points_o3d = MeshHandling.turn_points_to_o3d(all_moge_points, all_moge_colors)
            matches_cloud_img = ImageHandling.draw_matches(matches_img1, matches_kf, init_img, curr_keyframe) # °°°°°°°
            clouds_img_init, _ = mesh_handling.render_mesh_pic([all_moge_points_o3d], curr_keyframe_pose_gs2) # °°°°°°°°°
            
            # Estimate the Z offset and correct the full current cloud
            all_moge_points, _ = MeshHandling.estimate_and_apply_z_offset(
                cloud1=matched_3d_points_img1, cloud2=matched_3d_points_kf, cloud2_full=all_moge_points, pose2_ofthecamcloud=curr_keyframe_pose_gs2)
            msg = f"🟢{i}-Got kf {kf_vrsn} cloud and align it"; dt = time.time() - _t; print(msg); log_to_table(msg, "gs", dt); _t = time.time()

            all_moge_points_o3d = MeshHandling.turn_points_to_o3d(all_moge_points, all_moge_colors)
            clouds_img_after, _ = mesh_handling.render_mesh_pic([all_moge_points_o3d], curr_keyframe_pose_gs2) # °°°°°°°°°


            # Get txtr mask + new pixel mask (opacity) ___________________________

            # Get opacity mask 
            _, _, alpha_map = GaussiansHandling.render_gs_pic(*local_gaussians, curr_keyframe_pose_gs2, intrins_gs2, CAM_W, CAM_H, rndr_alpha=True)
            low_alpha_mask = GaussiansHandling.get_low_alpha_mask(alpha_map, alpha_threshold=0.5)

            # Get texture mask
            _, txtr_mask = ImageHandling.compute_texturemap_and_mask(curr_keyframe, threshold=0.08)
            final_mask = low_alpha_mask & moge_mask # °°°°°°°°°°°°°

            # Turning the new points to gaussians and merge
            new_gaussians = GaussiansHandling.turn_image_to_gaussians(curr_keyframe, all_moge_points, final_mask, txtr_mask, all_moge_colors)
            local_gaussians = GaussiansHandling.merge_2_gaussians(local_gaussians, new_gaussians)
            msg = f"🟢{i}-Turn new pointsclouds to gaussians nd merge"; dt = time.time() - _t; print(msg); log_to_table(msg, "gs", dt); _t = time.time()

            kf_render_merge, _ = GaussiansHandling.render_gs_pic(*local_gaussians, curr_keyframe_pose_gs2, intrins_gs2, CAM_W, CAM_H) # °°°°°°°
            des_render_merge, _ = GaussiansHandling.render_gs_pic(*local_gaussians, des_pose_gs2, intrins_gs2, CAM_W, CAM_H) # °°°°°°°°°°°°


            # Train gaussians with poses ______________________________

            poses_dict, local_gaussians, _ = GaussiansHandling.optimize_poses_gaussians(
            kf_names[-2:], poses_dict, keyframes_path, intrins_gs2, local_gaussians, number_iters=gs_nbr_itrs, last_2_kfs_weight=last_2_kfs_weight)
            curr_keyframe_pose_gs2 = poses_dict[kf_name]
            msg = f"🟢{i}-Trained local_gs for {gs_nbr_itrs} iterations"; dt = time.time() - _t; print(msg); log_to_table(msg, "gs", dt); _t = time.time()
            GaussiansHandling.turn_gaussians_to_ply(local_gaussians, f"{gs2s_dir_path}/gs2_{kf_vrsn}.ply")
            
            # After first refinement make the gs iterations less
            gs_nbr_itrs=gs_nbr_itrs2
            kf_render_final, _ = GaussiansHandling.render_gs_pic(*local_gaussians, curr_keyframe_pose_gs2, intrins_gs2, CAM_W, CAM_H) # °°°°°°°

            """
            # Saving all keyframes render for the curr keyframe refinement
            for kf_name, kf_pose in poses_dict.items():
                kf_name = kf_name.removesuffix(".png")
                keyframe_render, _ = GaussiansHandling.render_gs_pic(*local_gaussians, kf_pose, intrins_gs2, CAM_W, CAM_H)
                keyframe = ImageHandling.load_np_img(f"{keyframes_path}/{kf_name}.png")
                ImageHandling.save_img(keyframe, f"{kf_name}_c_original_kf", f"{gs_refi_path}/{kf_vrsn}")
                ImageHandling.save_img(keyframe_render, f"{kf_name}_d_render", f"{gs_refi_path}/{kf_vrsn}")
            """

            # On the last KF, update the desired pose once using dif_rendring on local-gs
            if is_last_kf:
                _t = time.time()
                des_pose_gs2, _ = PosesHandling.optimize_keyframe_pose(des_pose_gs2, des0_img, local_gaussians, intrins_gs2, CAM_W, CAM_H, iterations=des_refi_itrs, frame_mask=des0_mask, downscale=1)
                is_last_kf = False
                msg = f"🟢{i}-Refined des0 pose with diffrntl_rndring"; dt = time.time() - _t; print(msg); log_to_table(msg, "gs", dt); _t = time.time()
                MyUtils.save_arrays_to_npy(f"{case_test_path}/des_pose_gs2_dvs.npy", 0, des_pose_gs2)

            # Render the new des img and send it to the servo loop
            des_img, des_depth = GaussiansHandling.render_gs_pic(*local_gaussians, des_pose_gs2, intrins_gs2, CAM_W, CAM_H)
            des_mask = ImageHandling.get_mask_frm_depth(des_depth)
            ImageHandling.save_img(des_img, f"des{i}", des_imgs_path)
            des_img_queue.put([des_img, des_mask]); des_img_event.set()
            msg = f"🟢{i}-Render new des_img and send it to servo loop"; dt = time.time() - _t; print(msg); log_to_table(msg, "gs", dt)

            # Update last-kf infos for the next PnP (z-corrected cloud, back in the cam frame of this kf)
            last_kf_cloud_cam = LinAlgeb.transform_points_to_world(all_moge_points, np.linalg.inv(curr_keyframe_pose_gs2))
            last_kf_pose = curr_keyframe_pose_gs2
            last_keyframe = curr_keyframe
            last_kf_moge_mask = moge_mask
            init = False


            # Saving all results infos ____________________
            ImageHandling.save_img(matches_cloud_img, f"1_matches_cloud_img", f"{gs_results_path}/kf_{kf_vrsn}")
            ImageHandling.save_img(final_mask, f"2_final_mask", f"{gs_results_path}/kf_{kf_vrsn}")
            ImageHandling.save_img(clouds_img_init, f"3_clouds_img_init", f"{gs_results_path}/kf_{kf_vrsn}")
            ImageHandling.save_img(clouds_img_after, f"4_clouds_img_after", f"{gs_results_path}/kf_{kf_vrsn}")
            ImageHandling.save_img(curr_keyframe, f"5_original_keyframe", f"{gs_results_path}/kf_{kf_vrsn}")
            ImageHandling.save_img(kf_render_pnp, f"6_kf_render_pnp", f"{gs_results_path}/kf_{kf_vrsn}")
            ImageHandling.save_img(curr_keyframe, f"7_original_keyframe", f"{gs_results_path}/kf_{kf_vrsn}")
            ImageHandling.save_img(kf_render_diffrntl, f"8_kf_render_diffrntl", f"{gs_results_path}/kf_{kf_vrsn}")
            ImageHandling.save_img(kf_render_merge, f"9_kf_render_merge", f"{gs_results_path}/kf_{kf_vrsn}")
            ImageHandling.save_img(kf_render_final, f"10_kf_render_final", f"{gs_results_path}/kf_{kf_vrsn}")
            ImageHandling.save_img(curr_keyframe, f"11_original_keyframe", f"{gs_results_path}/kf_{kf_vrsn}")
            ImageHandling.save_img(des_render_merge, f"12_des_render_merge", f"{gs_results_path}/kf_{kf_vrsn}")
            ImageHandling.save_img(des_img, f"13_des_render_final", f"{gs_results_path}/kf_{kf_vrsn}")
            ImageHandling.save_img(des0_img, f"14_des0", f"{gs_results_path}/kf_{kf_vrsn}")
            MyUtils.save_arrays_to_npy(f"{gs_results_path}/kf_{kf_vrsn}/15_poses.npy", 0, poses_dict)
            GaussiansHandling.turn_gaussians_to_ply(local_gaussians, f"{gs_results_path}/kf_{kf_vrsn}/16_gaussians.ply")

            MyUtils.cleanup()

            if stop_event.is_set():
                break

    except Exception as error:
        error_traceback = traceback.format_exc()
        print(f"Error in GS loop: {error}")
        print(error_traceback)
        shared["stop"] = True
        stop_event.set()
        save_case_error(new_case_test_path, "local_gs_loop", error_traceback)
        MyUtils.cleanup()
        raise

    finally:
        stop_event.set()
        des_img_queue.cancel_join_thread() # don't block exit on unread des images
        des_img_event.set()








def dyna_ibvs_loop(shared, stop_event, kf_queue, des_img_queue, kf_event, gaussians1, init_pose_gs1, gt_des_pose_gs1, init_img, des_img, fx_gs1, fy_gs1, new_case_test_path) :

    try:

        # update again the paths inside this process, cuz this parallel process creates its own environement 
        # and didn't take into consid the changes that were done in the global_pahts (it's for an old envirnmnt)
        update_case_paths(new_case_test_path)

        # keyframe params
        kf_motion_ratio = 0.03    # 3% of img_W
        kf_motion_nbr_features = 100
        pxl_err_to_refi = 0.1 # ibvs err to apply des0 refinement
        pxl_err_to_morekf = 0.1 # ibvs err to make kf selection more frequent
        new_kf_motion_ratio = 0.005 # 0.5% of img_W 
        cossim_thresh = 0.83
        lambda_gain = 0.1
        ibvs_nbr_features = 25

        msg = f"🔵Ibvs_loop launched"; print(msg); log_to_table(msg, 'ibvs', 0); _t = time.time()
        
        # Loading gs1
        intrins_gs1 = PosesHandling.get_intrins_gs(gs1_sfm_path)
        last_kf_sent = False
        
        # get des0 kpnts
        xfeat_model = get_xfeat_model()
        des_kpts, des_desc = get_xfeat_kpts(des_img, xfeat_model)
        last_kf_kpts, last_kf_desc = get_xfeat_kpts(init_img, xfeat_model)
        dists_cur = dists_des = None
        
        # init vars
        pxl_error = pose_error = None
        ibvs_infos_storage = {}
        pxl_errors = []
        i = des_vrsn =convergence_count = 0
        cur_pose_gs1 = init_pose_gs1
        last_keyframe = init_img
        ibvs_tools = IbvsTools(CAM_W, CAM_H, fx_gs1, fy_gs1)
        best_median_error = None
        last_progress_count = 0
        des_mask = MyUtils.load_frst_dict_np_elmnt(des_masks_path)

        # loading moge infos
        moge_model2 = MoGeModelV2.from_pretrained("microsoft/moge-2-vits-normal").to("cuda")
        fov_x_rad = 2 * np.arctan(CAM_W / (2 * fx_gs1))
        fov_x_deg = np.rad2deg(fov_x_rad)

   
        msg = f"🔵Loaded xfeat and gs1"; dt = time.time()-_t; _t = time.time()
        print(msg); log_to_table(msg, 'ibvs', dt)

        while not stop_event.is_set():
            i+=1; _t = time.time()

            # Check if GS_loop got us new des_img, then update it   
            while not des_img_queue.empty():
                des_img_infos = des_img_queue.get()
                des_img = des_img_infos[0]; des_mask = des_img_infos[1]; des_vrsn += 1
                des_kpts, des_desc = get_xfeat_kpts(des_img, xfeat_model)
                dists_des = None
                msg = f"🔵🔵{i}-Got new des_img({des_vrsn})"; print(msg); log_to_table(msg, 'ibvs', 0)

            # Render new cur_gs_pic and get its depth_map
            cur_gs1_img, _ = GaussiansHandling.render_gs_pic(*gaussians1, T=cur_pose_gs1, K=intrins_gs1, W=CAM_W, H=CAM_H)

            # 1 - Match current_gs1_frame with des_img
            cur_kpts, cur_desc = ibvs_tools.get_xfeat_kpts(cur_gs1_img)
            matches_cur, matches_des, dists_cur, dists_des = ibvs_tools.filtered_matching(cur_gs1_img, des_img, max_matches=ibvs_nbr_features, mask2=des_mask, min_cossim=cossim_thresh, img1_kpts=cur_kpts, img1_desc=cur_desc, img2_kpts=des_kpts, img2_desc=des_desc, img1_dist=dists_cur, img2_dist=dists_des)

            # Notify GS_Loop if it's a keyframe
            if i % 20 == 0:
                send_refinement = (pxl_error < pxl_err_to_refi) and (not last_kf_sent)

                if send_refinement or validate_keyframe(last_kf_kpts, last_kf_desc, cur_kpts, cur_desc, xfeat_model, ibvs_itr_nbr=i, kf_motion_nbr_features=kf_motion_nbr_features, motion_thresh_ratio=kf_motion_ratio):
                    last_keyframe = cur_gs1_img
                    last_kf_kpts = cur_kpts
                    last_kf_desc = cur_desc
                    kf_queue.put([last_keyframe, cur_pose_gs1.copy(), send_refinement]) # send_refi true or false based on last kf or not

                    if send_refinement:
                        last_kf_sent = True

                    kf_event.set()
                    label = "Refinement KF" if send_refinement else "Keyframe"
                    msg = f"🔵🔵{i}-{label} was found and sent to gsloop"
                    print(msg); log_to_table(msg, 'ibvs', 0)


            # Stop if we got occluded or got no matches
            if (len(matches_cur) < 4) :
                shared["stop"] = True
                msg = f"!!!!🔵{i}- Not enough matches during ibvs" 
                print(msg); log_to_table(msg, 'ibvs', 0)
                cur_mtch_gs_img = ImageHandling.draw_matches(matches_cur, matches_des, cur_gs1_img, des_img)
                ImageHandling.save_img(cur_mtch_gs_img, i, matches_frames_path) 
                raise Exception(f"only {len(matches_cur)} < {ibvs_nbr_features}")


            # 2 - Get ss and depth from the matches (to make intr matrix)
            Ss_star = ibvs_tools.get_Ss_from_uv(matches_des)
            Ss_cur = ibvs_tools.get_Ss_from_uv(matches_cur)

            # Get ibvs depth map each 50 itrs 
            if((i==1) or (i % 50 == 0)):
                _t = time.time()
                _, _, all_moge_points_cam, _, _, _, _ = GaussiansHandling.get_moge_points(
                cur_gs1_img, fov_x=fov_x_deg, model_reso_lvl=moge_model_reso_lvl, depth_edge_threshold=moge_depth_edge_threshold, moge_model=moge_model2, use_fp16_bool=True)
                cur_gs1_depth_map = all_moge_points_cam[:, :, 2].copy()
                dt = time.time()-_t;  print(f"🔵{i}-ibvs depth in {dt:.3f} s")
            Ss_Z_cur = ibvs_tools.get_feats_depth(matches_cur, cur_gs1_depth_map)

            # 3 - Get the error vector
            errors = ibvs_tools.getting_errors(Ss_cur, Ss_star)
            errors = np.asarray(errors, dtype=float).reshape(-1)
            pxl_error = np.linalg.norm(errors); pxl_errors.append(pxl_error)
            pose_error = LinAlgeb.pose_distance(cur_pose_gs1, gt_des_pose_gs1)  

            if pxl_error < pxl_err_to_morekf :
                kf_motion_ratio = new_kf_motion_ratio

            # 4 - Get the intr matrix & its pseudo_inv & calc V with control law
            L = ibvs_tools.get_interaction_matrix(len(matches_cur), Ss_cur, Ss_Z_cur, 1)
            L_psinv = get_inter_mat_pseudo_inverse(L)
            V = - lambda_gain * (L_psinv @ errors)
 
            # 5 - Update cur_cam_pose and update visualization
            cur_pose_gs1 = ibvs_tools.update_cam_pose(cur_pose_gs1, V, dt_ibvs)

            # Save the information of the current iteration
            cond_nbr = LinAlgeb.get_mat_condition_number(L)
            ibvs_infos = [pxl_error, pose_error, cond_nbr, V, [matches_cur, matches_des], cur_pose_gs1, time.time()]
            MyUtils.accumulate_array(ibvs_infos_storage, i, ibvs_infos)

            msg = f"🔵{i}-IBVS: 2d_err:{pxl_error:.4f} | des_img({des_vrsn})"; dt = time.time()-_t   
            if (i % 50) == 0:  
                log_to_table(msg, "ibvs", dt); print(msg)
                cur_mtch_gs_img = ImageHandling.draw_matches(matches_cur, matches_des, cur_gs1_img, des_img)
                ImageHandling.save_img(cur_mtch_gs_img, i, matches_frames_path)
                MyUtils.cleanup()

            # Check convergance if 2 successive itrs are below trshhld
            if pxl_error < ibvs_pxl_error_conv:
                convergence_count += 1
            else:
                convergence_count = 0
            if convergence_count >= 2:
                stop_event.set()
                kf_event.set()
                break            

            #"""
            # Stop when the best median error has not improved by at least 2% over 1500 iterations
            n_errors = len(pxl_errors)
            # we calculate the median error for every last 50 iters
            if n_errors >= 50 and n_errors % 50 == 0:
                median_error = float(np.median(pxl_errors[-50:]))
                print(f"median={median_error:.5f} best={best_median_error} since_progress={n_errors - last_progress_count}")

                # if this median is 2% better than last ier we set it as best median
                if (best_median_error is None
                        or median_error < best_median_error * 0.98):
                    best_median_error = median_error
                    last_progress_count = n_errors

                # if more 1K iterations executed without no median update we stop    
                elif n_errors - last_progress_count >= 1500:
                    msg = f"🔵{i}- IBVS Stagnation detected"
                    save_case_error(new_case_test_path, "ibvs_loop", msg)
                    print(msg)
                    return
            #"""


    except Exception as error:
        error_traceback = traceback.format_exc()
        print(f"Error in GS loop: {error}")
        print(error_traceback)
        shared["stop"] = True
        stop_event.set()
        save_case_error(new_case_test_path, "ibvs_loop", error_traceback)
        raise


    # dyna_ibvs_loop
    finally:
        stop_event.set()
        kf_event.set()
        kf_queue.cancel_join_thread()      # don't block exit on unread keyframes
        try:
            MyUtils.save_accumulated_arrays(ibvs_infos_npy_path, ibvs_infos_storage)
            ibvs_infos_storage.clear()
        except Exception as save_error:
            print(f"Could not save accumulated IBVS results: {save_error}")








def dyna_ibvs_loop_fixed_features(shared, stop_event, kf_queue, des_img_queue, kf_event, gaussians1, init_pose_gs1, gt_des_pose_gs1, init_img, des_img, fx_gs1, fy_gs1, new_case_test_path) :
    """Run dynamic IBVS with desired feature identities fixed until refinement.

    Inputs: Same worker state, scene, poses, images, focal lengths and case
        directory as dyna_ibvs_loop.
    Output: None. Saves the trajectory and signals the other worker on exit.
    """

    try:

        # update again the paths inside this process, cuz this parallel process creates its own environement
        # and didn't take into consid the changes that were done in the global_pahts (it's for an old envirnmnt)
        update_case_paths(new_case_test_path)

        # keyframe params
        kf_motion_ratio = 0.03    # 3% of img_W
        kf_motion_nbr_features = 100
        pxl_err_to_refi = 0.1 # ibvs err to apply des0 refinement
        pxl_err_to_morekf = 0.1 # ibvs err to make kf selection more frequent
        new_kf_motion_ratio = 0.005 # 0.5% of img_W
        cossim_thresh = 0.83
        lambda_gain = 0.1
        ibvs_nbr_features = 25

        msg = f"🔵Ibvs_loop launched"; print(msg); log_to_table(msg, 'ibvs', 0); _t = time.time()

        # Loading gs1
        intrins_gs1 = PosesHandling.get_intrins_gs(gs1_sfm_path)
        last_kf_sent = False

        # get des0 kpnts
        xfeat_model = get_xfeat_model()
        des_kpts, des_desc = get_xfeat_kpts(des_img, xfeat_model)
        last_kf_kpts, last_kf_desc = get_xfeat_kpts(init_img, xfeat_model)
        dists_cur = dists_des = None
        tracks = {}

        # init vars
        pxl_error = pose_error = None
        ibvs_infos_storage = {}
        pxl_errors = []
        i = des_vrsn =convergence_count = 0
        cur_pose_gs1 = init_pose_gs1
        last_keyframe = init_img
        ibvs_tools = IbvsTools(CAM_W, CAM_H, fx_gs1, fy_gs1)
        best_median_error = None
        last_progress_count = 0
        des_mask = MyUtils.load_frst_dict_np_elmnt(des_masks_path)

        # loading moge infos
        moge_model2 = MoGeModelV2.from_pretrained("microsoft/moge-2-vits-normal").to("cuda")
        fov_x_rad = 2 * np.arctan(CAM_W / (2 * fx_gs1))
        fov_x_deg = np.rad2deg(fov_x_rad)


        msg = f"🔵Loaded xfeat and gs1"; dt = time.time()-_t; _t = time.time()
        print(msg); log_to_table(msg, 'ibvs', dt)

        while not stop_event.is_set():
            i+=1; _t = time.time()

            # Check if GS_loop got us new des_img, then update it
            while not des_img_queue.empty():
                des_img_infos = des_img_queue.get()
                des_img = des_img_infos[0]; des_mask = des_img_infos[1]; des_vrsn += 1
                des_kpts, des_desc = get_xfeat_kpts(des_img, xfeat_model)
                dists_des = None
                tracks.clear()
                convergence_count = 0
                msg = f"🔵🔵{i}-Got new des_img({des_vrsn})"; print(msg); log_to_table(msg, 'ibvs', 0)

            # Render new cur_gs_pic and get its depth_map
            cur_gs1_img, _ = GaussiansHandling.render_gs_pic(*gaussians1, T=cur_pose_gs1, K=intrins_gs1, W=CAM_W, H=CAM_H)

            # 1 - Match current_gs1_frame with des_img
            cur_kpts, cur_desc = ibvs_tools.get_xfeat_kpts(cur_gs1_img)
            matches_cur, matches_des, dists_cur, dists_des = ibvs_tools.fixed_feature_matching(
                cur_gs1_img, des_img, tracks, max_matches=ibvs_nbr_features,
                min_cossim=cossim_thresh, mask2=des_mask, img1_kpts=cur_kpts,
                img1_desc=cur_desc, img2_kpts=des_kpts, img2_desc=des_desc)


            # Notify GS_Loop if it's a keyframe
            if i % 20 == 0:
                send_refinement = (pxl_error is not None and pxl_error < pxl_err_to_refi) and (not last_kf_sent)

                if send_refinement or validate_keyframe(last_kf_kpts, last_kf_desc, cur_kpts, cur_desc, xfeat_model, ibvs_itr_nbr=i, kf_motion_nbr_features=kf_motion_nbr_features, motion_thresh_ratio=kf_motion_ratio):
                    last_keyframe = cur_gs1_img
                    last_kf_kpts = cur_kpts
                    last_kf_desc = cur_desc
                    kf_queue.put([last_keyframe, cur_pose_gs1.copy(), send_refinement]) # send_refi true or false based on last kf or not

                    if send_refinement:
                        last_kf_sent = True

                    kf_event.set()
                    label = "Refinement KF" if send_refinement else "Keyframe"
                    msg = f"🔵🔵{i}-{label} was found and sent to gsloop"
                    print(msg); log_to_table(msg, 'ibvs', 0)


            # Get ibvs depth map each 50 itrs
            if((i==1) or (i % 50 == 0)):
                _t = time.time()
                _, _, all_moge_points_cam, _, _, _, _ = GaussiansHandling.get_moge_points(
                cur_gs1_img, fov_x=fov_x_deg, model_reso_lvl=moge_model_reso_lvl, depth_edge_threshold=moge_depth_edge_threshold, moge_model=moge_model2, use_fp16_bool=True)
                cur_gs1_depth_map = all_moge_points_cam[:, :, 2].copy()
                dt = time.time()-_t;  print(f"🔵{i}-ibvs depth in {dt:.3f} s")
            if len(matches_cur) < 4:
                convergence_count = 0
                msg = f"🔵{i}-Holding pose: {len(matches_cur)} current matches"
                print(msg); log_to_table(msg, "ibvs", time.time() - _t)
                if i >= max_ibvs_nbr_itrs_init:
                    raise RuntimeError("Iteration limit reached while recovering fixed features")
                continue

            Ss_star = ibvs_tools.get_Ss_from_uv(matches_des)
            Ss_cur = ibvs_tools.get_Ss_from_uv(matches_cur)
            Ss_Z_cur = ibvs_tools.get_feats_depth(matches_cur, cur_gs1_depth_map)

            # 3 - Get the error vector
            errors = ibvs_tools.getting_errors(Ss_cur, Ss_star)
            errors = np.asarray(errors, dtype=float).reshape(-1)
            pxl_error = np.linalg.norm(errors); pxl_errors.append(pxl_error)
            pose_error = LinAlgeb.pose_distance(cur_pose_gs1, gt_des_pose_gs1)

            if pxl_error < pxl_err_to_morekf :
                kf_motion_ratio = new_kf_motion_ratio

            # 4 - Get the intr matrix & its pseudo_inv & calc V with control law
            L = ibvs_tools.get_interaction_matrix(len(matches_cur), Ss_cur, Ss_Z_cur, 1)
            L_psinv = get_inter_mat_pseudo_inverse(L)
            V = - lambda_gain * (L_psinv @ errors)

            # 5 - Update cur_cam_pose and update visualization
            cur_pose_gs1 = ibvs_tools.update_cam_pose(cur_pose_gs1, V, dt_ibvs)

            # Save the information of the current iteration
            cond_nbr = LinAlgeb.get_mat_condition_number(L)
            ibvs_infos = [pxl_error, pose_error, cond_nbr, V, [matches_cur, matches_des], cur_pose_gs1, time.time()]
            MyUtils.accumulate_array(ibvs_infos_storage, i, ibvs_infos)

            msg = f"🔵{i}-IBVS: 2d_err:{pxl_error:.4f} | des_img({des_vrsn})"; dt = time.time()-_t
            if (i % 50) == 0:
                log_to_table(msg, "ibvs", dt); print(msg)
                cur_mtch_gs_img = ImageHandling.draw_matches(matches_cur, matches_des, cur_gs1_img, des_img)
                ImageHandling.save_img(cur_mtch_gs_img, i, matches_frames_path)
                MyUtils.cleanup()

            # Check convergance if 2 successive itrs are below trshhld
            if pxl_error < ibvs_pxl_error_conv:
                convergence_count += 1
            else:
                convergence_count = 0
            if convergence_count >= 2:
                stop_event.set()
                kf_event.set()
                break

            #"""
            # Stop when the best median error has not improved by at least 2% over 1500 iterations
            n_errors = len(pxl_errors)
            # we calculate the median error for every last 50 iters
            if n_errors >= 50 and n_errors % 50 == 0:
                median_error = float(np.median(pxl_errors[-50:]))
                print(f"median={median_error:.5f} best={best_median_error} since_progress={n_errors - last_progress_count}")

                # if this median is 2% better than last ier we set it as best median
                if (best_median_error is None
                        or median_error < best_median_error * 0.98):
                    best_median_error = median_error
                    last_progress_count = n_errors

                # if more 1K iterations executed without no median update we stop
                elif n_errors - last_progress_count >= 1500:
                    msg = f"🔵{i}- IBVS Stagnation detected"
                    save_case_error(new_case_test_path, "ibvs_loop", msg)
                    print(msg)
                    return
            #"""


    except Exception as error:
        error_traceback = traceback.format_exc()
        print(f"Error in GS loop: {error}")
        print(error_traceback)
        shared["stop"] = True
        stop_event.set()
        save_case_error(new_case_test_path, "ibvs_loop", error_traceback)
        raise


    # dyna_ibvs_loop
    finally:
        stop_event.set()
        kf_event.set()
        kf_queue.cancel_join_thread()      # don't block exit on unread keyframes
        try:
            MyUtils.save_accumulated_arrays(ibvs_infos_npy_path, ibvs_infos_storage)
            ibvs_infos_storage.clear()
        except Exception as save_error:
            print(f"Could not save accumulated IBVS results: {save_error}")






def dyna_ibvs_loop_fixed_depth(shared, stop_event, kf_queue, des_img_queue, kf_event, gaussians1, init_pose_gs1, gt_des_pose_gs1, init_img, des_img, fx_gs1, fy_gs1, new_case_test_path) :
    """Run dynamic IBVS with one median MoGe camera depth from I0.

    Inputs:
        shared, stop_event, kf_queue, des_img_queue, kf_event: Worker state,
            queues, and events for exchanging keyframes and desired images.
        gaussians1, init_pose_gs1, gt_des_pose_gs1: Global scene, initial pose,
            and reference goal pose.
        init_img, des_img: Initial real image (I0) and desired image.
        fx_gs1, fy_gs1: Focal lengths used by the controller and MoGe FoV.
        new_case_test_path: Directory for this case's logs and trajectory.
    Output:
        None. Saves the trajectory and signals the other worker on exit.
    """

    try:

        # update again the paths inside this process, cuz this parallel process creates its own environement
        # and didn't take into consid the changes that were done in the global_pahts (it's for an old envirnmnt)
        update_case_paths(new_case_test_path)

        # keyframe params
        kf_motion_ratio = 0.03    # 3% of img_W
        kf_motion_nbr_features = 100
        pxl_err_to_refi = 0.1 # ibvs err to apply des0 refinement
        pxl_err_to_morekf = 0.1 # ibvs err to make kf selection more frequent
        new_kf_motion_ratio = 0.005 # 0.5% of img_W
        cossim_thresh = 0.83
        lambda_gain = 0.1
        ibvs_nbr_features = 25

        msg = f"🔵Ibvs_loop launched"; print(msg); log_to_table(msg, 'ibvs', 0); _t = time.time()

        # Loading gs1
        intrins_gs1 = PosesHandling.get_intrins_gs(gs1_sfm_path)
        last_kf_sent = False

        # get des0 kpnts
        xfeat_model = get_xfeat_model()
        des_kpts, des_desc = get_xfeat_kpts(des_img, xfeat_model)
        last_kf_kpts, last_kf_desc = get_xfeat_kpts(init_img, xfeat_model)
        dists_cur = dists_des = None

        # init vars
        pxl_error = pose_error = None
        ibvs_infos_storage = {}
        pxl_errors = []
        i = des_vrsn =convergence_count = 0
        cur_pose_gs1 = init_pose_gs1
        last_keyframe = init_img
        ibvs_tools = IbvsTools(CAM_W, CAM_H, fx_gs1, fy_gs1)
        best_median_error = None
        last_progress_count = 0
        des_mask = MyUtils.load_frst_dict_np_elmnt(des_masks_path)

        # loading moge infos
        moge_model2 = MoGeModelV2.from_pretrained("microsoft/moge-2-vits-normal").to("cuda")
        fov_x_rad = 2 * np.arctan(CAM_W / (2 * fx_gs1))
        fov_x_deg = np.rad2deg(fov_x_rad)


        msg = f"🔵Loaded xfeat and gs1"; dt = time.time()-_t; _t = time.time()
        print(msg); log_to_table(msg, 'ibvs', dt)

        while not stop_event.is_set():
            i+=1; _t = time.time()

            # Check if GS_loop got us new des_img, then update it
            while not des_img_queue.empty():
                des_img_infos = des_img_queue.get()
                des_img = des_img_infos[0]; des_mask = des_img_infos[1]; des_vrsn += 1
                des_kpts, des_desc = get_xfeat_kpts(des_img, xfeat_model)
                dists_des = None
                msg = f"🔵🔵{i}-Got new des_img({des_vrsn})"; print(msg); log_to_table(msg, 'ibvs', 0)

            # Render new cur_gs_pic and get its depth_map
            cur_gs1_img, _ = GaussiansHandling.render_gs_pic(*gaussians1, T=cur_pose_gs1, K=intrins_gs1, W=CAM_W, H=CAM_H)

            # 1 - Match current_gs1_frame with des_img
            cur_kpts, cur_desc = ibvs_tools.get_xfeat_kpts(cur_gs1_img)
            matches_cur, matches_des, dists_cur, dists_des = ibvs_tools.filtered_matching(cur_gs1_img, des_img, max_matches=ibvs_nbr_features, mask2=des_mask, min_cossim=cossim_thresh, img1_kpts=cur_kpts, img1_desc=cur_desc, img2_kpts=des_kpts, img2_desc=des_desc, img1_dist=dists_cur, img2_dist=dists_des)

            # Notify GS_Loop if it's a keyframe
            if i % 20 == 0:
                send_refinement = (pxl_error < pxl_err_to_refi) and (not last_kf_sent)

                if send_refinement or validate_keyframe(last_kf_kpts, last_kf_desc, cur_kpts, cur_desc, xfeat_model, ibvs_itr_nbr=i, kf_motion_nbr_features=kf_motion_nbr_features, motion_thresh_ratio=kf_motion_ratio):
                    last_keyframe = cur_gs1_img
                    last_kf_kpts = cur_kpts
                    last_kf_desc = cur_desc
                    kf_queue.put([last_keyframe, cur_pose_gs1.copy(), send_refinement]) # send_refi true or false based on last kf or not

                    if send_refinement:
                        last_kf_sent = True

                    kf_event.set()
                    label = "Refinement KF" if send_refinement else "Keyframe"
                    msg = f"🔵🔵{i}-{label} was found and sent to gsloop"
                    print(msg); log_to_table(msg, 'ibvs', 0)


            # Stop if we got occluded or got no matches
            if (len(matches_cur) < 4) :
                shared["stop"] = True
                msg = f"!!!!🔵{i}- Not enough matches during ibvs"
                print(msg); log_to_table(msg, 'ibvs', 0)
                cur_mtch_gs_img = ImageHandling.draw_matches(matches_cur, matches_des, cur_gs1_img, des_img)
                ImageHandling.save_img(cur_mtch_gs_img, i, matches_frames_path)
                raise Exception(f"only {len(matches_cur)} < {ibvs_nbr_features}")


            # 2 - Get ss and depth from the matches (to make intr matrix)
            Ss_star = ibvs_tools.get_Ss_from_uv(matches_des)
            Ss_cur = ibvs_tools.get_Ss_from_uv(matches_cur)

            # Estimate one depth from the initial real image on iteration 1.
            if i == 1:
                points, _, _, _, _, _, _ = GaussiansHandling.get_moge_points(
                    init_img, fov_x=fov_x_deg, model_reso_lvl=moge_model_reso_lvl,
                    depth_edge_threshold=moge_depth_edge_threshold,
                    moge_model=moge_model2, use_fp16_bool=True)
                z = points[:, 2]
                valid_z = z[np.isfinite(z) & (z > 0)]
                if valid_z.size == 0:
                    raise ValueError("No valid MoGe depth in the initial image")
                fixed_depth = float(np.median(valid_z))
            Ss_Z_cur = np.full(len(matches_cur), fixed_depth)

            # 3 - Get the error vector
            errors = ibvs_tools.getting_errors(Ss_cur, Ss_star)
            errors = np.asarray(errors, dtype=float).reshape(-1)
            pxl_error = np.linalg.norm(errors); pxl_errors.append(pxl_error)
            pose_error = LinAlgeb.pose_distance(cur_pose_gs1, gt_des_pose_gs1)

            if pxl_error < pxl_err_to_morekf :
                kf_motion_ratio = new_kf_motion_ratio

            # 4 - Get the intr matrix & its pseudo_inv & calc V with control law
            L = ibvs_tools.get_interaction_matrix(len(matches_cur), Ss_cur, Ss_Z_cur, 1)
            L_psinv = get_inter_mat_pseudo_inverse(L)
            V = - lambda_gain * (L_psinv @ errors)

            # 5 - Update cur_cam_pose and update visualization
            cur_pose_gs1 = ibvs_tools.update_cam_pose(cur_pose_gs1, V, dt_ibvs)

            # Save the information of the current iteration
            cond_nbr = LinAlgeb.get_mat_condition_number(L)
            ibvs_infos = [pxl_error, pose_error, cond_nbr, V, [matches_cur, matches_des], cur_pose_gs1, time.time()]
            MyUtils.accumulate_array(ibvs_infos_storage, i, ibvs_infos)

            msg = f"🔵{i}-IBVS: 2d_err:{pxl_error:.4f} | des_img({des_vrsn})"; dt = time.time()-_t
            if (i % 50) == 0:
                log_to_table(msg, "ibvs", dt); print(msg)
                cur_mtch_gs_img = ImageHandling.draw_matches(matches_cur, matches_des, cur_gs1_img, des_img)
                ImageHandling.save_img(cur_mtch_gs_img, i, matches_frames_path)
                MyUtils.cleanup()

            # Check convergance if 2 successive itrs are below trshhld
            if pxl_error < ibvs_pxl_error_conv:
                convergence_count += 1
            else:
                convergence_count = 0
            if convergence_count >= 2:
                stop_event.set()
                kf_event.set()
                break

            #"""
            # Stop when the best median error has not improved by at least 2% over 1500 iterations
            n_errors = len(pxl_errors)
            # we calculate the median error for every last 50 iters
            if n_errors >= 50 and n_errors % 50 == 0:
                median_error = float(np.median(pxl_errors[-50:]))
                print(f"median={median_error:.5f} best={best_median_error} since_progress={n_errors - last_progress_count}")

                # if this median is 2% better than last ier we set it as best median
                if (best_median_error is None
                        or median_error < best_median_error * 0.98):
                    best_median_error = median_error
                    last_progress_count = n_errors

                # if more 1K iterations executed without no median update we stop
                elif n_errors - last_progress_count >= 1500:
                    msg = f"🔵{i}- IBVS Stagnation detected"
                    save_case_error(new_case_test_path, "ibvs_loop", msg)
                    print(msg)
                    return
            #"""


    except Exception as error:
        error_traceback = traceback.format_exc()
        print(f"Error in GS loop: {error}")
        print(error_traceback)
        shared["stop"] = True
        stop_event.set()
        save_case_error(new_case_test_path, "ibvs_loop", error_traceback)
        raise


    # dyna_ibvs_loop
    finally:
        stop_event.set()
        kf_event.set()
        kf_queue.cancel_join_thread()      # don't block exit on unread keyframes
        try:
            MyUtils.save_accumulated_arrays(ibvs_infos_npy_path, ibvs_infos_storage)
            ibvs_infos_storage.clear()
        except Exception as save_error:
            print(f"Could not save accumulated IBVS results: {save_error}")








def generate_random_des_pose(init_img, all_moge_points, moge_mask, mesh_handling: MeshHandling, init_moge_points_o3d, diff_lvl) :


    if diff_lvl == 1 :
        trans_range  = [0.1, 0.4]
        z_rot_range = [-10, 10] 
        focal_range = [-0.35, 0.35] 

    elif diff_lvl == 2 :
        trans_range = [0.4, 0.7]
        z_rot_range = [-15, 15] 
        focal_range = [-0.65, 0.65] 

    elif diff_lvl == 3 :
        trans_range = [0.7, 1]
        z_rot_range = [-20, 20] 
        focal_range = [-1, 1]

    else :     
        trans_range = [1, 1.3]
        z_rot_range = [-22, 22] 
        focal_range = [-1.2, 1.2]

    # Apply a translation of 'entered range'
    trans_init_pose = LinAlgeb.apply_random_translation(trans_range)
    trans_img, _ = mesh_handling.render_mesh_pic([init_moge_points_o3d], trans_init_pose)

    # Make the pose look back again to the focal point (aftr getting it first)
    focal_point = MeshHandling.get_focal_point(all_moge_points, moge_mask)
    trans_init_pose_oldfoc = LinAlgeb.look_at_focal_point(trans_init_pose, focal_point)
    trans_img_oldfoc, _ = mesh_handling.render_mesh_pic([init_moge_points_o3d], trans_init_pose_oldfoc)
    
    # Add noise to focal point and make the cam look at it
    new_focal_point = LinAlgeb.perturb_focal_point(focal_point, focal_range)
    trans_init_pose_newfoc = LinAlgeb.look_at_focal_point(trans_init_pose_oldfoc, new_focal_point)
    trans_img_newfoc, _ = mesh_handling.render_mesh_pic([init_moge_points_o3d], trans_init_pose_newfoc)
    #ImageHandling.plot_4_imgs(init_img, trans_img, trans_img_oldfoc, trans_img_newfoc, "initial img", "translated img", "trans_img_oldfoc", "trans_img_newfoc")

    # Add a random rot around Z
    trans_init_pose_newfoc_rotz = LinAlgeb.apply_random_z_rotation(trans_init_pose_newfoc, z_rot_range)
    trans_img_newfoc_rotz, _ = mesh_handling.render_mesh_pic([init_moge_points_o3d], trans_init_pose_newfoc_rotz)
    #ImageHandling.plot_2_imgs(init_img, trans_img_newfoc_rotz, "init_img", "trans_img_newfoc_rotz")

    return trans_init_pose_newfoc_rotz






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






#_______________________________________________________________

def get_level_and_case(img_path):
    img_path = Path(img_path)

    diff_lvl = int(img_path.parent.name.split("_")[-1])
    case_nbr = int(img_path.stem.split("_")[0])

    return diff_lvl, case_nbr





#____________________________________________________________________




def prepare_test_case(des_img_path, case_test_path):
    """
    this function expects the input des_path to be inside : 
    case_test_path/all_lvl_des/level_'x'/'case_nbr'_des0.png with :
    'case_nbr'_desmask.npy and 'case_nbr'_des0.png and 'case_nbr'_des_moge_pose.npy

    and creates :
        case_test_path/level_x/case_'case_nbr'/ then inside it copy the corresponding elements
    """

    des_img_path = Path(des_img_path)
    case_test_path = Path(case_test_path)

    # Extract level and test number.
    diff_lvl = int(des_img_path.parent.name.split("_")[-1])
    tst_nbr = int(des_img_path.stem.split("_")[0])

    # Source folder:
    # all_lvl_des/level_1/
    source_lvl_path = des_img_path.parent

    # New test folder:
    # case_test_path/level_1/case_1/
    new_case_path = (
        case_test_path /
        f"level_{diff_lvl}" /
        f"case_{tst_nbr}"
    )

    desired_imgs_path = new_case_path / "desired_imgs"
    gs2s_path = new_case_path / "gs2s"
    ibvs_frames_path = new_case_path / "ibvs_frames"
    keyframes_path = new_case_path / "keyframes"
    sfm_path = new_case_path / "sfm"
    configs_path = new_case_path / "configs.txt"

    # Create all directories.
    for path in [
        desired_imgs_path,
        gs2s_path,
        ibvs_frames_path,
        sfm_path / "images",
        sfm_path / "sparse" / "0"]:
        path.mkdir(parents=True, exist_ok=True)

    # Source files.
    des0_source = source_lvl_path / f"{tst_nbr}_des0.png"
    mask_source = source_lvl_path / f"{tst_nbr}_desmask.npy"
    pose_source = source_lvl_path / f"{tst_nbr}_des_moge_pose.npy"
    gt_des_source = source_lvl_path / f"{tst_nbr}_gt_des.png"

    # Copy and rename files.
    shutil.copy2(
        #des0_source,
        f"{case_test_path}/level_{diff_lvl}/case_{tst_nbr}_old/desired_imgs/des0.png",
        desired_imgs_path / "des0.png")

    shutil.copy2(
        #mask_source,
        f"{case_test_path}/level_{diff_lvl}/case_{tst_nbr}_old/desired_imgs/des_masks.npy",
        desired_imgs_path / "des_masks.npy")

    shutil.copy2(
        #pose_source,
        f"{case_test_path}/level_{diff_lvl}/case_{tst_nbr}_old/init_des_trans.npy",
        new_case_path / "init_des_trans.npy")

    shutil.copy2(
        #gt_des_source,
        f"{case_test_path}/level_{diff_lvl}/case_{tst_nbr}_old/desired_imgs/gt_des.png",
        desired_imgs_path / "gt_des.png")    

    print(
        f"Prepared level {diff_lvl}, test {tst_nbr}:\n"
        f"{new_case_path}")

    type_configs_on_txt(configs_path)

    return new_case_path






#_________________________


def update_case_paths(new_case_test_path):

    global case_test_path
    global gs1_sfm_aligned_path
    global des_imgs_path, keyframes_path, sfm_path, gs2s_dir_path
    global pre_matches_frames_path, matches_frames_path
    global configs_path, results_txt_file
    global moge_path, init_des_trans_npy_path, des_masks_path
    global des0_ibvs_infos_npy_path, desGT_ibvs_infos_npy_path
    global ibvs_infos_npy_path, des_depths_npy_path
    global ibvs_frame_depths_npy_path, inria_saved_ply_path

    case_test_path = str(new_case_test_path)

    # Main paths
    des_imgs_path = f"{case_test_path}/desired_imgs"
    keyframes_path = f"{case_test_path}/keyframes"
    sfm_path = f"{case_test_path}/sfm"
    gs2s_dir_path = f"{case_test_path}/gs2s"
    pre_matches_frames_path = f"{case_test_path}/pre_des_ibvs_matches"
    matches_frames_path = f"{case_test_path}/ibvs_frames"
    configs_path = f"{case_test_path}/configs.txt"
    results_txt_file = f"{case_test_path}/results.txt"

    # Saved elements
    moge_path = f"{case_test_path}/init_moges.ply"
    init_des_trans_npy_path = f"{case_test_path}/init_des_trans.npy"
    des_masks_path = f"{case_test_path}/desired_imgs/des_masks.npy"

    # Saved results
    des0_ibvs_infos_npy_path = f"{case_test_path}/des0_ibvs_infos.npy"
    desGT_ibvs_infos_npy_path = f"{case_test_path}/desGT_ibvs_infos.npy"
    ibvs_infos_npy_path = f"{case_test_path}/ibvs_infos.npy"
    des_depths_npy_path = f"{case_test_path}/des_depths.npy"
    ibvs_frame_depths_npy_path = f"{case_test_path}/ibvs_frame_depths.npy"

    # Gaussian Splatting output
    inria_saved_ply_path = (
        f"{case_test_path}/gs2s/inria_output/"
        f"point_cloud/iteration_{gs_nbr_itrs}/point_cloud.ply"
    )








def save_case_error(case_path, source, error_text):
    error_path = Path(case_path) / "errors.txt"
    error_path.parent.mkdir(parents=True, exist_ok=True)

    with open(error_path, "a") as file:
        file.write("\n" + "=" * 80 + "\n")
        file.write(f"Time: {datetime.now()}\n")
        file.write(f"Source: {source}\n")
        file.write(error_text)
        file.write("\n")





"""

def testing_gs_pose_refinement() :

    # Configs
    moge_model3 = MoGeModelV3.from_pretrained("microsoft/moge-3-vitl").to("cuda")
    scene_path = "/home/user/Bureau/visual_navigation/IBVS_CODE/my_results/online_ibvs_test/new_tests/livingroom"
    test_path = f"{scene_path}/case_32"
    keyframe_names = ["keyframe2.png", "keyframe4.png", "keyframe6.png","keyframe8.png", "keyframe9.png", "keyframe10.png", 
                      "keyframe11.png", "keyframe12.png", "keyframe13.png", "keyframe14.png", "keyframe15.png", "keyframe16.png"]
    
    poses_dict = {}
    init_img_name = "init_img.png"
    keyframe_names_received = []
    des_img_pose = MyUtils.load_frst_dict_np_elmnt(f"{test_path}/init_des_trans.npy")

    # Load init img infos
    init_img = ImageHandling.load_np_img(f"{test_path}/{init_img_name}")
    init_pose = LinAlgeb.get_eye_matrix(4)
    poses_dict[init_img_name] = init_pose


    # Getting P0
    masked_moge_points_cam_init, masked_moge_colors_init, all_moge_points_cam_init, all_moge_colors_init, moge_mask_init, moge_intrins, normals_init = GaussiansHandling.get_moge_points(
            init_img, model_reso_lvl=moge_model_reso_lvl, depth_edge_threshold=moge_depth_edge_threshold, moge_model=moge_model3, use_fp16_bool=False) 

    # Getting Intrinsics
    fx_moge = moge_intrins[0, 0].item() * CAM_W
    fy_moge = moge_intrins[1, 1].item() * CAM_H
    cx_moge = moge_intrins[0, 2].item() * CAM_W
    cy_moge = moge_intrins[1, 2].item() * CAM_H
    moge_intrins = np.array([
    [fx_moge, 0.0, cx_moge],
    [0.0, fy_moge, cy_moge],
    [0.0, 0.0, 1.0]], dtype=np.float64)
    fov_x_rad = 2 * np.arctan(CAM_W / (2 * fx_moge))
    fov_x_deg = np.rad2deg(fov_x_rad)
    moge_intrins_gs = GaussiansHandling.turn_cam_matrix_to_gsplat_format(moge_intrins)
    ibvs_tools = IbvsTools(CAM_W, CAM_H, fx=fx_moge, fy=fy_moge, cx=cx_moge, cy=cy_moge)
    
    # Init GS
    _, txtr_mask = ImageHandling.compute_texturemap_and_mask(init_img, threshold=0.08)
    gaussians0 = GaussiansHandling.turn_image_to_gaussians(init_img, all_moge_points_cam_init, moge_mask_init, txtr_mask, all_moge_colors_init)


    refi_step=0
    nbr_itrs = 150
    for keyframe_name in keyframe_names :
        main_kf_name=keyframe_name.removesuffix(".png")
        refi_step+=1

        # Load the keyframe
        keyframe_names_received.append(keyframe_name)
        keyframe = ImageHandling.load_np_img(f"{test_path}/{keyframe_name}")

        # Init kf pose via pnp
        matched_2ds_init, matched_2ds_curr_kf = ibvs_tools.filtered_matching(init_img, keyframe, max_matches=80, mask1=moge_mask_init)
        init_3ds_matching_kf = MeshHandling.get_corresp_3d_points(matched_2ds_init, moge_mask_init, all_moge_points_cam_init)
        R, t, _ = PosesHandling.estimate_pose_pnp_ransac(init_3ds_matching_kf, matched_2ds_curr_kf, moge_intrins)
        R_relative = R.T; t_relative = (-R.T @ np.asarray(t).reshape(3, 1)).ravel()
        pnp_pose_relative = LinAlgeb.get_homog_frm_rt(R_relative, t_relative)
        refined_kf_pose = np.asarray(init_pose, dtype=np.float64) @ pnp_pose_relative

        # Refine pose with diff_rend
        #refined_kf_pose, loss_history = PosesHandling.optimize_keyframe_pose(
        #                initial_pose_np=refined_kf_pose, frame=keyframe, gaussians=gaussians0, K=moge_intrins, W=CAM_W, H=CAM_H, iterations=50)
        
        # Add the pose to the dictio
        poses_dict[keyframe_name] = refined_kf_pose

        # Get MoGe Points of keyframe
        _, _, all_moge_points_cam, all_moge_colors, moge_mask, _, _ = GaussiansHandling.get_moge_points(
            keyframe, fov_x=fov_x_deg, model_reso_lvl=moge_model_reso_lvl, depth_edge_threshold=moge_depth_edge_threshold, moge_model=moge_model3, use_fp16_bool=False)
        all_moge_points = LinAlgeb.transform_points_to_world(all_moge_points_cam, refined_kf_pose)

        # Align its cloud with init moge
        matched_3d_points_img1, matched_3d_points_kf = MeshHandling.get_corresp_3d_point_matches(
            matched_2ds_init, matched_2ds_curr_kf, moge_mask_init, moge_mask, all_moge_points_cam_init, all_moge_points)
        all_moge_points, _ = MeshHandling.estimate_and_apply_z_offset(
            cloud1=matched_3d_points_img1, cloud2=matched_3d_points_kf, cloud2_full=all_moge_points, pose2_ofthecamcloud=refined_kf_pose)

        # Get low opacity & texture mask
        _, _, alpha_map = GaussiansHandling.render_gs_pic(*gaussians0, refined_kf_pose, moge_intrins_gs, CAM_W, CAM_H, rndr_alpha=True)
        low_alpha_mask = GaussiansHandling.get_low_alpha_mask(alpha_map, alpha_threshold=0.5)
        _, txtr_mask = ImageHandling.compute_texturemap_and_mask(keyframe, threshold=0.08)
        final_mask = low_alpha_mask & moge_mask

        # Turning the pixels to gaussians using opacity and texture mask
        new_gaussians = GaussiansHandling.turn_image_to_gaussians(keyframe, all_moge_points, final_mask, txtr_mask, all_moge_colors)
        gaussians0 = GaussiansHandling.merge_2_gaussians(gaussians0, new_gaussians)
       
        # Train all gaussians and all kf poses
        poses_dict, gaussians0, _ = GaussiansHandling.optimize_poses_gaussians(
            keyframe_names_received, poses_dict, test_path, moge_intrins_gs, gaussians0, number_iters=nbr_itrs, last_2_kfs_weight=1, pose_learning_rate=0.005)
       
        # Saving des img for that kf refinement
        des_render, _ = GaussiansHandling.render_gs_pic(*gaussians0, des_img_pose, moge_intrins_gs, CAM_W, CAM_H)
        ImageHandling.save_img(des_render, f"des_render", f"{test_path}/{main_kf_name}")

        # Saving all keyframes render for the curr keyframe refinement
        for kf_name, kf_pose in poses_dict.items():
            kf_name = kf_name.removesuffix(".png")
            keyframe_render2, _ = GaussiansHandling.render_gs_pic(*gaussians0, kf_pose, moge_intrins_gs, CAM_W, CAM_H)
            ImageHandling.save_img(keyframe_render2, f"{kf_name}_render", f"{test_path}/{main_kf_name}")


    # Saving the final desired_img
    des_img = ImageHandling.load_np_img(f"{test_path}/des0.png")
    des0_mask = MyUtils.load_frst_dict_np_elmnt(f"{test_path}/des_masks.npy")
    des_img_pose, _ = PosesHandling.optimize_keyframe_pose(des_img_pose, des_img, gaussians0, moge_intrins_gs, CAM_W, CAM_H, iterations=300, frame_mask=des0_mask)
    des_render, _ = GaussiansHandling.render_gs_pic(*gaussians0, des_img_pose, moge_intrins_gs, CAM_W, CAM_H)
    ImageHandling.save_img(des_render, f"des_render_after", test_path)

"""






def testing_des_dense_matching(test_path, ibvs_tools : IbvsTools, moge_model, max_matches = 9999, cossim_thresh = 0.83) :

    keyframes_path = f"{test_path}/keyframes"
    test_matches_path = f"{test_path}/test_matches"
    xfeat_model = get_xfeat_model()
    keyframe_names = ["init_img", "keyframe2", "keyframe14"]
    init_des = ImageHandling.load_np_img(f"{test_path}/desired_imgs/des0.png")
    init_img = ImageHandling.load_np_img(f"{keyframes_path}/init_img.png")

    for kf_name in keyframe_names :
        keyframe = ImageHandling.load_np_img(f"{keyframes_path}/{kf_name}")

        """
        init_kpts, init_desc = get_xfeat_kpts(init_img, xfeat_model)
        des_kpts, des_desc = get_xfeat_kpts(init_des, xfeat_model)
        kf_kpts, kf_desc = get_xfeat_kpts(keyframe, xfeat_model)

        idxs_init, idxs_kf_init = xfeat.match(init_desc, kf_desc, min_cossim=cossim_thresh)
        matches_init = init_kpts[idxs_init].detach().cpu().numpy()
        matches_init = matches_init[:max_matches:]
        matches_kf_init = kf_kpts[idxs_kf_init].detach().cpu().numpy()
        matches_kf_init = matches_kf_init[:max_matches:]

        idxs_des, idxs_kf_des = xfeat.match(des_desc, kf_desc, min_cossim=cossim_thresh)
        matches_des = des_kpts[idxs_des].detach().cpu().numpy()
        matches_des= matches_des[:max_matches:]
        matches_kf_des = kf_kpts[idxs_kf_des].detach().cpu().numpy()
        matches_kf_des = matches_kf_des[:max_matches:]
        """

        matches_init, matches_kf_init, _, _ = ibvs_tools.filtered_matching(init_img, keyframe, max_matches=max_matches, min_cossim=cossim_thresh)
        matches_des, matches_kf_des, _, _ = ibvs_tools.filtered_matching(init_des, keyframe, max_matches=max_matches, min_cossim=cossim_thresh)
        
        init_kf_matches_img = ImageHandling.draw_matches(matches_init, matches_kf_init, init_img, keyframe)
        des_kf_matches_img = ImageHandling.draw_matches(matches_des, matches_kf_des, init_des, keyframe)
        
        ImageHandling.save_img(init_kf_matches_img, f"{test_matches_path}/init_{kf_name}", test_matches_path)
        ImageHandling.save_img(des_kf_matches_img, f"{test_matches_path}/des_{kf_name}", test_matches_path)




def testing_des_dense_matching_seq(
    test_path,
    ibvs_tools: IbvsTools,
    moge_model,
    max_matches=99999,
    cossim_thresh=0.83):

    test_path = Path(test_path)
    keyframes_path = test_path / "keyframes"
    test_matches_path = test_path / "test_matches"
    test_matches_path.mkdir(parents=True, exist_ok=True)

    # Find and numerically sort the keyframes.
    keyframe_paths = []
    for path in keyframes_path.iterdir():
        match = re.fullmatch(r"keyframe(\d+)", path.stem)
        if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg"} and match:
            keyframe_paths.append((int(match.group(1)), path))

    keyframe_paths.sort(key=lambda item: item[0])

    if not keyframe_paths:
        print(f"[skip] No keyframes found in {keyframes_path}")
        return

    image_paths = (
        [keyframes_path / "init_img.png"]
        + [path for _, path in keyframe_paths]
        + [test_path / "desired_imgs" / "des0.png"])

    for path in image_paths:
        if not path.is_file():
            raise FileNotFoundError(f"Missing image: {path}")

    previous_path = image_paths[0]
    previous_img = ImageHandling.load_np_img(str(previous_path))

    for current_path in image_paths[1:]:
        current_img = ImageHandling.load_np_img(str(current_path))
        pair_name = f"{previous_path.stem}_to_{current_path.stem}"

        matches_previous, matches_current, _, _ = ibvs_tools.filtered_matching(
            previous_img,
            current_img,
            max_matches=max_matches,
            min_cossim=cossim_thresh)
        print(f"[{pair_name}] {len(matches_previous)} matches")

        matches_img = ImageHandling.draw_matches(
            matches_previous,
            matches_current,
            previous_img,
            current_img)

        ImageHandling.save_img(
            matches_img,
            str(test_matches_path / pair_name),
            str(test_matches_path))

        previous_path = current_path
        previous_img = current_img



def draw_I0_des0_reprojections(
    init_img,
    des_img,
    moge_mask_init,
    reprojections,
    max_matches=40):

    mask = np.asarray(moge_mask_init, dtype=bool)

    if mask.shape != init_img.shape[:2]:
        raise ValueError("moge_mask_init must match the initial image size.")

    # Same ordering as points.reshape(-1, 3)[mask.reshape(-1)].
    v_init, u_init = np.nonzero(mask)
    pixels_init = np.column_stack((u_init, v_init))

    if len(pixels_init) != len(reprojections):
        raise ValueError("Mask point count and reprojections length differ.")

    valid_indices = np.array(
        [i for i, pixel in enumerate(reprojections) if pixel is not None],
        dtype=np.int64,
    )

    # Keep only a small, reproducible random sample for visualization.
    if len(valid_indices) > max_matches:
        rng = np.random.default_rng(0)
        valid_indices = rng.choice(
            valid_indices, size=max_matches, replace=False)

    matches_init = pixels_init[valid_indices]
    matches_des = np.asarray(
        [reprojections[i] for i in valid_indices],
        dtype=np.int64,
    ).reshape(-1, 2)

    print(f"Drawing {len(matches_init)} reprojection matches")


    return ImageHandling.draw_matches(
        matches_init,
        matches_des,
        init_img,
        des_img)







def matching_I0_to_des0(
    points_init,
    Td,
    depth_map,
    fx,
    fy,
    cx,
    cy,
    moge_mask_init,
    point_size=5,
    depth_tolerance_abs=0.005,
    depth_tolerance_rel=0.002,
):
    """
    Compute dense I0-des0 correspondences using point footprints
    and z-buffer visibility.

    Inputs
    ------
    points_init : (N, 3)
        Masked MoGe points expressed in the I0 camera frame.

    Td : (4, 4)
        Desired camera-to-world pose in the I0 coordinate system.

    depth_map : (H, W)
        Used to obtain the desired image dimensions.

    fx, fy, cx, cy : float
        Camera intrinsics.

    moge_mask_init : (H0, W0)
        Mask used to extract points_init from the original point cloud.

    point_size : int
        Odd footprint size, e.g. 3 for a 3x3 footprint.

    depth_tolerance_abs, depth_tolerance_rel
        Retained for compatibility. Unused for strict z-buffer ownership.

    Outputs
    -------
    pixels : list of length N
        Visible projected center of each point, or None.

    point_id_map : (H, W)
        Winning original point ID for every desired pixel.
        Uncovered pixels contain -1.

    matches_init : (M, 2)
        Corresponding I0 pixel coordinates.

    matches_des : (M, 2)
        Unique covered des0 pixel coordinates.

    Each desired pixel has exactly one owner.
    Each I0 pixel may own several desired pixels.
    """

    # ________________ Prepare inputs ___________________________

    points = np.asarray(
        points_init, dtype=np.float64
    ).reshape(-1, 3)

    Td = np.asarray(Td, dtype=np.float64)

    height, width = np.asarray(depth_map).shape

    mask = np.asarray(moge_mask_init, dtype=bool)

    if mask.ndim != 2:
        raise ValueError("moge_mask_init must be a 2D mask.")

    if (
        not isinstance(point_size, (int, np.integer))
        or point_size < 1
        or point_size % 2 == 0
    ):
        raise ValueError("point_size must be a positive odd integer.")

    radius = point_size // 2


    # ________________ Recover I0 pixel coordinates ______________

    v_init, u_init = np.nonzero(mask)

    pixels_init = np.column_stack(
        (u_init, v_init)
    )

    if len(pixels_init) != len(points):
        raise ValueError(
            "Number of masked I0 pixels must match point count."
        )

    pixels = [None] * len(points)


    # ________________ Transform points to desired camera _______

    T_cw = np.linalg.inv(Td)

    points_des = (
        points @ T_cw[:3, :3].T
        + T_cw[:3, 3]
    )

    valid = (
        np.isfinite(points_des).all(axis=1)
        & (points_des[:, 2] > 0)
    )

    indices = np.flatnonzero(valid)

    xyz = points_des[indices]


    # ________________ Project points into des0 _________________

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):

        u = fx * xyz[:, 0] / xyz[:, 2] + cx
        v = fy * xyz[:, 1] / xyz[:, 2] + cy

    # Keep points whose footprints may intersect the image.
    possible = (
        np.isfinite(u)
        & np.isfinite(v)
        & (u >= -radius - 1)
        & (u < width + radius + 1)
        & (v >= -radius - 1)
        & (v < height + radius + 1)
    )

    indices = indices[possible]

    u = np.rint(u[possible]).astype(np.int64)
    v = np.rint(v[possible]).astype(np.int64)

    z = points_des[indices, 2]


    # ________________ Initialize z-buffer ______________________

    depth_buffer = np.full(
        height * width,
        np.inf,
        dtype=np.float64
    )

    owner = np.full(
        height * width,
        len(points),
        dtype=np.int64
    )

    offsets = [
        (dx, dy)
        for dy in range(-radius, radius + 1)
        for dx in range(-radius, radius + 1)
    ]


    # ________________ Find nearest depth per pixel _____________

    for dx, dy in offsets:

        px = u + dx
        py = v + dy

        inside = (
            (px >= 0) & (px < width)
            & (py >= 0) & (py < height)
        )

        ids = py[inside] * width + px[inside]

        np.minimum.at(
            depth_buffer,
            ids,
            z[inside]
        )


    # ________________ Find winning point per pixel _____________

    for dx, dy in offsets:

        px = u + dx
        py = v + dy

        inside = (
            (px >= 0) & (px < width)
            & (py >= 0) & (py < height)
        )

        ids = py[inside] * width + px[inside]

        nearest = (
            z[inside] == depth_buffer[ids]
        )

        # Equal-depth ties are resolved using the smaller point ID.
        np.minimum.at(
            owner,
            ids[nearest],
            indices[inside][nearest]
        )


    # ________________ Construct point ID map ___________________

    owner[owner == len(points)] = -1

    point_id_map = owner.reshape(height, width)


    # ________________ Get dense des0-I0 matches ________________

    v_des, u_des = np.nonzero(point_id_map >= 0)

    visible_point_ids = point_id_map[v_des, u_des]

    matches_init = pixels_init[visible_point_ids].astype(
        np.int64, copy=False
    )

    matches_des = np.column_stack(
        (u_des, v_des)
    ).astype(np.int64, copy=False)


    # ________________ Get visible projected centers ____________

    inside = (
        (u >= 0) & (u < width)
        & (v >= 0) & (v < height)
    )

    center_indices = indices[inside]

    center_u = u[inside]
    center_v = v[inside]

    visible = (
        point_id_map[center_v, center_u] == center_indices
    )

    for index, px, py in zip(
        center_indices[visible],
        center_u[visible],
        center_v[visible],
    ):
        pixels[int(index)] = (int(px), int(py))


    return pixels, point_id_map, matches_init, matches_des






def render_des0_from_pixels(point_id_map, colors, height, width):
    colors = np.asarray(colors)
    point_id_map = np.asarray(point_id_map)
    image = np.zeros((height, width, 3), dtype=colors.dtype)

    # Fill the complete visible footprints using their winning point colors.
    valid = point_id_map >= 0
    image[valid] = colors[point_id_map[valid]]

    return image





def save_des0_kfs_matches(
    test_path,
    output_dir,
    des0_kfs_matches,
    max_draw_matches=100,
):
    """
    Draw and save tracked matches between des0 and each keyframe.

    Inputs:
        test_path         : Folder containing des0.png and keyframes.
        output_dir        : Folder where visualizations are saved.
        des0_kfs_matches  : tracking_result["matches"].
        max_draw_matches  : Maximum matches to draw per image.
                            Set to None to draw all matches.
    """

    os.makedirs(output_dir, exist_ok=True)

    des_0 = ImageHandling.load_np_img(
        f"{test_path}/des0.png"
    )

    rng = np.random.default_rng(0)

    for kf_name, kf_matches in des0_kfs_matches.items():

        matches_des = kf_matches["matches_des"]
        matches_kf = kf_matches["matches_kf"]

        n_matches = len(matches_des)

        if n_matches == 0:
            print(f"No matches found for {kf_name}")
            continue

        # Randomly sample matches for visualization.
        indices = np.arange(n_matches)

        if max_draw_matches is not None and n_matches > max_draw_matches:

            indices = rng.choice(
                n_matches,
                size=max_draw_matches,
                replace=False
            )

        # Load keyframe.
        kf_img = ImageHandling.load_np_img(
            f"{test_path}/{kf_name}"
        )

        # Draw matches.
        matches_img = ImageHandling.draw_matches(
            matches_des[indices],
            matches_kf[indices],
            des_0,
            kf_img
        )

        # Save visualization.
        kf_stem = os.path.splitext(kf_name)[0]

        ImageHandling.save_img(
            matches_img,
            f"des0_to_{kf_stem}",
            output_dir
        )

        print(
            f"des0 -> {kf_name}: "
            f"{len(indices)}/{n_matches} matches drawn"
        )





def save_surviving_matches(
    test_path,
    output_dir,
    tracking_result,
    min_observations=3,
    max_draw_matches=100,
):
    """
    Draw and save des0-KF matches that survive across multiple images.

    min_observations includes I0 but excludes des0.

        2 -> I0 + at least 1 KF
        3 -> I0 + at least 2 KFs
        4 -> I0 + at least 3 KFs

    Observations do not need to be consecutive.
    """

    save_dir = os.path.join(
        output_dir,
        f"surviving_matches_min{min_observations}"
    )

    os.makedirs(save_dir, exist_ok=True)

    des_0 = ImageHandling.load_np_img(
        f"{test_path}/des0.png"
    )

    table = tracking_result["table"]
    matches = tracking_result["matches"]


    # ________________ Count observations per track ______________

    # Column 0 = des0
    # Column 1 = I0
    # Column 2 onwards = keyframes

    valid = np.isfinite(table[:, 1:, :]).all(axis=2)

    n_observations = valid.sum(axis=1)

    surviving = n_observations >= min_observations

    print(f"Total unique source points: {len(table)}")
    print(f"Surviving tracks: {surviving.sum()}")


    # ________________ Draw surviving matches ____________________

    rng = np.random.default_rng(0)

    for kf_name, kf_matches in matches.items():

        track_ids = kf_matches["track_ids"]

        # Keep only features surviving in enough images.
        keep = surviving[track_ids]

        matches_des = kf_matches["matches_des"][keep]
        matches_kf = kf_matches["matches_kf"][keep]

        n_matches = len(matches_des)

        print(
            f"{kf_name}: {n_matches}/{len(track_ids)} "
            f"surviving matches"
        )

        if n_matches == 0:
            continue

        # Random sampling for visualization only.
        indices = np.arange(n_matches)

        if max_draw_matches is not None and n_matches > max_draw_matches:

            indices = rng.choice(
                n_matches,
                size=max_draw_matches,
                replace=False
            )

        kf_img = ImageHandling.load_np_img(
            f"{test_path}/{kf_name}"
        )

        matches_img = ImageHandling.draw_matches(
            matches_des[indices],
            matches_kf[indices],
            des_0,
            kf_img
        )

        kf_stem = os.path.splitext(kf_name)[0]

        ImageHandling.save_img(
            matches_img,
            f"des0_to_{kf_stem}",
            save_dir
        )




#______________________________________________________________________________________________________________________________________________________________________________________________________________
#______________________________________________________________________________________________________________________________________________________________________________________________________________


def main() :


    # Load Main compos and elements _______________________________________________________________________________________  

    # Loading moge, gs1, gs1_intrins, making the mesh_handling, 
    moge_model3 = MoGeModelV3.from_pretrained("microsoft/moge-3-vitl").to("cuda").eval()
    gaussians1 = GaussiansHandling.load_gaussians_from_ply(gs1_ply_path)
    gs1_recon = PosesHandling.get_recons(gs1_sfm_path)

    """
    K_gs1 = PosesHandling.get_cam_matrix(gs1_recon)
    intrins_gs1 = GaussiansHandling.turn_cam_matrix_to_gsplat_format(K_gs1)   

    fx_moge = K_gs1[0, 0]
    fy_moge = K_gs1[1, 1]
    cx_moge = K_gs1[0, 2]
    cy_moge = K_gs1[1, 2]   
    #"""

    """livingroom
    # lvl 1-4
    fx_moge = 1586.4139278970772
    fy_moge = 1588.1052572089864
    cx_moge = 778.5
    cy_moge = 519.0
    gs_scaling_factor = 1.0 / 2.12
    """

    """thehouse
    # lvl 4
    fx_moge = 913.4813339710236
    fy_moge = 913.4813733100891
    cx_moge = 666.0
    cy_moge = 438.0
    gs_scaling_factor = 1.0 / 1.0
    """
    
    """
    # lvl 1-3
    fx_moge = 1035.44232036451
    fy_moge = 1035.4423742294312
    cx_moge = 666.0
    cy_moge = 438.0
    gs_scaling_factor = 1.0 / 1.0
    """


    """ playroom
    # lvl 4
    fx_moge = 727.6869659423828
    fy_moge = 727.6869812011719
    cx_moge = 632.0 
    cy_moge = 416.0
    gs_scaling_factor = 1.0 / 2.65
    """
    
    #"""
    # lvl 1-3
    fx_moge = 1040.0290120583456
    fy_moge = 1040.2378644416935
    cx_moge = 632.0 
    cy_moge = 416.0
    gs_scaling_factor = 1.0 / 2.65
    #"""

    """
    moge_intrins  = np.array([
    [fx_moge, 0.0, cx_moge],
    [0.0, fy_moge, cy_moge],
    [0.0, 0.0, 1.0]], dtype=np.float64)
    """
    
    fx_moge, fy_moge = 1040.0290120583456, 1040.2378644416935
    cx_moge, cy_moge = 632.0, 416.0
    gs_scaling_factor = 1.0 / 2.65

    # Get fovx
    #"""
    fov_x_rad = 2 * np.arctan(CAM_W / (2 * fx_moge))
    fov_x_deg = np.rad2deg(fov_x_rad)
    #"""
    
    # Init img & init pose gs1 & P0
    #"""
    init_img = ImageHandling.load_np_img(f"{gs1_sfm_path}/images/{init_img_gs1_name}")  
    init_img_pose_gs1 = PosesHandling.get_img_sfm_pose(gs1_recon, init_img_gs1_name)
    #"""

    # scaling the global 3dgs and init pose _____________________
    #"""
    gaussians1 = GaussiansHandling.scale_gaussians(gaussians1, gs_scaling_factor)
    init_img_pose_gs1 = GaussiansHandling.scale_pose(init_img_pose_gs1, gs_scaling_factor)
    #"""
    
    #GaussiansHandling.turn_gaussians_to_ply(gaussians1,"/home/user/Bureau/visual_navigation/IBVS_CODE/my_results/online_ibvs_test/gs_scaled.ply")
    #return

    # Getting P0
    #"""
    masked_moge_points_cam_init, masked_moge_colors_init, all_moge_points_cam_init, all_moge_colors_init, moge_mask_init, _ , normals_init = GaussiansHandling.get_moge_points(
        init_img, model_reso_lvl=moge_model_reso_lvl, depth_edge_threshold=moge_depth_edge_threshold, moge_model=moge_model3, use_fp16_bool=False, fov_x=fov_x_deg) 
    init_moge_points_o3d =  MeshHandling.turn_points_to_o3d(masked_moge_points_cam_init, masked_moge_colors_init)

    del moge_model3
    gc.collect()
    torch.cuda.empty_cache()
    #"""

    """
    masked_moge_points_cam_init, masked_moge_colors_init, all_moge_points_cam_init, all_moge_colors_init, moge_mask_init, moge_intrins, normals_init = GaussiansHandling.get_moge_points(
            init_img, model_reso_lvl=moge_model_reso_lvl, depth_edge_threshold=moge_depth_edge_threshold, moge_model=moge_model3, use_fp16_bool=False) 
    init_moge_points_o3d =  MeshHandling.turn_points_to_o3d(masked_moge_points_cam_init, masked_moge_colors_init)        
    """
    
    
    # Get the intrins of moge
    """
    fx_moge = moge_intrins[0, 0].item() * CAM_W
    fy_moge = moge_intrins[1, 1].item() * CAM_H
    cx_moge = moge_intrins[0, 2].item() * CAM_W
    cy_moge = moge_intrins[1, 2].item() * CAM_H
    """
    
    #"""
    moge_intrins = np.array([
    [fx_moge, 0.0, cx_moge],
    [0.0, fy_moge, cy_moge],
    [0.0, 0.0, 1.0]], dtype=np.float64)
    intrins_gs = GaussiansHandling.turn_cam_matrix_to_gsplat_format(moge_intrins)   
    #"""
    
    mesh_handling = MeshHandling(CAM_W, CAM_H, fx=fx_moge, fy=fy_moge, cx=cx_moge, cy=cy_moge,)
    ibvs_tools = IbvsTools(CAM_W, CAM_H, fx=fx_moge, fy=fy_moge, cx=cx_moge, cy=cy_moge,)



    # Saving init infos_______________________
    
    """
    # Save init img, and P0.o3d
    ImageHandling.save_img(init_img, "init_img", case_test_path)  
    
    # Save P0 infos
    MeshHandling.save_o3dpcd(init_moge_points_o3d, moge_path) 
    MyUtils.save_arrays_to_npy(f"{parent_case_test_path}/all_moge_points1.npy", 0, all_moge_points_cam_init)
    MyUtils.save_arrays_to_npy(f"{parent_case_test_path}/all_moge_colors1.npy", 0, all_moge_colors_init)
    MyUtils.save_arrays_to_npy(f"{parent_case_test_path}/moge_mask1.npy", 0, moge_mask_init)
    """



    # Generate des imgs from different levels _________________________________________________________________________________

    """
    #for diff_lvl in range(1, 4):          # Levels 1, 2, 3
    for diff_lvl in range(4, 5):     
        lvl_path = Path(f"{case_test_path}/all_lvl_des") / f"level_{diff_lvl}"
        lvl_path.mkdir(parents=True, exist_ok=True)

        #for tst_nbr in range(1, 11):      # Tests 1 to 10
        for tst_nbr in range(1, 101):      # Tests 1 to 10
            print(f"Generating level {diff_lvl}, test {tst_nbr}")

            moge_des_pose = generate_random_des_pose(
                init_img, all_moge_points_cam_init,
                moge_mask_init, mesh_handling,
                init_moge_points_o3d, diff_lvl)

            des_estim_img, depth = mesh_handling.render_mesh_pic([init_moge_points_o3d], moge_des_pose)

            # Save initimg, moge0, des0_mask, moge_des_pose
            ImageHandling.save_img(des_estim_img, f"{tst_nbr}_des0", str(lvl_path))
            des_mask = ImageHandling.get_mask_frm_depth(depth) 
            MyUtils.save_arrays_to_npy(f"{case_test_path}/all_lvl_des/level_{diff_lvl}/{tst_nbr}_desmask.npy", 0, des_mask)
            MyUtils.save_arrays_to_npy(f"{case_test_path}/all_lvl_des/level_{diff_lvl}/{tst_nbr}_des_moge_pose.npy", 0, moge_des_pose)
      
    #return
    """


    

    # Align all saved des0 imgs frm all lvls ________________________________________________________

    """
    # Get all estimated desired images.
    des_imgs_paths = get_lvl_des_paths(case_test_path, levels=[4], tst_nbrs=range(1, 101))
    print("des_imgs_paths  : ", des_imgs_paths)
                                                                     
    # Give every image a unique name for COLMAP.
    alignment_inputs_path = Path(case_test_path) / "alignment_inputs"
    alignment_inputs_path.mkdir(parents=True, exist_ok=True)

    aligned_names = {}
    unique_des_paths = []

    for des_path in map(Path, des_imgs_paths):
        unique_name = f"{des_path.parent.name}_{des_path.name}"
        unique_path = alignment_inputs_path / unique_name
        shutil.copy2(des_path, unique_path)

        aligned_names[str(des_path)] = unique_name
        unique_des_paths.append(str(unique_path))

    # Align all images.
    if not (os.path.isdir(gs1_sfm_aligned_path)) :
        MyUtils.copy_any(gs1_sfm_path, gs1_sfm_aligned_path, overwrite=True)
    PosesHandling.align_new_images(unique_des_paths, gs1_sfm_aligned_path, sequential=True)
    
    #return
    """
    




    # After alignement, we render the GT corresps to all des0 and save ______________________________________________________________

    """    
    # Get all estimated desired images.
    des_imgs_paths = get_lvl_des_paths(case_test_path, levels=4, tst_nbrs=range(1, 101))

    # Recreate the same original-path -> COLMAP-name mapping.
    des_paths = [Path(path) for path in des_imgs_paths]
    aligned_names = {
        str(des_path): f"{des_path.parent.name}_{des_path.name}"
        for des_path in des_paths}

    recons1_align = PosesHandling.get_recons(gs1_sfm_aligned_path)

    # Render and save all ground-truth desired images.
    for des_path in des_paths:
        aligned_name = aligned_names[str(des_path)]
        tst_nbr = des_path.stem.replace("_des0", "")

        try:
            gt_des_pose = PosesHandling.get_img_sfm_pose(recons1_align, aligned_name)
        except Exception as error:
            print(f"Could not get pose for {aligned_name}: {error}")
            continue

        gt_des_img, _ = GaussiansHandling.render_gs_pic(*gaussians1, gt_des_pose, intrins_gs1, CAM_W, CAM_H)
        ImageHandling.save_img(gt_des_img, f"{tst_nbr}_gt_des", str(des_path.parent))

        print(f"Saved {des_path.parent.name}/{tst_nbr}_gt_des.png")
    
    return
    """
    

    # Apply IBVS on GT des imgs _________________________________________________________________________________________________________  
    """
    # pick the des i want, make matches folder next to each one     
    gt_des_paths = get_lvl_des_paths(case_test_path, levels=[4], tst_nbrs=[1, 4, 7, 12, 15, 16, 27, 34, 42, 46], des_type= "gt_des")

    for gt_des_path in map(Path, gt_des_paths):
        diff_lvl = int(gt_des_path.parent.name.split("_")[-1])
        tst_nbr = int(gt_des_path.stem.split("_")[0])
        matches_save_path = gt_des_path.parent / f"{tst_nbr}_matches_folder"

        # Skip images whose matches folder already exists
        if matches_save_path.exists():
            continue

        matches_save_path.mkdir(parents=True, exist_ok=True)
        gt_ibvs_path = gt_des_path.parent / f"{tst_nbr}_gt_ibvs.npy"
        gt_des_img = ImageHandling.load_np_img(gt_des_path)

        # Run dyna IBVS on gt_des
        print(f"Running level {diff_lvl}, test {tst_nbr}")
        try:
            dyna_ibvs(
                gaussians1, intrins_gs1, init_img_pose_gs1,
                gt_des_img, gt_ibvs_path, matches_save_path)
        except Exception as error:
            print(
                f"\nError in gt_ibvs for level {diff_lvl}, "
                f"test {tst_nbr}: {type(error).__name__}: {error}")
            traceback.print_exc()
            continue
    
    return
    """

 
    # Prepare the case test folders for the clean desired imgs _________________________________________________________________________________
    
    from run_gs_variants import INPUTS, VARIANTS, finished, write_outcome
    from contextlib import redirect_stdout

    for archived, diff_lvl, case_nbr, reference in [('/home/user/Bureau/visual_navigation/IBVS_CODE/my_results/online_ibvs_test/playroom/playroom_case1/level_2/case_1_gs', 2, 1, ('/home/user/Bureau/visual_navigation/IBVS_CODE/my_results/online_ibvs_test/playroom/playroom_case1/gs1_sfm_aligned', 'level_2_1_des0.png')), ('/home/user/Bureau/visual_navigation/IBVS_CODE/my_results/online_ibvs_test/playroom/playroom_case1/level_2/case_2_gs', 2, 2, ('/home/user/Bureau/visual_navigation/IBVS_CODE/my_results/online_ibvs_test/playroom/playroom_case1/gs1_sfm_aligned', 'level_2_2_des0.png')), ('/home/user/Bureau/visual_navigation/IBVS_CODE/my_results/online_ibvs_test/playroom/playroom_case1/level_3/case_1_gs', 3, 1, ('/home/user/Bureau/visual_navigation/IBVS_CODE/my_results/online_ibvs_test/playroom/playroom_case1/gs1_sfm_aligned', 'level_3_1_des0.png')), ('/home/user/Bureau/visual_navigation/IBVS_CODE/my_results/online_ibvs_test/playroom/playroom_case1/level_3/case_2_gs', 3, 2, ('/home/user/Bureau/visual_navigation/IBVS_CODE/my_results/online_ibvs_test/playroom/playroom_case1/gs1_sfm_aligned', 'level_3_2_des0.png'))]:
      for variant in VARIANTS:
        new_case_test_path = Path(f"{archived}_{variant}")
        if finished(new_case_test_path):
            continue
        if new_case_test_path.exists():
            attempt = 1
            while (backup := new_case_test_path.with_name(f"{new_case_test_path.name}_partial_{attempt:02d}")).exists():
                attempt += 1
            new_case_test_path.rename(backup)
        new_case_test_path.mkdir()
        print(f"[case] Starting {scene_name} level {diff_lvl}, case {case_nbr}, {variant}", flush=True)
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
            MyUtils.add_line_to_text(configs_path, f"Worker = {variant}")
            MyUtils.add_line_to_text(configs_path, f"Aligned pose = {reference[0]} / {reference[1]}")
            MyUtils.add_line_to_text(configs_path, f"Scene scale = {gs_scaling_factor}")

            # Adding intrs to text    
            #"""
            intrins_line = f"fx_moge {fx_moge} , fy_moge {fy_moge}, cx_moge {cx_moge}, cy_moge {cy_moge}"
            MyUtils.add_line_to_text(configs_path, "Intrinsics______")
            MyUtils.add_line_to_text(configs_path, intrins_line)
            #"""

            # Load the des pose
            moge_des_trans = MyUtils.load_frst_dict_np_elmnt(init_des_trans_npy_path)
            #des_estim_img, depth = mesh_handling.render_mesh_pic([moge_points_o3d], moge_des_trans)    

            #______________________________________________________________

            # Get I*0 to start ibvs, init_frame for ibvs next frame selection
            des_img = ImageHandling.load_np_img(f"{des_imgs_path}/des0.png")
            des_img_mask = MyUtils.load_frst_dict_np_elmnt(f"{des_imgs_path}/des_masks.npy")

            # Get init pose in gs1 for ibvs start, and des poses in gs1 for GT
            gs1_recon_align = PosesHandling.get_recons(reference[0])
            gt_des_pose_gs1 = PosesHandling.get_img_sfm_pose(gs1_recon_align, reference[1])
            gt_des_pose_gs1 = GaussiansHandling.scale_pose(gt_des_pose_gs1, gs_scaling_factor)
            #gt_des_img = ImageHandling.load_np_img(f"{des_imgs_path}/gt_des.png")

            # Load clouds1 infos
            """
            all_moge_points_init = MyUtils.load_frst_dict_np_elmnt(f"{parent_case_test_path}/all_moge_points1.npy")
            all_moge_colors1 = MyUtils.load_frst_dict_np_elmnt(f"{parent_case_test_path}/all_moge_colors1.npy")
            moge_mask1 = MyUtils.load_frst_dict_np_elmnt(f"{parent_case_test_path}/moge_mask1.npy")
            """
            
            #dyna_ibvs(gaussians1, intrins_gs, init_img_pose_gs1, des_img, des_img_mask, gt_des_pose_gs1, new_case_test_path)
            #continue

            # Start multi-process elements // We can use fork or spawn (fork is faster and works on ubuntu)
            ctx = mp.get_context("spawn")
            manager = ctx.Manager()
            shared = manager.dict()
            shared["stop"] = False
            kf_queue = ctx.Queue()
            des_img_queue = ctx.Queue()
            kf_event = ctx.Event()
            des_img_event = ctx.Event()
            stop_event = ctx.Event()

            # Starting the ibvs and gs loops after getting all the infos we need
            p1 = ctx.Process(target=dyna_ibvs_loop_fixed_depth if variant == "fixed_depth" else dyna_ibvs_loop_fixed_features, args=(shared, stop_event, kf_queue, des_img_queue, kf_event, gaussians1, init_img_pose_gs1, gt_des_pose_gs1, init_img, des_img, fx_moge, fy_moge, new_case_test_path))
            #p2 = ctx.Process(target=local_cloud_loop, args=(shared, stop_event, kf_queue, des_img_queue, des_img_event, all_moge_points_cam_init, masked_moge_points_cam_init, all_moge_colors_init, masked_moge_colors_init, moge_mask_init, moge_des_trans, moge_intrins, init_img, new_case_test_path))
            #p2 = ctx.Process(target=local_mesh_loop, args=(shared, stop_event, kf_queue, des_img_queue, des_img_event, all_moge_points_cam_init, all_moge_colors_init, moge_mask_init, moge_des_trans, moge_intrins, init_img, new_case_test_path))
            p2 = ctx.Process(target=local_gs_loop, args=(shared, stop_event, kf_queue, des_img_queue, des_img_event, all_moge_points_cam_init, all_moge_colors_init, moge_mask_init, normals_init, moge_des_trans, moge_intrins, init_img, new_case_test_path))

            p1.start()
            p2.start()
            p1.join()
            p2.join()

            # Check whether they finished successfully.
            if p1.exitcode != 0 or p2.exitcode != 0:
                message = (
                    f"Child-process failure\n"
                    f"IBVS exit code: {p1.exitcode}\n"
                    f"GS exit code: {p2.exitcode}\n")
                save_case_error( new_case_test_path, "main process", message)
                print(f"Failed level {diff_lvl}, case {case_nbr}: " f"IBVS={p1.exitcode}, GS={p2.exitcode}")
            
            write_outcome(new_case_test_path, p1.exitcode, p2.exitcode, ibvs_pxl_error_conv)
        except KeyboardInterrupt:
            for child in (p1, p2):
                if child is not None and child.is_alive():
                    child.terminate()
                    child.join()
            raise
        except Exception as error:
            save_case_error(new_case_test_path, "main iteration", traceback.format_exc())
            (new_case_test_path/"outcome.txt").write_text(f"FAILED\n{type(error).__name__}: {error}\n")
        finally:
            if manager is not None:
                manager.shutdown()
            outcome = new_case_test_path / "outcome.txt"
            if outcome.is_file():
                lines = outcome.read_text().splitlines()
                print(f"[case] {{scene_name}} level {{diff_lvl}}, case {{case_nbr}}, {{variant}}. {{lines[0]}}. {{lines[1]}}", flush=True)

    return




    
if __name__ == "__main__":
    main()































   # __________________ The old intrinsics 


    """livingroom
    fx_moge = 1586.4139278970772
    fy_moge = 1588.1052572089864
    cx_moge = 778.5
    cy_moge = 519.0
    gs_scaling_factor = 1.0 / 2.12
    """

    """thehouse
    fx_moge = 913.4813339710236
    fy_moge = 913.4813733100891
    cx_moge = 666.0
    cy_moge = 438.0
    gs_scaling_factor = 1.0 / 1.0
    """
    
    """ __gs1 ones
    fx_moge = 1035.44232036451
    fy_moge = 1035.4423742294312
    cx_moge = 666.0
    cy_moge = 438.0
    gs_scaling_factor = 1.0 / 1.0
    """


    """ playroom
    fx_moge = 727.6869659423828
    fy_moge = 727.6869812011719
    cx_moge = 632.0 
    cy_moge = 416.0
    gs_scaling_factor = 1.0 / 2.65
    """
    
    """
    fx_moge = 1040.0290120583456
    fy_moge = 1040.2378644416935
    cx_moge = 632.0 
    cy_moge = 416.0
    gs_scaling_factor = 1.0 / 2.65
    """











    # ________________ matching des0 with all kfs ______________________________

    
    """
    # des0 dense matching test ____________________
    test_path = (
        "/home/user/Bureau/visual_navigation/IBVS_CODE/my_results/"
        "online_ibvs_test/playroom/playroom_case1/level_4/"
        "case_25_gs/test_matches")
    
    output_dir = os.path.join(test_path, "tracked_matches")
    os.makedirs(output_dir, exist_ok=True)

    
    des_0 = ImageHandling.load_np_img(f"{test_path}/des0.png")
    init_img = ImageHandling.load_np_img(f"{test_path}/init_img.png")

    kf_names = [
        "keyframe1.png",
        "keyframe6.png",
        "keyframe7.png",
        "keyframe11.png",
        "keyframe13.png",
        "keyframe14.png",
        "keyframe16.png",
        "keyframe17.png", 
        "keyframe18.png",
        "keyframe19.png",
        "keyframe20.png",
        "keyframe21.png",
        "keyframe4.png",
        "keyframe5.png",
        "keyframe8.png",
        "keyframe15.png"]


    # Get the dense I0-des0 correspondences BEFORE tracking.
    init_des_pose = MyUtils.load_frst_dict_np_elmnt(
        f"{test_path}/init_des_trans.npy")
    
    des_render, des_depth = mesh_handling.render_mesh_pic([init_moge_points_o3d], init_des_pose)

    if des_0.shape[:2] != des_depth.shape:
        raise ValueError("des0.png and the rendered desired depth have different sizes.")

    if np.asarray(moge_mask_init).shape != init_img.shape[:2]:
        raise ValueError("moge_mask_init must match init_img.png's dimensions.")

    P0_reprojections, point_id_map, matches_init_dense, matches_des_dense = (
        matching_I0_to_des0(
            masked_moge_points_cam_init,
            init_des_pose,
            des_depth,
            fx_moge,
            fy_moge,
            cx_moge,
            cy_moge,
            moge_mask_init=moge_mask_init,
            point_size=3))

    # ________________ Check dense correspondences _________________

    n_matches = len(matches_des_dense)

    n_unique_des = len(
        np.unique(matches_des_dense, axis=0)
    )

    n_unique_init = len(
        np.unique(matches_init_dense, axis=0)
    )

    n_covered = np.count_nonzero(point_id_map >= 0)

    n_total = point_id_map.size

    print("\\n========== Dense matching statistics ==========")

    print(f"Total correspondences  : {n_matches}")
    print(f"Unique des0 pixels     : {n_unique_des}")
    print(f"Unique I0 pixels       : {n_unique_init}")

    print(f"Duplicated des0 pixels : {n_matches - n_unique_des}")
    print(f"Repeated I0 pixels     : {n_matches - n_unique_init}")

    print(f"Covered des0 pixels    : {n_covered}")
    print(f"Total des0 pixels      : {n_total}")

    print(f"Coverage               : {100*n_covered/n_total:.2f}%")

    if n_unique_init > 0:
        print(
            f"Pixels per owner       : "
            f"{n_matches/n_unique_init:.2f}"
        )

    assert n_matches == n_unique_des
    assert n_matches == n_covered
    assert n_unique_init <= n_unique_des

    print("===============================================\\n")

    np.savez_compressed(
        os.path.join(output_dir, "dense_des0_to_I0.npz"),
        matches_des=matches_des_dense,
        matches_init=matches_init_dense)

    print(f"Dense des0-I0 correspondences: {len(matches_des_dense)}")



    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    max_draw_matches = 100
    show_final = True
    save_pairwise = True

    tracking_result = tracker.track_des0_matches(
        test_path=test_path,
        matches_des_init=matches_des_dense,
        matches_init_des=matches_init_dense,
        ibvs_tools=ibvs_tools,
        ImageHandling=ImageHandling,
        kf_names=kf_names,
        max_matches=9999,
        anchor=0.49,
        radius=1.5,
        agreement=1.5,
        collision=0.5,
        margin=0.15,
        gap=0.2,
        hop=0.35,
    )

    names = tracking_result["names"]
    des0_kfs_matches = tracking_result["matches"]
    fields = ("names", "table", "parent", "cost", "support",
            "owner_of_seed", "representative")
    np.savez_compressed(out / "des0_tracks.npz",
                        **{key: tracking_result[key] for key in fields})

    # Save all accepted tracks before drawing anything.
    for frame_id, kf_name in enumerate(kf_names, start=2):
        m = des0_kfs_matches[kf_name]
        ids = m["track_ids"]
        m["paths"] = [tracker.route(tracking_result, int(k), frame_id) for k in ids]
        paths = np.asarray([" -> ".join(p) for p in m["paths"]], dtype=np.str_)
        path = out / f"des0_to_{Path(kf_name).stem}.npz"
        np.savez_compressed(
            path,
            matches_des=m["matches_des"],
            matches_kf=m["matches_kf"],
            track_ids=ids,
            seed_indices=m["seed_indices"],
            paths=paths,
            cost=tracking_result["cost"][ids, frame_id],
            support=tracking_result["support"][ids, frame_id],
        )
        print(f"Saved {len(ids)} matches to {path}")


    # ________________ Draw and save des0-KFs matches ________________

    save_des0_kfs_matches(
        test_path=test_path,
        output_dir=output_dir,
        des0_kfs_matches=tracking_result["matches"],
        max_draw_matches=1000)

    save_surviving_matches(
        test_path=test_path,
        output_dir=output_dir,
        tracking_result=tracking_result,
        min_observations=6,
        max_draw_matches=100)

    return
    """





    """
    # The init gs tests ___________________________________________________________________________________________
    #______________________________________________________________________________________________________________


    # Configs
    save_path = "/home/user/Bureau/visual_navigation/IBVS_CODE/my_results/other_tests/gs_init_frm_nmrls_test/playroom"
    new_case_test_path = f"{parent_case_test_path}/level_1/case_6"
    update_case_paths(new_case_test_path) 
    recons_gs2 = PosesHandling.get_recons(sfm_path)
    
    # init pose in gs2 nd align moges
    init_pose_gs2 = PosesHandling.get_img_sfm_pose(recons_gs2, "init_img.png")
    all_moge_points_init = LinAlgeb.transform_points_to_world(all_moge_points_cam_init, init_pose_gs2)
    all_moge_points_init_o3d = MeshHandling.turn_points_to_o3d(all_moge_points_init, all_moge_colors_init)

    # getting kf and kf's gs2_pose
    curr_keyframe = ImageHandling.load_np_img(f"{sfm_path}/images/keyframe1.png")
    kf_pose_gs2 = PosesHandling.get_img_sfm_pose(recons_gs2, "keyframe1.png")

    # getting kf's moge points nd align it with gs2
    masked_moge_points_cam_kf, masked_moge_colors_kf, all_moge_points_cam_kf, all_moge_colors_kf, moge_mask_kf, moge_intrins, normals_kf = GaussiansHandling.get_moge_points(
        curr_keyframe, fov_x=fov_x_deg, model_reso_lvl=moge_model_reso_lvl, depth_edge_threshold=moge_depth_edge_threshold,moge_model=moge_model3) 
    all_moge_points_kf = LinAlgeb.transform_points_to_world(all_moge_points_cam_kf, kf_pose_gs2)

    # load current gaussian and render kf and get the alpha mask
    gaussians_init = GaussiansHandling.load_gaussians_from_ply(f"/home/user/Bureau/visual_navigation/IBVS_CODE/my_results/other_tests/gs_init_frm_nmrls_test/playroom/new_gs/init/gaussians.ply")
    kf_gs_render, kf_gs_depth, alpha_map = GaussiansHandling.render_gs_pic(*gaussians_init, kf_pose_gs2, intrins_gs1, CAM_W, CAM_H, rndr_alpha=True)
    alpha_mask = GaussiansHandling.get_low_alpha_mask(alpha_map, alpha_threshold=0.5)
    final_kf_mask = alpha_mask & moge_mask_kf
    """
    
    # re align kf moge with gs2 : ftr matching -> getting corresp 3ds -> umeyama 
    """
    matches_init, matches_kf = ibvs_tools.filtered_matching(init_img, curr_keyframe, max_matches=30) # both maks to def None cuz both kf nd init are frm gs1 with no depthedges 
    matched_3d_points_init, matched_3d_points_kf = MeshHandling.get_corresp_3d_point_matches(matches_init, matches_kf, moge_mask_init, moge_mask_kf, all_moge_points_init, all_moge_points_kf)        
    _, s, R, t = MeshHandling.align_points(matched_3d_points_kf, matched_3d_points_init)
    all_moge_points_kf_fltnd = LinAlgeb.reshape_to_flat(all_moge_points_kf)
    all_moge_points_kf_fltnd = (s * (R @ all_moge_points_kf_fltnd.T)).T + t
    all_moge_points_kf = LinAlgeb.reshape_to_image(all_moge_points_kf_fltnd, CAM_H, CAM_W)
    """


    # get surfaces of the new points of the keyframe
    """
    normal_groups, normal_label_map = MeshHandling.group_points_by_normals(points=all_moge_points_kf, normals=normals_kf, valid_mask=final_kf_mask)
    organized_sub_surfaces = MeshHandling.organize_planar_subsurfaces(points=all_moge_points_kf, label_map=normal_label_map)
    #surfaces_img, subsurfaces_img = mesh_handling.render_planar_structure_imgs(all_moge_points_kf_aligned, organized_sub_surfaces, kf_pose_gs2)
    MyUtils.save_arrays_to_npy(f"{save_path}/organized_sub_surfaces_kf.npy", 0, organized_sub_surfaces)   
    #return
    """

    """
    surfaces_kf = MyUtils.load_frst_dict_np_elmnt(f"{save_path}/organized_sub_surfaces_kf.npy") 
    surfaces_kf_img, subsurfaces_kf_img = mesh_handling.render_planar_structure_imgs(all_moge_points_kf, surfaces_kf, kf_pose_gs2)
    ImageHandling.save_img(subsurfaces_kf_img, "subsurfaces_kf_img", save_path)
    
    masked_kf = ImageHandling.apply_mask_on_img(curr_keyframe, final_kf_mask)
    ImageHandling.save_img(masked_kf, "masked_kf", save_path)

    texture_map_kf, texture_mask_kf = ImageHandling.compute_texturemap_and_mask(curr_keyframe)
    ImageHandling.save_img(texture_mask_kf, "txtr_mask_kf", save_path)


    gaussians_kf = GaussiansHandling.turn_surfaces_to_gaussians(points=all_moge_points_kf, colors=all_moge_colors_kf, organized_subsurfaces=surfaces_kf, 
                                                             texture_mask=texture_mask_kf)

    gaussians = GaussiansHandling.merge_2_gaussians(gaussians_init, gaussians_kf)

    kf_render_new_gs, _ = GaussiansHandling.render_gs_pic(*gaussians, kf_pose_gs2, intrins_gs1, CAM_W, CAM_H)
    ImageHandling.save_img(kf_render_new_gs, "kf_render_new_gs", save_path)

    GaussiansHandling.turn_gaussians_to_ply(gaussians, f"{save_path}/gaussians.ply")

    return
    """



    # Turning surfaces to gaussians ____________________________________________________________
    """
    surfaces_init = MyUtils.load_frst_dict_np_elmnt(f"{save_path}/organized_sub_surfaces.npy")   
    texture_map, texture_mask = ImageHandling.compute_texturemap_and_mask(init_img)
    ImageHandling.save_img(texture_mask, "txtr_mask", save_path)
    gaussians = GaussiansHandling.turn_surfaces_to_gaussians(points=all_moge_points_init_scaled, colors=all_moge_colors_init, organized_subsurfaces=surfaces_init, 
                                                             texture_mask=texture_mask, scale_multiplier=1.5)
    GaussiansHandling.turn_gaussians_to_ply(gaussians, f"{save_path}/gaussians.ply")
    #return
    """



    # Render a representation from all keyframes____________________________________________________________________________________

    """
    save_path_rndrs = f"{save_path}/new_gs/init3/"
    
    # Get des pose gs2
    init_des_trans = MyUtils.load_frst_dict_np_elmnt(init_des_trans_npy_path) 
    des_pose_gs2 = LinAlgeb.transform_pose(init_des_trans, init_pose_gs2)

    # Load the saved gaussian
    gaussians = GaussiansHandling.load_gaussians_from_ply(f"{save_path}/gaussians.ply")

    # Render the desired img and save it
    #des_rndr, _ = mesh_handling.render_mesh_pic([all_moge_points_scaled_o3d], des_pose_gs2)
    des_rndr, _ = GaussiansHandling.render_gs_pic(*gaussians, des_pose_gs2, intrins_gs1, CAM_W, CAM_H)
    ImageHandling.save_img(des_rndr, "des_rndr", save_path_rndrs)

    # Render all keyframes and save them
    keyframe_names=["init_img.png", "keyframe1.png", "keyframe2.png", "keyframe3.png", "keyframe4.png", "keyframe5.png"] 
    for kf_name in keyframe_names :
        kf_pose_gs2 = PosesHandling.get_img_sfm_pose(recons_gs2, kf_name)
        #kf_rndr, _ = mesh_handling.render_mesh_pic([all_moge_points_scaled_o3d], kf_pose_gs2)
        kf_rndr, _ = GaussiansHandling.render_gs_pic(*gaussians, kf_pose_gs2, intrins_gs1, CAM_W, CAM_H)
        ImageHandling.save_img(kf_rndr, f"{kf_name}_rndr", save_path_rndrs)

    return
    """



    # Training a gs ____________________________________________________________________________
    """
    GaussiansHandling.run_gs_training(sfm_path=sfm_path, output_path=f"{save_path}/inria_output", gs_reso=gs_reso, gs_nbr_itrs=150, curr_case_gs2_path=f"{save_path}/gaussians.ply")
    return
    """
    #________________________________________________________________________________________________




    # ibvs on des 0 ________________________
    """
    new_case_test_path = "/home/user/Bureau/visual_navigation/IBVS_CODE/my_results/online_ibvs_test/thehouse/thehouse_case1/level_3/case_3_old/"
    des_img = ImageHandling.load_np_img(f"{new_case_test_path}/desired_imgs/des0.png")
    des0_ibvs_infos_npy_path = f"{new_case_test_path}/des0_ibvs_infos.npy"
    dyna_ibvs(gaussians1, intrins_gs1, init_img_pose_gs1, des_img, des0_ibvs_infos_npy_path, f"{new_case_test_path}/des0_matches")
    return
    """



    # testing gs refi :
    """
    local_gaussians = GaussiansHandling.load_gaussians_from_ply("/home/user/Bureau/visual_navigation/IBVS_CODE/my_results/online_ibvs_test/playroom/playroom_case1/level_4/case_2/results/kf_15/16_gaussians.ply")
    des0_img = ImageHandling.load_np_img(f"{des_imgs_path}/des0.png")
    intrins_gs2 = GaussiansHandling.turn_cam_matrix_to_gsplat_format(moge_intrins)
    des_pose_gs2 = MyUtils.load_frst_dict_np_elmnt("/home/user/Bureau/visual_navigation/IBVS_CODE/my_results/online_ibvs_test/playroom/playroom_case1/level_4/case_2/init_des_trans.npy")
    des0_mask = MyUtils.load_frst_dict_np_elmnt("/home/user/Bureau/visual_navigation/IBVS_CODE/my_results/online_ibvs_test/playroom/playroom_case1/level_4/case_2/desired_imgs/des_masks.npy")
    des_pose_gs2, _ = PosesHandling.optimize_keyframe_pose(des_pose_gs2, des0_img, local_gaussians, intrins_gs2, CAM_W, CAM_H, iterations=3000, frame_mask=des0_mask, downscale=1)    
    new_des, _ = GaussiansHandling.render_gs_pic(*local_gaussians, des_pose_gs2, intrins_gs2, CAM_W, CAM_H)
    ImageHandling.save_img(new_des, "new_des", "/home/user/Bureau/visual_navigation/IBVS_CODE/my_results/online_ibvs_test/playroom/playroom_case1/level_4/case_2/desired_imgs/")
    return
    """ 


         
     # Improve the GT des img _____________________________________________________________________
  
    """
    # Paths
    scene_path = "/home/user/Bureau/visual_navigation/IBVS_CODE/my_results/online_ibvs_test/new_tests/playroom"
    test_path = f"{scene_path}/case_19"
    global_gs_sfm_align_path = f"{scene_path}/gs1_sfm_aligned"
  
    gt_des_name = "level_4_19_des0.png"
  
    # Get desimg
    des_img = ImageHandling.load_np_img(f"{test_path}/des0.png")
    des0_mask = MyUtils.load_frst_dict_np_elmnt(f"{test_path}/des_masks.npy")
  
    # Gt init pose
    global_gs_align_recons = PosesHandling.get_recons(global_gs_sfm_align_path)
    des_gt_pose = PosesHandling.get_img_sfm_pose(global_gs_align_recons, gt_des_name)
    
    # optimize des0's gt pose on gs1
    des_gt_pose, _ = PosesHandling.optimize_keyframe_pose(des_gt_pose, des_img, gaussians1, intrins_gs1, CAM_W, CAM_H, iterations=2000, ssim_weight=0.2, frame_mask=des0_mask, learning_rate=1e-4, downscale=6)
  
    des_render, _ = GaussiansHandling.render_gs_pic(*gaussians1, des_gt_pose, intrins_gs1, CAM_W, CAM_H)
    ImageHandling.save_img(des_render, f"gt_des_dw_2ks", test_path)

    return
    """


















"""
def local_gs_loop(shared, stop_event, kf_queue, des_img_queue, des_img_event, moge_points1_cmfrm, moge_colors1, moge_mask1, moge_normals1, moge_des_trans, moge_intrins, init_img, new_case_test_path):
    import queue

    try:
        # Update the paths inside this process (a parallel process does not inherit later changes to the globals)
        update_case_paths(new_case_test_path)
        gs_results_path = f"{new_case_test_path}/results/"
        #gs_refi_path = f"{new_case_test_path}/results/gs_refi"

        # Init Vars
        gs_nbr_itrs = 200
        gs_nbr_itrs2 = 100
        pose_refi_itrs = 50
        last_2_kfs_weight = 4
        des_refi_itrs = 250

        i = kf_vrsn  = 0
        init = True
        is_last_kf = False
        poses_dict = {}; kf_names = []
        init_img_name = "init_img.png"
        des0_img = ImageHandling.load_np_img(f"{des_imgs_path}/des0.png")
        des0_mask = MyUtils.load_frst_dict_np_elmnt(des_masks_path)
                
        # cam_init is the origin, so the init pose is identity and the MoGe cam frame IS the world (gs2) frame.
        init_pose_gs2 = LinAlgeb.get_eye_matrix(4)
        des_pose_gs2 = moge_des_trans
        moge_points1 = moge_points1_cmfrm
        poses_dict[init_img_name] = init_pose_gs2
        ImageHandling.save_img(init_img, f"init_img", keyframes_path)
        #moge_points1_o3d = MeshHandling.turn_points_to_o3d(moge_points1, moge_colors1)

        # Intrinsics and helper objects
        fx_moge = moge_intrins[0, 0]; fy_moge = moge_intrins[1, 1]; cx_moge = moge_intrins[0, 2]; cy_moge = moge_intrins[1, 2]
        intrins_gs2 = GaussiansHandling.turn_cam_matrix_to_gsplat_format(moge_intrins)
        mesh_handling = MeshHandling(CAM_W, CAM_H, fx_moge, fy_moge, cx_moge, cy_moge)
        ibvs_tools = IbvsTools(CAM_W, CAM_H, fx_moge, fy_moge, cx_moge, cy_moge)
        fov_x_rad = 2 * np.arctan(CAM_W / (2 * fx_moge))
        fov_x_deg = np.rad2deg(fov_x_rad)

        # Load the MoGe model once at the beginning.
        _t = time.time()
        moge_model3 = MoGeModelV3.from_pretrained("microsoft/moge-3-vitl").to("cuda")
        msg = f"🟢{i}-Just Loaded Moge model"; dt = time.time() - _t; print(f"{msg} || {dt:.3f} s"); log_to_table(msg, "gs", dt)

        # Last-kf infos used for PnP pose estimation (init image is the first "last kf")
        last_kf_pose = init_pose_gs2
        last_kf_cloud_cam = moge_points1_cmfrm
        last_keyframe = init_img
        last_kf_moge_mask = moge_mask1

        while not shared["stop"] and not stop_event.is_set():
            curr_keyframe = None

            # Get the latest keyframe (drain the queue, keep the newest)
            while True:
                try:
                    curr_keyframe_list = kf_queue.get(timeout=0.2)
                except queue.Empty:
                    break
                curr_keyframe = curr_keyframe_list[0]
                is_last_kf = is_last_kf or curr_keyframe_list[2]
                kf_vrsn += 1
                i += 1
                msg = f"🟢🟢{i}-Received KF{kf_vrsn}"; print(msg); log_to_table(msg, "gs"); _t = time.time()

            if curr_keyframe is None:
                continue


            # We init GS using P0 for the init keyframe____________________

            if init:
                # Turn img to gaussians based on txtr (normals -> planar surfaces -> sub-surfaces -> gaussians)
                _, txtr_mask = ImageHandling.compute_texturemap_and_mask(init_img, threshold=0.08)
                normal_groups, normal_label_map = MeshHandling.group_points_by_normals(points=moge_points1, normals=moge_normals1, valid_mask=moge_mask1)
                organized_sub_surfaces = MeshHandling.organize_planar_subsurfaces(points=moge_points1, label_map=normal_label_map)
                local_gaussians = GaussiansHandling.turn_surfaces_to_gaussians(points=moge_points1, colors=moge_colors1, organized_subsurfaces=organized_sub_surfaces,
                                                                               texture_mask=txtr_mask, scale_multiplier=1.5)
                msg = f"🟢{i}-Init gaussians from P0"; dt = time.time() - _t; print(msg); log_to_table(msg, "gs", dt)   

            
            # Keyframe pose estimation with PnP ____________________________________

            # Init kf pose with Pnp (current keyframe X last keyframe's cloud)
            matched_2ds_last_kf, matched_2ds_curr_kf, _, _ = ibvs_tools.filtered_matching(last_keyframe, curr_keyframe, max_matches=80, mask1=last_kf_moge_mask) # 2D matches
            matched_3dpoints_lastkf_cam = MeshHandling.get_corresp_3d_points(matched_2ds_last_kf, last_kf_moge_mask, last_kf_cloud_cam) # corresp 3d points of last kf cloud
            R, t, _ = PosesHandling.estimate_pose_pnp_ransac(matched_3dpoints_lastkf_cam, matched_2ds_curr_kf, moge_intrins) # PnP R,t using the pairs
           
            # Get the kf pose in gs2 frame based on the R,t we got
            R_relative = R.T; t_relative = (-R.T @ np.asarray(t).reshape(3, 1)).ravel()
            pnp_pose_relative = LinAlgeb.get_homog_frm_rt(R_relative, t_relative)
            refined_pose_world = np.asarray(last_kf_pose, dtype=np.float64) @ pnp_pose_relative
            msg = f"🟢{i}-init pose of Kf_{kf_vrsn} via pnp"; dt = time.time() - _t; print(msg); log_to_table(msg, "gs", dt); _t = time.time()

            kf_render_pnp , _ = GaussiansHandling.render_gs_pic(*local_gaussians, refined_pose_world, intrins_gs2, CAM_W, CAM_H) # °°°°°°°
            

            # Keyframe pose refinement with diff_rendering ____________________________________
            if not init :
                refined_pose_world, _ = PosesHandling.optimize_keyframe_pose(
                initial_pose_np=refined_pose_world, frame=curr_keyframe, gaussians=local_gaussians, K=intrins_gs2, W=CAM_W, H=CAM_H, iterations=pose_refi_itrs)
                msg = f"🟢{i}-Refined pose of Kf_{kf_vrsn} via diff_rend"; dt = time.time() - _t; print(msg); log_to_table(msg, "gs", dt); _t = time.time()
                
            curr_keyframe_pose_gs2 = np.asarray(refined_pose_world, dtype=np.float64).reshape(4, 4)
            kf_name = f"keyframe{kf_vrsn}"; poses_dict[kf_name] = curr_keyframe_pose_gs2; kf_names.append(kf_name)
            kf_render_diffrntl , _ = GaussiansHandling.render_gs_pic(*local_gaussians, curr_keyframe_pose_gs2, intrins_gs2, CAM_W, CAM_H) # °°°°°°°
            ImageHandling.save_img(curr_keyframe, f"keyframe{kf_vrsn}", keyframes_path)
             

            # Get kf cloud and align it with z correction against init cloud _____________________________________
            
            # get kf moge cloud
            _, _, all_moge_points_cam, all_moge_colors, moge_mask, _, normals = GaussiansHandling.get_moge_points(
                curr_keyframe, fov_x=fov_x_deg, model_reso_lvl=moge_model_reso_lvl, depth_edge_threshold=moge_depth_edge_threshold, moge_model=moge_model3, use_fp16_bool=False)
            all_moge_points = LinAlgeb.transform_points_to_world(all_moge_points_cam, curr_keyframe_pose_gs2)


            # 2d matches between the initial image and the current keyframe, and their 3D correspondences
            matches_img1, matches_kf, _, _ = ibvs_tools.filtered_matching(init_img, curr_keyframe, max_matches=80, mask1=moge_mask1)
            matched_3d_points_img1, matched_3d_points_kf = MeshHandling.get_corresp_3d_point_matches(
                matches_img1, matches_kf, moge_mask1, moge_mask, moge_points1, all_moge_points)

            all_moge_points_o3d = MeshHandling.turn_points_to_o3d(all_moge_points, all_moge_colors)
            matches_cloud_img = ImageHandling.draw_matches(matches_img1, matches_kf, init_img, curr_keyframe) # °°°°°°°
            clouds_img_init, _ = mesh_handling.render_mesh_pic([all_moge_points_o3d], curr_keyframe_pose_gs2) # °°°°°°°°°
            
            # Estimate the Z offset and correct the full current cloud
            all_moge_points, _ = MeshHandling.estimate_and_apply_z_offset(
                cloud1=matched_3d_points_img1, cloud2=matched_3d_points_kf, cloud2_full=all_moge_points, pose2_ofthecamcloud=curr_keyframe_pose_gs2)
            msg = f"🟢{i}-Got kf {kf_vrsn} cloud and align it"; dt = time.time() - _t; print(msg); log_to_table(msg, "gs", dt); _t = time.time()

            all_moge_points_o3d = MeshHandling.turn_points_to_o3d(all_moge_points, all_moge_colors)
            clouds_img_after, _ = mesh_handling.render_mesh_pic([all_moge_points_o3d], curr_keyframe_pose_gs2) # °°°°°°°°°


            # Get txtr mask + new pixel mask (opacity) ___________________________

            # Get opacity mask 
            _, _, alpha_map = GaussiansHandling.render_gs_pic(*local_gaussians, curr_keyframe_pose_gs2, intrins_gs2, CAM_W, CAM_H, rndr_alpha=True)
            low_alpha_mask = GaussiansHandling.get_low_alpha_mask(alpha_map, alpha_threshold=0.5)

            # Get texture mask
            _, txtr_mask = ImageHandling.compute_texturemap_and_mask(curr_keyframe, threshold=0.08)
            final_mask = low_alpha_mask & moge_mask # °°°°°°°°°°°°°

            # Turning the new points to gaussians and merge (normals -> planar surfaces -> sub-surfaces -> gaussians)
            # the grouping only compares normals between them, so the cam-frame normals are fine here
            normal_groups, normal_label_map = MeshHandling.group_points_by_normals(points=all_moge_points, normals=normals, valid_mask=final_mask)
            organized_sub_surfaces = MeshHandling.organize_planar_subsurfaces(points=all_moge_points, label_map=normal_label_map)
            try:
                new_gaussians = GaussiansHandling.turn_surfaces_to_gaussians(points=all_moge_points, colors=all_moge_colors, organized_subsurfaces=organized_sub_surfaces,
                                                                             texture_mask=txtr_mask)
                local_gaussians = GaussiansHandling.merge_2_gaussians(local_gaussians, new_gaussians)
            except ValueError:
                print(f"🟡{i}-No new gaussians for KF{kf_vrsn} (nothing new to add), skipping merge")
            msg = f"🟢{i}-Turn new pointsclouds to gaussians nd merge"; dt = time.time() - _t; print(msg); log_to_table(msg, "gs", dt); _t = time.time()

            kf_render_merge, _ = GaussiansHandling.render_gs_pic(*local_gaussians, curr_keyframe_pose_gs2, intrins_gs2, CAM_W, CAM_H) # °°°°°°°
            des_render_merge, _ = GaussiansHandling.render_gs_pic(*local_gaussians, des_pose_gs2, intrins_gs2, CAM_W, CAM_H) # °°°°°°°°°°°°


            # Train gaussians with poses ______________________________

            poses_dict, local_gaussians, _ = GaussiansHandling.optimize_poses_gaussians(
            kf_names[-2:], poses_dict, keyframes_path, intrins_gs2, local_gaussians, number_iters=gs_nbr_itrs, last_2_kfs_weight=last_2_kfs_weight)
            curr_keyframe_pose_gs2 = poses_dict[kf_name]
            msg = f"🟢{i}-Trained local_gs for {gs_nbr_itrs} iterations"; dt = time.time() - _t; print(msg); log_to_table(msg, "gs", dt); _t = time.time()
            GaussiansHandling.turn_gaussians_to_ply(local_gaussians, f"{gs2s_dir_path}/gs2_{kf_vrsn}.ply")
            
            # After first refinement make the gs iterations less
            gs_nbr_itrs=gs_nbr_itrs2
            kf_render_final, _ = GaussiansHandling.render_gs_pic(*local_gaussians, curr_keyframe_pose_gs2, intrins_gs2, CAM_W, CAM_H) # °°°°°°°

            # On the last KF, update the desired pose once using dif_rendring on local-gs
            if is_last_kf:
                _t = time.time()
                des_pose_gs2, _ = PosesHandling.optimize_keyframe_pose(des_pose_gs2, des0_img, local_gaussians, intrins_gs2, CAM_W, CAM_H, iterations=des_refi_itrs, frame_mask=des0_mask, downscale=1)
                is_last_kf = False
                msg = f"🟢{i}-Refined des0 pose with diffrntl_rndring"; dt = time.time() - _t; print(msg); log_to_table(msg, "gs", dt); _t = time.time()
                MyUtils.save_arrays_to_npy(f"{case_test_path}/des_pose_gs2_dvs.npy", 0, des_pose_gs2)

            # Render the new des img and send it to the servo loop
            des_img, des_depth = GaussiansHandling.render_gs_pic(*local_gaussians, des_pose_gs2, intrins_gs2, CAM_W, CAM_H)
            des_mask = ImageHandling.get_mask_frm_depth(des_depth)
            ImageHandling.save_img(des_img, f"des{i}", des_imgs_path)
            des_img_queue.put([des_img, des_mask]); des_img_event.set()
            msg = f"🟢{i}-Render new des_img and send it to servo loop"; dt = time.time() - _t; print(msg); log_to_table(msg, "gs", dt)

            # Update last-kf infos for the next PnP (z-corrected cloud, back in the cam frame of this kf)
            last_kf_cloud_cam = LinAlgeb.transform_points_to_world(all_moge_points, np.linalg.inv(curr_keyframe_pose_gs2))
            last_kf_pose = curr_keyframe_pose_gs2
            last_keyframe = curr_keyframe
            last_kf_moge_mask = moge_mask
            init = False


            # Saving all results infos ____________________
            ImageHandling.save_img(matches_cloud_img, f"1_matches_cloud_img", f"{gs_results_path}/kf_{kf_vrsn}")
            ImageHandling.save_img(final_mask, f"2_final_mask", f"{gs_results_path}/kf_{kf_vrsn}")
            ImageHandling.save_img(clouds_img_init, f"3_clouds_img_init", f"{gs_results_path}/kf_{kf_vrsn}")
            ImageHandling.save_img(clouds_img_after, f"4_clouds_img_after", f"{gs_results_path}/kf_{kf_vrsn}")
            ImageHandling.save_img(curr_keyframe, f"5_original_keyframe", f"{gs_results_path}/kf_{kf_vrsn}")
            ImageHandling.save_img(kf_render_pnp, f"6_kf_render_pnp", f"{gs_results_path}/kf_{kf_vrsn}")
            ImageHandling.save_img(curr_keyframe, f"7_original_keyframe", f"{gs_results_path}/kf_{kf_vrsn}")
            ImageHandling.save_img(kf_render_diffrntl, f"8_kf_render_diffrntl", f"{gs_results_path}/kf_{kf_vrsn}")
            ImageHandling.save_img(kf_render_merge, f"9_kf_render_merge", f"{gs_results_path}/kf_{kf_vrsn}")
            ImageHandling.save_img(kf_render_final, f"10_kf_render_final", f"{gs_results_path}/kf_{kf_vrsn}")
            ImageHandling.save_img(curr_keyframe, f"11_original_keyframe", f"{gs_results_path}/kf_{kf_vrsn}")
            ImageHandling.save_img(des_render_merge, f"12_des_render_merge", f"{gs_results_path}/kf_{kf_vrsn}")
            ImageHandling.save_img(des_img, f"13_des_render_final", f"{gs_results_path}/kf_{kf_vrsn}")
            ImageHandling.save_img(des0_img, f"14_des0", f"{gs_results_path}/kf_{kf_vrsn}")
            MyUtils.save_arrays_to_npy(f"{gs_results_path}/kf_{kf_vrsn}/15_poses.npy", 0, poses_dict)
            GaussiansHandling.turn_gaussians_to_ply(local_gaussians, f"{gs_results_path}/kf_{kf_vrsn}/16_gaussians.ply")

            MyUtils.cleanup()

            if stop_event.is_set():
                break

    except Exception as error:
        error_traceback = traceback.format_exc()
        print(f"Error in GS loop: {error}")
        print(error_traceback)
        shared["stop"] = True
        stop_event.set()
        save_case_error(new_case_test_path, "local_gs_loop", error_traceback)
        MyUtils.cleanup()
        raise

    finally:
        stop_event.set()
        des_img_queue.cancel_join_thread() # don't block exit on unread des images
        des_img_event.set()


"""


