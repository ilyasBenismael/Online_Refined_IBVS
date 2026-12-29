import numpy as np
import os
import sys
from utils.lin_algeb import LinAlgeb
import math
import cv2

from typing import List
import torch
from utils.image_handling import ImageHandling
from utils.gaussians_handling import GaussiansHandling
from utils.poses_handling import PosesHandling
from utils.mesh_handling import MeshHandling
from utils.my_utils import MyUtils
from scipy.ndimage import distance_transform_edt


project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(os.path.join(project_root, "accelerated_features"))
from modules.xfeat import XFeat





class IbvsTools : 


    def __init__(self, CAM_W, CAM_H, fx = None, fy = None, cx = None, cy = None): 
        self.CAM_W = CAM_W
        self.CAM_H = CAM_H
        
        if fx is None : 
            self.FX = self.FY = 0.8 * max(CAM_W, CAM_H)
        else :
            self.FX = fx
            self.FY = fy

        if cx is None :
            self.CX = CAM_W / 2.0
            self.CY = CAM_H / 2.0
        else :    
            self.CX = cx
            self.CY = cy
        self.xfeat = XFeat()

        self.dvs_dt = 0.5
        self.dvs_mu = 0.01
        self.dvs_lamda = 4


    """
    @staticmethod
    def update_cam_pose(cam_homog, Vc, dt): 
    
        # Getting w and v vector (expresed in Cf) and the homog_mat in Wf : T
        T = np.array(cam_homog, dtype=float) 
        vx, vy, vz, wx, wy, wz = [float(x) for x in Vc] 
        w = np.array([wx, wy, wz], dtype=float) 
        v = np.array([vx, vy, vz], dtype=float) 
    
        R_cur = T[:3, :3]  # Current rotation matrix in Wf
        t_cur = T[:3, 3]   # Current translation vector in Wf
        
        # Step 1: Update translation
        # v is trans veloc in cam frame, v*dt give the trans vector made by v*dt (still in cam frame ofc)
        v_cam = v * dt
        # turn this v_cam to wf so we can update our homog matrix
        v_world = R_cur @ v_cam
        # Update translation in world frame
        t_new = t_cur + v_world
        
        # Step 2: Update rotation separately
        w_norm = np.linalg.norm(w) 
        I3 = np.eye(3) 
        
        if w_norm < 1e-12: 
            # Rotation is very small, use first-order approximation (tangent space)
            # R_delta ≈ I + skew(w*dt)
            w_skew = LinAlgeb.skew(w * dt)
            R_delta = I3 + w_skew
        else: 
            # Use exponential map for larger rotations
            theta = w_norm * dt 
            u = w / w_norm 
    
            # Skew(u) 
            ux = LinAlgeb.skew(u) 
            
            # Rodrigues rotation formula
            R_delta = I3 + math.sin(theta)*ux + (1.0 - math.cos(theta))*(ux @ ux) 
        
        # Apply rotation update (body frame, so right-multiply)
        R_new = R_cur @ R_delta
        
        # Build new transformation matrix
        new_T = np.eye(4)
        new_T[:3, :3] = R_new
        new_T[:3, 3] = t_new
        
        return new_T

    """



    #"""
    @staticmethod
    def update_cam_pose(cam_homog, Vc, dt):

        T = np.asarray(cam_homog, dtype=np.float64)
        Vc = np.asarray(Vc, dtype=np.float64).reshape(6)

        v = Vc[:3]
        w = Vc[3:]

        # Twist integrated over dt
        rho = v * dt
        phi = w * dt

        theta = np.linalg.norm(phi)
        phi_skew = LinAlgeb.skew(phi)
        phi_skew_squared = phi_skew @ phi_skew
        I3 = np.eye(3)

        if theta < 1e-8:
            # Stable Taylor expansions for very small rotations
            R_delta = I3 + phi_skew + 0.5 * phi_skew_squared
            J = I3 + 0.5 * phi_skew + (1.0 / 6.0) * phi_skew_squared
        else:
            # SO(3) exponential and SE(3) translation Jacobian
            R_delta = I3 + (np.sin(theta) / theta) * phi_skew + ((1.0 - np.cos(theta)) / theta**2) * phi_skew_squared
            J = I3 + ((1.0 - np.cos(theta)) / theta**2) * phi_skew + ((theta - np.sin(theta)) / theta**3) * phi_skew_squared

        T_delta = np.eye(4)
        T_delta[:3, :3] = R_delta
        T_delta[:3, 3] = J @ rho

        # Right multiplication because Vc is expressed in the camera/local frame
        return T @ T_delta
    #"""




    @staticmethod
    def get_feats_depth(features, depth_map) :
        #the depth map got the cam_img_H, img_W, and the z value
        #the features are list of u,v (pxls coord)
        features_depth = []
        for f  in features :
            
            if(depth_map[f[1],f[0]]>1000) :
                depth_map[f[1],f[0]] = 1000
                print("some features with z > 1000")

            if(depth_map[f[1],f[0]] < 0) :
                print("some features with z < 0")
            
            if(depth_map[f[1],f[0]] == 0) :
                depth_map[f[1],f[0]] = 0.5

            features_depth.append(depth_map[f[1],f[0]])        

        return np.array(features_depth)



    # -------------- Get errors --------------------------------
    @staticmethod
    def getting_errors(Ss : List[List[float]], Ss_star : List[List[float]]) -> List[float]:      
        return [a - b for row1, row2 in zip(Ss, Ss_star) for a, b in zip(row1, row2)]



    # ------------- Getting L and pseudo L --------------------
    @staticmethod
    def get_interaction_matrix(nbr_features, Ss, Ss_z, f=1):

        Ls = np.zeros((nbr_features, 2, 6), dtype=float)

        for i, s in enumerate(Ss) :
            x=s[0]
            y=s[1]
            Z=Ss_z[i]

            # Build interaction matrix (2x6)
            L = np.zeros((2, 6))
            L[0, 0] = -f / Z
            L[0, 1] = 0.0
            L[0, 2] = x / Z
            L[0, 3] = x * y / f
            L[0, 4] = -(f + (x * x) / f)
            L[0, 5] = y
            L[1, 0] = 0.0
            L[1, 1] = -f / Z
            L[1, 2] = y / Z
            L[1, 3] = f + (y * y) / f
            L[1, 4] = -(x * y) / f
            L[1, 5] = -x

            Ls[i] = L

        return Ls


    @staticmethod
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




    def get_Ss_from_uv(self, uv_list):
        Ss = []
        for u, v in uv_list:
            x = (u - self.CX) / self.FX
            y = (v - self.CY) / self.FY
            Ss.append([x, y])
        return np.array(Ss)





    def get_xfeat_kpts(self, img, max_kpts=1000):
        tensor = torch.from_numpy(img).permute(2, 0, 1).float()

        # Normalize only if the image is in the [0, 255] range
        if tensor.max() > 1.0:
            tensor = tensor / 255.0

        tensor = tensor.unsqueeze(0)  # (1, 3, H, W)
        out = self.xfeat.detectAndCompute(tensor, top_k=max_kpts)[0]

        kpts = out["keypoints"]
        desc = out["descriptors"]

        return kpts, desc











    def compute_image_interaction_matrix(self, cur_depth_map, grad_Ix, grad_Iy, f=1):    

        # Create 2d of just u coords nd 2d of just v coords, both (H, W)
        u_coords, v_coords = np.meshgrid(np.arange(self.CAM_W), np.arange(self.CAM_H))  
        
        # get a 2d of x coords nd y coords in meters , both (H, W)
        x = (u_coords - self.CX) / self.FX
        y = (v_coords - self.CY) / self.FY
        
        # get a copy of depth with 0s as 100
        Z = cur_depth_map.copy()
        Z[Z == 0] = 100
        
        # Flatten everything for computation, from H,W to H*W
        x_flat = x.ravel() 
        y_flat = y.ravel() 
        Z_flat = Z.ravel() 
        grad_Ix_flat = grad_Ix.ravel() 
        grad_Iy_flat = grad_Iy.ravel() 


        # we will do − (Ix_Lx + Iy_Ly)
        # np.stack takes arrays of same shape nd stack nth element of each array in a single array then go to (n+1)th elemnt
        # this will give [[lx1], [lx2], [lx2].. ]

        Ix_Lx = grad_Ix_flat[:, None] * np.stack([
            -f / Z_flat,                   
            np.zeros_like(Z_flat),          
            x_flat / Z_flat,                
            x_flat * y_flat / f,            
            -(f + (x_flat * x_flat) / f),   
            y_flat                          
        ], axis=1)  # (H*W, 6)
        
        Iy_Ly = grad_Iy_flat[:, None] * np.stack([
            np.zeros_like(Z_flat),          
            -f / Z_flat,                    
            y_flat / Z_flat,                
            f + (y_flat * y_flat) / f,      
            -(x_flat * y_flat) / f,         
            -x_flat                         
        ], axis=1)  # (H*W, 6)


        Ls = -(Ix_Lx + Iy_Ly)  # (H*W, 6)    
        return Ls









    #(last_gaussians2, intrins_gs2, des_pose_gs2, des0_img, case_test_path, des0_mask, max_itrs=125)

    def start_dvs_loop_o3d(self, scene_o3d, mesh_handling : MeshHandling, des_pose_gs2, des0_img, case_test_path, mask = None, max_itrs=50) :

        try:

            costs = []
            cur_pose = des_pose_gs2
            des_img = ImageHandling.img_255_to_01(des0_img)
            gray_des = ImageHandling.turn_img_to_gray(des_img)
            S_star = gray_des.flatten()

            for i in range(max_itrs):

                # 1 - Capture current img nd get S
                cur_img, cur_depth = mesh_handling.render_mesh_pic([scene_o3d], cur_pose)

                if mask is not None :
                    cur_img = ImageHandling.apply_mask_on_img(cur_img, mask)

                cur_img = ImageHandling.img_255_to_01(cur_img)
                gray_cur = ImageHandling.turn_img_to_gray(cur_img)            
                S = gray_cur.flatten()

                # 2 - Compute the cost and the diff img for visua
                diff = S - S_star
                cost = diff.T @ diff
                costs.append(cost)
                print(f"Cost {i} :", cost)

                # 3- Checking oscillations
                if len(costs) >= 10:
                    last_10 = costs[-10:]
                    # 1. Oscillation check (if in last 10 iters we didn't improve with 5 pxls)
                    cost_range = max(last_10) - min(last_10)
                    stagnating = cost_range < 5
                    # 2. Divergence
                    first_half_mean = sum(last_10[:5]) / 5
                    second_half_mean = sum(last_10[5:]) / 5
                    diverging = second_half_mean > first_half_mean
                    if stagnating :
                        print("oscillations")
                        return cur_pose
                    if diverging:
                        print("divering")
                        return cur_pose
                    

                if (i % 5) == 0 :
                    current_diff_img = ImageHandling.compute_grayscale_difference(gray_cur, gray_des)
                    ImageHandling.save_img(cur_img, f"img_{i}", f"{case_test_path}/dvs_infos/DVS_frames")
                    ImageHandling.save_img(current_diff_img, f"diff_{i}", f"{case_test_path}/dvs_infos/DVS_diffs")

                # 3 - Compute Gradient and Ls 
                grad_Ix, grad_Iy = ImageHandling.get_grads_visp(gray_cur, self.FX, self.FY)
                Ls = self.compute_image_interaction_matrix(cur_depth, grad_Ix, grad_Iy)
                        
                # 4 - Compute V with GN or LM 
                V = -self.dvs_lamda * np.linalg.solve(Ls.T @ Ls + self.dvs_mu * np.diag(np.diag(Ls.T @ Ls)), Ls.T @ diff)      
                #V = -lamda * np.linalg.pinv(Ls) @ diff
    
                # 5 - Update camera pose & update matplotlib vis data
                cur_pose = IbvsTools.update_cam_pose(cur_pose, V, self.dvs_dt)

            return cur_pose
    

        except KeyboardInterrupt:
            print("\nCtrl+C detected, exiting loop cleanly.")
            os._exit(0)
            return cur_pose




    def start_dvs_loop_gs(self, gaussians, intrins_gs2, des_pose_gs2, des0_img, case_test_path, mask = None, max_itrs=50) :

        try:

            costs = []
            cur_pose = des_pose_gs2
            des_img = ImageHandling.img_255_to_01(des0_img)
            gray_des = ImageHandling.turn_img_to_gray(des_img)
            S_star = gray_des.flatten()

            for i in range(max_itrs):

                # 1 - Capture current img nd get S
                cur_img, cur_depth = GaussiansHandling.render_gs_pic(*gaussians, cur_pose, intrins_gs2, self.CAM_W, self.CAM_H)

                if mask is not None :
                    cur_img = ImageHandling.apply_mask_on_img(cur_img, mask)

                cur_img = ImageHandling.img_255_to_01(cur_img)
                gray_cur = ImageHandling.turn_img_to_gray(cur_img)            
                S = gray_cur.flatten()

                # 2 - Compute the cost and the diff img for visua
                diff = S - S_star
                cost = diff.T @ diff
                costs.append(cost)
                print(f"Cost {i} :", cost)

                # 3- Checking oscillations
                """
                if len(costs) >= 10:
                    last_10 = costs[-10:]
                    # 1. Oscillation check (if in last 10 iters we didn't improve with 5 pxls)
                    cost_range = max(last_10) - min(last_10)
                    stagnating = cost_range < 5
                    # 2. Divergence
                    first_half_mean = sum(last_10[:5]) / 5
                    second_half_mean = sum(last_10[5:]) / 5
                    diverging = second_half_mean > first_half_mean
                    if stagnating :
                        print("oscillations")
                        return cur_pose
                    if diverging:
                        print("divering")
                        return cur_pose
                """            

                if (i % 5) == 0 :
                    current_diff_img = ImageHandling.compute_grayscale_difference(gray_cur, gray_des)
                    ImageHandling.save_img(cur_img, f"img_{i}", f"{case_test_path}/dvs_infos/DVS_frames")
                    ImageHandling.save_img(current_diff_img, f"diff_{i}", f"{case_test_path}/dvs_infos/DVS_diffs")

                # 3 - Compute Gradient and Ls 
                grad_Ix, grad_Iy = ImageHandling.get_grads_visp(gray_cur, self.FX, self.FY)
                Ls = self.compute_image_interaction_matrix(cur_depth, grad_Ix, grad_Iy)
                        
                # 4 - Compute V with GN or LM 
                V = -self.dvs_lamda * np.linalg.solve(Ls.T @ Ls + self.dvs_mu * np.diag(np.diag(Ls.T @ Ls)), Ls.T @ diff)      
                #V = -lamda * np.linalg.pinv(Ls) @ diff
    
                # 5 - Update camera pose & update matplotlib vis data
                cur_pose = IbvsTools.update_cam_pose(cur_pose, V, self.dvs_dt)

            return cur_pose
    

        except KeyboardInterrupt:
            print("\nCtrl+C detected, exiting loop cleanly.")
            os._exit(0)
            return cur_pose







    def border_safe_indices(self, kpts_img1, kpts_img2, mask1, mask2, margin=10, dist1=None, dist2=None):
        """
        Return the indices of matches whose keypoints are safely inside
        the valid regions of BOTH images.

        A match is kept only if both corresponding keypoints:
        - are inside their respective image/mask bounds
        - are at least `margin` pixels away from an invalid mask region

        Returns
        -------
        safe : np.ndarray, shape (N,), dtype=bool
            Boolean mask indicating the matches to keep.
        """

        kpts1 = np.asarray(kpts_img1).astype(np.int32)
        kpts2 = np.asarray(kpts_img2).astype(np.int32)

        if mask1 is None :
            safe1 = np.ones(len(kpts1), dtype=bool)
        
        else :
            mask1 = np.asarray(mask1, dtype=bool)

            # Distance from each valid pixel to the nearest invalid region
            if dist1 is None :
                dist1 = distance_transform_edt(mask1)
            x1, y1 = kpts1[:, 0], kpts1[:, 1]
            h1, w1 = mask1.shape
            
            # Check that keypoints are inside their corresponding masks
            valid1 = (x1 >= 0) & (x1 < w1) & (y1 >= 0) & (y1 < h1)
            
            # we init considere all kpts invalid
            safe1 = np.zeros(len(kpts1), dtype=bool)
            
            # then turn the safe ones to true (ones far 10pxls frm borders(masks))
            safe1[valid1] = dist1[y1[valid1], x1[valid1]] >= margin


        if mask2 is None :
            safe2 = np.ones(len(kpts2), dtype=bool)

        else :
            mask2 = np.asarray(mask2, dtype=bool)

            # Distance from each valid pixel to the nearest invalid region
            if dist2 is None :
                dist2 = distance_transform_edt(mask2)
            
            x2, y2 = kpts2[:, 0], kpts2[:, 1]
            h2, w2 = mask2.shape

            # Check that keypoints are inside their corresponding masks
            valid2 = (x2 >= 0) & (x2 < w2) & (y2 >= 0) & (y2 < h2)

            # we init considere all kpts invalid
            safe2 = np.zeros(len(kpts2), dtype=bool)

            # then turn the safe ones to true (ones far 10pxls frm borders(masks))
            safe2[valid2] = dist2[y2[valid2], x2[valid2]] >= margin


        # A match is valid only when both sides are safe
        return (safe1 & safe2), dist1, dist2




    @staticmethod
    def select_distributed_matches(
        matches_cur,
        matches_des,
        img_width,
        img_height,
        top_x):

        """
        Select spatially distributed matches based on desired-image points.

        matches_cur, matches_des: NumPy arrays with shape (N, 2),
        containing coordinates in (u, v) format.
        """
        matches_cur = np.asarray(matches_cur)
        matches_des = np.asarray(matches_des)

        top_x = min(top_x, len(matches_des))

        if top_x == 0:
            return matches_cur[:0], matches_des[:0]

        # Normalize coordinates by the image dimensions.
        scale = np.array([img_width, img_height], dtype=np.float64)
        points = matches_des.astype(np.float64) / scale

        # Start with the point closest to the image centre.
        center = np.array([0.5, 0.5], dtype=np.float64)
        first_idx = np.argmin(np.linalg.norm(points - center, axis=1))

        selected_indices = [first_idx]

        min_distances = np.linalg.norm(
            points - points[first_idx],
            axis=1)

        min_distances[first_idx] = -1

        # Select the point farthest from all previously selected points.
        for _ in range(1, top_x):
            next_idx = np.argmax(min_distances)
            selected_indices.append(next_idx)
            new_distances = np.linalg.norm(points - points[next_idx], axis=1)
            min_distances = np.minimum(min_distances, new_distances)
            min_distances[selected_indices] = -1

        selected_indices = np.asarray(
            selected_indices,
            dtype=np.int64)

        return (matches_cur[selected_indices], matches_des[selected_indices])





    @staticmethod
    def _sampson_sq(F, p1, p2):
        x1 = np.c_[p1, np.ones(len(p1))]
        x2 = np.c_[p2, np.ones(len(p2))]

        Fx1 = x1 @ F.T
        Ftx2 = x2 @ F

        num = np.sum(x2 * Fx1, axis=1) ** 2
        den = (
            Fx1[:, 0]**2 + Fx1[:, 1]**2
            + Ftx2[:, 0]**2 + Ftx2[:, 1]**2
        )

        return num / np.maximum(den, 1e-12)



    @staticmethod
    def filter_matches_ransac(
            matches_cur, matches_des,
            ransac_threshold=0.5, confidence=0.999,
            min_matches=4, pad_factor=2.0, match_scores=None,
            sampson_threshold=0.35, max_iters=1000):
        """
        Keep strictly filtered matches, then add rejected matches if needed
        to reach min_matches (provided enough candidates exist).

        Coordinates and thresholds are in pixels.
        pad_factor is retained for compatibility but is not used.
        """
        p1 = np.asarray(matches_cur, dtype=np.float32).reshape(-1, 2)
        p2 = np.asarray(matches_des, dtype=np.float32).reshape(-1, 2)

        if len(p1) != len(p2):
            raise ValueError("Correspondence arrays must have the same length.")
        if min_matches < 4:
            raise ValueError("min_matches must be at least 4.")

        target_count = min(min_matches, len(p1))

        # Fallback when geometric estimation is unavailable.
        if match_scores is not None:
            scores = np.asarray(match_scores, dtype=float).reshape(-1)
            if len(scores) != len(p1):
                raise ValueError("match_scores must have one score per match.")

            scores = np.where(np.isfinite(scores), scores, -np.inf)
            fallback_indices = np.argsort(-scores, kind="stable")[:target_count]
        else:
            fallback_indices = np.arange(target_count)

        if len(p1) < 8:
            return p1[fallback_indices], p2[fallback_indices]

        try:
            F, mask = cv2.findFundamentalMat(
                p1, p2,
                method=cv2.USAC_MAGSAC,
                ransacReprojThreshold=ransac_threshold,
                confidence=confidence,
                maxIters=max_iters,
            )
        except cv2.error:
            F, mask = None, None

        if (
            F is None or mask is None
            or F.shape != (3, 3)
            or not np.all(np.isfinite(F))
            or np.linalg.norm(F) == 0
            or mask.size != len(p1)
        ):
            return p1[fallback_indices], p2[fallback_indices]

        # Compute squared Sampson errors once.
        errors = IbvsTools._sampson_sq(F, p1, p2)
        errors = np.where(np.isfinite(errors), errors, np.inf)

        # Keep only matches passing BOTH MAGSAC and the strict final check.
        inliers = mask.ravel().astype(bool)
        inliers &= errors <= sampson_threshold ** 2

        # Preserve the minimum-count fallback.
        missing = target_count - int(inliers.sum())
        if missing > 0:
            rejected_indices = np.flatnonzero(~inliers)
            ranked_indices = rejected_indices[
                np.argsort(errors[rejected_indices], kind="stable")
            ]
            inliers[ranked_indices[:missing]] = True

        return p1[inliers], p2[inliers]


        
    
    def filtered_matching(self, img1, img2, max_matches, mask1=None, mask2=None, min_cossim=0.83, img1_kpts=None, img1_desc=None, img2_kpts=None, img2_desc=None, img1_dist=None, img2_dist=None, ransac_threshold = 2.0, ransac_confidence=0.999) :
        """
        input :
        -imgs nd mask: 2d npy
        -the mask of the img with holes (in all our matching for now only 1 img got holes)
        -holes_on2, means the second img got holes instead of the first (so we take the mask2 & matches2 into consid for border's safe indices)
        
        -->  border filter with mask, outlier filter ransac, distributed selction
        
        return :
        mtches_img1, mtches_img2,, dist1, dist2 (np (list of corresp 2d coords : ints))
        """

        if img1_kpts is None :
            img1_kpts, img1_desc = self.get_xfeat_kpts(img1)
        
        if img2_kpts is None :
            img2_kpts, img2_desc = self.get_xfeat_kpts(img2)

        idxs0, idxs1 = self.xfeat.match(img2_desc, img1_desc, min_cossim=min_cossim)
        matches_img2 = img2_kpts[idxs0].detach().cpu().numpy()
        matches_img1 = img1_kpts[idxs1].detach().cpu().numpy()
                
        safe_indices, dist1, dist2 = self.border_safe_indices(matches_img1, matches_img2, mask1, mask2, dist1=img1_dist, dist2=img2_dist)   

        matches_img2 = matches_img2[safe_indices]
        matches_img1 = matches_img1[safe_indices]

        matches_img2, matches_img1 = self.filter_matches_ransac(matches_img2, matches_img1, ransac_threshold=ransac_threshold, confidence=ransac_confidence)
        
        matches_img2, matches_img1 = IbvsTools.select_distributed_matches(matches_img2, matches_img1, self.CAM_W, self.CAM_H, top_x=max_matches)
        
        matches_img2 = matches_img2.astype(np.int32)
        matches_img1 = matches_img1.astype(np.int32)

        return matches_img1, matches_img2, dist1, dist2

    








    @staticmethod
    def _fixed_feature_flow(previous_gray, current_gray, points, win_size, max_level):
        """
        *Input: Two grayscale frames, starting XY points and LK settings.
        -runs one pass of Lucas–Kanade. It returns the estimated coordinates and a validity flag for each point. 
        -A prediction is valid if OpenCV reports success and the coordinate is finite and inside the image. 
        -The matcher calls the same helper with the frames swapped when it needs a backward check
        *Output: Predicted XY points and a mask of successful in-frame estimates.
        """
        if len(points):
            predicted, status, _ = cv2.calcOpticalFlowPyrLK(
                previous_gray, current_gray, points, None, winSize=win_size, maxLevel=max_level)
            if predicted is not None and status is not None:
                height, width = current_gray.shape
                
                # Flatten OpenCV's status to one flag per point before checking XY.
                valid = status.ravel().astype(bool) & np.isfinite(predicted).all(axis=1)
                valid &= ((predicted >= 0) & (predicted <= [width - 1, height - 1])).all(axis=1)
                return predicted, valid
        
        # Keep one output row per input point, with every row flagged invalid.
        return points.copy(), np.zeros(len(points), dtype=bool)



    @staticmethod
    def _claim_fixed_detections(candidates, similarity, detections, matches, claimed):
        """
        *Input: Allowed pairs, cosine scores, integer detections and match state.
        -assigns XFeat detections to frozen desired features. It visits eligible pairs from highest to lowest cosine similarity. 
        -If two features want the same current pixel, the stronger pair gets it. 
        -The other feature can still claim a different eligible detection.
        *Output: None. Assigns the best available detections without sharing pixels.
        """
        
        # Get the frozen feature row and current detection column of each allowed pair.
        features, indices = np.nonzero(candidates)
        for pair in np.argsort(-similarity[features, indices], kind="stable"):
            feature, index = features[pair], indices[pair]
            point = tuple(detections[index])
            
            # Fill only empty slots and reserve each current pixel once.
            if matches[feature, 0] < 0 and point not in claimed:
                matches[feature] = point
                claimed.add(point)





    @staticmethod
    def _fixed_feature_ransac(current_xy, desired_xy, threshold, confidence):
        """Input: Fresh current/desired pixel pairs and MAGSAC settings.
        Output: Boolean inlier mask. If no model can be fitted, keep the
        pairs already validated by the tracker.
        """
        accepted = np.ones(len(current_xy), dtype=bool)
        if len(current_xy) < 8:
            return accepted
        try:
            model, mask = cv2.findFundamentalMat(
                current_xy.astype(np.float32), desired_xy.astype(np.float32),
                method=cv2.USAC_MAGSAC, ransacReprojThreshold=threshold,
                confidence=confidence, maxIters=1000)
        except cv2.error:
            return accepted
        if (model is None or model.shape != (3, 3) or not np.isfinite(model).all()
                or not model.any() or mask is None or mask.size != len(current_xy)):
            return accepted
        return mask.ravel().astype(bool)
    

    @torch.inference_mode()
    def fixed_feature_matching(
        self, img1, img2, tracks, max_matches=25, mask1=None, mask2=None, min_cossim=0.83, track_cossim=0.80, agreement_px=3.0, roundtrip_px=3.0,
        recovery_px=12.0, win_size=(21, 21), max_level=2, img1_kpts=None, img1_desc=None, img2_kpts=None, img2_desc=None,
        ransac_threshold=2.0, ransac_confidence=0.999, v2=False):
        """
        *Input: Current and desired RGB frames, optional masks and XFeat data, thresholds, and a tracking dictionary. Clear it for each new desired image.
        -runs your original filtered_matching when a new desired image arrives and freezes the selected desired coordinates and descriptors. 
        -On later frames, it first accepts XFeat detections that agree with forward flow. 
        -For unresolved features, it tries flow with a backward check, then searches the 12 px window for a qualifying XFeat detection. 
        -Checks fresh pairs with RANSAC. Pairs that fail tracking or RANSAC reuse their last accepted XY.
        -v2 skips per-frame RANSAC and carries the most recent distinct pixels
        only when fewer than four fresh matches survive.
        *Output: Current XY pairs, desired XY pairs and both mask distance maps, in the same format as filtered_matching. 
        Freezes the initial desired pairs and tracks their current locations with XFeat and optical flow.
        """
        
        if img1_kpts is None:
            img1_kpts, img1_desc = self.get_xfeat_kpts(img1)
        gray = ImageHandling.img_01_to_255(
            ImageHandling.turn_img_to_gray(ImageHandling.img_255_to_01(img1)))

        # An empty state means this desired image needs a new set of fixed pairs.
        if not tracks:
            if img2_kpts is None:
                img2_kpts, img2_desc = self.get_xfeat_kpts(img2)
            current, desired, dist1, dist2 = self.filtered_matching(
                img1, img2, max_matches=max_matches, mask1=mask1, mask2=mask2,
                min_cossim=min_cossim, img1_kpts=img1_kpts, img1_desc=img1_desc,
                img2_kpts=img2_kpts, img2_desc=img2_desc)
           
            if len(current) < 4:
                raise RuntimeError(f"Only {len(current)} initial fixed matches. Need at least 4.")
           
            # Recover the original descriptor rows after filtered_matching casts XY to int.
            desired_xy = img2_kpts.cpu().numpy().astype(np.int32)
            indices = [np.flatnonzero((desired_xy == point).all(axis=1))[0] for point in desired]
            tracks.update(desired=desired.copy(), descriptors=img2_desc[indices].clone(),
                          gray=gray, last_xy=current.astype(np.float32),
                          fresh=np.ones(len(current), dtype=bool), dist1=dist1, dist2=dist2)
            if v2:
                tracks.update(frame=0, last_seen=np.zeros(len(current), dtype=int))
            return current, desired, dist1, dist2

        last_xy = tracks["last_xy"]
        fresh = tracks["fresh"]
        
        # Start flow only from positions verified in the immediately previous frame.
        predicted, valid = self._fixed_feature_flow(tracks["gray"], gray, last_xy[fresh], win_size, max_level)
        have_flow = fresh.copy()
        have_flow[fresh] = valid
        
        # Use the last valid XY as the search center wherever forward flow failed.
        centers = last_xy.copy()
        centers[have_flow] = predicted[valid]
        detections = img1_kpts.cpu().numpy().astype(np.int32)
        
        # Each score compares one frozen desired descriptor with one current detection.
        scores = (tracks["descriptors"] @ img1_desc.T).cpu().numpy()
        distance = np.linalg.norm(centers[:, None] - detections[None, :], axis=2)
        matches = np.full(tracks["desired"].shape, -1, dtype=np.int32)
        claimed = set()

        # Use XFeat first where its location and forward flow agree.
        agrees = have_flow[:, None] & (distance <= agreement_px) & (scores >= track_cossim)
        self._claim_fixed_detections(agrees, scores, detections, matches, claimed)

        # Check backward flow only for tracks without an agreed XFeat correction.
        fallback = np.flatnonzero(have_flow & (matches[:, 0] < 0))
        returned, valid = self._fixed_feature_flow(gray, tracks["gray"], centers[fallback], win_size, max_level)
        roundtrip = np.linalg.norm(returned - last_xy[fallback], axis=1)
        for index in fallback[valid & (roundtrip <= roundtrip_px)]:
            point = tuple(np.rint(centers[index]).astype(np.int32))
            if point not in claimed:
                matches[index] = point
                claimed.add(point)

        # Try the wider descriptor search for any feature that still has an empty slot.
        recovery = (distance <= recovery_px) & (scores > track_cossim)
        self._claim_fixed_detections(recovery, scores, detections, matches, claimed)
        
        if v2:
            fresh = matches[:, 0] >= 0
            last_xy[fresh] = matches[fresh]
            tracks["frame"] += 1
            tracks["last_seen"][fresh] = tracks["frame"]
            tracks.update(gray=gray, fresh=fresh)

            # Carry just enough distinct pixels to reach four, newest first.
            use = fresh.copy()
            if use.sum() < 4:
                missing = np.flatnonzero(~fresh)
                for idx in missing[np.argsort(-tracks["last_seen"][missing], kind="stable")]:
                    point = tuple(last_xy[idx].astype(np.int32))
                    if point in claimed:
                        continue
                    use[idx] = True
                    claimed.add(point)
                    if use.sum() == 4:
                        break
            return last_xy[use].astype(np.int32), tracks["desired"][use], tracks["dist1"], tracks["dist2"]

        # Check fresh observations together before replacing their last accepted positions.
        candidates = np.flatnonzero(matches[:, 0] >= 0)
        inliers = self._fixed_feature_ransac(
            matches[candidates], tracks["desired"][candidates], ransac_threshold, ransac_confidence)
        fresh = np.zeros(len(matches), dtype=bool)
        fresh[candidates[inliers]] = True
        last_xy[fresh] = matches[fresh]
        # Carried positions go to IBVS, but only fresh points can seed the next LK pass.
        tracks.update(gray=gray, fresh=fresh)
        return last_xy.astype(np.int32), tracks["desired"].copy(), tracks["dist1"], tracks["dist2"]
