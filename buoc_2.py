# -*- coding: utf-8 -*-
"""
BƯỚC 2: TÍNH TOÁN HAND-EYE CALIBRATION (EYE-IN-HAND)
=====================================================
Mô hình bài toán (eye-in-hand):
    - gripper2base : pose của TCP (gripper) trong hệ tọa độ base robot
                      (lấy từ RTDE ở bước 1)
    - target2cam   : pose của bàn cờ (target) trong hệ tọa độ camera
                      (tính bằng PnP từ ảnh + intrinsics)
    - cam2gripper  : pose của camera trong hệ tọa độ gripper/TCP
                      (ĐÂY LÀ KẾT QUẢ CẦN TÌM - ma trận hand-eye)

OpenCV hàm cv2.calibrateHandEye() giải hệ phương trình AX=XB với:
    A = chuyển động tương đối của gripper giữa các pose (gripper2base)
    B = chuyển động tương đối tương ứng của target trong hệ camera (target2cam)
    X = cam2gripper (cần tìm)

Quy trình:
    1. Nạp dữ liệu đã thu thập ở bước 1 (ảnh, pose TCP, corners bàn cờ).
    2. Calib intrinsic của riêng tập ảnh này (hoặc dùng intrinsics gốc D435
       làm initial guess rồi tối ưu lại) để PnP chính xác nhất với chính
       bộ ảnh đang dùng.
    3. Với mỗi ảnh, dùng solvePnP để tính target2cam (rvec, tvec).
    4. Chạy cv2.calibrateHandEye() với 5 thuật toán khác nhau:
       Tsai, Park, Horaud, Andreff, Daniilidis.
    5. Đánh giá độ nhất quán giữa các thuật toán bằng cách tính lại vị trí
       TUYỆT ĐỐI của bàn cờ trong base frame từ mỗi pose (phải ra cùng 1
       điểm nếu calib đúng) -> dùng độ lệch chuẩn (residual) làm thước đo.
    6. (Refine bằng depth) So sánh tâm bàn cờ tính từ PnP (hình học, dùng
       camera intrinsics + reprojection) với tâm bàn cờ đo trực tiếp từ
       depth sensor (đã lưu ở bước 1). Dùng độ lệch này để:
         - Đánh giá sai số hệ thống của depth/PnP
         - Tính hệ số scale-correction (nếu có lệch tỉ lệ theo khoảng cách)
    7. Chọn thuật toán có residual thấp nhất, lưu kết quả cuối cùng ra
       file handeye_result.npz để dùng trong main loop của hệ thống.

Yêu cầu dữ liệu đầu vào (từ buoc1_capture_data.py, trong ./data_handeye/):
    - tcp_poses.npy
    - chessboard_corners.npy
    - chessboard_points3d_depth.npy
    - capture_config.npz
    - pose_XXX_rgb.png (dùng để tự calib intrinsic nếu cần)
"""

import os
import numpy as np
import cv2

# ===================== CẤU HÌNH =====================
DATA_DIR = "./data_handeye"
OUTPUT_PATH = "./handeye_result.npz"

# Nếu True: tự calib lại intrinsic camera từ chính tập ảnh thu thập được
# (khuyến nghị True nếu có >= 15 ảnh tốt, cho kết quả nhất quán hơn vì
#  dùng cùng 1 bộ ảnh cho cả intrinsic và hand-eye).
# Nếu False: dùng intrinsic gốc do D435 báo cáo (lưu trong capture_config.npz).
RECALIBRATE_INTRINSICS = True
# ======================================================


def load_capture_config():
    cfg = np.load(os.path.join(DATA_DIR, "capture_config.npz"))
    checkerboard_size = tuple(cfg["checkerboard_size"])
    square_size_mm = float(cfg["square_size_mm"])
    
    # ƯU TIÊN NẠP MA TRẬN NỘI VÀ HỆ SỐ MÉO TỪ FILE SẴN CÓ
    try:
        custom_params = np.load("camera_params.npz")
        K_custom = custom_params['camera_matrix']
        dist_custom = custom_params['dist_coeffs']
        print("[INFO] Đã nạp K và hệ số méo dist thành công từ camera_params.npz")
        return checkerboard_size, square_size_mm, K_custom, dist_custom
    except Exception as e:
        print(f"[WARN] Không tìm thấy camera_params.npz, dùng thông số gốc SDK. Lỗi: {e}")
        K_factory = np.array([
            [float(cfg["intrinsics_fx"]), 0, float(cfg["intrinsics_cx"])],
            [0, float(cfg["intrinsics_fy"]), float(cfg["intrinsics_cy"])],
            [0, 0, 1]
        ])
        dist_factory = np.array(cfg["intrinsics_coeffs"], dtype=np.float64)
        return checkerboard_size, square_size_mm, K_factory, dist_factory


def build_object_points(checkerboard_size, square_size_mm):
    """Tạo lưới điểm 3D chuẩn của bàn cờ trong hệ tọa độ của chính nó (Z=0),
    đơn vị mét. Gốc tọa độ tại góc trong đầu tiên của bàn cờ."""
    cols, rows = checkerboard_size
    objp = np.zeros((cols * rows, 3), np.float64)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp *= (square_size_mm / 1000.0)  # đổi mm -> m
    return objp


def rotvec_pose_to_matrix(pose6):
    """Chuyển pose UR [x,y,z,rx,ry,rz] (rotation vector) -> ma trận 4x4."""
    x, y, z, rx, ry, rz = pose6
    R, _ = cv2.Rodrigues(np.array([rx, ry, rz], dtype=np.float64))
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [x, y, z]
    return T


def recalibrate_intrinsics(corners_list, checkerboard_size, square_size_mm, image_size):
    """Tự calib lại intrinsic camera bằng chính tập ảnh đã thu thập.
    Trả về K, dist, và RMS reprojection error tổng thể."""
    objp = build_object_points(checkerboard_size, square_size_mm)
    objpoints = [objp.astype(np.float32) for _ in corners_list]
    imgpoints = [c.reshape(-1, 1, 2).astype(np.float32) for c in corners_list]

    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, image_size, None, None,
        flags=cv2.CALIB_RATIONAL_MODEL
    )
    return K, dist, rms, rvecs, tvecs


def solve_pnp_per_pose(corners_list, checkerboard_size, square_size_mm, K, dist):
    """Tính target2cam (rvec, tvec) cho từng pose bằng solvePnP (dùng phương
    pháp ITERATIVE rồi refine bằng VVS để chính xác nhất)."""
    objp = build_object_points(checkerboard_size, square_size_mm).astype(np.float64)
    R_target2cam = []
    t_target2cam = []
    reproj_errors = []

    for corners in corners_list:
        imgp = corners.reshape(-1, 1, 2).astype(np.float64)
        ok, rvec, tvec = cv2.solvePnP(objp, imgp, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            raise RuntimeError("solvePnP thất bại với 1 pose - kiểm tra lại dữ liệu corners.")

        # Refine thêm bằng Virtual Visual Servoing (chính xác hơn ITERATIVE đơn thuần)
        rvec, tvec = cv2.solvePnPRefineVVS(objp, imgp, K, dist, rvec, tvec)

        # Tính reprojection error để kiểm tra chất lượng từng pose
        proj, _ = cv2.projectPoints(objp, rvec, tvec, K, dist)
        err = np.linalg.norm(proj.reshape(-1, 2) - imgp.reshape(-1, 2), axis=1).mean()
        reproj_errors.append(err)

        R, _ = cv2.Rodrigues(rvec)
        R_target2cam.append(R)
        t_target2cam.append(tvec.reshape(3))

    return R_target2cam, t_target2cam, np.array(reproj_errors)


def compute_residual_for_method(R_gripper2base, t_gripper2base,
                                  R_target2cam, t_target2cam,
                                  R_cam2gripper, t_cam2gripper):
    """
    Đánh giá độ nhất quán của 1 phương pháp hand-eye: với cam2gripper đã
    tìm được, tính vị trí TUYỆT ĐỐI của bàn cờ trong BASE FRAME từ mỗi pose.
    Nếu calib đúng, tất cả các pose phải cho ra (xấp xỉ) CÙNG 1 vị trí bàn cờ
    trong base frame (vì bàn cờ đứng yên, không di chuyển).
    Trả về: std (độ lệch chuẩn vị trí, mét) - càng nhỏ càng tốt,
             toạ độ trung bình của bàn cờ trong base frame.
    """
    board_positions_in_base = []

    T_cam2gripper = np.eye(4)
    T_cam2gripper[:3, :3] = R_cam2gripper
    T_cam2gripper[:3, 3] = t_cam2gripper.reshape(3)

    for i in range(len(R_gripper2base)):
        T_gripper2base = np.eye(4)
        T_gripper2base[:3, :3] = R_gripper2base[i]
        T_gripper2base[:3, 3] = t_gripper2base[i].reshape(3)

        T_target2cam = np.eye(4)
        T_target2cam[:3, :3] = R_target2cam[i]
        T_target2cam[:3, 3] = t_target2cam[i].reshape(3)

        # target2base = gripper2base * cam2gripper * target2cam
        T_target2base = T_gripper2base @ T_cam2gripper @ T_target2cam
        board_positions_in_base.append(T_target2base[:3, 3])

    board_positions_in_base = np.array(board_positions_in_base)
    mean_pos = board_positions_in_base.mean(axis=0)
    dist_from_mean = np.linalg.norm(board_positions_in_base - mean_pos, axis=1)
    std_residual = dist_from_mean.std()
    max_residual = dist_from_mean.max()

    return std_residual, max_residual, mean_pos, board_positions_in_base


def refine_with_depth(board_centers_depth_cam, R_target2cam, t_target2cam, checkerboard_size, square_size_mm):
    """
    So sánh tâm bàn cờ đo bằng DEPTH THỰC (board_centers_depth_cam, hệ camera)
    với tâm bàn cờ tính từ HÌNH HỌC qua PnP (target2cam + tâm hình học của
    lưới điểm bàn cờ). Hai giá trị này độc lập nhau (1 dùng depth sensor,
    1 dùng RGB + intrinsics), nên độ lệch giữa chúng phản ánh:
        - Sai số hệ thống còn lại của depth sensor (sau OCC + filter chain)
        - Hoặc sai số intrinsic/distortion của RGB
    Trả về: mean_error_mm, per_pose_errors_mm, các pose có depth hợp lệ
    """
    objp = build_object_points(checkerboard_size, square_size_mm)
    board_center_local = objp.mean(axis=0)  # tâm hình học bàn cờ trong hệ của chính nó

    errors_mm = []
    valid_idx = []

    for i in range(len(R_target2cam)):
        if np.any(np.isnan(board_centers_depth_cam[i])):
            continue

        # Tâm bàn cờ tính từ PnP, chuyển sang hệ camera
        center_pnp_cam = R_target2cam[i] @ board_center_local + t_target2cam[i]
        center_depth_cam = board_centers_depth_cam[i]

        err = np.linalg.norm(center_pnp_cam - center_depth_cam) * 1000.0  # mm
        errors_mm.append(err)
        valid_idx.append(i)

    if len(errors_mm) == 0:
        return None, [], []

    return float(np.mean(errors_mm)), errors_mm, valid_idx


def main():
    print("=== BƯỚC 2: TÍNH TOÁN HAND-EYE CALIBRATION ===\n")

    # --- 1) Nạp dữ liệu ---
    checkerboard_size, square_size_mm, K_factory, dist_factory = load_capture_config()
    tcp_poses = np.load(os.path.join(DATA_DIR, "tcp_poses.npy"))
    corners_list = np.load(os.path.join(DATA_DIR, "chessboard_corners.npy"), allow_pickle=True)
    board_centers_depth = np.load(os.path.join(DATA_DIR, "chessboard_points3d_depth.npy"))

    n_poses = len(tcp_poses)
    print(f"Số pose đã thu thập: {n_poses}")
    if n_poses < 8:
        print("[CẢNH BÁO] Số pose quá ít (<8). cv2.calibrateHandEye cần tối thiểu 3 pose, "
              "nhưng để kết quả ổn định nên có >= 15 pose.")

    sample_img = cv2.imread(os.path.join(DATA_DIR, "pose_000_rgb.png"))
    image_size = (sample_img.shape[1], sample_img.shape[0])  # (width, height)

    # --- 2) Intrinsics: tự calib lại hoặc dùng factory ---
    if RECALIBRATE_INTRINSICS:
        print("\nĐang tự calib lại intrinsic camera từ tập ảnh thu thập...")
        K, dist, rms, _, _ = recalibrate_intrinsics(corners_list, checkerboard_size, square_size_mm, image_size)
        print(f"RMS reprojection error (intrinsic calib): {rms:.4f} px")
        print(f"K (recalibrated) =\n{K}")
        print(f"dist coeffs = {dist.ravel()}")
    else:
        print("\nDùng intrinsics gốc của D435 (factory).")
        K, dist = K_factory, dist_factory
        print(f"K (factory) =\n{K}")

    # --- 3) solvePnP cho từng pose để có target2cam ---
    print("\nĐang tính target2cam (pose bàn cờ trong hệ camera) cho từng ảnh...")
    R_target2cam, t_target2cam, reproj_errors = solve_pnp_per_pose(
        corners_list, checkerboard_size, square_size_mm, K, dist
    )
    print(f"Reprojection error trung bình (PnP): {reproj_errors.mean():.4f} px "
          f"(min={reproj_errors.min():.4f}, max={reproj_errors.max():.4f})")

    bad_poses = np.where(reproj_errors > 1.0)[0]
    if len(bad_poses) > 0:
        print(f"[CẢNH BÁO] {len(bad_poses)} pose có reprojection error > 1.0 px: {bad_poses.tolist()}. "
              f"Nên xem xét loại bỏ các pose này nếu calib cuối không tốt.")

    # --- 4) Chuẩn bị gripper2base cho từng pose ---
    R_gripper2base = []
    t_gripper2base = []
    for pose6 in tcp_poses:
        T = rotvec_pose_to_matrix(pose6)
        R_gripper2base.append(T[:3, :3])
        t_gripper2base.append(T[:3, 3])

    # --- 5) Chạy cv2.calibrateHandEye với 5 thuật toán ---
    methods = {
        "Tsai":       cv2.CALIB_HAND_EYE_TSAI,
        "Park":       cv2.CALIB_HAND_EYE_PARK,
        "Horaud":     cv2.CALIB_HAND_EYE_HORAUD,
        "Andreff":    cv2.CALIB_HAND_EYE_ANDREFF,
        "Daniilidis": cv2.CALIB_HAND_EYE_DANIILIDIS,
    }

    print("\n" + "=" * 70)
    print("KẾT QUẢ TỪNG THUẬT TOÁN HAND-EYE (residual = độ lệch vị trí bàn cờ")
    print("tính ngược lại trong base frame, càng nhỏ càng tốt - bàn cờ đứng yên)")
    print("=" * 70)

    results = {}
    for name, flag in methods.items():
        try:
            R_cam2gripper, t_cam2gripper = cv2.calibrateHandEye(
                R_gripper2base, t_gripper2base,
                R_target2cam, t_target2cam,
                method=flag
            )
        except cv2.error as e:
            print(f"[{name:10s}] LỖI: {e}")
            continue

        std_res, max_res, mean_pos, _ = compute_residual_for_method(
            R_gripper2base, t_gripper2base,
            R_target2cam, t_target2cam,
            R_cam2gripper, t_cam2gripper
        )

        rvec_result, _ = cv2.Rodrigues(R_cam2gripper)
        print(f"[{name:10s}] std_residual = {std_res*1000:7.3f} mm | "
              f"max_residual = {max_res*1000:7.3f} mm | "
              f"t_cam2gripper = {np.round(t_cam2gripper.ravel()*1000, 2)} mm")

        results[name] = {
            "R": R_cam2gripper,
            "t": t_cam2gripper,
            "std_residual": std_res,
            "max_residual": max_res,
            "mean_board_pos_base": mean_pos,
        }

    if len(results) == 0:
        print("[LỖI] Tất cả thuật toán đều thất bại. Kiểm tra lại dữ liệu đầu vào "
              "(số pose, độ đa dạng góc quay giữa các pose).")
        return

    # --- 6) Chọn thuật toán tốt nhất theo residual thấp nhất ---
    best_name = min(results, key=lambda k: results[k]["std_residual"])
    best = results[best_name]
    print(f"\n>>> THUẬT TOÁN TỐT NHẤT: {best_name} (std_residual = {best['std_residual']*1000:.3f} mm)")

    R_best = best["R"]
    t_best = best["t"]
    T_cam2gripper_best = np.eye(4)
    T_cam2gripper_best[:3, :3] = R_best
    T_cam2gripper_best[:3, 3] = t_best.reshape(3)

    rvec_best, _ = cv2.Rodrigues(R_best)
    print(f"\nMa trận cam2gripper (camera -> TCP), 4x4:\n{np.round(T_cam2gripper_best, 6)}")
    print(f"\nTịnh tiến (mm): {np.round(t_best.ravel()*1000, 3)}")
    print(f"Rotation vector (rad): {np.round(rvec_best.ravel(), 6)}")

    # --- 7) Refine / kiểm chứng bằng depth ---
    print("\n" + "=" * 70)
    print("KIỂM CHỨNG BẰNG DEPTH (so sánh tâm bàn cờ: PnP hình học vs depth đo thực)")
    print("=" * 70)
    mean_err_mm, per_pose_err_mm, valid_idx = refine_with_depth(
        board_centers_depth, R_target2cam, t_target2cam, checkerboard_size, square_size_mm
    )
    if mean_err_mm is not None:
        print(f"Số pose có depth hợp lệ tại bàn cờ: {len(valid_idx)}/{n_poses}")
        print(f"Sai số trung bình (PnP vs Depth) tại tâm bàn cờ: {mean_err_mm:.3f} mm")
        print(f"Sai số min/max: {min(per_pose_err_mm):.3f} / {max(per_pose_err_mm):.3f} mm")
        if mean_err_mm > 5.0:
            print("[CẢNH BÁO] Sai số PnP-Depth > 5mm, có thể do: lệch intrinsic, "
                  "lệch extrinsic depth-color của D435, hoặc bàn cờ bị nghiêng/cong nhẹ.")
        else:
            print("[OK] Sai số PnP-Depth ở mức tốt (<5mm), dữ liệu nhất quán giữa "
                  "RGB hình học và depth sensor.")
    else:
        print("[CẢNH BÁO] Không có pose nào có dữ liệu depth hợp lệ để kiểm chứng. "
              "Hand-eye calib vẫn dùng được (dựa trên PnP), nhưng không kiểm chứng "
              "được bằng depth độc lập.")

    # --- 8) Lưu kết quả cuối cùng ---
    np.savez(
        OUTPUT_PATH,
        T_cam2gripper=T_cam2gripper_best,
        R_cam2gripper=R_best,
        t_cam2gripper=t_best,
        method_used=best_name,
        std_residual_m=best["std_residual"],
        max_residual_m=best["max_residual"],
        K=K,
        dist=dist,
        checkerboard_size=np.array(checkerboard_size),
        square_size_mm=square_size_mm,
        depth_verification_mean_error_mm=mean_err_mm if mean_err_mm is not None else -1.0,
        all_methods_t=np.array([results[k]["t"].ravel() for k in results]),
        all_methods_names=np.array(list(results.keys())),
        all_methods_std_residual=np.array([results[k]["std_residual"] for k in results]),
    )

    print(f"\n=== ĐÃ LƯU KẾT QUẢ HAND-EYE CALIBRATION VÀO: {os.path.abspath(OUTPUT_PATH)} ===")
    print("Tiếp theo: chạy buoc3_validate.py để kiểm tra lại độ chính xác bằng pose mới.")


if __name__ == "__main__":
    main()