# -*- coding: utf-8 -*-
"""
BƯỚC 3: KIỂM CHỨNG (VALIDATION) KẾT QUẢ HAND-EYE CALIBRATION
===============================================================
Mục đích: kiểm tra độ chính xác THỰC TẾ của ma trận cam2gripper vừa tính
bằng cách di chuyển robot tới các pose MỚI (không nằm trong tập dữ liệu
dùng để calib ở bước 2), rồi kiểm tra xem vị trí bàn cờ tính ra trong
BASE FRAME có ổn định và đúng không.

Cách dùng:
    1. Đảm bảo đã chạy xong buoc2_handeye_calib.py và có file
       ./handeye_result.npz.
    2. Chạy script này.
    3. Di chuyển robot tới 1 pose mới (khác các pose đã dùng để calib),
       đảm bảo camera thấy rõ bàn cờ.
    4. Nhấn [SPACE] để đo. Script sẽ in ra:
         - Vị trí bàn cờ trong base frame (tính qua hand-eye)
         - So sánh với lần đo trước (nếu đã đo >= 2 lần) -> sai số lệch
           vị trí giữa các lần đo (vì bàn cờ đứng yên, các lần đo phải
           cho cùng 1 vị trí trong base frame)
         - Sai số PnP vs Depth tại pose hiện tại (kiểm chứng độc lập)
    5. Lặp lại ở nhiều pose khác nhau. Nhấn [Q] để kết thúc và xem báo
       cáo tổng hợp (sai số trung bình, max, std).

Tiêu chí đánh giá tham khảo (tùy yêu cầu ứng dụng pick-and-place):
    - std vị trí bàn cờ giữa các lần đo < 2-3 mm: TỐT
    - std 3-5mm: CHẤP NHẬN ĐƯỢC cho gắp vật kích thước trung bình/lớn
    - std > 5mm: NÊN THU THẬP THÊM DỮ LIỆU và calib lại (thêm pose đa
      dạng góc quay hơn, đặc biệt là các pose nghiêng nhiều)
"""

import os
import numpy as np
import cv2

import pyrealsense2 as rs
import rtde_receive

OUTPUT_PATH = "./handeye_result.npz"

# Import lại các hàm xử lý ảnh/depth đã viết ở bước 1 để tái sử dụng
import importlib.util
spec = importlib.util.spec_from_file_location("buoc1", os.path.join(os.path.dirname(__file__), "buoc_1.py"))
buoc1 = importlib.util.module_from_spec(spec)
# Không chạy main() của buoc1, chỉ lấy các hàm tiện ích
spec.loader.exec_module(buoc1)

ROBOT_IP = "192.168.125.11"


def rotvec_pose_to_matrix(pose6):
    x, y, z, rx, ry, rz = pose6
    R, _ = cv2.Rodrigues(np.array([rx, ry, rz], dtype=np.float64))
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [x, y, z]
    return T


def build_object_points(checkerboard_size, square_size_mm):
    cols, rows = checkerboard_size
    objp = np.zeros((cols * rows, 3), np.float64)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp *= (square_size_mm / 1000.0)
    return objp


def main():
    if not os.path.exists(OUTPUT_PATH):
        print(f"[LỖI] Không tìm thấy '{OUTPUT_PATH}'. Hãy chạy buoc2_handeye_calib.py trước.")
        return

    result = np.load(OUTPUT_PATH)
    T_cam2gripper = result["T_cam2gripper"]
    K = result["K"]
    dist = result["dist"]
    checkerboard_size = tuple(result["checkerboard_size"])
    square_size_mm = float(result["square_size_mm"])
    method_used = str(result["method_used"])

    print("=== BƯỚC 3: KIỂM CHỨNG HAND-EYE CALIBRATION ===")
    print(f"Phương pháp đã dùng để calib: {method_used}")
    print(f"T_cam2gripper =\n{np.round(T_cam2gripper, 6)}\n")

    objp = build_object_points(checkerboard_size, square_size_mm)
    board_center_local = objp.mean(axis=0)

    print("Đang kết nối robot qua RTDE...")
    rtde_recv = rtde_receive.RTDEReceiveInterface(ROBOT_IP)
    print("Đang khởi tạo camera D435...")
    pipeline, align, filters, intrinsics, depth_scale = buoc1.init_realsense()
    print("Sẵn sàng.\n")

    print("=" * 70)
    print("HƯỚNG DẪN: Di chuyển robot tới pose MỚI (khác tập calib), nhấn [SPACE]")
    print("để đo. Nhấn [Q]/[ESC] để dừng và xem báo cáo tổng hợp.")
    print("=" * 70 + "\n")

    measured_board_positions_base = []
    pnp_depth_errors_mm = []

    cv2.namedWindow("Validation - Hand-Eye", cv2.WINDOW_NORMAL)

    try:
        while True:
            frames = pipeline.wait_for_frames()
            frames = align.process(frames)
            color_frame = frames.get_color_frame()
            preview = np.asanyarray(color_frame.get_data())

            gray_preview = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY)
            found_preview, corners_preview = cv2.findChessboardCorners(
                gray_preview, checkerboard_size,
                flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_FAST_CHECK
            )
            display = preview.copy()
            if found_preview:
                cv2.drawChessboardCorners(display, checkerboard_size, corners_preview, found_preview)
                cv2.putText(display, "BAN CO: OK - Nhan SPACE de do", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            else:
                cv2.putText(display, "BAN CO: KHONG THAY", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            cv2.putText(display, f"Da do: {len(measured_board_positions_base)} lan",
                        (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.imshow("Validation - Hand-Eye", display)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord('q'), 27):
                break

            if key == ord(' '):
                tcp_pose = rtde_recv.getActualTCPPose()
                color_image, depth_image_m = buoc1.get_filtered_frames(pipeline, align, filters)

                gray = cv2.cvtColor(color_image, cv2.COLOR_BGR2GRAY)
                found, corners = buoc1.detect_checkerboard(gray, checkerboard_size)

                if not found:
                    print("[BỎ QUA] Không phát hiện bàn cờ. Hãy chỉnh lại góc nhìn.")
                    continue

                # solvePnP -> target2cam
                imgp = corners.reshape(-1, 1, 2).astype(np.float64)
                ok, rvec, tvec = cv2.solvePnP(objp, imgp, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
                rvec, tvec = cv2.solvePnPRefineVVS(objp, imgp, K, dist, rvec, tvec)
                R_target2cam, _ = cv2.Rodrigues(rvec)
                t_target2cam = tvec.reshape(3)

                # Tính target2base = gripper2base * cam2gripper * target2cam
                T_gripper2base = rotvec_pose_to_matrix(tcp_pose)
                T_target2cam = np.eye(4)
                T_target2cam[:3, :3] = R_target2cam
                T_target2cam[:3, 3] = t_target2cam

                T_target2base = T_gripper2base @ T_cam2gripper @ T_target2cam
                board_pos_base = T_target2base[:3, 3]
                measured_board_positions_base.append(board_pos_base)

                print(f"\n--- Lần đo #{len(measured_board_positions_base)} ---")
                print(f"   TCP pose hiện tại (m): {np.round(tcp_pose[:3], 5)}")
                print(f"   Vị trí bàn cờ trong BASE FRAME (m): {np.round(board_pos_base, 6)}")

                if len(measured_board_positions_base) >= 2:
                    arr = np.array(measured_board_positions_base)
                    mean_pos = arr.mean(axis=0)
                    dist_from_mean = np.linalg.norm(arr - mean_pos, axis=1)
                    print(f"   So với trung bình {len(arr)} lần đo: "
                          f"lệch = {dist_from_mean[-1]*1000:.3f} mm | "
                          f"std tổng = {dist_from_mean.std()*1000:.3f} mm")

                # Kiểm chứng PnP vs Depth tại pose này
                center_3d_depth = buoc1.estimate_board_center_3d_from_depth(
                    depth_image_m, corners, intrinsics
                )
                if center_3d_depth is not None:
                    center_pnp_cam = R_target2cam @ board_center_local + t_target2cam
                    err_mm = np.linalg.norm(center_pnp_cam - center_3d_depth) * 1000.0
                    pnp_depth_errors_mm.append(err_mm)
                    print(f"   Sai số PnP vs Depth (tâm bàn cờ, hệ camera): {err_mm:.3f} mm")

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()

    # --- Báo cáo tổng hợp ---
    print("\n" + "=" * 70)
    print("BÁO CÁO TỔNG HỢP KIỂM CHỨNG")
    print("=" * 70)

    if len(measured_board_positions_base) >= 2:
        arr = np.array(measured_board_positions_base)
        mean_pos = arr.mean(axis=0)
        dist_from_mean = np.linalg.norm(arr - mean_pos, axis=1)
        print(f"Số lần đo: {len(arr)}")
        print(f"Vị trí bàn cờ trung bình trong base frame (m): {np.round(mean_pos, 6)}")
        print(f"Độ lệch chuẩn (std) vị trí giữa các lần đo: {dist_from_mean.std()*1000:.3f} mm")
        print(f"Lệch tối đa (max): {dist_from_mean.max()*1000:.3f} mm")

        std_mm = dist_from_mean.std() * 1000
        if std_mm < 2:
            print(">>> ĐÁNH GIÁ: TỐT (std < 2mm)")
        elif std_mm < 5:
            print(">>> ĐÁNH GIÁ: CHẤP NHẬN ĐƯỢC (std 2-5mm)")
        else:
            print(">>> ĐÁNH GIÁ: CHƯA ĐẠT (std > 5mm). Nên thu thập thêm dữ liệu "
                  "đa dạng góc quay và calib lại ở bước 2.")
    else:
        print("Cần ít nhất 2 lần đo để đánh giá độ ổn định. Hãy chạy lại và đo nhiều pose hơn.")

    if len(pnp_depth_errors_mm) > 0:
        print(f"\nSai số PnP vs Depth trung bình: {np.mean(pnp_depth_errors_mm):.3f} mm "
              f"(trên {len(pnp_depth_errors_mm)} lần đo có depth hợp lệ)")


if __name__ == "__main__":
    main()