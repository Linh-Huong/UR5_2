# -*- coding: utf-8 -*-
"""
BƯỚC 1: THU THẬP DỮ LIỆU HAND-EYE CALIBRATION (EYE-IN-HAND)
=============================================================
Camera RealSense D435 gắn cố định trên gripper của robot UR5.
Bàn cờ (checkerboard) đặt cố định trên bàn/world.

Quy trình sử dụng:
    1. Chạy script này.
    2. Dùng tay (hoặc Freedrive trên màn hình UR) di chuyển robot tới một
       pose sao cho camera nhìn thấy TOÀN BỘ bàn cờ, rõ nét, không bị mờ.
    3. Nhấn phím [SPACE] trên cửa sổ ảnh (hoặc Enter trên terminal) để:
         - Đọc pose TCP hiện tại của robot qua RTDE
         - Chụp ảnh RGB + Depth từ D435
         - Detect bàn cờ, nếu OK thì lưu lại
    4. Lặp lại bước 2-3 cho NHIỀU pose khác nhau (tối thiểu 15-20 pose,
       nên >= 20 để kết quả ổn định). Các pose nên:
         - Đa dạng góc quay (roll/pitch/yaw) của TCP, không chỉ tịnh tiến
         - Đa dạng khoảng cách tới bàn cờ (gần/xa)
         - Bàn cờ luôn nằm trong khung hình, không bị cắt góc
    5. Nhấn [Q] hoặc [ESC] để dừng và lưu toàn bộ dữ liệu ra đĩa.

Dữ liệu lưu ra trong thư mục ./data_handeye/:
    - pose_XXX_rgb.png        : ảnh màu
    - pose_XXX_depth.npy      : ảnh depth thô (đơn vị mét, float32)
    - tcp_poses.npy           : danh sách pose TCP (x,y,z,rx,ry,rz) - rotation vector (UR format)
    - chessboard_corners.npy  : danh sách ảnh điểm góc bàn cờ (2D, pixel) tương ứng từng pose
    - chessboard_points3d_depth.npy : tâm bàn cờ ước lượng từ depth (nếu đo được) - dùng để refine
    - capture_log.txt         : log chi tiết
"""

import os
import time
import datetime
import numpy as np
import cv2

import pyrealsense2 as rs
import rtde_receive

# ===================== CẤU HÌNH (CHỈNH THEO HỆ THỐNG CỦA BẠN) =====================
ROBOT_IP = "192.168.125.11"          # IP của robot UR5
CHECKERBOARD_SIZE = (9, 6)           # Số góc trong (inner corners) của bàn cờ: (cols, rows)
SQUARE_SIZE_MM = 20                # Kích thước 1 ô vuông bàn cờ (mm)

OUTPUT_DIR = "./data_handeye"        # Thư mục lưu dữ liệu
MIN_POSES_RECOMMENDED = 15           # Số pose tối thiểu khuyến nghị

RGB_WIDTH, RGB_HEIGHT, RGB_FPS = 1280, 720, 30
DEPTH_WIDTH, DEPTH_HEIGHT, DEPTH_FPS = 1280, 720, 30   # Khớp resolution RGB để align chuẩn

# Ngưỡng để cảnh báo pose rung/lệch lúc chụp (mm) - chỉ mang tính tham khảo
MOTION_WARNING_MM = 0.5
# ====================================================================================


def init_realsense():
    """Khởi tạo và cấu hình camera D435: bật on-chip self-calibration (OCC)
    và bộ lọc post-processing đầy đủ để tăng độ chính xác depth."""
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, RGB_WIDTH, RGB_HEIGHT, rs.format.bgr8, RGB_FPS)
    config.enable_stream(rs.stream.depth, DEPTH_WIDTH, DEPTH_HEIGHT, rs.format.z16, DEPTH_FPS)

    profile = pipeline.start(config)

    # Lấy depth sensor để chỉnh các thông số nâng cao
    depth_sensor = profile.get_device().first_depth_sensor()

    # Bật chế độ High Accuracy preset nếu có (giảm noise, đổi lấy giảm density nhẹ)
    try:
        preset_range = depth_sensor.get_option_range(rs.option.visual_preset)
        for i in range(int(preset_range.min), int(preset_range.max) + 1):
            preset_name = depth_sensor.get_option_value_description(rs.option.visual_preset, i)
            if preset_name == "High Accuracy":
                depth_sensor.set_option(rs.option.visual_preset, i)
                print(f"[INFO] Đã đặt Visual Preset = High Accuracy")
                break
    except Exception as e:
        print(f"[WARN] Không thể đặt visual preset: {e}")

    # Bật laser ở cường độ tối đa để tăng chất lượng depth (nếu có)
    try:
        if depth_sensor.supports(rs.option.emitter_enabled):
            depth_sensor.set_option(rs.option.emitter_enabled, 1)
        if depth_sensor.supports(rs.option.laser_power):
            laser_range = depth_sensor.get_option_range(rs.option.laser_power)
            depth_sensor.set_option(rs.option.laser_power, laser_range.max)
    except Exception as e:
        print(f"[WARN] Không thể chỉnh laser power: {e}")

    # Align depth vào khung của color để pixel (u,v) khớp nhau
    align = rs.align(rs.stream.color)

    # Bộ lọc post-processing chuẩn để giảm nhiễu depth, lấp lỗ, giữ biên cạnh
    filters = {
        "decimation": rs.decimation_filter(),       # giảm độ phân giải depth -> giảm nhiễu (downsample)
        "depth_to_disparity": rs.disparity_transform(True),
        "spatial": rs.spatial_filter(),             # lọc không gian, giữ biên cạnh
        "temporal": rs.temporal_filter(),            # lọc theo thời gian, cần nhiều frame liên tiếp
        "disparity_to_depth": rs.disparity_transform(False),
        "hole_filling": rs.hole_filling_filter(),    # lấp các điểm depth bị thiếu (lỗ đen)
    }
    # Tinh chỉnh tham số filter (có thể chỉnh thêm nếu cần)
    filters["decimation"].set_option(rs.option.filter_magnitude, 1)  # 1 = không giảm res (giữ chi tiết)
    filters["spatial"].set_option(rs.option.filter_magnitude, 2)
    filters["spatial"].set_option(rs.option.filter_smooth_alpha, 0.5)
    filters["spatial"].set_option(rs.option.filter_smooth_delta, 20)
    filters["temporal"].set_option(rs.option.filter_smooth_alpha, 0.4)
    filters["temporal"].set_option(rs.option.filter_smooth_delta, 20)

    intrinsics = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    depth_scale = depth_sensor.get_depth_scale()

    print(f"[INFO] Camera Intrinsics (color stream):")
    print(f"       fx={intrinsics.fx:.3f}, fy={intrinsics.fy:.3f}, "
          f"cx={intrinsics.ppx:.3f}, cy={intrinsics.ppy:.3f}")
    print(f"[INFO] Depth scale (m/unit): {depth_scale}")

    return pipeline, align, filters, intrinsics, depth_scale


def apply_depth_filters(depth_frame, filters):
    """Áp dụng toàn bộ filter chain lên 1 depth frame theo đúng thứ tự khuyến nghị của Intel."""
    f = depth_frame
    f = filters["decimation"].process(f)
    f = filters["depth_to_disparity"].process(f)
    f = filters["spatial"].process(f)
    f = filters["temporal"].process(f)
    f = filters["disparity_to_depth"].process(f)
    f = filters["hole_filling"].process(f)
    return f.as_depth_frame()


def get_filtered_frames(pipeline, align, filters, n_warmup=5, n_temporal_accumulate=8):
    """
    Lấy 1 cặp RGB + Depth đã được lọc kỹ.
    - n_warmup: số frame bỏ qua đầu tiên để cảm biến ổn định (auto-exposure...)
    - n_temporal_accumulate: số frame depth liên tiếp đưa qua temporal filter
      để temporal filter phát huy hiệu quả (nó cần lịch sử nhiều frame).
    Trả về: color_image (BGR np.array), depth_image_meters (float32 np.array)
    """
    color_image = None
    depth_frame_filtered = None

    for i in range(n_warmup + n_temporal_accumulate):
        frames = pipeline.wait_for_frames()
        frames = align.process(frames)

        depth_frame = frames.get_depth_frame()
        color_frame = frames.get_color_frame()

        if i < n_warmup:
            continue  # bỏ qua warmup

        depth_frame_filtered = apply_depth_filters(depth_frame, filters)
        color_image = np.asanyarray(color_frame.get_data())  # BGR sẵn vì format.bgr8

    depth_image_raw = np.asanyarray(depth_frame_filtered.get_data())  # uint16, đơn vị "depth unit"
    depth_scale = depth_frame_filtered.get_units()
    depth_image_meters = depth_image_raw.astype(np.float32) * depth_scale

    return color_image, depth_image_meters


def detect_checkerboard(gray_image, pattern_size):
    """
    Phát hiện bàn cờ với cờ tìm kiếm chuẩn + refine subpixel.
    Trả về (found, corners) với corners có shape (N,1,2) float32, đơn vị pixel.
    """
    flags = (
        cv2.CALIB_CB_ADAPTIVE_THRESH
        | cv2.CALIB_CB_NORMALIZE_IMAGE
        | cv2.CALIB_CB_FAST_CHECK
    )
    found, corners = cv2.findChessboardCorners(gray_image, pattern_size, flags=flags)

    if found:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)
        corners = cv2.cornerSubPix(gray_image, corners, (11, 11), (-1, -1), criteria)

    return found, corners


def estimate_board_center_3d_from_depth(depth_image_m, corners, intrinsics, win=2):
    """
    Ước lượng tọa độ 3D (trong hệ camera) của TÂM bàn cờ bằng depth thực đo,
    dùng để refine lại kết quả hand-eye sau này (so sánh với tâm tính từ PnP).

    Cách làm: lấy trung bình các điểm góc bàn cờ, deproject từng điểm góc
    sang 3D bằng depth đo thực tế tại pixel đó (lấy median của 1 vùng nhỏ
    win x win quanh điểm để giảm nhiễu), rồi lấy trung bình toàn bộ điểm 3D.

    Trả về: center_3d (3,) tính bằng mét trong hệ camera, hoặc None nếu
    không đủ điểm depth hợp lệ.
    """
    h, w = depth_image_m.shape
    pts_3d = []

    for pt in corners.reshape(-1, 2):
        u, v = pt
        u_i, v_i = int(round(u)), int(round(v))

        if u_i - win < 0 or u_i + win >= w or v_i - win < 0 or v_i + win >= h:
            continue

        patch = depth_image_m[v_i - win:v_i + win + 1, u_i - win:u_i + win + 1]
        valid = patch[patch > 0.05]  # bỏ giá trị 0 (lỗ) và quá gần (nhiễu)
        if valid.size == 0:
            continue

        z = float(np.median(valid))
        x = (u - intrinsics.ppx) * z / intrinsics.fx
        y = (v - intrinsics.ppy) * z / intrinsics.fy
        pts_3d.append([x, y, z])

    if len(pts_3d) < len(corners) * 0.5:
        # Quá ít điểm depth hợp lệ -> không tin cậy
        return None

    pts_3d = np.array(pts_3d)
    return pts_3d.mean(axis=0)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    log_path = os.path.join(OUTPUT_DIR, "capture_log.txt")
    log_file = open(log_path, "a", encoding="utf-8")

    def log(msg):
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line)
        log_file.write(line + "\n")
        log_file.flush()

    log("=== BẮT ĐẦU THU THẬP DỮ LIỆU HAND-EYE CALIBRATION ===")
    log(f"Robot IP: {ROBOT_IP} | Checkerboard: {CHECKERBOARD_SIZE} | Square size: {SQUARE_SIZE_MM}mm")

    # --- Kết nối robot qua RTDE ---
    log("Đang kết nối tới robot qua RTDE...")
    try:
        rtde_recv = rtde_receive.RTDEReceiveInterface(ROBOT_IP)
        log("Kết nối RTDE thành công.")
    except Exception as e:
        log(f"[LỖI] Không kết nối được RTDE: {e}")
        return

    # --- Khởi tạo camera ---
    log("Đang khởi tạo camera RealSense D435...")
    pipeline, align, filters, intrinsics, depth_scale = init_realsense()

    # NẠP INTRINSIC TỰ CALIB ĐỂ ĐÈ LÊN THÔNG SỐ XUẤT XƯỞNG CỦA SDK
    try:
        custom_params = np.load("camera_params.npz")
        K_custom = custom_params['camera_matrix']
        intrinsics.fx = float(K_custom[0, 0])
        intrinsics.fy = float(K_custom[1, 1])
        intrinsics.ppx = float(K_custom[0, 2])
        intrinsics.ppy = float(K_custom[1, 2])
        log(f"[INFO] Đã NẠP ĐÈ thông số Intrinsic từ file camera_params.npz thành công!")
        log(f"       fx={intrinsics.fx:.2f}, fy={intrinsics.fy:.2f}, cx={intrinsics.ppx:.2f}, cy={intrinsics.ppy:.2f}")
    except Exception as e:
        log(f"[WARN] Không nạp được file camera_params.npz, sử dụng thông số mặc định: {e}")

    log("Camera đã sẵn sàng.")

    tcp_poses = []              # list các pose TCP (x,y,z,rx,ry,rz) - rotation vector UR
    chessboard_corners_list = []  # list các mảng corners (N,1,2)
    board_centers_depth = []    # list tâm bàn cờ đo từ depth (camera frame), có thể chứa None

    pose_idx = 0

    print("\n" + "=" * 70)
    print(" HƯỚNG DẪN: ")
    print(" - Di chuyển robot tới pose mong muốn (Freedrive/teach pendant).")
    print(" - Khi camera thấy RÕ bàn cờ ở cửa sổ hiển thị, nhấn [SPACE] để lưu.")
    print(" - Nhấn [Q] hoặc [ESC] để dừng và lưu toàn bộ dữ liệu.")
    print("=" * 70 + "\n")

    cv2.namedWindow("D435 - Hand-Eye Capture", cv2.WINDOW_NORMAL)

    try:
        while True:
            # Lấy 1 cặp frame nhanh để hiển thị preview (không cần filter nặng ở preview)
            frames = pipeline.wait_for_frames()
            frames = align.process(frames)
            color_frame = frames.get_color_frame()
            preview_color = np.asanyarray(color_frame.get_data())

            gray_preview = cv2.cvtColor(preview_color, cv2.COLOR_BGR2GRAY)
            found_preview, corners_preview = cv2.findChessboardCorners(
                gray_preview, CHECKERBOARD_SIZE,
                flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_FAST_CHECK
            )

            display = preview_color.copy()
            if found_preview:
                cv2.drawChessboardCorners(display, CHECKERBOARD_SIZE, corners_preview, found_preview)
                status_text = "BAN CO: OK - Nhan SPACE de luu"
                color_status = (0, 255, 0)
            else:
                status_text = "BAN CO: KHONG THAY - chinh lai goc nhin"
                color_status = (0, 0, 255)

            cv2.putText(display, status_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, color_status, 2)
            cv2.putText(display, f"Da luu: {pose_idx} pose", (20, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

            cv2.imshow("D435 - Hand-Eye Capture", display)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord('q'), 27):  # Q hoặc ESC
                log("Người dùng yêu cầu dừng thu thập.")
                break

            if key == ord(' '):  # SPACE -> chụp chính thức
                log(f"--- Đang chụp pose #{pose_idx} ---")

                # 1) Đọc pose TCP NGAY LẬP TỨC (trước khi chụp ảnh kỹ để giảm trễ giữa pose và ảnh)
                tcp_pose = rtde_recv.getActualTCPPose()  # [x,y,z,rx,ry,rz] (m, rotation vector)
                log(f"   TCP pose (m, rotvec): {np.round(tcp_pose, 5)}")

                # 2) Chụp ảnh RGB + Depth chất lượng cao (có warmup + temporal accumulate)
                color_image, depth_image_m = get_filtered_frames(pipeline, align, filters)

                # 3) Detect bàn cờ trên ảnh đã chụp chính thức
                gray = cv2.cvtColor(color_image, cv2.COLOR_BGR2GRAY)
                found, corners = detect_checkerboard(gray, CHECKERBOARD_SIZE)

                if not found:
                    log("   [BỎ QUA] Không phát hiện được bàn cờ trong ảnh chụp chính thức. "
                        "Hãy chỉnh lại góc nhìn và thử lại.")
                    continue

                # 4) Ước lượng tâm bàn cờ từ depth thực đo (để refine sau)
                center_3d = estimate_board_center_3d_from_depth(depth_image_m, corners, intrinsics)
                if center_3d is not None:
                    log(f"   Tâm bàn cờ từ depth (m, camera frame): {np.round(center_3d, 5)}")
                else:
                    log("   [CẢNH BÁO] Không đủ dữ liệu depth hợp lệ tại bàn cờ pose này.")

                # 5) Lưu ảnh + dữ liệu
                rgb_path = os.path.join(OUTPUT_DIR, f"pose_{pose_idx:03d}_rgb.png")
                depth_path = os.path.join(OUTPUT_DIR, f"pose_{pose_idx:03d}_depth.npy")
                cv2.imwrite(rgb_path, color_image)
                np.save(depth_path, depth_image_m)

                tcp_poses.append(tcp_pose)
                chessboard_corners_list.append(corners.reshape(-1, 2))
                board_centers_depth.append(center_3d if center_3d is not None else np.full(3, np.nan))

                pose_idx += 1
                log(f"   [OK] Đã lưu pose #{pose_idx - 1}: {rgb_path}")

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()

    # --- Lưu toàn bộ dữ liệu tổng hợp ---
    if pose_idx == 0:
        log("[LỖI] Không có pose nào được lưu. Kết thúc.")
        log_file.close()
        return

    tcp_poses_arr = np.array(tcp_poses)  # (N, 6)
    board_centers_arr = np.array(board_centers_depth)  # (N, 3), có thể chứa NaN

    np.save(os.path.join(OUTPUT_DIR, "tcp_poses.npy"), tcp_poses_arr)
    np.save(os.path.join(OUTPUT_DIR, "chessboard_corners.npy"),
            np.array(chessboard_corners_list, dtype=object))
    np.save(os.path.join(OUTPUT_DIR, "chessboard_points3d_depth.npy"), board_centers_arr)

    # Lưu thêm config để bước 2 dùng lại đúng tham số
    np.savez(
        os.path.join(OUTPUT_DIR, "capture_config.npz"),
        checkerboard_size=np.array(CHECKERBOARD_SIZE),
        square_size_mm=SQUARE_SIZE_MM,
        intrinsics_fx=intrinsics.fx,
        intrinsics_fy=intrinsics.fy,
        intrinsics_cx=intrinsics.ppx,
        intrinsics_cy=intrinsics.ppy,
        intrinsics_model=str(intrinsics.model),
        intrinsics_coeffs=np.array(intrinsics.coeffs),
    )

    n_valid_depth = np.sum(~np.isnan(board_centers_arr[:, 0]))
    log(f"=== HOÀN TẤT: Đã lưu {pose_idx} pose vào '{OUTPUT_DIR}' ===")
    log(f"    Trong đó {n_valid_depth}/{pose_idx} pose có dữ liệu depth hợp lệ tại bàn cờ.")

    if pose_idx < MIN_POSES_RECOMMENDED:
        log(f"[CẢNH BÁO] Số pose ({pose_idx}) ít hơn khuyến nghị ({MIN_POSES_RECOMMENDED}). "
            f"Nên thu thập thêm để kết quả calib ổn định hơn.")

    log_file.close()
    print(f"\nDữ liệu đã được lưu tại: {os.path.abspath(OUTPUT_DIR)}")
    print("Tiếp theo: chạy buoc2_handeye_calib.py để tính toán ma trận hand-eye.")


if __name__ == "__main__":
    main()