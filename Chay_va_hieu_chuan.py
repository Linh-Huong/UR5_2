"""
BƯỚC 2 – CHẠY ROBOT, CHỤP ẢNH VÀ TÍNH MA TRẬN NỘI CAMERA
===========================================================
Đọc file robot_waypoints.json từ Bước 1.
Robot di chuyển đến từng điểm (moveJ), chụp ảnh, tìm checkerboard.
Sau khi thu thập đủ ảnh hợp lệ → tính Camera Matrix (K) + Distortion.
Kết quả: in kích thước ô pixel, lưu camera_params.npz, hiển thị ảnh so sánh.

Chạy sau:  python buoc2_chup_calib.py
"""

import cv2
import json
import time
import sys
import numpy as np
from pathlib import Path

# ──────────────────────────────────────────────
# CẤU HÌNH
# ──────────────────────────────────────────────
ROBOT_IP       = "192.168.125.11"
CAMERA_IDX     = 2              # index camera USB
CHECKERBOARD   = (9, 6)          # số góc trong (cột, hàng) – khớp với Bước 1
SQUARE_SIZE_MM = 22.5            # cạnh ô thực tế (mm)

WAYPOINTS_FILE = "Goc_dep/robot_waypoints.json"
OUTPUT_NPZ     = "camera_params.npz"
DEBUG_DIR      = "Goc_dep/debug_imgs"   # để trống "" nếu không muốn lưu ảnh debug

# Tốc độ moveJ (rad/s) và gia tốc (rad/s²)
JOINT_SPEED  = 1.0
JOINT_ACCEL  = 1.2
SETTLE_TIME  = 0.6   # giây chờ robot ổn định sau khi dừng

# Số ảnh hợp lệ tối thiểu để tính calib
MIN_VALID = 15
# ──────────────────────────────────────────────


# ══════════════════════════════════════════════
# HÀM TIỆN ÍCH
# ══════════════════════════════════════════════

def mo_camera(idx: int) -> cv2.VideoCapture:
    """Mở camera USB, đặt buffer=1 để tránh frame lag."""
    cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
    
    # 1. ÉP ĐỊNH DẠNG NÉN MJPG (Bắt buộc để vượt băng thông USB lên được Full HD)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    
    # 2. ĐẶT ĐỘ PHÂN GIẢI CHUẨN ĐƯỢC PHẦN CỨNG HỖ TRỢ (1920x1080)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được camera index={idx}")
    return cap

def chup_frame(cap: cv2.VideoCapture) -> np.ndarray:
    """Bỏ frame cũ trong buffer, lấy frame mới nhất."""
    cap.grab()
    ret, frame = cap.retrieve()
    if not ret or frame is None:
        raise RuntimeError("Không đọc được frame từ camera")
    return frame


def tim_checkerboard(frame: np.ndarray, board_size: tuple):
    """
    Tìm và tinh chỉnh góc checkerboard.

    Returns:
        (found: bool, corners: ndarray | None, gray: ndarray)
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    flags = (
        cv2.CALIB_CB_ADAPTIVE_THRESH
        | cv2.CALIB_CB_NORMALIZE_IMAGE
        | cv2.CALIB_CB_FAST_CHECK
    )
    found, corners = cv2.findChessboardCorners(gray, board_size, flags)
    if found:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners  = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return found, corners, gray


def tinh_pixel_moi_o(corners: np.ndarray, board_size: tuple) -> float:
    """
    Tính kích thước trung bình của 1 ô checkerboard theo pixel.
    Đo khoảng cách giữa các góc liền kề theo cả 2 chiều ngang và dọc.

    Returns:
        Trung bình số pixel / cạnh ô
    """
    w, h        = board_size
    pts         = corners.reshape(h, w, 2)
    dists       = []

    # Khoảng cách ngang (liền cột)
    for r in range(h):
        for c in range(w - 1):
            dists.append(np.linalg.norm(pts[r, c+1] - pts[r, c]))

    # Khoảng cách dọc (liền hàng)
    for c in range(w):
        for r in range(h - 1):
            dists.append(np.linalg.norm(pts[r+1, c] - pts[r, c]))

    return float(np.mean(dists)) if dists else 0.0


def ve_so_sanh(frame_goc: np.ndarray,
               camera_matrix: np.ndarray,
               dist_coeffs: np.ndarray,
               corners: np.ndarray,
               board_size: tuple,
               px_mean: float,
               px_std: float,
               rms: float) -> np.ndarray:
    """
    Tạo ảnh so sánh 2 cột: trái = distorted, phải = undistorted.
    Vẽ góc checkerboard lên cả hai phía.
    In thêm thông số calib ở góc dưới.

    Returns:
        Ảnh kết hợp BGR
    """
    h, w = frame_goc.shape[:2]

    # ── Ảnh trái: gốc + vẽ góc ──────────────
    trai = frame_goc.copy()
    cv2.drawChessboardCorners(trai, board_size, corners, True)

    # ── Ảnh phải: undistort + vẽ góc ─────────
    new_K, _ = cv2.getOptimalNewCameraMatrix(
        camera_matrix, dist_coeffs, (w, h), alpha=1, newImgSize=(w, h)
    )
    phai_raw   = cv2.undistort(frame_goc, camera_matrix, dist_coeffs, None, new_K)
    found2, corners2, _ = tim_checkerboard(phai_raw, board_size)
    phai = phai_raw.copy()
    if found2:
        cv2.drawChessboardCorners(phai, board_size, corners2, True)

    # ── Resize về cùng chiều cao 640px ───────
    TH = 640
    sc = TH / h
    TW = int(w * sc)
    trai = cv2.resize(trai, (TW, TH))
    phai = cv2.resize(phai, (TW, TH))

    # ── Nhãn tiêu đề ──────────────────────────
    FONT  = cv2.FONT_HERSHEY_SIMPLEX
    YELLOW = (0, 220, 220)
    GREEN  = (0, 220, 0)
    RED    = (0, 60, 220)
    WHITE  = (240, 240, 240)

    cv2.rectangle(trai, (0, 0), (TW, 44), (30, 30, 30), -1)
    cv2.putText(trai, "TRUOC hieu chinh  (distorted)",
                (10, 30), FONT, 0.72, RED, 2)

    cv2.rectangle(phai, (0, 0), (TW, 44), (30, 30, 30), -1)
    cv2.putText(phai, "SAU hieu chinh  (undistorted)",
                (10, 30), FONT, 0.72, GREEN, 2)

    # ── Thanh thông số ở dưới ─────────────────
    INFO_H = 70
    info   = np.zeros((INFO_H, TW * 2 + 4, 3), dtype=np.uint8)
    info[:] = (25, 25, 25)

    fx = camera_matrix[0, 0]
    fy = camera_matrix[1, 1]
    cx = camera_matrix[0, 2]
    cy = camera_matrix[1, 2]

    line1 = f"fx={fx:.1f}  fy={fy:.1f}  cx={cx:.1f}  cy={cy:.1f}"
    line2 = (f"O trung binh: {px_mean:.1f} px (+/-{px_std:.1f})  |  "
             f"{SQUARE_SIZE_MM:.0f}mm/o  |  RMS: {rms:.4f} px")

    cv2.putText(info, line1, (10, 24), FONT, 0.58, YELLOW, 1)
    cv2.putText(info, line2, (10, 52), FONT, 0.58, WHITE,  1)

    # ── Ghép cuối cùng ───────────────────────
    separator = np.full((TH, 4, 3), 120, dtype=np.uint8)
    top       = np.hstack([trai, separator, phai])
    combined  = np.vstack([top, info])

    return combined


# ══════════════════════════════════════════════
# CHƯƠNG TRÌNH CHÍNH
# ══════════════════════════════════════════════

def main():
    print("=" * 65)
    print("  BƯỚC 2 – CHỤP ẢNH & TÍNH MA TRẬN NỘI CAMERA")
    print("=" * 65)
    print(f"  Waypoints    : {WAYPOINTS_FILE}")
    print(f"  Checkerboard : {CHECKERBOARD[0]} × {CHECKERBOARD[1]} góc trong")
    print(f"  Cạnh ô       : {SQUARE_SIZE_MM} mm")
    print(f"  Camera USB   : index={CAMERA_IDX}")
    print("=" * 65 + "\n")

    # ── Đọc waypoints ──────────────────────────
    if not Path(WAYPOINTS_FILE).exists():
        print(f"[LỖI] Không tìm thấy {WAYPOINTS_FILE}")
        print("      Hãy chạy buoc1_lay_goc.py trước!")
        sys.exit(1)

    with open(WAYPOINTS_FILE, encoding="utf-8") as f:
        waypoints = json.load(f)

    total_wp = len(waypoints)
    print(f"[Waypoints] Đọc được {total_wp} điểm từ {WAYPOINTS_FILE}")

    # ── Kết nối robot ──────────────────────────
    try:
        import rtde_control
        import rtde_receive
    except ImportError:
        print("[LỖI] Chưa cài ur-rtde.  Chạy:  pip install ur-rtde")
        sys.exit(1)

    print(f"[Robot] Đang kết nối {ROBOT_IP} ...")
    try:
        rtde_c = rtde_control.RTDEControlInterface(ROBOT_IP)
        rtde_r = rtde_receive.RTDEReceiveInterface(ROBOT_IP)
    except Exception as e:
        print(f"[LỖI] Không kết nối được robot: {e}")
        sys.exit(1)
    print("[Robot] Kết nối thành công!\n")

    # ── Mở camera ──────────────────────────────
    try:
        cap = mo_camera(CAMERA_IDX)
    except RuntimeError as e:
        print(f"[LỖI] {e}")
        rtde_c.disconnect()
        sys.exit(1)

    # ── Chuẩn bị thư mục debug ─────────────────
    if DEBUG_DIR:
        Path(DEBUG_DIR).mkdir(parents=True, exist_ok=True)

    # ── Chuẩn bị tọa độ 3D bảng cờ ────────────
    board_size = CHECKERBOARD
    W, H       = board_size

    objp = np.zeros((W * H, 3), np.float32)
    objp[:, :2] = np.mgrid[0:W, 0:H].T.reshape(-1, 2)
    objp *= SQUARE_SIZE_MM   # đơn vị mm

    obj_points   = []   # điểm 3D thế giới
    img_points   = []   # điểm 2D ảnh
    px_sizes     = []   # kích thước ô pixel từng ảnh
    last_frame   = None
    last_corners = None
    n_valid      = 0

    # ── Vòng lặp chính ─────────────────────────
    print("[Bắt đầu] Di chuyển qua các waypoints...\n")
    print(f"  {'ID':>4}  {'Hàng':>4}  {'Cột':>4}  {'Trạng thái':<30}  {'Ô (px)':>8}")
    print("  " + "-" * 58)

    for wp in waypoints:
        pid     = wp["id"]
        row     = wp.get("row", "?")
        col     = wp.get("col", "?")
        q_deg   = wp["joint"]
        q_rad   = np.deg2rad(q_deg).tolist()

        # Di chuyển
        try:
            rtde_c.moveJ(q_rad, JOINT_SPEED, JOINT_ACCEL)
        except Exception as e:
            status = f"LỖI moveJ: {e}"
            print(f"  {pid:>4}  {str(row):>4}  {str(col):>4}  {status:<30}")
            continue

        # Chờ robot ổn định
        time.sleep(SETTLE_TIME)

        # Chụp ảnh
        try:
            frame = chup_frame(cap)
        except RuntimeError as e:
            print(f"  {pid:>4}  {str(row):>4}  {str(col):>4}  LỖI camera: {e}")
            continue

        # Tìm checkerboard
        found, corners, _ = tim_checkerboard(frame, board_size)

        if found:
            px_sz = tinh_pixel_moi_o(corners, board_size)
            px_sizes.append(px_sz)
            obj_points.append(objp.copy())
            img_points.append(corners)
            last_frame   = frame.copy()
            last_corners = corners.copy()
            n_valid     += 1
            status = f"✓  ({n_valid} hop le)"

            # Lưu ảnh debug
            if DEBUG_DIR:
                dbg = frame.copy()
                cv2.drawChessboardCorners(dbg, board_size, corners, True)
                cv2.putText(dbg, f"id={pid}  o={px_sz:.1f}px  [{n_valid}]",
                            (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0,220,0), 2)
                cv2.imwrite(f"{DEBUG_DIR}/wp_{pid:04d}.png", dbg)

            print(f"  {pid:>4}  {str(row):>4}  {str(col):>4}  {status:<30}  {px_sz:>7.1f}")
        else:
            status = "— khong thay checkerboard"
            print(f"  {pid:>4}  {str(row):>4}  {str(col):>4}  {status:<30}")

    # ── Dọn dẹp ────────────────────────────────
    cap.release()
    print(f"\n[Robot] Hoàn thành {total_wp} waypoints  |  Ảnh hợp lệ: {n_valid}")

    # Quay về waypoint đầu tiên (pose gốc)
    q0 = np.deg2rad(waypoints[0]["joint"]).tolist()
    rtde_c.moveJ(q0, JOINT_SPEED, JOINT_ACCEL)
    rtde_c.disconnect()
    print("[Robot] Đã ngắt kết nối.")

    # ── Kiểm tra đủ ảnh ────────────────────────
    if n_valid < MIN_VALID:
        print(f"\n[LỖI] Chỉ có {n_valid} ảnh hợp lệ (cần tối thiểu {MIN_VALID}).")
        print("      Hãy kiểm tra ánh sáng, vị trí bảng và CHECKERBOARD config.")
        sys.exit(1)

    # ── Tính calibration ───────────────────────
    print(f"\n[Calib] Đang tính toán từ {n_valid} ảnh hợp lệ ...")
    img_h, img_w = last_frame.shape[:2]

    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        obj_points, img_points,
        (img_w, img_h),
        None, None
    )

    # ── Thống kê pixel / ô ─────────────────────
    px_arr  = np.array(px_sizes)
    px_mean = float(np.mean(px_arr))
    px_std  = float(np.std(px_arr))
    px_min  = float(np.min(px_arr))
    px_max  = float(np.max(px_arr))

    # ── In kết quả ─────────────────────────────
    print(f"\n{'='*65}")
    print("  KẾT QUẢ HIỆU CHỈNH MA TRẬN NỘI")
    print(f"{'='*65}")
    print(f"  Số ảnh hợp lệ   : {n_valid}")
    print(f"  Độ phân giải    : {img_w} × {img_h} px")
    print(f"  RMS error       : {rms:.4f} px  {'(tốt)' if rms < 1.0 else '(hơi cao, thêm ảnh nếu được)'}")
    print()
    print(f"  Camera Matrix K :")
    print(f"    fx = {K[0,0]:>10.3f} px")
    print(f"    fy = {K[1,1]:>10.3f} px")
    print(f"    cx = {K[0,2]:>10.3f} px")
    print(f"    cy = {K[1,2]:>10.3f} px")
    print()
    print(f"  Hệ số méo (Distortion) :")
    print(f"    k1 = {dist[0,0]:>10.6f}")
    print(f"    k2 = {dist[0,1]:>10.6f}")
    print(f"    p1 = {dist[0,2]:>10.6f}")
    print(f"    p2 = {dist[0,3]:>10.6f}")
    if dist.shape[1] > 4:
        print(f"    k3 = {dist[0,4]:>10.6f}")
    print()
    print(f"  Kích thước ô checkerboard (pixel) :")
    print(f"    Trung bình : {px_mean:>7.2f} px/ô")
    print(f"    Std dev    : {px_std:>7.2f} px")
    print(f"    Min / Max  : {px_min:>7.2f} / {px_max:>7.2f} px")
    print(f"    (Thực tế   :  {SQUARE_SIZE_MM:.0f} mm/ô  →  {px_mean:.2f} px/ô)")
    print(f"    Scale      : {px_mean/SQUARE_SIZE_MM:.4f} px/mm")
    print(f"{'='*65}")

    # ── Lưu kết quả ────────────────────────────
    np.savez(
        OUTPUT_NPZ,
        camera_matrix  = K,
        dist_coeffs    = dist,
        rms            = rms,
        image_size     = np.array([img_w, img_h]),
        square_size_mm = SQUARE_SIZE_MM,
        px_per_square_mean = px_mean,
        px_per_square_std  = px_std,
    )
    print(f"\n[Lưu] Đã lưu tham số → {OUTPUT_NPZ}")

    # ── Hiển thị ảnh so sánh ───────────────────
    if last_frame is not None:
        combined = ve_so_sanh(
            last_frame, K, dist,
            last_corners, board_size,
            px_mean, px_std, rms
        )

        # Lưu ảnh so sánh
        cv2.imwrite("so_sanh_calib.png", combined)
        print("[Lưu] Đã lưu ảnh so sánh → so_sanh_calib.png")

        print("\n[Hiển thị] Nhấn phím bất kỳ để đóng cửa sổ so sánh.")
        cv2.imshow("Ket qua Calib – TRUOC (trai) vs SAU (phai) – Nhan phim de dong", combined)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    print("\n✅ Hoàn thành! Bước tiếp theo: dùng camera_params.npz cho calib hand-eye.")


if __name__ == "__main__":
    main()