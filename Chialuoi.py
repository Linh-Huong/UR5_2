"""
BƯỚC 1 – LẤY 4 GÓC VÀ NỘI SUY LƯỚI ZICZAC
============================================
Kéo tay robot (free-drive) đặt camera ở 4 góc của vùng bảng checkerboard.
Tại mỗi góc nhấn Enter khi thấy checkerboard được nhận dạng (khung xanh).
Chương trình nội suy song tuyến tạo ra lưới điểm ziczac và lưu vào JSON.

Chạy trước:  python buoc1_lay_goc.py
Chạy sau:    python buoc2_chup_calib.py
"""

import cv2
import os
import json
import numpy as np
import rtde_receive

# ──────────────────────────────────────────────
# CẤU HÌNH – chỉnh các thông số này
# ──────────────────────────────────────────────
ROBOT_IP    = "192.168.125.11"
CAMERA_IDX  = 2              # index camera USB (0 hoặc 1)
CHECKERBOARD = (9, 6)          # số góc trong (cột, hàng)

# Số khoảng chia lưới  (số điểm = số khoảng + 1)
STEPS_AB = 9   # ngang A→B  →  10 cột
STEPS_AD = 6   # dọc  A→D  →  10 hàng  (tổng 100 điểm)

OUTPUT_DIR  = "Goc_dep"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "robot_waypoints.json")
# ──────────────────────────────────────────────

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Kết nối robot ────────────────────────────
print(f"Đang kết nối robot tại {ROBOT_IP} ...")
try:
    rtde_r = rtde_receive.RTDEReceiveInterface(ROBOT_IP)
    print("→ Kết nối thành công!\n")
except Exception as e:
    print(f"→ Lỗi kết nối: {e}")
    exit(1)

# ── Mở camera ────────────────────────────────
cap = cv2.VideoCapture(CAMERA_IDX, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
# Thêm 2 dòng này để ép độ phân giải tối đa
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
if not cap.isOpened():
    print(f"Không mở được camera index={CAMERA_IDX}")
    exit(1)

# ── Hướng dẫn ────────────────────────────────
POINT_NAMES = [
    "A Goc Tren-Trai",
    "B Goc Tren-Phai",
    "C Goc Duoi-Phai",
    "D Goc Duoi-Trai",
]
total_pts = (STEPS_AB + 1) * (STEPS_AD + 1)

print("=" * 65)
print(f"  TEACH MODE  –  Lưới Ziczac {STEPS_AB+1} × {STEPS_AD+1} = {total_pts} điểm")
print("=" * 65)
print("Kéo tay robot (free-drive) đến 4 góc của vùng checkerboard:")
for i, name in enumerate(POINT_NAMES):
    print(f"  {i+1}. {name}  → Nhấn Enter")
print(f"\n[Q] Thoát   [Enter] Chốt điểm (chỉ khi thấy khung XANH)")
print("=" * 65 + "\n")

# ── Vòng lặp lấy 4 góc ───────────────────────
raw_poses = []
# THÊM 2 DÒNG NÀY VÀO ĐÂY ĐỂ CHỈNH KÍCH THƯỚC CỬA SỔ
cv2.namedWindow("Buoc 1 – Lay 4 Goc", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Buoc 1 – Lay 4 Goc", 1820, 720) # Bạn có thể đổi số này (Rộng, Cao) tùy ý

while len(raw_poses) < 4:
    # Lấy frame mới nhất (bỏ buffer cũ)
    cap.grab()
    ret, frame = cap.read()
    if not ret:
        continue

    display = frame.copy()
    gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray    = cv2.GaussianBlur(gray, (5, 5), 0)

    cb_flags = (
        cv2.CALIB_CB_ADAPTIVE_THRESH
        | cv2.CALIB_CB_FAST_CHECK
        | cv2.CALIB_CB_NORMALIZE_IMAGE
    )
    found, corners = cv2.findChessboardCorners(gray, CHECKERBOARD, cb_flags)

    idx      = len(raw_poses)
    ten_diem = POINT_NAMES[idx]

    if found:
        # Tinh chỉnh sub-pixel
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners  = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        cv2.drawChessboardCorners(display, CHECKERBOARD, corners, found)
        cv2.putText(display,
                    f"[GOC DEP] {ten_diem}  ->  Nhan Enter de chot",
                    (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 0), 2)
    else:
        cv2.putText(display,
                    f"[Tim bang co...] {ten_diem}",
                    (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 220), 2)

    # Hiển thị tiến trình góc đã lấy
    progress = f"Da chot: {idx}/4 goc"
    cv2.putText(display, progress, (15, display.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 0), 1)

    cv2.imshow("Buoc 1 – Lay 4 Goc", display)
    key = cv2.waitKey(1) & 0xFF

    if key == 13:  # Enter
        if found:
            q_deg = np.rad2deg(rtde_r.getActualQ())
            raw_poses.append({"label": ten_diem, "joint": q_deg.tolist()})
            print(f"  ✅ Đã chốt {ten_diem} | Q = {[f'{v:.2f}' for v in q_deg]}")
        else:
            print(f"  ⚠️  Chưa thấy checkerboard rõ ràng tại {ten_diem}, hãy chỉnh lại!")

    elif key == ord('q'):
        print("Thoát theo yêu cầu.")
        cap.release()
        cv2.destroyAllWindows()
        rtde_r.disconnect()
        exit(0)

cap.release()
cv2.destroyAllWindows()
rtde_r.disconnect()

# ── Nội suy song tuyến + ziczac ──────────────
print(f"\n{'='*65}")
print("  NỘI SUY LƯỚI SONG TUYẾN – ZICZAC")
print(f"{'='*65}")

jA = np.array(raw_poses[0]["joint"])
jB = np.array(raw_poses[1]["joint"])
jC = np.array(raw_poses[2]["joint"])
jD = np.array(raw_poses[3]["joint"])

ROWS = STEPS_AD + 1
COLS = STEPS_AB + 1
saved = []
pid   = 0

for row in range(ROWS):
    v          = row / STEPS_AD if STEPS_AD > 0 else 0.0
    col_range  = range(COLS) if row % 2 == 0 else reversed(range(COLS))
    direction  = "→" if row % 2 == 0 else "←"

    for col in col_range:
        u = col / STEPS_AB if STEPS_AB > 0 else 0.0
        # Nội suy song tuyến: Q(u,v) = (1-u)(1-v)A + u(1-v)B + uv·C + (1-u)v·D
        q_interp = (
            (1 - u) * (1 - v) * jA +
            u       * (1 - v) * jB +
            u       * v       * jC +
            (1 - u) * v       * jD
        )
        saved.append({"id": pid, "row": row, "col": col, "joint": q_interp.tolist()})
        pid += 1

    print(f"  Hàng {row+1:2d}/{ROWS}  {direction}  ({COLS} điểm)")

# Lưu JSON
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(saved, f, indent=2, ensure_ascii=False)

print(f"\n🎉 Đã lưu {len(saved)} điểm ziczac → {OUTPUT_FILE}")
print("👉 Chạy tiếp:  python buoc2_chup_calib.py")