import rtde_receive
import rtde_control
import math
import time
import numpy as np
import cv2
import threading

from pipeline_vision import VisionConfig, VisionPipeline, RealSenseReader

class VisionPipelineAdapter:
    """
    Lớp Wrapper (Adapter) để chuyển đổi đầu ra của pipeline_vision 
    sao cho khớp 100% với định dạng mà UR5_control.py đang dùng.
    """
    def __init__(self, model_path="best.pt", show_cv_window: bool = True):
        self.cfg = VisionConfig()
        self.cfg.segmentation.model_path = model_path
        
        # Khởi tạo Camera và Pipeline
        self.camera = RealSenseReader(self.cfg.camera)
        self.pipeline = VisionPipeline(self.cfg)
        self.camera.start()

        self.window_name = "Camera Realtime (Pipeline 3D)"
        self.last_click = None
        self.show_cv_window = show_cv_window

        # Thiết lập bắt sự kiện click chuột cho MODE 2.
        # show_cv_window=False khi nhúng video vào GUI khác (Tkinter...):
        # trong trường hợp đó, nơi gọi tự set vision.last_click = (x, y)
        # từ sự kiện click của chính GUI đó, không cần cửa sổ OpenCV riêng.
        if self.show_cv_window:
            cv2.namedWindow(self.window_name)
            cv2.setMouseCallback(self.window_name, self._on_mouse_click)

    def _on_mouse_click(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.last_click = (x, y)

    def pop_last_click(self):
        click = self.last_click
        self.last_click = None
        return click

    def get_data(self):
        try:
            frame = self.camera.read()
        except RuntimeError:
            return None, []

        # 1. Chạy pipeline để lấy mask và ảnh overlay (ảnh đã crop 720x720)
        seg, skeletons, overlay = self.pipeline.run_segmentation(frame.color_bgr_crop)
        objects = []

        try:
            # 2. Tính toán 3D Pointcloud & PCA Pose
            pose_results = self.pipeline.estimate_pose_from_segmentation(frame, seg)

            for inst in pose_results["instances"]:
                if inst["pose"] is None: 
                    continue

                cx, cy = inst["centroid_xy"]
                pos_cam = inst["pose"]["position_camera_m"]
                euler = inst["pose"]["euler_zyx_deg"]

                # QUAN TRỌNG: Đảo ngược trục Y và Z.
                # PointCloudBuilder trong pipeline_vision đã nhân -1 cho Y và Z để hiển thị 
                # chuẩn trên Open3D, ta cần nhân -1 lại để trả về hệ tọa độ RealSense gốc cho Robot.
                real_x = pos_cam[0]
                real_y = pos_cam[1]
                real_z = pos_cam[2]

                objects.append({
                    "class_id": inst["class_id"],
                    "u": cx,
                    "v": cy,
                    "angle_deg": euler["yaw"], # Góc Yaw từ PCA
                    "depth_m": real_z,         # Độ sâu Z đã sửa trục
                    "point_cam": (real_x, real_y, real_z),
                    "low_confidence_edge": False # Bỏ qua logic viền cũ
                })
                
        except Exception as e:
            # Bỏ qua nếu lỗi tính toán pointcloud do không có độ sâu tại vùng đó
            pass

        return overlay, objects

    def close(self):
        self.camera.stop()

# ================= CẤU HÌNH ROBOT =================
ROBOT_IP = "192.168.125.11"
speed_L = 0.5
acceleration_L = 0.25
speed_J = 0.5
acceleration_J = 0.25

Home        = [-0.250, 0.500, 0.200, math.radians(180), 0.0, 0.0]

dat_relay   = [-0.420, -0.020]
dat_battery = [-0.420, 0.060]
dat_button  = [-0.500, 0.060]
dat_switch  = [-0.500, -0.020]

Z_PICK_OFFSET = -0.0  # Bù thêm theo Z nếu cần "ăn sâu" hơn/hụt hơn so với mặt vật đo được (mét)
Z_PICK_HOVER_OFFSET = 0.050  # Khoảng cách lùi lên trên trước khi hạ xuống gắp (mét)
Z_DROP = 0.00
Z_DROP_HOVER = Z_DROP + 0.150

# Tên class để hiển thị + cho phép gõ tên khi chọn chế độ gắp theo class
CLASS_NAMES = {
    0: "relay",
    1: "battery",
    2: "button",
    3: "switch",
}

# ================= CẤU HÌNH HAND-EYE (CAMERA COLOR -> TCP) =================
# File này được tạo ra bởi buoc_2.py (quy trình calib mới: chụp bàn cờ,
# cv2.calibrateHandEye với 5 thuật toán, tự chọn thuật toán có residual
# thấp nhất). Các key bên trong file .npz:
#   R_cam2gripper, t_cam2gripper : ma trận xoay / vector tịnh tiến
#                                  Camera Color -> TCP (gripper)
#   method_used                  : tên thuật toán đã chọn (Tsai/Park/...)
#   std_residual_m                : độ lệch chuẩn residual (mét), để tham khảo
#
# QUAN TRỌNG: ma trận hand-eye này phải đại diện cho camera COLOR -> TCP,
# vì vision_yolo.py giờ deproject điểm 3D bằng intrinsics của stream Color
# (YOLO chạy trên ảnh color). Khi chụp bàn cờ ở buoc_2.py / bước thu thập
# dữ liệu, ảnh dùng để detect bàn cờ (solvePnP) PHẢI LÀ ảnh color, không
# phải ảnh IR hay depth, nếu không ma trận này sẽ sai hệ quy chiếu.
HANDEYE_RESULT_PATH = "handeye_result.npz"

try:
    handeye_data = np.load(HANDEYE_RESULT_PATH, allow_pickle=True)
    R_cam2tcp = handeye_data['R_cam2gripper']
    t_cam2tcp = handeye_data['t_cam2gripper'].reshape(3, 1)  # đảm bảo vector tịnh tiến dạng cột

    # Ma trận đồng nhất 4x4 biểu diễn camera trong hệ TCP
    E_T_C = np.eye(4)
    E_T_C[0:3, 0:3] = R_cam2tcp
    E_T_C[0:3, 3:] = t_cam2tcp

    method_used = str(handeye_data['method_used']) if 'method_used' in handeye_data else "?"
    std_residual_mm = float(handeye_data['std_residual_m']) * 1000.0 if 'std_residual_m' in handeye_data else None

    print(f"[THÀNH CÔNG] Đã nạp Hand-eye từ '{HANDEYE_RESULT_PATH}' "
          f"(thuật toán: {method_used}"
          + (f", std_residual = {std_residual_mm:.3f} mm" if std_residual_mm is not None else "")
          + ").")
except Exception as e:
    print(f"[CẢNH BÁO NGHIÊM TRỌNG] Không nạp được '{HANDEYE_RESULT_PATH}': {e}")
    print("[CẢNH BÁO NGHIÊM TRỌNG] Đang dùng E_T_C = identity (coi camera trùng TCP). "
          "TUYỆT ĐỐI KHÔNG chạy robot thật với cấu hình này - tọa độ gắp sẽ sai hoàn toàn!")
    E_T_C = np.eye(4)

# Cờ (Flag) khóa luồng để ngăn người dùng bấm phím liên tục khi Robot đang chạy
robot_is_running = False

# Chế độ gắp hiện tại: 1 = tự động hết, 2 = chọn vật bằng click, 3 = chọn theo class
PICK_MODE = 1
# Class đang được chọn để gắp khi PICK_MODE == 3
SELECTED_CLASS_ID = None


# ================= HÀM HỖ TRỢ TỌA ĐỘ =================
def pose_to_matrix(pose: list[float]) -> np.ndarray:
    T = np.eye(4)
    T[0:3, 3] = pose[0:3]
    Rmat, _ = cv2.Rodrigues(np.array(pose[3:6]))
    T[0:3, 0:3] = Rmat
    return T


def cam_point_to_base(point_cam: tuple[float, float, float], observation_pose: list[float]) -> tuple[float, float, float]:
    """
    Chuyển điểm 3D đo được trong hệ tọa độ CAMERA (mét, từ deprojection
    bằng depth thực tế của RealSense) sang hệ tọa độ BASE của robot.

    point_base = T_base_tcp(observation_pose) @ E_T_C @ point_cam
    """
    X_c, Y_c, Z_c = point_cam
    P_cam = np.array([[X_c], [Y_c], [Z_c], [1.0]])

    P_base = pose_to_matrix(observation_pose) @ E_T_C @ P_cam
    return float(P_base[0, 0]), float(P_base[1, 0]), float(P_base[2, 0])


def find_nearest_object(danh_sach_vat, click_uv, max_pixel_dist=40):
    """Tìm vật có tâm (u, v) gần nhất với điểm click chuột, trong bán kính cho phép."""
    if not danh_sach_vat:
        return None

    cu, cv_ = click_uv
    best_item = None
    best_dist = float("inf")

    for item in danh_sach_vat:
        dist = math.hypot(item["u"] - cu, item["v"] - cv_)
        if dist < best_dist:
            best_dist = dist
            best_item = item

    if best_dist <= max_pixel_dist:
        return best_item
    return None


# ================= CHU TRÌNH GẮP 1 VẬT =================
def pick_one_object(nhan, truyen, obs_pose, item):
    """Thực hiện chu trình gắp + thả cho 1 vật, dùng tọa độ Base tính từ depth thực tế."""
    c_id, u, v, angle_deg = item["class_id"], item["u"], item["v"], item["angle_deg"]
    point_cam = item["point_cam"]

    print(f"\n-> Đang gắp: ID {c_id} ({CLASS_NAMES.get(c_id, '?')}) | Góc PCA: {angle_deg:.2f}° "
          f"| Độ sâu đo được: {item['depth_m']*100:.1f} cm")

    target_X, target_Y, target_Z = cam_point_to_base(point_cam, obs_pose)
    Rx, Ry, Rz = Home[3], Home[4], Home[5]

    # Z thực tế của vật (đáy/đỉnh vật theo bề mặt camera nhìn thấy) + offset hiệu chỉnh
    z_pick = target_Z + Z_PICK_OFFSET
    z_pick_hover = z_pick + Z_PICK_HOVER_OFFSET

    angle_rad = math.radians(angle_deg)

    # --- CHU TRÌNH ĐIỀU KHIỂN CHÍNH ---
    diem_hover_gap = [target_X, target_Y, z_pick_hover, Rx, Ry, Rz]
    truyen.moveL(diem_hover_gap, speed_L, acceleration_L)
    time.sleep(0.5)  # Pause nhẹ để robot ổn định trước khi xoay

    q_current = nhan.getActualQ()
    q_current[5] -= angle_rad + math.radians(0)
    truyen.moveJ(q_current, speed_J, acceleration_J)
    time.sleep(0.5)  # Pause nhẹ để robot ổn định sau khi xoay

    pose_sau_xoay = nhan.getActualTCPPose()

    diem_gap = pose_sau_xoay.copy()
    diem_gap[2] = z_pick
    truyen.moveL(diem_gap, speed_L, acceleration_L)
    time.sleep(0.5)  # Pause nhẹ để robot ổn định sau khi gắp
    # truyen.sendCustomScript("rq_close_and_wait()")
    time.sleep(1)

    diem_len_gap = pose_sau_xoay.copy()
    diem_len_gap[2] = z_pick_hover
    truyen.moveL(diem_len_gap, speed_L, acceleration_L)
    time.sleep(0.5)  # Pause nhẹ để robot ổn định trước khi di chuyển đến vị trí thả

    match c_id:
        case 0: drop_X, drop_Y = dat_relay
        case 1: drop_X, drop_Y = dat_battery
        case 2: drop_X, drop_Y = dat_button
        case 3: drop_X, drop_Y = dat_switch
        case _: drop_X, drop_Y = dat_relay

    diem_hover_tha = pose_sau_xoay.copy()
    diem_hover_tha[0] = drop_X
    diem_hover_tha[1] = drop_Y
    diem_hover_tha[2] = Z_DROP_HOVER
    # Gán cố định hướng đặt vật theo yêu cầu của bạn (đơn vị: radian)
    diem_hover_tha[3] = 2.22  # Rx
    diem_hover_tha[4] = 2.22  # Ry
    diem_hover_tha[5] = 0.0   # Rz
    truyen.moveL(diem_hover_tha, speed_L, acceleration_L)
    time.sleep(0.5)  # Pause nhẹ để robot ổn định trước khi thả

    diem_tha = diem_hover_tha.copy()
    diem_tha[2] = Z_DROP
    truyen.moveL(diem_tha, speed_L, acceleration_L)
    time.sleep(0.5)  # Pause nhẹ để robot ổn định sau khi thả

    # truyen.sendCustomScript("rq_open_and_wait()")
    time.sleep(1)

    truyen.moveL(diem_hover_tha, speed_L, acceleration_L)
    time.sleep(0.5)  # Pause nhẹ để robot ổn định sau khi nâng lên sau thả

    # Trở về Home để gỡ xoắn cổ tay và tránh va chạm cho vật tiếp theo
    truyen.moveL(Home, speed_L, acceleration_L)
    time.sleep(0.5)  # Pause nhẹ để robot ổn định sau khi về Home


# ================= CHU TRÌNH ROBOT (BACKGROUND THREAD) =================
def robot_task(nhan, truyen, obs_pose, danh_sach_vat):
    """
    MODE 1: Gắp tự động toàn bộ danh_sach_vat đã được vision phát hiện
    (đã lọc sẵn từ main loop theo chế độ hiện tại - xem run_pick_cycle).
    """
    global robot_is_running
    try:
        for item in danh_sach_vat:
            try:
                pick_one_object(nhan, truyen, obs_pose, item)
            except Exception as e:
                # Không để 1 vật lỗi (vd. moveL bị protective stop, tọa độ
                # ngoài tầm với) làm hỏng cả mẻ gắp và bỏ robot lửng lơ giữa
                # chừng. Ghi log lỗi, cố quay về Home, rồi mới thử vật tiếp theo.
                print(f"[LỖI] Bỏ qua vật ID {item.get('class_id')}: {e}")
                try:
                    truyen.moveL(Home, speed_L, acceleration_L)
                except Exception as e2:
                    print(f"[LỖI NGHIÊM TRỌNG] Không thể về Home sau lỗi: {e2}")
                    raise

        truyen.moveL(Home, speed_L, acceleration_L)
        print("\n[HỆ THỐNG] Đã gắp xong! Bạn có thể xếp đồ mới và ấn SPACE để tiếp tục.")

    except Exception as e:
        print(f"Lỗi Runtime Robot: {e}")
    finally:
        robot_is_running = False


def robot_task_single(nhan, truyen, obs_pose, item):
    """MODE 2 / MODE 3 dùng chung: chỉ gắp đúng 1 vật được chọn."""
    global robot_is_running
    try:
        pick_one_object(nhan, truyen, obs_pose, item)
        truyen.moveL(Home, speed_L, acceleration_L)
        print("\n[HỆ THỐNG] Đã gắp xong vật được chọn!")
    except Exception as e:
        print(f"Lỗi Runtime Robot: {e}")
    finally:
        robot_is_running = False


# ================= LOGIC CHỌN VẬT THEO CHẾ ĐỘ =================
def start_pick_cycle(nhan, truyen, vision, danh_sach_vat):
    """
    Quyết định danh sách vật cần gắp dựa theo PICK_MODE hiện tại, rồi khởi
    chạy background thread tương ứng. Trả về True nếu đã khởi chạy robot,
    False nếu không có gì để gắp (in cảnh báo tương ứng).
    """
    global robot_is_running, PICK_MODE, SELECTED_CLASS_ID

    if len(danh_sach_vat) == 0:
        print("[CẢNH BÁO] Không có vật thể nào (có độ sâu hợp lệ) trên bàn!")
        return False

    obs_pose = nhan.getActualTCPPose()

    if PICK_MODE == 1:
        # ---- Chế độ 1: gắp tự động đến hết ----
        print(f"\n[HỆ THỐNG] (MODE 1 - Tự động) Khởi động luồng Robot gắp {len(danh_sach_vat)} vật thể...")
        robot_is_running = True
        t = threading.Thread(target=robot_task, args=(nhan, truyen, obs_pose, danh_sach_vat), daemon=True)
        t.start()
        return True

    elif PICK_MODE == 2:
        # ---- Chế độ 2: chọn vật bằng click chuột ----
        click = vision.pop_last_click()
        if click is None:
            print("[CẢNH BÁO] (MODE 2) Hãy click chuột vào vật muốn gắp trên cửa sổ camera trước, rồi ấn SPACE.")
            return False

        item = find_nearest_object(danh_sach_vat, click)
        if item is None:
            print("[CẢNH BÁO] (MODE 2) Không tìm thấy vật nào đủ gần điểm bạn click. Hãy click lại chính xác hơn.")
            return False

        print(f"\n[HỆ THỐNG] (MODE 2 - Click chọn) Gắp vật ID {item['class_id']} tại pixel ({item['u']}, {item['v']})...")
        robot_is_running = True
        t = threading.Thread(target=robot_task_single, args=(nhan, truyen, obs_pose, item), daemon=True)
        t.start()
        return True

    elif PICK_MODE == 3:
        # ---- Chế độ 3: chọn theo class_id ----
        if SELECTED_CLASS_ID is None:
            print("[CẢNH BÁO] (MODE 3) Chưa chọn class nào. Bấm phím số 0-3 để chọn class cần gắp.")
            return False

        candidates = [it for it in danh_sach_vat if it["class_id"] == SELECTED_CLASS_ID]
        if not candidates:
            print(f"[CẢNH BÁO] (MODE 3) Không thấy vật nào thuộc class "
                  f"{SELECTED_CLASS_ID} ({CLASS_NAMES.get(SELECTED_CLASS_ID, '?')}) trên bàn.")
            return False

        print(f"\n[HỆ THỐNG] (MODE 3 - Theo class) Gắp {len(candidates)} vật thuộc class "
              f"{SELECTED_CLASS_ID} ({CLASS_NAMES.get(SELECTED_CLASS_ID, '?')})...")
        robot_is_running = True
        t = threading.Thread(target=robot_task, args=(nhan, truyen, obs_pose, candidates), daemon=True)
        t.start()
        return True

    return False


# ================= CHƯƠNG TRÌNH CHÍNH (MAIN THREAD) =================
def main():
    global robot_is_running, PICK_MODE, SELECTED_CLASS_ID

    try:
        nhan = rtde_receive.RTDEReceiveInterface(ROBOT_IP)
        truyen = rtde_control.RTDEControlInterface(ROBOT_IP)
        vision = VisionPipelineAdapter(model_path="best.pt")
    except Exception as e:
        print(f"Lỗi khởi tạo hệ thống: {e}")
        return

    print("\n[HỆ THỐNG] Khởi động... Đang đưa Robot về Home...")
    truyen.moveL(Home, speed_L, acceleration_L)

    print("\n" + "=" * 50)
    print(" HƯỚNG DẪN ĐIỀU KHIỂN (TRÊN CỬA SỔ CAMERA)")
    print(" Phím m           : Đổi chế độ gắp, xoay vòng 1 -> 2 -> 3 -> 1 ...")
    print("                    (1=Tự động, 2=Click chọn, 3=Theo class)")
    print(" Phím [ và ]      : (khi ở MODE 3) lùi / tới để chọn class cần gắp")
    print(" Click chuột      : (khi ở MODE 2) chọn vật cần gắp")
    print(" Phím SPACE       : Bắt đầu gắp theo chế độ đang chọn")
    print(" Phím 'q'         : Thoát chương trình")
    print("=" * 50 + "\n")

    try:
        while True:
            # 1. Đọc luồng hình ảnh + AI + độ sâu thực tế
            frame, danh_sach_vat = vision.get_data()
            if frame is None:
                continue

            # 2. Vẽ HUD hướng dẫn (Heads-up Display) lên Camera
            mode_text = {1: "TU DONG", 2: "CLICK CHON", 3: "THEO CLASS"}[PICK_MODE]
            if robot_is_running:
                cv2.putText(frame, "ROBOT DANG GAP...", (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
            else:
                cv2.putText(frame, f"MODE: {mode_text} - [SPACE] DE GAP", (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                cv2.putText(frame, f"Phat hien: {len(danh_sach_vat)} vat the (co depth hop le)", (10, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                if PICK_MODE == 3:
                    sel_text = CLASS_NAMES.get(SELECTED_CLASS_ID, "CHUA CHON")
                    cv2.putText(frame, f"Class dang chon: {sel_text}", (10, 115),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)

            cv2.imshow(vision.window_name, frame)

            # 3. Lắng nghe phím bấm
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                print("\nĐang thoát chương trình...")
                break

            elif key == ord('m'):
                PICK_MODE = PICK_MODE + 1 if PICK_MODE < 3 else 1
                mode_name = {1: "Tự động", 2: "Click chọn", 3: "Theo class"}[PICK_MODE]
                print(f"[HỆ THỐNG] Chuyển sang MODE {PICK_MODE} - {mode_name}.")

            elif key == ord('[') and PICK_MODE == 3:
                ids = sorted(CLASS_NAMES.keys())
                if SELECTED_CLASS_ID is None:
                    SELECTED_CLASS_ID = ids[-1]
                else:
                    idx = ids.index(SELECTED_CLASS_ID)
                    SELECTED_CLASS_ID = ids[idx - 1] if idx > 0 else ids[-1]
                print(f"[HỆ THỐNG] Đã chọn class: {SELECTED_CLASS_ID} ({CLASS_NAMES[SELECTED_CLASS_ID]})")

            elif key == ord(']') and PICK_MODE == 3:
                ids = sorted(CLASS_NAMES.keys())
                if SELECTED_CLASS_ID is None:
                    SELECTED_CLASS_ID = ids[0]
                else:
                    idx = ids.index(SELECTED_CLASS_ID)
                    SELECTED_CLASS_ID = ids[idx + 1] if idx < len(ids) - 1 else ids[0]
                print(f"[HỆ THỐNG] Đã chọn class: {SELECTED_CLASS_ID} ({CLASS_NAMES[SELECTED_CLASS_ID]})")

            elif key == ord(' '):  # Phím Dấu Cách
                if not robot_is_running:
                    start_pick_cycle(nhan, truyen, vision, danh_sach_vat)
                else:
                    print("[CẢNH BÁO] Robot đang bận đi gắp, xin đừng hối!")

    except KeyboardInterrupt:
        print("\nĐã dừng khẩn cấp từ bàn phím!")
    finally:
        vision.close()
        cv2.destroyAllWindows()
        if 'truyen' in locals(): truyen.disconnect()
        if 'nhan' in locals(): nhan.disconnect()
        print("Hoàn tất ngắt kết nối.")


if __name__ == '__main__':
    main()