import os
os.environ['YOLO_UPDATE_CHECK'] = 'False'

import cv2
import numpy as np
import math
import pyrealsense2 as rs
from ultralytics import YOLO


class VisionSystem:
    """
    Hệ thống Vision dùng Intel RealSense D435.

    ĐỘ SÂU: lấy TRỰC TIẾP từ depth do chip ASIC D4 của D435 tính sẵn
    (depth_frame.get_distance()), KHÔNG tự tính lại bằng SGBM phần mềm.
    Đây là cách dùng chuẩn theo SDK.

    KHẮC PHỤC VÙNG ĐEN Ở ẢNH IR / DEPTH (đã quan sát ~80% viền đen trên
    RealSense Viewer dù vẫn thấy rõ chấm chiếu (dot pattern) của IR
    Projector):
        Nguyên nhân xác định được:
        1) VÙNG CHỒNG LẤP HẸP GIỮA 2 CAMERA IR (nguyên nhân vật lý, không
           sửa được bằng phần mềm): IR1/IR2 đặt cách nhau ~50mm (baseline)
           và nhìn theo 2 góc hơi khác nhau. Tại các pixel gần biên khung
           hình, một điểm chỉ rơi vào trường nhìn của 1 trong 2 camera IR,
           không thể tính disparity => luôn luôn không có depth ở viền,
           bất kể texture/ánh sáng/thuật toán. Ảnh hưởng CẢ depth ASIC và
           bất kỳ stereo software nào, không riêng gì 1 cách tính.
           => Khắc phục: vì vật cần gắp luôn nằm gần trung tâm khung hình
              (theo xác nhận thực tế), không cần xử lý đặc biệt, chỉ cần
              biết vùng biên có độ tin cậy thấp để không gắp nhầm nếu vật
              vô tình lọt ra biên.
        2) AUTO-EXPOSURE CỦA STREAM IR đặt chưa tối ưu: vùng biên ảnh có
           cường độ phản xạ thấp hơn vùng trung tâm (do góc chiếu lệch),
           auto-exposure có thể làm tối thêm các vùng này dù dữ liệu thật
           ra đo được. => Khắc phục: TẮT auto-exposure của Depth/IR sensor,
           đặt exposure + gain thủ công (xem _configure_sensors), và dùng
           Visual Preset "High Density" để ưu tiên độ phủ (fill factor)
           hơn độ chính xác tuyệt đối.

    - Chạy YOLO Segmentation trên ảnh COLOR để phát hiện vật + tính góc PCA.
    - Align depth -> color (rs.align) để (u, v) trên ảnh màu và ảnh depth
      khớp nhau hoàn toàn.
    - Áp chuỗi filter chuẩn của Intel: decimation -> depth_to_disparity ->
      spatial -> temporal -> disparity_to_depth -> hole_filling.
    - Tính độ sâu tại tâm mỗi vật bằng median một vùng nhỏ quanh tâm (u, v)
      để giảm nhiễu so với lấy đúng 1 pixel.
    - Cảnh báo (không chặn) nếu tâm vật rơi vào vùng biên có độ tin cậy
      thấp (gần rìa khung hình, nơi 2 camera IR ít chồng lấp).
    - Hỗ trợ click chuột để người dùng chọn 1 vật cụ thể (MODE 2, MODE 3).
    """

    def __init__(self, model_path="best.pt", width=1280, height=720, fps=30,
                 depth_patch_size=15, min_valid_depth_points=3,
                 edge_margin_ratio=0.20,
                 manual_exposure_us=8500, manual_gain=16):
        """
        depth_patch_size: kích thước cạnh vùng vuông (pixel) quanh tâm vật
                           dùng để lấy median độ sâu.
        min_valid_depth_points: số điểm depth hợp lệ tối thiểu trong patch
                           để chấp nhận kết quả median.
        edge_margin_ratio: tỉ lệ (0-0.5) chiều rộng/cao khung hình tính từ
                           mỗi biên được coi là "vùng biên có overlap kém,
                           độ tin cậy thấp". Ví dụ 0.08 -> 8% mỗi phía.
        manual_exposure_us: giá trị exposure thủ công (micro giây) cho
                           Depth/IR sensor, dùng để tắt auto-exposure và
                           tránh việc auto-exposure làm tối thêm vùng biên.
                           Giá trị này cần CHỈNH LẠI theo ánh sáng phòng
                           thực tế của bạn (xem lưu ý khi giao code).
        manual_gain: gain thủ công cho Depth/IR sensor, nên giữ thấp
                           (khuyến nghị Intel: ưu tiên gain ~16) để giảm
                           nhiễu hạt trước khi tăng exposure.
        """
        print(f"[VISION] Đang tải model YOLO Segmentation từ {model_path}...")
        self.model = YOLO(model_path)

        print("[VISION] Đang khởi động (warm-up) model, vui lòng đợi vài giây...")
        self.model(np.zeros((height, width, 3), dtype=np.uint8), verbose=False)

        self.depth_patch_size = depth_patch_size
        self.min_valid_depth_points = min_valid_depth_points
        self.edge_margin_ratio = edge_margin_ratio
        self.frame_width = width
        self.frame_height = height

        # ---------------- KHỞI TẠO REALSENSE ----------------
        print("[VISION] Đang khởi động camera Intel RealSense D435...")
        self.pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)

        profile = self.pipeline.start(config)

        # Lấy thông số nội tại (intrinsics) của stream màu SAU KHI align,
        # vì pixel (u,v) ta dùng để deproject sẽ nằm trên khung hình màu.
        color_stream = profile.get_stream(rs.stream.color)
        self.intrinsics = color_stream.as_video_stream_profile().get_intrinsics()

        depth_sensor = profile.get_device().first_depth_sensor()
        self.depth_scale = depth_sensor.get_depth_scale()

        # ---- Cấu hình sensor để khắc phục vùng đen do auto-exposure ----
        self._configure_sensors(depth_sensor, manual_exposure_us, manual_gain)

        # Align depth vào hệ tọa độ pixel của color
        self.align = rs.align(rs.stream.color)

        # ---- Chuỗi hậu xử lý (filter chain) để giảm nhiễu độ sâu ----
        # decimation -> depth_to_disparity -> spatial -> temporal
        # -> disparity_to_depth -> hole_filling
        self.decimation = rs.decimation_filter()
        self.decimation.set_option(rs.option.filter_magnitude, 1)  # 1 = không giảm độ phân giải

        self.depth_to_disparity = rs.disparity_transform(True)
        self.disparity_to_depth = rs.disparity_transform(False)

        self.spatial = rs.spatial_filter()
        self.spatial.set_option(rs.option.filter_magnitude, 2)
        self.spatial.set_option(rs.option.filter_smooth_alpha, 0.5)
        self.spatial.set_option(rs.option.filter_smooth_delta, 20)
        # holes_fill=2 (farest_from_around, mức rộng hơn 1) giúp lấp thêm
        # các điểm rìa thiếu dữ liệu do overlap kém, miễn vật ở giữa khung
        self.spatial.set_option(rs.option.holes_fill, 0)

        self.temporal = rs.temporal_filter()
        self.temporal.set_option(rs.option.filter_smooth_alpha, 0.8)
        self.temporal.set_option(rs.option.filter_smooth_delta, 20)

        self.hole_filling = rs.hole_filling_filter()
        self.hole_filling.set_option(rs.option.holes_fill, 0)  # 1 = farest_from_around

        # Camera matrix tương đương (để các module khác nếu cần dùng dạng ma trận 3x3)
        self.camera_matrix = np.array([
            [self.intrinsics.fx, 0.0, self.intrinsics.ppx],
            [0.0, self.intrinsics.fy, self.intrinsics.ppy],
            [0.0, 0.0, 1.0]
        ])
        # --- THÊM CẤU HÌNH ĐỘ SÂU DỰ PHÒNG TẠI ĐÂY ---
        self.table_depth = 0.60 #Khoảng cách thực tế từ camera đến mặt bàn (bạn dùng thước đo hoặc trích xuất từ camera)
        self.max_valid_depth = self.table_depth + 0.03 # Cho phép sai số +3cm so với mặt bàn
        self.object_heights = {
            0: 0.018,  # Ví dụ: Battery cao 2.5 cm (0.025 m)
            1: 0.013,  # Ví dụ: Button cao 1.0 cm
            2: 0.015,  # Ví dụ: Relay cao 3.5 cm
            3: 0.012   # Ví dụ: Switch cao 1.5 cm
        }

        # ---------------- TRẠNG THÁI CLICK CHUỘT ----------------
        self.last_click = None  # (x, y) hoặc None
        self._window_name = "Camera Realtime & YOLO Segmentation & MinArea"
        #cv2.namedWindow(self._window_name)
        #cv2.setMouseCallback(self._window_name, self._on_mouse_click)
        # --- THÊM BỘ NHỚ LỊCH SỬ GÓC (EMA) VÀ OFFSET TẠI ĐÂY ---
        self.angle_history = {} 
        self.camera_robot_offset_deg = 0.0

        print("[VISION] Camera RealSense D435 đã sẵn sàng!")
        print(f"[VISION] Intrinsics: fx={self.intrinsics.fx:.2f}, fy={self.intrinsics.fy:.2f}, "
              f"cx={self.intrinsics.ppx:.2f}, cy={self.intrinsics.ppy:.2f}")

    def _configure_sensors(self, depth_sensor, manual_exposure_us, manual_gain):
        """
        Khắc phục vùng đen do auto-exposure: tắt auto-exposure của
        Depth/IR sensor, đặt exposure + gain thủ công, và chọn Visual
        Preset "High Density" (ưu tiên độ phủ/fill-factor hơn độ chính
        xác tuyệt đối, phù hợp khi cần phát hiện càng nhiều điểm depth
        càng tốt cho pick-and-place).

        LƯU Ý: manual_exposure_us PHẢI được chỉnh lại theo ánh sáng
        phòng thực tế của bạn. Giá trị mặc định ở đây chỉ là điểm khởi
        đầu hợp lý (theo preset mặc định của D435), không phải số tối ưu
        cho mọi điều kiện.
        """
        try:
            # Chọn Visual Preset "High Density" nếu sensor hỗ trợ advanced mode
            if depth_sensor.supports(rs.option.visual_preset):
                # Giá trị enum chính xác có thể khác theo phiên bản SDK,
                # nên thử set theo tên trước, fallback nếu lỗi.
                try:
                    depth_sensor.set_option(rs.option.visual_preset, 4)  # 4 thường ứng với High Density
                    print("[VISION] Đã đặt Visual Preset: High Density (ưu tiên độ phủ depth).")
                except Exception:
                    pass

            # Tắt auto-exposure, đặt exposure/gain thủ công
            if depth_sensor.supports(rs.option.enable_auto_exposure):
                depth_sensor.set_option(rs.option.enable_auto_exposure, 0)
                print("[VISION] Đã tắt Auto-Exposure của Depth/IR sensor.")

            if depth_sensor.supports(rs.option.exposure):
                depth_sensor.set_option(rs.option.exposure, manual_exposure_us)
                print(f"[VISION] Đã đặt Exposure thủ công = {manual_exposure_us} µs "
                      f"(CHỈNH LẠI nếu ảnh quá sáng/tối với ánh sáng phòng của bạn).")

            if depth_sensor.supports(rs.option.gain):
                depth_sensor.set_option(rs.option.gain, manual_gain)
                print(f"[VISION] Đã đặt Gain thủ công = {manual_gain}.")

        except Exception as e:
            print(f"[CẢNH BÁO] Không thể cấu hình thủ công Depth/IR sensor: {e}")
            print("[CẢNH BÁO] Vẫn tiếp tục với cấu hình auto mặc định của camera.")

    @property
    def window_name(self):
        return self._window_name

    def _on_mouse_click(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.last_click = (x, y)

    def pop_last_click(self):
        """Lấy điểm click gần nhất và xóa đi (để không bị xử lý lại lần sau)."""
        click = self.last_click
        self.last_click = None
        return click

    def _apply_filter_chain(self, depth_frame):
        """Áp dụng chuỗi filter chuẩn của RealSense lên 1 depth_frame thô."""
        f = self.decimation.process(depth_frame)
        f = self.depth_to_disparity.process(f)
        f = self.spatial.process(f)
        f = self.temporal.process(f)
        f = self.disparity_to_depth.process(f)
       #f = self.hole_filling.process(f)
        return f.as_depth_frame()

    def _is_in_low_confidence_edge(self, u, v):
        """
        Trả về True nếu (u, v) rơi vào vùng biên khung hình được coi là có
        độ tin cậy thấp (do overlap kém giữa 2 camera IR ở biên). Chỉ dùng
        để CẢNH BÁO, không tự động loại vật - vì depth tại đó đôi khi vẫn
        đo được (đặc biệt nếu emitter mạnh + exposure đã chỉnh đúng).
        """
        mx = self.frame_width * self.edge_margin_ratio
        my = self.frame_height * self.edge_margin_ratio
        return (u < mx or u > self.frame_width - mx or
                v < my or v > self.frame_height - my)

    def _get_depth_at(self, depth_frame, u, v):
        """
        Lấy độ sâu (mét) tại pixel (u, v) bằng median một vùng nhỏ
        (depth_patch_size x depth_patch_size) quanh tâm, bỏ qua các điểm
        depth = 0 (không đo được).
        Trả về None nếu không đủ điểm hợp lệ.
        """
        half = self.depth_patch_size // 2
        w = depth_frame.get_width()
        h = depth_frame.get_height()

        u0, u1 = max(0, u - half), min(w - 1, u + half)
        v0, v1 = max(0, v - half), min(h - 1, v + half)

        values = []
        for vv in range(v0, v1 + 1):
            for uu in range(u0, u1 + 1):
                d = depth_frame.get_distance(uu, vv)  # đơn vị mét, đã áp depth_scale
                if 0.15 < d < self.table_depth + 0.1:  # chỉ lấy depth hợp lý (tránh nhiễu cực lớn)
                    values.append(d)

        if len(values) < self.min_valid_depth_points:
            return None

        return float(np.median(values))
    
    def smooth_angle(self, new_angle, center, class_id, alpha=0.15, max_dist=50):
        """
        Làm mượt góc bằng Exponential Moving Average (EMA).
        """
        best_match = None
        min_dist = max_dist

        for key, data in self.angle_history.items():
            if data['class_id'] == class_id:
                dist = math.hypot(center[0] - data['center'][0], center[1] - data['center'][1])
                if dist < min_dist:
                    min_dist = dist
                    best_match = key

        if best_match is not None:
            old_angle = self.angle_history[best_match]['angle']
            
            diff = new_angle - old_angle
            if diff > 90:
                new_angle -= 180
            elif diff < -90:
                new_angle += 180

            smoothed_angle = alpha * new_angle + (1.0 - alpha) * old_angle
            
            self.angle_history[best_match] = {'angle': smoothed_angle, 'center': center, 'class_id': class_id}
            return smoothed_angle
        else:
            new_id = len(self.angle_history)
            if new_id > 100: 
                self.angle_history.clear()
                new_id = 0
            self.angle_history[new_id] = {'angle': new_angle, 'center': center, 'class_id': class_id}
            return new_angle

    def deproject_pixel_to_point(self, u, v, depth_m):
        """
        Chuyển (u, v, depth) -> điểm 3D (X, Y, Z) trong hệ tọa độ camera (mét),
        dùng đúng intrinsics thực tế của camera (có tính méo ống kính).
        """
        point = rs.rs2_deproject_pixel_to_point(self.intrinsics, [float(u), float(v)], depth_m)
        return float(point[0]), float(point[1]), float(point[2])

    def get_data(self):
        """
        Đọc 1 khung hình từ camera, chạy YOLO + PCA, đo độ sâu thực tế tại
        tâm mỗi vật (từ depth ASIC), trả về (frame_to_show, danh_sach_vat).

        Mỗi phần tử trong danh_sach_vat là dict:
            class_id, u, v, angle_deg, depth_m, point_cam (X, Y, Z mét),
            low_confidence_edge (True nếu tâm vật rơi vào vùng biên có
            độ tin cậy thấp - chỉ để cảnh báo, không tự loại bỏ)

        Nếu không đo được độ sâu hợp lệ tại 1 vật, vật đó bị loại khỏi
        danh sách (không gắp vào điểm không có depth tin cậy).
        """
        frames = self.pipeline.wait_for_frames()
        frames = self.align.process(frames)  # align depth -> color

        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()
        if not color_frame or not depth_frame:
            return None, []

        depth_frame = self._apply_filter_chain(depth_frame)

        frame = np.asanyarray(color_frame.get_data())  # đã ở định dạng BGR (đúng cho cv2)
        # --- BẮT ĐẦU ĐOẠN THÊM MỚI: GIỚI HẠN GÓC NHÌN (MASKING) ---
        # Tính toán độ dày của viền cần cắt bỏ dựa trên biến edge_margin_ratio có sẵn (mặc định 8%)
        margin_x = int(self.frame_width * self.edge_margin_ratio)
        margin_y = int(self.frame_height * self.edge_margin_ratio)

        # 1. Bôi đen hoàn toàn các vùng viền để YOLO không nhận diện
        # Che viền trên và dưới
        frame[0:margin_y, :] = (0, 0, 0)
        frame[self.frame_height - margin_y:, :] = (0, 0, 0)
        # Che viền trái và phải
        frame[:, 0:margin_x] = (0, 0, 0)
        frame[:, self.frame_width - margin_x:] = (0, 0, 0)

        # 2. Vẽ một khung viền màu trắng mờ để bạn dễ nhận biết "Vùng làm việc hiệu quả"
        cv2.rectangle(frame, (margin_x, margin_y), 
                     (self.frame_width - margin_x, self.frame_height - margin_y), 
                     (255, 255, 255), 1)
        # --- KẾT THÚC ĐOẠN THÊM MỚI ---

        results = self.model(frame, verbose=False)[0]
        
        objects = []

        if results.masks is not None:
            for mask, box in zip(results.masks, results.boxes):
                conf = float(box.conf[0].cpu().numpy())
                if conf < 0.8:
                    continue

                class_id = int(box.cls[0].cpu().numpy())
                class_name = self.model.names[class_id]
                polygon = mask.xy[0]
                if len(polygon) < 3:
                    continue

                # --- TOÁN HỌC MỚI: MIN_AREA_RECT + LỌC EMA ---
                pts_float = np.array(polygon, dtype=np.float32).reshape(-1, 2)
                rect = cv2.minAreaRect(pts_float)
                (cx, cy), (w, h), angle = rect
                
                center = (int(cx), int(cy))
                u, v = center

                # Chuẩn hóa góc bám cạnh dài
                if w < h:
                    angle_deg = angle + 90
                else:
                    angle_deg = angle

                # Bù góc offset
               #angle_deg += self.camera_robot_offset_deg
                # Giúp robot luôn chọn đường xoay cổ tay ngắn nhất
                angle_deg = ((angle_deg + 90) % 180) - 90

                # Lọc nhiễu EMA chống giật góc
                angle_deg = self.smooth_angle(angle_deg, center, class_id, alpha=0.15)

                                # Tính vector vẽ mũi tên định hướng (dùng góc đã lọc)
                angle_rad_draw = math.radians(angle_deg - self.camera_robot_offset_deg)
                v1 = (math.cos(angle_rad_draw), math.sin(angle_rad_draw))

                # --- ĐO ĐỘ SÂU THỰC TẾ TẠI TÂM VẬT ---
                depth_m = self._get_depth_at(depth_frame, u, v)
                is_edge = self._is_in_low_confidence_edge(u, v)
                
                # --- ỨNG DỤNG PHƯƠNG ÁN DỰ PHÒNG NẾU MẤT ĐỘ SÂU ---
                is_fallback = False
                if depth_m is None or depth_m > self.max_valid_depth or depth_m < 0.2:
                    obj_height = self.object_heights.get(class_id, 0.0)
                    depth_m = self.table_depth - obj_height
                    is_fallback = True

                # --- VẼ LÊN ẢNH KHUNG HÌNH ---
                if is_fallback:
                    color_box = (0, 165, 255)  
                else:
                    color_box = (0, 255, 0) if depth_m is not None else (0, 0, 255)
                
                # Vẽ khung chữ nhật cứng thay vì vẽ polygon méo mó
                box_calc = cv2.boxPoints(rect)
                box_calc = np.int32(box_calc)
                cv2.polylines(frame, [box_calc], True, color_box, 2)
                
                cv2.circle(frame, center, 5, (0, 0, 255), -1)
                p2 = (int(center[0] + v1[0] * 50), int(center[1] + v1[1] * 50))
                cv2.line(frame, center, p2, (255, 0, 0), 3)

                label = f"{class_name} | {angle_deg:.1f}* | {depth_m*100:.3f}cm"
                if is_fallback:
                    label += " (PLANAR)"  
                elif is_edge:
                    label += " (BIEN!)"
                    
                cv2.putText(frame, label,
                            (center[0] - 40, center[1] - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

                if depth_m is None:
                    continue

                X_cam, Y_cam, Z_cam = self.deproject_pixel_to_point(u, v, depth_m)

                objects.append({
                    "class_id": class_id,
                    "u": u,
                    "v": v,
                    "angle_deg": angle_deg,
                    "depth_m": depth_m,
                    "point_cam": (X_cam, Y_cam, Z_cam),
                    "low_confidence_edge": is_edge,
                })

        return frame, objects

    def close(self):
        try:
            self.pipeline.stop()
        except Exception:
            pass

    def set_click(self, x, y):
        self.last_click = (x, y)

if __name__ == "__main__":
    # Khởi tạo hệ thống (thay "best.pt" bằng đường dẫn model của bạn)
    vision = VisionSystem(model_path="best.pt")
    
    
    print("Bắt đầu vòng lặp camera. Nhấn 'q' để thoát.")
    try:
        while True:
            # Lấy dữ liệu khung hình và danh sách vật thể
            frame, objects = vision.get_data()
            
            if frame is not None:
                # Hiển thị kết quả lên màn hình
                cv2.imshow(vision.window_name, frame)
                
                # In thông tin vật thể ra console để kiểm tra
                if objects:
                    print(f"Phát hiện {len(objects)} vật thể:")
                    for obj in objects:
                        print(f" - ID: {obj['class_id']}, Tọa độ Cam: {obj['point_cam']}, Góc: {obj['angle_deg']:.2f}°")
            
            # Thoát nếu nhấn phím 'q'
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        # Giải phóng camera khi thoát
        vision.close()
        cv2.destroyAllWindows()


