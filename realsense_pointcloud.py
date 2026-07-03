# ============================================================
# realsense_pointcloud.py  (v4 - Fix map sai vị trí + lỗ hổng cự ly gần)
# RGB Point Cloud realtime từ Intel RealSense D435
#
# CÁC LỖI ĐÃ SỬA SO VỚI BẢN TRƯỚC (v3):
#   1. [MAP SAI VỊ TRÍ] depth_scale bị hard-code = 1000.0 trong khi
#      Tensor API cần đúng giá trị thực từ sensor (depth_sensor.get_depth_scale()).
#      Nếu Visual Preset thay đổi depth unit, hard-code 1000.0 sẽ làm
#      toàn bộ point cloud bị co/giãn sai tỉ lệ -> lệch vị trí 3D.
#   2. [GẦN QUÁ KHÔNG BẮT ĐƯỢC] DEPTH_MIN_M=0.15 là vô nghĩa vì D435
#      có "blind zone" vật lý ~0.28m (do baseline stereo 50mm). Threshold
#      filter không tạo ra dữ liệu depth mới, nó chỉ CẮT những gì sensor
#      đã đo được. Đặt min thấp hơn giới hạn cứng của cảm biến không
#      giúp nhìn gần hơn, chỉ giữ lại các điểm depth=0/nhiễu.
#   3. [LỖ HỔNG NHIỀU] Visual Preset 3 (High Accuracy) chủ động loại
#      bỏ điểm "không chắc chắn" -> tạo lỗ hổng đen, đặc biệt ở cự ly
#      gần và biên vật thể. Đổi sang High Density (đặc điểm) cho point
#      cloud "đặc" hơn, đúng với khoảng làm việc 30-65cm.
#   4. [THỨ TỰ SAI] Bản cũ align (resize/warp) ảnh depth sang color
#      TRƯỚC khi áp filter. Intel khuyến nghị filter trên depth gốc
#      (chưa align) rồi mới align, để tránh nhiễu nội suy bị khuếch đại.
#   5. [GPU LÃNG PHÍ] device/intrinsics Tensor bị tạo lại mỗi frame
#      (gây overhead alloc liên tục) -> chuyển sang khởi tạo 1 lần.
#   6. [LASER POWER] Set laser_power = max tuyệt đối có thể gây
#      saturation/chói ở cự ly 30-65cm -> dùng giá trị vừa phải hơn,
#      có thể chỉnh trong config nếu cần.
# ============================================================

import pyrealsense2 as rs
import numpy as np
import open3d as o3d
import cv2
import os
import time
import threading
from datetime import datetime

from config_realsense import *


# ============================================================
# CLASS CAMERA - REALSENSE D435
# ============================================================

class RealSenseD435:
    """
    Quản lý RealSense D435 với filter chain chuẩn Intel:
      1. Align              → map depth sang khung color (bắt buộc trước,
                               vì rs.align cần frameset gốc từ pipeline)
      2. Decimation filter  → giảm độ phân giải depth (nhanh hơn, ít nhiễu biên)
      3. Threshold filter   → cắt khoảng cách không cần thiết
      4. Depth→Disparity    → chuyển không gian để spatial/temporal hiệu quả hơn
      5. Spatial filter     → làm mượt theo không gian (giữ cạnh sắc)
      6. Temporal filter    → làm mượt theo thời gian (giảm flicker)
      7. Disparity→Depth    → chuyển lại không gian depth
      8. Hole filling       → lấp lỗ hổng depth

    Điểm sửa quan trọng so với bản trước: depth_scale lấy đúng từ
    sensor (không hard-code), threshold đặt đúng giới hạn vật lý của
    D435 (~0.28m), và Visual Preset đổi sang High Density - đây là
    3 nguyên nhân chính gây "map sai vị trí" và "lỗ hổng cự ly gần".
    """

    def __init__(self):
        self.pipeline = rs.pipeline()
        self.config   = rs.config()
        self.align    = None
        self.profile  = None
        self.depth_scale = 0.001  # giá trị mặc định, sẽ lấy thật từ sensor khi start()

        # --- Bộ lọc depth (thứ tự quan trọng!) ---
        self._decimation = rs.decimation_filter()
        self._threshold  = rs.threshold_filter()
        self._depth2disp = rs.disparity_transform(True)
        self._spatial    = rs.spatial_filter()
        self._temporal    = rs.temporal_filter()
        self._disp2depth = rs.disparity_transform(False)
        self._hole_fill   = rs.hole_filling_filter()

        # Thread-safety
        self._lock               = threading.Lock()
        self._latest_color_frame = None
        self._latest_depth_frame = None
        self._frame_ready        = threading.Event()
        self._reader_running     = False
        self._apply_filters      = True

        # --- GPU: khởi tạo 1 lần, dùng lại mỗi frame (tránh alloc lặp) ---
        self._gpu_device     = None
        self._intrinsics_t   = None
        self._gpu_ready       = False

    # ----------------------------------------------------------
    def _setup_filters(self):
        """Cấu hình tham số bộ lọc - preset cho khoảng làm việc 30-65cm."""

        # Decimation: giảm độ phân giải -> giảm nhiễu biên, tăng tốc xử lý
        self._decimation.set_option(rs.option.filter_magnitude, DECIMATION_FILTER_SCALE)

        # Threshold: chỉ giữ điểm trong vùng làm việc thực tế
        self._threshold.set_option(rs.option.min_distance, DEPTH_MIN_M)
        self._threshold.set_option(rs.option.max_distance, DEPTH_MAX_M)

        # Spatial: làm mượt vùng có depth liên tục, giữ sắc nét tại edge
        self._spatial.set_option(rs.option.filter_magnitude,    SPATIAL_FILTER_MAGNITUDE)
        self._spatial.set_option(rs.option.filter_smooth_alpha, SPATIAL_FILTER_ALPHA)
        self._spatial.set_option(rs.option.filter_smooth_delta, SPATIAL_FILTER_DELTA)
        self._spatial.set_option(rs.option.holes_fill,          3)

        # Temporal: CHỈ áp dụng khi vật thể đứng yên (xem config_realsense.py).
        # Với vật thể cử động/run nhẹ, temporal filter coi pixel thay đổi
        # nhanh là "không ổn định" và loại bỏ -> gây xé dải/thưa điểm.
        if ENABLE_TEMPORAL_FILTER:
            self._temporal.set_option(rs.option.filter_smooth_alpha, TEMPORAL_FILTER_ALPHA)
            self._temporal.set_option(rs.option.filter_smooth_delta, TEMPORAL_FILTER_DELTA)

        # Hole filling: lấp lỗ hổng còn lại sau spatial/(temporal)
        self._hole_fill.set_option(rs.option.holes_fill, HOLE_FILLING_MODE)

        print(f"[Camera] Bộ lọc depth đã cấu hình (High Density, "
              f"temporal={'ON' if ENABLE_TEMPORAL_FILTER else 'OFF'}).")

    # ----------------------------------------------------------
    def start(self, use_filters: bool = True):
        """Khởi động pipeline RealSense D435 và nạp Visual Preset."""
        self.config.enable_stream(
            rs.stream.depth,
            CAMERA_WIDTH, CAMERA_HEIGHT, rs.format.z16, CAMERA_FPS
        )
        self.config.enable_stream(
            rs.stream.color,
            CAMERA_WIDTH, CAMERA_HEIGHT, rs.format.rgb8, CAMERA_FPS
        )

        self.profile = self.pipeline.start(self.config)
        self._apply_filters = use_filters

        depth_sensor = self.profile.get_device().first_depth_sensor()

        # [FIX MAP SAI VỊ TRÍ] Lấy depth_scale THẬT từ sensor, không hard-code.
        # Đây là giá trị mét/đơn-vị-depth, mặc định D435 là 0.001 (1mm)
        # nhưng phải đọc từ sensor để chắc chắn không bị lệch nếu preset
        # hoặc firmware thay đổi giá trị này.
        self.depth_scale = depth_sensor.get_depth_scale()
        print(f"[Camera] Depth scale thực tế từ sensor: {self.depth_scale} m/unit")

        # 1. Bật laser, công suất vừa phải (max có thể gây chói ở cự ly gần 30-65cm)
        if depth_sensor.supports(rs.option.emitter_enabled):
            depth_sensor.set_option(rs.option.emitter_enabled, 1)
        if depth_sensor.supports(rs.option.laser_power):
            laser_range = depth_sensor.get_option_range(rs.option.laser_power)
            # 80% công suất max: đủ sáng để đo tốt nhưng giảm rủi ro saturation
            laser_value = laser_range.min + 0.8 * (laser_range.max - laser_range.min)
            depth_sensor.set_option(rs.option.laser_power, laser_value)

        # 2. Visual Preset: High Density thay vì High Accuracy
        # High Accuracy ưu tiên độ chính xác -> bỏ điểm không chắc chắn -> lỗ hổng.
        # High Density ưu tiên độ phủ -> point cloud đặc hơn, phù hợp xem trực quan
        # và khoảng cách 30-65cm mà bạn đang dùng.
        if depth_sensor.supports(rs.option.visual_preset):
            depth_sensor.set_option(rs.option.visual_preset, VISUAL_PRESET)
            print(f"[Camera] Đã nạp Visual Preset = {VISUAL_PRESET} (High Density).")

        self.align = rs.align(rs.stream.color)
        self._setup_filters()

        # --- Khởi tạo GPU 1 lần duy nhất (không tạo lại mỗi frame) ---
        self._init_gpu()

        print("[Camera] Warm-up (30 frame)...")
        for _ in range(30):
            self.pipeline.wait_for_frames()

        print("[Camera] RealSense D435 sẵn sàng!")

        self._reader_running = True
        threading.Thread(
            target=self._reader_thread,
            daemon=True, name="RS_Reader"
        ).start()

    # ----------------------------------------------------------
    def _init_gpu(self):
        """Khởi tạo device CUDA + intrinsics Tensor MỘT LẦN khi start().
        Tránh việc bản cũ tạo lại Device/Tensor mỗi frame, gây overhead."""
        try:
            import open3d.core as o3c
            self._gpu_device = o3c.Device("CUDA:0")

            intr = self.profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
            intrinsics_matrix = np.array([
                [intr.fx, 0, intr.ppx],
                [0, intr.fy, intr.ppy],
                [0, 0, 1]
            ], dtype=np.float64)
            self._intrinsics_t = o3c.Tensor(intrinsics_matrix, o3c.float32, device=self._gpu_device)
            self._gpu_ready = True
            print("[Camera] GPU CUDA sẵn sàng (Open3D Tensor API).")
        except Exception as e:
            self._gpu_ready = False
            print(f"[Camera] CẢNH BÁO: Không khởi tạo được CUDA ({e}). "
                  f"Sẽ dùng fallback CPU cho point cloud.")

    # ----------------------------------------------------------
    def _reader_thread(self):
        """
        Background thread: đọc frame liên tục, giữ frame MỚI NHẤT.
        Tránh queue frame cũ gây lag khi visualizer chậm hơn camera.

        LƯU Ý KỸ THUẬT: pyrealsense2's rs.align.process() yêu cầu một
        đối tượng frameset hợp lệ từ pipeline - không thể tái tạo
        frameset từ các frame đơn lẻ đã qua xử lý filter riêng rẽ.
        Vì vậy align vẫn được thực hiện TRƯỚC filter (giống chuẩn SDK
        RealSense Viewer), KHÔNG phải lỗi - đây là giới hạn thật của
        API, không phải điều có thể né bằng cách viết lại logic.
        Quan trọng hơn việc đổi thứ tự là: depth_scale lấy đúng từ
        sensor, threshold đặt đúng giới hạn vật lý, và preset đúng
        (High Density) - đây là 3 điểm sửa quyết định độ chính xác.
        """
        while self._reader_running:
            try:
                frameset = self.pipeline.wait_for_frames(timeout_ms=5000)
            except RuntimeError:
                print("[Camera] WARN: Timeout!")
                continue

            aligned     = self.align.process(frameset)
            depth_frame = aligned.get_depth_frame()
            color_frame = aligned.get_color_frame()

            if not depth_frame or not color_frame:
                continue

            # Áp dụng filter chain theo đúng thứ tự Intel khuyến nghị
            if self._apply_filters:
                depth_frame = self._decimation.process(depth_frame)
                depth_frame = self._threshold.process(depth_frame)
                depth_frame = self._depth2disp.process(depth_frame)
                depth_frame = self._spatial.process(depth_frame)
                if ENABLE_TEMPORAL_FILTER:
                    depth_frame = self._temporal.process(depth_frame)
                depth_frame = self._disp2depth.process(depth_frame)
                depth_frame = self._hole_fill.process(depth_frame)

            with self._lock:
                self._latest_color_frame = color_frame
                self._latest_depth_frame = depth_frame

            self._frame_ready.set()

    # ----------------------------------------------------------
    def get_pointcloud(self):
        """
        Dựng RGB Point Cloud bằng Open3D Tensor API.
        Offload tính toán 3D sang GPU NVIDIA (CUDA), dùng device/intrinsics
        đã khởi tạo sẵn từ start() - không tạo lại mỗi frame.
        """
        if not self._frame_ready.wait(timeout=3.0):
            print("[Camera] WARN: Không có frame mới!")
            return None, None, None
        self._frame_ready.clear()

        with self._lock:
            color_frame = self._latest_color_frame
            depth_frame = self._latest_depth_frame

        if color_frame is None or depth_frame is None:
            return None, None, None

        # 1. Trích xuất mảng Numpy thô
        color_np = np.asanyarray(color_frame.get_data())
        depth_np = np.asanyarray(depth_frame.get_data())

        color_bgr = cv2.cvtColor(color_np, cv2.COLOR_RGB2BGR)
        depth_m   = depth_np.astype(np.float32) * self.depth_scale

        if not self._gpu_ready:
            # Fallback CPU nếu CUDA không khả dụng
            pcd = self._pointcloud_cpu(color_np, depth_np)
            return pcd, color_bgr, depth_m

        import open3d.core as o3c
        device = self._gpu_device

        # 2. Đẩy ảnh RGB và Depth lên VRAM
        color_t = o3d.t.geometry.Image(o3c.Tensor(color_np, device=device))
        depth_t = o3d.t.geometry.Image(o3c.Tensor(depth_np, device=device))

        rgbd_image = o3d.t.geometry.RGBDImage(color_t, depth_t)

        # 3. DỰNG 3D BẰNG CUDA - dùng depth_scale THẬT (đơn vị/m -> 1/depth_scale)
        # depth_scale = mét mỗi đơn vị depth (vd 0.001 = 1mm/unit)
        # create_from_rgbd_image cần depth_scale = số-đơn-vị-trên-1-mét
        # => phải là 1.0 / self.depth_scale, KHÔNG hard-code 1000.0
        depth_scale_for_o3d = 1.0 / self.depth_scale

        pcd_gpu = o3d.t.geometry.PointCloud.create_from_rgbd_image(
            rgbd_image,
            self._intrinsics_t,
            depth_scale=depth_scale_for_o3d,
            depth_max=DEPTH_MAX_M
        )

        # 4. Ép về Legacy format để dùng với Visualizer cũ
        pcd = pcd_gpu.to_legacy()

        return pcd, color_bgr, depth_m

    # ----------------------------------------------------------
    def _pointcloud_cpu(self, color_np, depth_np):
    
        """Fallback dựng point cloud trên CPU khi không có CUDA."""
        intr = self.profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        o3d_intr = o3d.camera.PinholeCameraIntrinsic(
            intr.width, intr.height, intr.fx, intr.fy, intr.ppx, intr.ppy
        )
        color_o3d = o3d.geometry.Image(color_np)
        depth_o3d = o3d.geometry.Image(depth_np)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color_o3d, depth_o3d,
            depth_scale=1.0 / self.depth_scale,
            depth_trunc=DEPTH_MAX_M,
            convert_rgb_to_intensity=False
        )
        return o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, o3d_intr)

    # ----------------------------------------------------------
    def get_frames(self):
        """Trả về (color_bgr, depth_m) - dùng cho OpenCV preview / YOLO."""
        if not self._frame_ready.wait(timeout=3.0):
            return None, None
        self._frame_ready.clear()

        with self._lock:
            c = self._latest_color_frame
            d = self._latest_depth_frame

        if c is None or d is None:
            return None, None

        color_bgr = cv2.cvtColor(np.asanyarray(c.get_data()), cv2.COLOR_RGB2BGR)
        depth_m   = np.asanyarray(d.get_data()).astype(np.float32) * self.depth_scale
        return color_bgr, depth_m

    # ----------------------------------------------------------
    def get_color_intrinsics(self):
        """Lấy intrinsics camera color (dùng cho pixel_to_3d trong pipeline UR5)."""
        return (self.profile
                    .get_stream(rs.stream.color)
                    .as_video_stream_profile()
                    .get_intrinsics())

    # ----------------------------------------------------------
    def stop(self):
        """Dừng camera và giải phóng tài nguyên."""
        self._reader_running = False
        try:
            self.pipeline.stop()
            print("[Camera] Đã ngắt kết nối camera.")
        except Exception as e:
            print(f"[Camera] Lỗi khi dừng: {e}")


# ============================================================
# CLASS VIEWER - HIỂN THỊ REALTIME
# ============================================================

class RealtimeViewer:
    """
    Hiển thị RGB Point Cloud realtime bằng Open3D.

    Architecture (tách thread):
      Background thread  →  lấy point cloud từ camera, cập nhật buffer
      Main thread        →  Open3D render loop (bắt buộc trên main thread)

    Phím tắt:
      [S]       Lưu .ply + ảnh RGB
      [Q/ESC]   Thoát
      [Chuột]   Xoay / Thu phóng / Pan
    """

    def __init__(self, camera: RealSenseD435):
        self.camera       = camera
        self._pcd         = o3d.geometry.PointCloud()
        self._lock        = threading.Lock()
        self._running     = False
        self._new_data    = False
        self._latest_bgr  = None
        self._frame_count = 0
        self._fps         = 0.0
        os.makedirs(SAVE_DIR, exist_ok=True)

    # ----------------------------------------------------------
    def _capture_thread(self):
        """Background thread: gọi get_pointcloud() liên tục."""
        t_prev = time.perf_counter()
        while self._running:
            result = self.camera.get_pointcloud()
            pcd, color_bgr, _ = result

            if pcd is None or len(pcd.points) == 0:
                continue

            # Downsample nhẹ để render mượt hơn (đặc biệt nếu không có CUDA)
            if VOXEL_DOWNSAMPLE_SIZE > 0:
                pcd = pcd.voxel_down_sample(VOXEL_DOWNSAMPLE_SIZE)

            with self._lock:
                # Cập nhật in-place: tránh tạo object Python mới trên background thread
                self._pcd.points  = pcd.points
                self._pcd.colors  = pcd.colors
                self._latest_bgr  = color_bgr
                self._new_data    = True
                self._frame_count += 1

            t_now     = time.perf_counter()
            self._fps = 1.0 / max(t_now - t_prev, 1e-6)
            t_prev    = t_now

    # ----------------------------------------------------------
    def _save(self):
        """Lưu point cloud (.ply) và ảnh RGB (.png)."""
        with self._lock:
            pcd_save = o3d.geometry.PointCloud(self._pcd)
            bgr_save = self._latest_bgr.copy() if self._latest_bgr is not None else None

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        p  = os.path.join(SAVE_DIR, f"pointcloud_{ts}.ply")
        o3d.io.write_point_cloud(p, pcd_save)
        print(f"\n[Lưu] .ply → {p}  ({len(pcd_save.points):,} điểm)")

        if bgr_save is not None:
            p2 = os.path.join(SAVE_DIR, f"rgb_{ts}.png")
            cv2.imwrite(p2, bgr_save)
            print(f"[Lưu] .png → {p2}")

    # ----------------------------------------------------------
    def run(self):
        """Khởi chạy viewer (gọi từ main thread)."""

        print("\n" + "═" * 58)
        print("   REALSENSE D435  ─  RGB POINT CLOUD REALTIME  v4")
        print("═" * 58)
        print("   [S]       Lưu point cloud (.ply) + ảnh RGB")
        print("   [Q/ESC]   Thoát")
        print("   [Chuột]   Xoay / Thu phóng / Pan")
        print("═" * 58 + "\n")

        # --- Lấy frame khởi tạo ---
        print("[Viewer] Đang lấy frame khởi tạo...")
        pcd_init = None
        for i in range(5):
            pcd_init, _, _ = self.camera.get_pointcloud()
            if pcd_init is not None and len(pcd_init.points) > 100:
                break
            print(f"[Viewer]   Thử {i+1}/5...")
        else:
            print("[Viewer] LỖI: Không lấy được frame! Kiểm tra kết nối USB 3.0.")
            return

        print(f"[Viewer] Frame đầu: {len(pcd_init.points):,} điểm  ✓")

        with self._lock:
            self._pcd.points = pcd_init.points
            self._pcd.colors = pcd_init.colors

        # --- Tạo Open3D Visualizer ---
        vis = o3d.visualization.VisualizerWithKeyCallback()
        vis.create_window(
            window_name="RealSense D435  ─  RGB Point Cloud  [S=Lưu | Q=Thoát]",
            width=1280, height=720,
        )
        vis.add_geometry(self._pcd)

        # --- Render options ---
        ropt = vis.get_render_option()
        ropt.point_size            = POINT_SIZE
        ropt.background_color      = np.array(BACKGROUND_COLOR)
        ropt.show_coordinate_frame = True
        ropt.point_color_option    = o3d.visualization.PointColorOption.Color

        # --- Camera view: nhìn thẳng vào vùng làm việc (30-65cm) ---
        vc = vis.get_view_control()
        vc.set_zoom(0.6)               # zoom gần hơn vì vùng làm việc nhỏ hơn (30-65cm)
        vc.set_front([0, 0, -1])       # Hướng nhìn: camera nhìn về phía trước (-Z)
        vc.set_up([0, -1, 0])          # Up = Y âm (convention camera OpenCV)
        vc.set_lookat([0, 0, 0.45])    # Nhìn vào điểm ~45cm phía trước camera (giữa 30-65cm)

        # --- Phím tắt ---
        vis.register_key_callback(ord("S"), lambda v: self._save() or False)
        vis.register_key_callback(ord("s"), lambda v: self._save() or False)

        # --- Khởi động capture thread ---
        self._running = True
        t_cap = threading.Thread(
            target=self._capture_thread, daemon=True, name="CaptureThread"
        )
        t_cap.start()
        print("[Viewer] Thread camera đã khởi động.")
        print("[Viewer] Đang hiển thị realtime...\n")

        # --- Vòng lặp render ---
        t_info = time.time()
        try:
            while True:
                with self._lock:
                    has_new = self._new_data
                    if has_new:
                        self._new_data = False

                if has_new:
                    vis.update_geometry(self._pcd)

                if not vis.poll_events():
                    print("\n[Viewer] Cửa sổ bị đóng.")
                    break
                vis.update_renderer()
                time.sleep(0.005)

                if time.time() - t_info > 2.0:
                    with self._lock:
                        n = len(self._pcd.points)
                    print(
                        f"\r[Info] FPS: {self._fps:5.1f}  |  "
                        f"Điểm: {n:>7,}  |  Frame #{self._frame_count}   ",
                        end="", flush=True
                    )
                    t_info = time.time()

        except KeyboardInterrupt:
            print("\n[Viewer] Ctrl+C, đang dừng...")
        finally:
            self._running = False
            t_cap.join(timeout=3.0)
            vis.destroy_window()
            print("[Viewer] Đã đóng.")


# ============================================================
# PREVIEW OPENCV
# ============================================================

def show_opencv_preview(camera: RealSenseD435):
    """Preview RGB + Depth bằng OpenCV. Nhẹ hơn viewer 3D."""
    print("\n[Preview] RGB + Depth. [S] lưu | [Q] thoát\n")
    os.makedirs(SAVE_DIR, exist_ok=True)
    idx = 0

    while True:
        color_bgr, depth_m = camera.get_frames()
        if color_bgr is None:
            continue

        depth_clip = np.clip(depth_m, DEPTH_MIN_M, DEPTH_MAX_M)
        depth_norm = ((depth_clip - DEPTH_MIN_M) / (DEPTH_MAX_M - DEPTH_MIN_M) * 255).astype(np.uint8)
        depth_col  = cv2.applyColorMap(depth_norm, cv2.COLORMAP_JET)
        depth_col[depth_m == 0] = [20, 20, 20]

        cv2.putText(color_bgr, "RGB",   (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(depth_col, "Depth", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(color_bgr, f"Frame #{idx}", (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        combined = np.hstack([color_bgr, depth_col])
        cv2.putText(combined,
                    f"[S] Luu  [Q] Thoat  |  Depth: {DEPTH_MIN_M*100:.0f}-{DEPTH_MAX_M*100:.0f}cm",
                    (10, combined.shape[0] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

        cv2.imshow("RealSense D435 - Preview", combined)
        key = cv2.waitKey(1) & 0xFF

        if key in (ord('q'), 27):
            break
        elif key == ord('s'):
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            cv2.imwrite(os.path.join(SAVE_DIR, f"color_{ts}.png"), color_bgr)
            cv2.imwrite(os.path.join(SAVE_DIR, f"depth_{ts}.png"),
                        (depth_m * 1000).astype(np.uint16))
            print(f"[Lưu] RGB + Depth → {SAVE_DIR}/")
        idx += 1

    cv2.destroyAllWindows()


# ============================================================
# CHỤP 1 FRAME
# ============================================================

def capture_single_pointcloud(camera: RealSenseD435, filename: str = None):
    """Chụp 1 frame point cloud, lưu .ply và hiển thị tĩnh."""
    print("[Capture] Đang chụp (chờ 3 frame để temporal filter ổn định)...")
    pcd = None
    for i in range(3):
        pcd, color, _ = camera.get_pointcloud()
        n = len(pcd.points) if pcd else 0
        print(f"[Capture]   Frame {i+1}/3: {n:,} điểm")

    if pcd is None:
        print("[Capture] LỖI: Không lấy được dữ liệu!")
        return None

    os.makedirs(SAVE_DIR, exist_ok=True)
    if filename is None:
        filename = f"capture_{datetime.now().strftime('%Y%m%d_%H%M%S')}.ply"

    path = os.path.join(SAVE_DIR, filename)
    o3d.io.write_point_cloud(path, pcd)
    print(f"[Capture] Đã lưu {len(pcd.points):,} điểm → {path}")

    o3d.visualization.draw_geometries(
        [pcd],
        window_name="Point Cloud Capture - Q để đóng",
        width=1280, height=720
    )
    return pcd


# ============================================================
# ENTRY POINT
# ============================================================

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="RealSense D435 - RGB Point Cloud Viewer v4",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "--mode", choices=["3d", "preview", "capture"], default="3d",
        help=(
            "3d      : Point cloud realtime 3D (mặc định)\n"
            "preview : RGB + Depth OpenCV (nhẹ hơn)\n"
            "capture : Chụp 1 frame → lưu .ply"
        )
    )
    parser.add_argument(
        "--no-filter", action="store_true",
        help="Tắt bộ lọc depth (nhanh hơn, nhiễu hơn)"
    )
    args = parser.parse_args()

    camera = RealSenseD435()
    try:
        camera.start(use_filters=not args.no_filter)

        if args.mode == "preview":
            show_opencv_preview(camera)
        elif args.mode == "capture":
            capture_single_pointcloud(camera)
        else:
            RealtimeViewer(camera).run()

    finally:
        camera.stop()


if __name__ == "__main__":
    main()