# ============================================================
# config_realsense.py - Cấu hình cho hệ thống RealSense D435 + UR5
# (v3 - Fix point cloud bị xé dải/thưa điểm khi vật thể cử động)
# ============================================================

# --- Cấu hình Camera ---
CAMERA_WIDTH       = 640
CAMERA_HEIGHT      = 480
CAMERA_FPS         = 30          # 30 fps là ổn định nhất cho D435

# --- Giới hạn khoảng cách depth (đơn vị: mét) ---
# D435 có baseline ~50mm, không đo chính xác dưới ~0.28m (blind zone).
# 30-65cm nằm trong vùng đo tốt nên KHÔNG phải nguyên nhân gây thưa điểm.
DEPTH_MIN_M        = 0.28
DEPTH_MAX_M        = 0.80

# --- Visual Preset của sensor ---
# 4 = High Density: ưu tiên độ phủ, ít lỗ hổng hơn High Accuracy.
VISUAL_PRESET      = 4

# --- Cấu hình bộ lọc depth ---
# NGUYÊN NHÂN CHÍNH gây "xé dải/thưa điểm" khi vật thể cử động/run nhẹ:
# Temporal filter trộn depth hiện tại với depth của (nhiều) frame trước
# theo trọng số alpha. Khi vật thể di chuyển/rung liên tục, từng pixel
# thay đổi giá trị nhanh hơn temporal filter có thể "theo kịp" -> nó
# coi pixel là không ổn định và LOẠI BỎ (return 0) thay vì giữ giá trị
# cũ. Mỗi frame, vùng bị loại khác nhau -> tạo cảm giác "dải" do cách
# hole-fill quét theo hàng ngang lấp các lỗ còn sót không đều.
# => Giải pháp: TẮT temporal filter khi mục đích là xem trực quan vật
# thể đang cử động (chỉ nên dùng temporal cho vật ĐỨNG YÊN, ví dụ khi
# chụp .ply tĩnh để hand-eye calibration).
ENABLE_TEMPORAL_FILTER     = False   # Bật lại = True nếu vật thể đứng yên hoàn toàn
TEMPORAL_FILTER_ALPHA      = 0.4     # Chỉ dùng khi ENABLE_TEMPORAL_FILTER = True
TEMPORAL_FILTER_DELTA      = 20      # Chỉ dùng khi ENABLE_TEMPORAL_FILTER = True

DECIMATION_FILTER_SCALE    = 1    # Giữ nguyên độ phân giải - decimation=2 làm thưa thêm
                                    # khi kết hợp với vật thể động, mất quá nhiều chi tiết
SPATIAL_FILTER_MAGNITUDE   = 3    # Tăng nhẹ để bù lại việc tắt temporal
SPATIAL_FILTER_ALPHA       = 0.6  # Mượt hơn một chút (không ăn theo thời gian)
SPATIAL_FILTER_DELTA       = 25
HOLE_FILLING_MODE          = 2    # 2=xa nhất: ít kéo dài "vết sọc" hơn mode 1 (gần nhất)
                                    # khi có nhiều lỗ liên tiếp trên cùng 1 hàng quét

# --- Cấu hình Open3D Visualizer ---
VOXEL_DOWNSAMPLE_SIZE      = 0.003   # 3mm - vùng làm việc nhỏ (30-65cm) nên giữ chi tiết hơn
POINT_SIZE                 = 2.0     # Kích thước điểm hiển thị
BACKGROUND_COLOR           = [0.05, 0.05, 0.05]  # Nền tối

# --- Robot UR5 ---
ROBOT_IP = "192.168.125.11"

# --- Thư mục lưu file ---
SAVE_DIR = "./realsense"