import pyrealsense2 as rs
import numpy as np
import cv2

# Biến toàn cục để lưu trữ tọa độ điểm được click
clicked_point = None

# Hàm callback xử lý sự kiện chuột
def mouse_click(event, x, y, flags, param):
    global clicked_point
    if event == cv2.EVENT_LBUTTONDOWN:
        clicked_point = (x, y)

def main():
    pipeline = rs.pipeline()
    config = rs.config()
    
    # Kích hoạt camera IR 1 và 2
    config.enable_stream(rs.stream.infrared, 1, 640, 480, rs.format.y8, 30)
    config.enable_stream(rs.stream.infrared, 2, 640, 480, rs.format.y8, 30)

    profile = pipeline.start(config)

    ir1_stream = profile.get_stream(rs.stream.infrared, 1).as_video_stream_profile()
    ir2_stream = profile.get_stream(rs.stream.infrared, 2).as_video_stream_profile()
    
    intrinsics = ir1_stream.get_intrinsics()
    extrinsics = ir1_stream.get_extrinsics_to(ir2_stream)

    focal_length = intrinsics.fx
    baseline = abs(extrinsics.translation[0])

    # Khởi tạo SGBM
    min_disp = 0
    num_disp = 64
    block_size = 5
    
    stereo = cv2.StereoSGBM_create(
        minDisparity=min_disp,
        numDisparities=num_disp,
        blockSize=block_size,
        P1=8 * 1 * block_size ** 2,
        P2=32 * 1 * block_size ** 2,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=32,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
    )

    # Khởi tạo cửa sổ OpenCV và gán hàm callback cho chuột
    window_name = 'Custom Stereo IR Depth'
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_click)

    try:
        while True:
            frames = pipeline.wait_for_frames()
            ir1_frame = frames.get_infrared_frame(1)
            ir2_frame = frames.get_infrared_frame(2)

            if not ir1_frame or not ir2_frame:
                continue

            ir1_image = np.asanyarray(ir1_frame.get_data())
            ir2_image = np.asanyarray(ir2_frame.get_data())

            # Tính toán Disparity và Depth map
            disparity = stereo.compute(ir1_image, ir2_image).astype(np.float32) / 16.0
            disparity[disparity <= 0] = 0.1
            depth_map = (focal_length * baseline) / disparity
            depth_map[depth_map > 5.0] = 0

            # Xử lý hình ảnh để hiển thị
            depth_vis = cv2.normalize(depth_map, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)
            depth_colormap = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)
            
            # Khung hình hiển thị ghép (Bên trái: IR, Bên phải: Depth)
            images = np.hstack((cv2.cvtColor(ir1_image, cv2.COLOR_GRAY2BGR), depth_colormap))

            # Nếu có điểm được click, vẽ điểm đó và hiển thị giá trị độ sâu
            global clicked_point
            if clicked_point is not None:
                x, y = clicked_point
                
                # Xác định xem người dùng click vào ảnh trái (IR) hay ảnh phải (Depth)
                # Vì ảnh ghép ngang, nếu x >= 640 nghĩa là đang click vào ảnh Depth
                actual_x = x if x < 640 else x - 640
                
                # Lấy giá trị độ sâu tại tọa độ (actual_x, y)
                depth_value = depth_map[y, actual_x]
                
                # Vẽ một vòng tròn nhỏ tại vị trí click
                cv2.circle(images, (x, y), 5, (0, 255, 0), -1)
                
                # Hiển thị text giá trị độ sâu (đơn vị: mét)
                text = f"{depth_value:.3f} m"
                cv2.putText(images, text, (x - 20, y - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            cv2.imshow(window_name, images)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()