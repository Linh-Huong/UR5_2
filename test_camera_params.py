import numpy as np
import cv2
import os

# Load camera parameters from npz file
camera_params_file = "handeye_result.npz"

if os.path.exists(camera_params_file):
    print(f"[INFO] Đang tải tham số camera từ {camera_params_file}...")
    
    data = np.load(camera_params_file)
    
    print("\n[INFO] Các khóa (keys) trong file:")
    for key in data.files:
        print(f"  - {key}: shape {data[key].shape}, dtype {data[key].dtype}")
    
    # Hiển thị nội dung chi tiết
    print("\n[INFO] Nội dung chi tiết:")
    for key in data.files:
        print(f"\n{key}:")
        print(data[key])
    
    data.close()
else:
    print(f"[ERROR] File {camera_params_file} không tìm thấy!")
