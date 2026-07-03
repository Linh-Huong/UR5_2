import numpy as np
from scipy.spatial.transform import Rotation as R

def create_handeye_params(x, y, z, rx, ry, rz, output_filename="handeye_result.npz"):
    """
    Tạo file .npz chứa thông số hand-eye calibration từ bản vẽ thiết kế CAD.
    
    Tham số:
    x, y, z : Độ lệch tịnh tiến (Translation) - Chú ý đồng nhất đơn vị (mét).
    rx, ry, rz : Độ lệch góc xoay (Euler angles: Roll, Pitch, Yaw) - Đơn vị là độ (degrees).
    """
    
    # 1. Tạo vector tịnh tiến (Translation Vector)
    # Tay máy UR5 dùng hệ đơn vị mét (m). Nếu bản vẽ CAD dùng milimet (mm), hãy chia cho 1000.
    t_vector = np.array([[x], 
                         [y], 
                         [z]], dtype=np.float64)

    # 2. Tạo ma trận xoay 3x3 (Rotation Matrix) từ góc Euler
    # Tuỳ thuộc vào quy ước hệ tọa độ, thứ tự xoay thường là 'xyz' (Roll-Pitch-Yaw)
    r_matrix = R.from_euler('xyz', [rx, ry, rz], degrees=True).as_matrix()

    # 3. Lưu thành file .npz với ĐÚNG TÊN BIẾN mà UR5_control.py yêu cầu
    np.savez(output_filename, 
             R_cam2gripper=r_matrix, 
             t_cam2gripper=t_vector,
             method_used="CAD_Design_Manual", # Bổ sung để hiển thị đẹp hơn
             std_residual_m=0.0)              # Bổ sung sai số giả định (0 vì lấy từ CAD)
    
    print(f" Đã tạo thành công file: {output_filename}")
    print("-" * 30)
    print("Ma trận xoay R_cam2gripper:\n", r_matrix)
    print("Vector tịnh tiến t_cam2gripper:\n", t_vector)

# ==========================================
# KHU VỰC ĐIỀN THÔNG SỐ TỪ BẢN VẼ CỦA BẠN
# ==========================================

# Độ lệch vị trí (Ví dụ: lệch X 5cm, Y 10cm, Z 2cm -> Đổi sang mét)
TX = -0.00
TY = -0.00
TZ = -0.185

# Độ lệch góc xoay (Ví dụ: Góc Roll xoay 90 độ, các góc khác 0)
RX_deg = 0.0
RY_deg = 0.0
RZ_deg = 0.0

# Chạy hàm tạo file
if __name__ == "__main__":
    create_handeye_params(TX, TY, TZ, RX_deg, RY_deg, RZ_deg)