import rtde_receive
import numpy as np
import cv2
import config

class UR5Controller:
    def __init__(self, ip: str = config.UR_IP):
        try:
            print(f"Đang kết nối với UR5 tại IP: {ip}...")
            self.receiver = rtde_receive.RTDEReceiveInterface(ip)
            print("Kết nối UR5 thành công!")
        except Exception as e:
            print(f"Lỗi kết nối UR5: {e}")
            self.receiver = None

    def get_tcp_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Đọc Pose hiện tại của TCP.
        Trả về: Ma trận xoay R_gripper2base (3x3), Vector tịnh tiến T_gripper2base (3x1)
        """
        if not self.receiver:
            raise ConnectionError("Chưa kết nối được với Robot.")

        # UR5 trả về pose dạng [x, y, z, rx, ry, rz]
        # x, y, z theo mét. rx, ry, rz là rotation vector.
        pose = self.receiver.getActualTCPPose()
        
        # Tách vector tịnh tiến (Translation)
        tvec = np.array([pose[0], pose[1], pose[2]], dtype=np.float64).reshape(3, 1)
        
        # Tách vector xoay và chuyển thành Ma trận xoay 3x3
        rvec = np.array([pose[3], pose[4], pose[5]], dtype=np.float64)
        R_mat, _ = cv2.Rodrigues(rvec)
        
        return R_mat, tvec