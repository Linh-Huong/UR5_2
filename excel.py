import cv2
import pandas as pd
from datetime import datetime
import rtde_receive

# Import trực tiếp các hàm và cấu hình từ file UR5_control_2 của bạn
# Giúp giữ nguyên logic tính toán mà không cần copy paste lại code
from UR5_control_2 import (
    VisionPipelineAdapter, 
    cam_point_to_base, 
    CLASS_NAMES, 
    ROBOT_IP
)

def main():
    print("=" * 65)
    print(" CÔNG CỤ ĐO LƯỜNG SAI SỐ TỌA ĐỘ VISION -> ROBOT BASE ")
    print("=" * 65)

    # 1. Kết nối với Robot để lấy tọa độ TCP (obs_pose)
    print(f"[HỆ THỐNG] Đang kết nối với Robot tại {ROBOT_IP}...")
    try:
        nhan = rtde_receive.RTDEReceiveInterface(ROBOT_IP)
        print("[THÀNH CÔNG] Đã kết nối RTDE Receive để đọc tọa độ Robot.")
    except Exception as e:
        print(f"[LỖI] Không thể kết nối Robot. Hãy kiểm tra IP hoặc xem robot có đang bật không: {e}")
        return

    # 2. Khởi tạo Camera và AI
    print("[HỆ THỐNG] Đang khởi động Camera RealSense và mô hình YOLO...")
    try:
        vision = VisionPipelineAdapter(model_path="best.pt", show_cv_window=True)
    except Exception as e:
        print(f"[LỖI] Không thể khởi động Camera: {e}")
        return

    # Biến lưu trữ dữ liệu để xuất Excel
    report_data = []

    print("\n" + "=" * 50)
    print(" HƯỚNG DẪN SỬ DỤNG:")
    print(" 1. Dùng tay điều khiển robot ra vị trí quan sát (hoặc Home).")
    print(" 2. Đặt vật thể vào vùng nhìn của camera.")
    print(" 3. Nhấn phím 's' trên cửa sổ Camera để GHI LẠI TỌA ĐỘ.")
    print(" 4. Nhấn phím 'q' để THOÁT và XUẤT EXCEL.")
    print("=" * 50 + "\n")

    try:
        while True:
            # Đọc dữ liệu từ camera và AI
            frame, danh_sach_vat = vision.get_data()
            if frame is None:
                continue

            # Vẽ chữ hướng dẫn lên màn hình Camera
            cv2.putText(frame, f"Phat hien: {len(danh_sach_vat)} vat", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, "[s] Luu toa do | [q] Thoat & Xuat Excel", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            cv2.imshow(vision.window_name, frame)
            key = cv2.waitKey(1) & 0xFF

            # Bấm 'q' để thoát
            if key == ord('q'):
                print("\n[HỆ THỐNG] Đang đóng chương trình và xuất file báo cáo...")
                break

            # Bấm 's' để lưu data
            elif key == ord('s'):
                if len(danh_sach_vat) == 0:
                    print("[CẢNH BÁO] Không thấy vật thể nào. Đảm bảo vật nằm trong khung hình!")
                else:
                    # Lấy tọa độ mỏ gắp (TCP) hiện tại của robot
                    obs_pose = nhan.getActualTCPPose()
                    timestamp = datetime.now().strftime('%H:%M:%S')
                    
                    for item in danh_sach_vat:
                        c_id = item["class_id"]
                        cam_x, cam_y, cam_z = item["point_cam"]
                        
                        # Sử dụng hàm cam_point_to_base từ file UR5_control_2
                        base_x, base_y, base_z = cam_point_to_base(item["point_cam"], obs_pose)
                        
                        report_data.append({
                            "Thời gian": timestamp,
                            "Tên linh kiện": CLASS_NAMES.get(c_id, f"Unknown_{c_id}"),
                            "Pixel U": item["u"],
                            "Pixel V": item["v"],
                            "Góc Yaw (PCA)": round(item["angle_deg"], 2),
                            "Camera X (m)": round(cam_x, 4),
                            "Camera Y (m)": round(cam_y, 4),
                            "Camera Z (m)": round(cam_z, 4),
                            "Robot Base X (m)": round(base_x, 4),
                            "Robot Base Y (m)": round(base_y, 4),
                            "Robot Base Z (m)": round(base_z, 4)
                        })
                    
                    print(f"[ĐÃ LƯU] Đã ghi nhận tọa độ {len(danh_sach_vat)} vật thể lúc {timestamp}.")

    except KeyboardInterrupt:
        print("\n[HỆ THỐNG] Đã dừng đột ngột từ bàn phím (Ctrl+C).")
    finally:
        # Dọn dẹp tài nguyên
        vision.close()
        cv2.destroyAllWindows()
        if 'nhan' in locals(): 
            nhan.disconnect()
        
        # Tiến hành xuất Excel nếu có dữ liệu
        if report_data:
            excel_filename = f"Ket_Qua_Do_Sai_So_Toa_Do_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
            df = pd.DataFrame(report_data)
            df.to_excel(excel_filename, index=False, engine='openpyxl')
            print(f"\n[THÀNH CÔNG] Đã lưu toàn bộ dữ liệu vào file: {excel_filename}")
        else:
            print("\n[THÔNG BÁO] Bạn chưa bấm 's' lần nào nên không có dữ liệu để xuất.")

if __name__ == "__main__":
    main()