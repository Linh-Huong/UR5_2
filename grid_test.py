import time
import numpy as np
import cv2
import csv
from datetime import datetime
import rtde_receive
import rtde_control

# Tái sử dụng các thành phần từ file điều khiển hiện tại
from UR5_control_2 import (
    VisionPipelineAdapter, cam_point_to_base, 
    ROBOT_IP, speed_L, acceleration_L, Home, Z_DROP
)
Z_DROP = 0.03

# ================= CẤU HÌNH BÀI TEST =================
GRID_CENTER_X = -0.270  
GRID_CENTER_Y =  0.550  
GRID_STEP = 0.040  
TEST_CLASS_ID = 0 

# Giữ cố định độ cao Z cách mặt bàn 5cm để chỉ điểm (tránh quệt vào vật)
Z_CHI_DIEM = Z_DROP + 0.005  

def generate_grid(center_x, center_y, step, size=5):
    points = []
    offset = size // 2
    for i in range(-offset, offset + 1):
        for j in range(-offset, offset + 1):
            x = center_x + i * step
            y = center_y + j * step
            points.append((x, y))
    return points

def main():
    print("\n" + "="*55)
    print(" BẮT ĐẦU ĐÁNH GIÁ SAI SỐ - CHẾ ĐỘ BÁN TỰ ĐỘNG (LIVE HUD)")
    print("="*55)

    nhan = rtde_receive.RTDEReceiveInterface(ROBOT_IP)
    truyen = rtde_control.RTDEControlInterface(ROBOT_IP)
    
    # Bật show_cv_window=True để hiển thị giao diện tương tác
    vision = VisionPipelineAdapter(model_path="best.pt", show_cv_window=True) 
    
    grid_points = generate_grid(GRID_CENTER_X, GRID_CENTER_Y, GRID_STEP)
    results = []
    
    # Đưa robot về Home trước khi bắt đầu
    truyen.moveL(Home, speed_L, acceleration_L)
    
    # Các trạng thái của hệ thống
    STATE_MOVE_TO_POINT = 0
    STATE_WAIT_PLACE_OBJ = 1
    STATE_MEASURE = 2
    STATE_WAIT_REMOVE_OBJ = 3
    
    current_state = STATE_MOVE_TO_POINT
    point_idx = 0
    total_points = len(grid_points)
    
    print("\n[HỆ THỐNG] Đã sẵn sàng! Hãy thao tác trực tiếp trên cửa sổ Camera.")

    try:
        while True:
            # Liên tục cập nhật hình ảnh từ camera
            frame, objects = vision.get_data()
            if frame is None:
                continue
                
            target_X, target_Y = grid_points[point_idx] if point_idx < total_points else (0,0)

            # --- VẼ GIAO DIỆN HUD CHUNG ---
            cv2.putText(frame, f"TIEN TRINH: {point_idx + 1}/{total_points}", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

            # --- XỬ LÝ LOGIC THEO TRẠNG THÁI ---
            if current_state == STATE_MOVE_TO_POINT:
                cv2.putText(frame, "ROBOT DANG DI CHUYEN...", (10, 70), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.imshow(vision.window_name, frame)
                cv2.waitKey(1)
                
                # Di chuyển Robot (Chỉ trượt ngang trên mặt phẳng Z_CHI_DIEM)
                diem_chi_diem = [target_X, target_Y, Z_CHI_DIEM, 3.14, 0.0, 0.0]
                truyen.moveL(diem_chi_diem, speed_L, acceleration_L)
                
                current_state = STATE_WAIT_PLACE_OBJ

            elif current_state == STATE_WAIT_PLACE_OBJ:
                cv2.putText(frame, f"MOC: X={target_X:.3f}, Y={target_Y:.3f}", (10, 70), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.putText(frame, "-> DAT VAT DUOI TÂM ROBOT ROI BAM [SPACE]", (10, 110), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord(' '):
                    current_state = STATE_MEASURE

            elif current_state == STATE_MEASURE:
                cv2.putText(frame, "ROBOT DANG RUT VE HOME DE DO DAC...", (10, 70), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.imshow(vision.window_name, frame)
                cv2.waitKey(1)
                
                # Rút về Home
                truyen.moveL(Home, speed_L, acceleration_L)
                time.sleep(1.0) # Đợi rung động và Auto-Exposure ổn định
                
                # Lấy frame mới nhất sau khi đã ổn định
                for _ in range(3):
                    vision.get_data()
                fresh_frame, fresh_objects = vision.get_data()
                
                # Đo đạc
                detected_obj = next((obj for obj in fresh_objects if obj["class_id"] == TEST_CLASS_ID), None)
                if detected_obj is not None:
                    obs_pose = nhan.getActualTCPPose()
                    det_X, det_Y, det_Z = cam_point_to_base(detected_obj["point_cam"], obs_pose)
                    
                    e_x = det_X - target_X
                    e_y = det_Y - target_Y
                    results.append((target_X, target_Y, det_X, det_Y, e_x, e_y))
                    print(f"Điểm {point_idx+1}: Sai số X: {e_x*1000:.1f}mm, Y: {e_y*1000:.1f}mm")
                else:
                    print(f"Điểm {point_idx+1}: [CẢNH BÁO] Không nhận diện được vật!")
                
                current_state = STATE_WAIT_REMOVE_OBJ

            elif current_state == STATE_WAIT_REMOVE_OBJ:
                if len(results) > 0:
                    last_res = results[-1]
                    cv2.putText(frame, f"Sai so buoc truoc: X: {last_res[4]*1000:.1f}mm | Y: {last_res[5]*1000:.1f}mm", 
                                (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
                
                cv2.putText(frame, "-> NHAT VAT RA ROI BAM [SPACE] DI TIEP", (10, 110), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord(' '):
                    point_idx += 1
                    if point_idx >= total_points:
                        break # Hoàn thành
                    current_state = STATE_MOVE_TO_POINT

            # Thoát khẩn cấp
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\n[CẢNH BÁO] Đã ngắt ngang tiến trình!")
                break
                
            cv2.imshow(vision.window_name, frame)

    except KeyboardInterrupt:
        pass
    finally:
        truyen.moveL(Home, speed_L, acceleration_L)
        vision.close()
        cv2.destroyAllWindows()
        truyen.disconnect()
        nhan.disconnect()

    # --- XUẤT FILE EXCEL (.CSV) VÀ BÁO CÁO ---
    if not results:
        print("\nKhông thu thập được dữ liệu nào.")
        return

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"GridTest_Results_{timestamp}.csv"

    try:
        with open(filename, mode='w', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            writer.writerow(["Point", "Target_X (m)", "Target_Y (m)", "Detect_X (m)", "Detect_Y (m)", "Error_X (mm)", "Error_Y (mm)"])
            for i, r in enumerate(results):
                writer.writerow([i+1, r[0], r[1], r[2], r[3], r[4]*1000, r[5]*1000])
        print(f"\n✅ ĐÃ XUẤT FILE EXCEL: {filename}")
    except Exception as e:
        print(f"\n❌ Lỗi khi lưu file excel: {e}")

    errors_x = np.array([r[4] for r in results])
    errors_y = np.array([r[5] for r in results])
    
    print("\n" + "="*50)
    print(" BÁO CÁO THỐNG KÊ NHANH")
    print("="*50)
    print(f"  - MAE_X : {np.mean(np.abs(errors_x)) * 1000:.2f} mm")
    print(f"  - MAE_Y : {np.mean(np.abs(errors_y)) * 1000:.2f} mm")
    print(f"  - RMSE_X: {np.sqrt(np.mean(errors_x**2)) * 1000:.2f} mm")
    print(f"  - RMSE_Y: {np.sqrt(np.mean(errors_y**2)) * 1000:.2f} mm")
    print("="*50)

if __name__ == '__main__':
    main()