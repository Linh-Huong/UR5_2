import sys
import cv2
import math
import numpy as np
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QPushButton, QLabel, QRadioButton, 
                             QGroupBox, QTextEdit, QComboBox, QShortcut)
from PyQt5.QtCore import QThread, pyqtSignal, Qt
from PyQt5.QtGui import QImage, QPixmap, QKeySequence

# Import các module của bạn
import rtde_receive
import rtde_control
from vision_yolo import VisionSystem
import UR5_control 

class RobotVisionThread(QThread):
    # Các tín hiệu (Signals) để gửi dữ liệu lên giao diện
    update_frame = pyqtSignal(np.ndarray)
    update_pose = pyqtSignal(list)
    log_msg = pyqtSignal(str)
    
    def __init__(self):
        super().__init__()
        self._run_flag = True
        self.vision = None
        self.nhan = None
        self.truyen = None
        
        # Biến trạng thái do UI điều khiển
        self.do_init = False
        self.trigger_pick = False
        
    def run(self):
        while self._run_flag:
            # 1. Khởi tạo Robot và Camera khi người dùng bấm Start
            if self.do_init:
                try:
                    self.log_msg.emit("Khởi tạo hệ thống... Đang kết nối UR5 và RealSense.")
                    self.nhan = rtde_receive.RTDEReceiveInterface(UR5_control.ROBOT_IP)
                    self.truyen = rtde_control.RTDEControlInterface(UR5_control.ROBOT_IP)
                    self.vision = VisionSystem(model_path="best.pt")
                    
                    self.log_msg.emit("Đang đưa Robot về vị trí Home...")
                    self.truyen.moveL(UR5_control.Home, UR5_control.speed_L, UR5_control.acceleration_L)
                    self.log_msg.emit("Hệ thống Sẵn Sàng!")
                    self.do_init = False
                except Exception as e:
                    self.log_msg.emit(f"Lỗi khởi tạo: {e}")
                    self.do_init = False
                    continue

            # 2. Vòng lặp lấy hình ảnh và TCP Pose
            if self.vision is not None and self.nhan is not None:
                # Đọc tọa độ Base của Robot
                pose = self.nhan.getActualTCPPose()
                self.update_pose.emit(pose)
                
                # Đọc camera và YOLO
                frame, danh_sach_vat = self.vision.get_data()
                if frame is not None:
                    # Gửi frame lên UI
                    self.update_frame.emit(frame)
                    
                    # Xử lý lệnh gắp nếu có
                    if self.trigger_pick:
                        if not UR5_control.robot_is_running:
                            success = UR5_control.start_pick_cycle(self.nhan, self.truyen, self.vision, danh_sach_vat)
                            if success:
                                self.log_msg.emit("Bắt đầu chu trình gắp.")
                        else:
                            self.log_msg.emit("[Cảnh báo] Robot đang bận!")
                        self.trigger_pick = False

            # Nghỉ ngắn để nhường CPU
            self.msleep(30)
            
    def stop(self):
        self._run_flag = False
        if self.vision: self.vision.close()
        if self.truyen: self.truyen.disconnect()
        if self.nhan: self.nhan.disconnect()
        self.wait()

class ClickableLabel(QLabel):
    # Kế thừa QLabel để bắt sự kiện click trên khung hình video
    clicked = pyqtSignal(int, int)
    
    def mousePressEvent(self, event):
        self.clicked.emit(event.x(), event.y())

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("UR5 Pick & Place Control System")
        self.resize(1200, 800)
        
        # Thread chạy ngầm
        self.worker = RobotVisionThread()
        self.worker.update_frame.connect(self.display_frame)
        self.worker.update_pose.connect(self.display_pose)
        self.worker.log_msg.connect(self.append_log)
        self.worker.start()

        self.init_ui()

    def init_ui(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)

        # ====== CỘT TRÁI: BẢNG ĐIỀU KHIỂN ======
        # SỬA LỖI: Bọc Layout vào trong một QWidget để setFixedWidth
        left_widget = QWidget()
        left_widget.setFixedWidth(350)
        left_layout = QVBoxLayout(left_widget)
        
        # 1. Nút khởi động
        self.btn_start = QPushButton("BẬT HỆ THỐNG (Khởi động & Về Home)")
        self.btn_start.setMinimumHeight(50)
        self.btn_start.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold; font-size: 14px;")
        self.btn_start.clicked.connect(self.start_system)
        left_layout.addWidget(self.btn_start)

        # 2. Chế độ gắp
        group_mode = QGroupBox("CHẾ ĐỘ GẮP")
        mode_layout = QVBoxLayout()
        self.radio_auto = QRadioButton("1. Tự động gắp tất cả")
        self.radio_click = QRadioButton("2. Click chọn trên Camera")
        self.radio_class = QRadioButton("3. Gắp theo Class")
        self.radio_auto.setChecked(True)
        
        self.radio_auto.toggled.connect(self.change_mode)
        self.radio_click.toggled.connect(self.change_mode)
        self.radio_class.toggled.connect(self.change_mode)
        
        self.combo_class = QComboBox()
        for c_id, name in UR5_control.CLASS_NAMES.items():
            self.combo_class.addItem(f"{c_id}: {name.upper()}", c_id)
        self.combo_class.currentIndexChanged.connect(self.change_class)
        self.combo_class.setEnabled(False) # Chỉ bật khi chọn mode 3

        mode_layout.addWidget(self.radio_auto)
        mode_layout.addWidget(self.radio_click)
        mode_layout.addWidget(self.radio_class)
        mode_layout.addWidget(QLabel("Chọn linh kiện (cho Chế độ 3):"))
        mode_layout.addWidget(self.combo_class)
        group_mode.setLayout(mode_layout)
        left_layout.addWidget(group_mode)

        # 3. Thông số TCP Pose
        group_pose = QGroupBox("TỌA ĐỘ ROBOT (BASE)")
        pose_layout = QVBoxLayout()
        self.lbl_x = QLabel("X: 0.000 m")
        self.lbl_y = QLabel("Y: 0.000 m")
        self.lbl_z = QLabel("Z: 0.000 m")
        self.lbl_rx = QLabel("Rx: 0.000 rad")
        self.lbl_ry = QLabel("Ry: 0.000 rad")
        self.lbl_rz = QLabel("Rz: 0.000 rad")
        for lbl in (self.lbl_x, self.lbl_y, self.lbl_z, self.lbl_rx, self.lbl_ry, self.lbl_rz):
            lbl.setStyleSheet("font-size: 14px; font-weight: bold; color: blue;")
            pose_layout.addWidget(lbl)
        group_pose.setLayout(pose_layout)
        left_layout.addWidget(group_pose)

        # 4. Nút thực hiện gắp
        self.btn_pick = QPushButton("BẮT ĐẦU GẮP [SPACE]")
        self.btn_pick.setMinimumHeight(60)
        self.btn_pick.setStyleSheet("background-color: #2196F3; color: white; font-weight: bold; font-size: 16px;")
        self.btn_pick.clicked.connect(self.trigger_pick)
        left_layout.addWidget(self.btn_pick)

        # 5. Màn hình Log
        self.text_log = QTextEdit()
        self.text_log.setReadOnly(True)
        left_layout.addWidget(QLabel("Logs Hệ Thống:"))
        left_layout.addWidget(self.text_log)

        # Đưa khối bên trái vào layout chính
        main_layout.addWidget(left_widget)

        # ====== CỘT PHẢI: CAMERA DISPLAY ======
        right_layout = QVBoxLayout()
        self.video_label = ClickableLabel("Nhấn 'Bật hệ thống' để xem camera")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setStyleSheet("background-color: black; color: white; font-size: 16px;")
        self.video_label.clicked.connect(self.handle_video_click)
        right_layout.addWidget(self.video_label)
        
        # Đưa khối bên phải (camera) vào layout chính
        main_layout.addLayout(right_layout)
        self.shortcut_space = QShortcut(QKeySequence(Qt.Key_Space), self)
        self.shortcut_space.activated.connect(self.trigger_pick)

    def start_system(self):
        self.worker.do_init = True
        self.btn_start.setEnabled(False)
        self.btn_start.setText("HỆ THỐNG ĐANG CHẠY")
        
    def change_mode(self):
        if self.radio_auto.isChecked():
            UR5_control.PICK_MODE = 1
            self.combo_class.setEnabled(False)
        elif self.radio_click.isChecked():
            UR5_control.PICK_MODE = 2
            self.combo_class.setEnabled(False)
        elif self.radio_class.isChecked():
            UR5_control.PICK_MODE = 3
            self.combo_class.setEnabled(True)
            self.change_class() # Cập nhật class ID
        self.append_log(f"Đổi sang chế độ: {UR5_control.PICK_MODE}")

    def change_class(self):
        class_id = self.combo_class.currentData()
        UR5_control.SELECTED_CLASS_ID = class_id
        self.append_log(f"Đã chọn linh kiện: {UR5_control.CLASS_NAMES[class_id]}")

    def trigger_pick(self):
        self.worker.trigger_pick = True

    def handle_video_click(self, x, y):
        # Scale lại tọa độ click nếu kích thước label khác với kích thước thật của video
        label_w = self.video_label.width()
        label_h = self.video_label.height()
        
        # Giả định khung hình gốc từ RealSense là 1280x720
        real_w, real_h = 1280, 720 
        
        real_x = int((x / label_w) * real_w)
        real_y = int((y / label_h) * real_h)
        
        if self.worker.vision:
            self.worker.vision.set_click(real_x, real_y)
            if UR5_control.PICK_MODE == 2:
                self.append_log(f"Đã click chọn điểm ({real_x}, {real_y})")

    def display_frame(self, frame):
        # Scale khung hình để vừa với label
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = frame.shape
        bytes_per_line = ch * w
        convert_to_Qt_format = QImage(frame.data, w, h, bytes_per_line, QImage.Format_RGB888)
        p = convert_to_Qt_format.scaled(self.video_label.width(), self.video_label.height(), Qt.KeepAspectRatio)
        self.video_label.setPixmap(QPixmap.fromImage(p))

    def display_pose(self, pose):
        self.lbl_x.setText(f"X: {pose[0]:.4f} m")
        self.lbl_y.setText(f"Y: {pose[1]:.4f} m")
        self.lbl_z.setText(f"Z: {pose[2]:.4f} m")
        self.lbl_rx.setText(f"Rx: {pose[3]:.4f} rad")
        self.lbl_ry.setText(f"Ry: {pose[4]:.4f} rad")
        self.lbl_rz.setText(f"Rz: {pose[5]:.4f} rad")

    def append_log(self, text):
        self.text_log.append(text)
        self.text_log.verticalScrollBar().setValue(self.text_log.verticalScrollBar().maximum())
        
    # def keyPressEvent(self, event):
    #     if event.key() == Qt.Key_Space:
    #         self.trigger_pick()

    def closeEvent(self, event):
        self.append_log("Đang đóng kết nối hệ thống...")
        self.worker.stop()
        event.accept()

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())