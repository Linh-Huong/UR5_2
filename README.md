# Hệ thống Robot UR5 Phân loại Linh kiện Điện tử 

Dự án này ứng dụng thị giác máy tính (Machine Vision) để tự động hóa quá trình nhận diện, tính toán tọa độ và điều khiển cánh tay robot UR5 gắp/thả các linh kiện điện tử trên dây chuyền.

## 🎥 Demo
https://youtu.be/X1tkdIKsaHw?si=3jnxf3ERcFtmgb3I 

## 🛠 Công nghệ & Thư viện (Tech Stack)
- **Phần cứng:** Cánh tay robot tự động UR5.
- **Ngôn ngữ lập trình:** Python 3.11.
- **Trí tuệ nhân tạo & Xử lý ảnh:** OpenCV, PyTorch, kiến trúc YOLO.
- **Quản lý Dataset:** Sử dụng Roboflow để thu thập, gán nhãn (ví dụ: class `battery`) và quản lý tập dữ liệu hình ảnh linh kiện.
- **Điều khiển Robot:** Tích hợp thư viện `ur-rtde` để giao tiếp, truyền nhận tọa độ và lập trình kịch bản chuyển động cho robot.
