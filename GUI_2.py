# -*- coding: utf-8 -*-
"""
UR5_gui.py — Giao diện người dùng cho hệ thống UR5 pick-and-place.

Đây KHÔNG viết lại logic điều khiển robot. File này chỉ bọc một lớp giao
diện Tkinter quanh các hàm/biến đã có sẵn trong UR5_control_2.py
(VisionPipelineAdapter, start_pick_cycle, pick_one_object, CLASS_NAMES...).

Cách chạy:
    python UR5_gui.py

Yêu cầu thêm ngoài các thư viện UR5_control_2.py đã cần:
    pip install pillow
"""

import sys
import io
import time
import queue
import threading
import traceback

import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk

import UR5_control_2 as ctrl  # module gốc: KHÔNG sửa logic, chỉ import và điều khiển qua đó


# =====================================================================
# BẢNG MÀU / FONT — theme tối hiện đại
# =====================================================================
BG        = "#0f1117"
PANEL_BG  = "#171a24"
PANEL_BG2 = "#1e2230"
BORDER    = "#2a2f3f"
TEXT      = "#e8e9ee"
MUTED     = "#8a8fa3"
ACCENT    = "#4f8ff7"
ACCENT_HV = "#6ea1ff"
SUCCESS   = "#30c48d"
DANGER    = "#e5484d"
DANGER_HV = "#f2666a"
WARN      = "#f5a524"

FONT_TITLE = ("Segoe UI", 26, "bold")
FONT_SUB   = ("Segoe UI", 11)
FONT_BASE  = ("Segoe UI", 10)
FONT_BOLD  = ("Segoe UI", 10, "bold")
FONT_H2    = ("Segoe UI", 12, "bold")
FONT_MONO  = ("Consolas", 9)


def styled_button(parent, text, command, bg=ACCENT, hover=ACCENT_HV, fg="white",
                   font=FONT_BOLD, pady=10, padx=14, disabled_bg="#3a3f4f"):
    """tk.Button phẳng, có hiệu ứng hover, giả 'bo góc' bằng padding lớn."""
    btn = tk.Button(
        parent, text=text, command=command, bg=bg, fg=fg, font=font,
        activebackground=hover, activeforeground=fg, relief=tk.FLAT,
        bd=0, cursor="hand2", padx=padx, pady=pady,
        disabledforeground="#6b7080",
    )
    btn._bg, btn._hover, btn._disabled_bg = bg, hover, disabled_bg

    def on_enter(e):
        if btn["state"] == tk.NORMAL:
            btn.config(bg=btn._hover)

    def on_leave(e):
        btn.config(bg=btn._bg if btn["state"] == tk.NORMAL else btn._disabled_bg)

    btn.bind("<Enter>", on_enter)
    btn.bind("<Leave>", on_leave)
    return btn


def set_btn_state(btn: tk.Button, enabled: bool):
    if enabled:
        btn.config(state=tk.NORMAL, bg=btn._bg)
    else:
        btn.config(state=tk.DISABLED, bg=btn._disabled_bg)


class QueueWriter(io.TextIOBase):
    """Chuyển print() của UR5_control_2 vào ô Log trên GUI (vẫn in ra console song song)."""
    def __init__(self, log_queue, also_stream=None):
        self.log_queue = log_queue
        self.also_stream = also_stream

    def write(self, s):
        if s and s != "\n":
            self.log_queue.put(s)
        if self.also_stream:
            self.also_stream.write(s)
        return len(s)

    def flush(self):
        if self.also_stream:
            self.also_stream.flush()


class UR5App:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("UR5 Pick & Place")
        self.root.geometry("1240x780")
        self.root.minsize(980, 620)
        self.root.configure(bg=BG)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self._setup_style()

        # ---- trạng thái kết nối / vòng lặp video ----
        self.nhan = None
        self.truyen = None
        self.vision = None
        self.capture_thread = None
        self.capture_running = False
        self.frame_lock = threading.Lock()
        self.latest_frame_bgr = None
        self.latest_objects = []
        self._render_info = None  # (scale, off_x, off_y, disp_w, disp_h)

        self.log_queue = queue.Queue()
        self._orig_stdout = sys.stdout

        self._build_start_screen()
        self._build_main_screen()

        self.start_frame.pack(fill=tk.BOTH, expand=True)
        self._poll_gui()

    def _setup_style(self):
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("TFrame", background=PANEL_BG)
        style.configure("TLabel", background=PANEL_BG, foreground=TEXT, font=FONT_BASE)
        style.configure("Muted.TLabel", background=PANEL_BG, foreground=MUTED, font=FONT_BASE)
        style.configure("TCombobox", fieldbackground=PANEL_BG2, background=PANEL_BG2,
                         foreground=TEXT, arrowcolor=TEXT)
        style.configure("TProgressbar", background=ACCENT, troughcolor=PANEL_BG2,
                         bordercolor=PANEL_BG2, lightcolor=ACCENT, darkcolor=ACCENT)

    # ===================================================================
    # MÀN HÌNH START
    # ===================================================================
    def _build_start_screen(self):
        self.start_frame = tk.Frame(self.root, bg=BG)

        center = tk.Frame(self.start_frame, bg=BG)
        center.place(relx=0.5, rely=0.44, anchor="center")

        tk.Label(center, text="🤖", font=("Segoe UI", 48), bg=BG, fg=ACCENT).pack()
        tk.Label(center, text="UR5 PICK & PLACE", font=FONT_TITLE, bg=BG, fg=TEXT).pack(pady=(4, 0))
        tk.Label(center, text="Hệ thống gắp vật bằng thị giác máy tính",
                 font=FONT_SUB, bg=BG, fg=MUTED).pack(pady=(2, 28))

        self.btn_start = styled_button(
            center, "▶   KHỞI ĐỘNG HỆ THỐNG", self.start_system,
            bg=ACCENT, hover=ACCENT_HV, font=("Segoe UI", 13, "bold"), pady=14, padx=34,
        )
        self.btn_start.pack()

        self.start_progress = ttk.Progressbar(center, mode="indeterminate", length=340)
        self.start_status = tk.Label(center, text="", font=FONT_BASE, bg=BG, fg=MUTED)
        self.start_status.pack(pady=(18, 0))

        footer = tk.Label(self.start_frame, text="UR5 · RealSense D435 · YOLO11-Seg · RTDE",
                           font=("Segoe UI", 9), bg=BG, fg="#4a4f5f")
        footer.place(relx=0.5, rely=0.97, anchor="s")

    def start_system(self):
        set_btn_state(self.btn_start, False)
        self.start_status.config(text="Đang kết nối tới robot và camera...", fg=MUTED)
        self.start_progress.pack(pady=(14, 0))
        self.start_progress.start(12)
        threading.Thread(target=self._connect_worker, daemon=True).start()

    def _connect_worker(self):
        try:
            self.root.after(0, lambda: self.start_status.config(text="Đang kết nối RTDE tới robot..."))
            nhan = ctrl.rtde_receive.RTDEReceiveInterface(ctrl.ROBOT_IP)
            truyen = ctrl.rtde_control.RTDEControlInterface(ctrl.ROBOT_IP)

            self.root.after(0, lambda: self.start_status.config(text="Đang khởi tạo camera + pipeline vision..."))
            vision = ctrl.VisionPipelineAdapter(model_path="best.pt", show_cv_window=False)
        except Exception as e:
            err = str(e)
            traceback.print_exc()
            self.root.after(0, lambda: self._connect_failed(err))
            return

        self.nhan, self.truyen, self.vision = nhan, truyen, vision
        sys.stdout = QueueWriter(self.log_queue, also_stream=self._orig_stdout)

        try:
            self.root.after(0, lambda: self.start_status.config(text="Đưa robot về vị trí Home..."))
            truyen.moveL(ctrl.Home, ctrl.speed_L, ctrl.acceleration_L)
        except Exception as e:
            self._log_system(f"[CẢNH BÁO] Không về được Home: {e}")

        self.capture_running = True
        self.capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.capture_thread.start()

        self.root.after(0, self._connect_success)

    def _connect_failed(self, err_text):
        self.start_progress.stop()
        self.start_progress.pack_forget()
        self.start_status.config(text=f"⚠ Kết nối thất bại: {err_text}", fg=DANGER)
        set_btn_state(self.btn_start, True)

    def _connect_success(self):
        self.start_progress.stop()
        self.start_progress.pack_forget()
        self.start_frame.pack_forget()
        self.main_frame.pack(fill=tk.BOTH, expand=True)
        self._on_connected()

    # ===================================================================
    # MÀN HÌNH CHÍNH (DASHBOARD)
    # ===================================================================
    def _build_main_screen(self):
        self.main_frame = tk.Frame(self.root, bg=BG)

        topbar = tk.Frame(self.main_frame, bg=PANEL_BG, height=52)
        topbar.pack(fill=tk.X, side=tk.TOP)
        topbar.pack_propagate(False)
        tk.Label(topbar, text="🤖  UR5 PICK & PLACE", font=FONT_H2, bg=PANEL_BG, fg=TEXT).pack(
            side=tk.LEFT, padx=16)

        right_status = tk.Frame(topbar, bg=PANEL_BG)
        right_status.pack(side=tk.RIGHT, padx=16)
        self.lbl_conn = tk.Label(right_status, text="●  Đã kết nối", font=FONT_BOLD, bg=PANEL_BG, fg=SUCCESS)
        self.lbl_conn.pack(side=tk.LEFT, padx=10)
        self.lbl_robot_state = tk.Label(right_status, text="Robot: Sẵn sàng", font=FONT_BOLD, bg=PANEL_BG, fg=SUCCESS)
        self.lbl_robot_state.pack(side=tk.LEFT, padx=10)
        self.btn_disconnect_top = styled_button(
            right_status, "Ngắt kết nối", self.disconnect, bg="#3a3f4f", hover="#4a4f60",
            font=FONT_BASE, pady=6, padx=12,
        )
        self.btn_disconnect_top.pack(side=tk.LEFT, padx=(10, 0))

        body = tk.Frame(self.main_frame, bg=BG)
        body.pack(fill=tk.BOTH, expand=True, padx=14, pady=14)

        # ---- video (trái) ----
        left = tk.Frame(body, bg=PANEL_BG, highlightbackground=BORDER, highlightthickness=1)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.video_canvas = tk.Canvas(left, bg="#000000", highlightthickness=0)
        self.video_canvas.pack(fill=tk.BOTH, expand=True, padx=2, pady=2)
        self.video_canvas.bind("<Button-1>", self._on_video_click)
        self._canvas_img_id = self.video_canvas.create_image(0, 0, anchor="center")

        stat = tk.Frame(left, bg=PANEL_BG)
        stat.pack(fill=tk.X, padx=12, pady=(0, 10))
        self.lbl_count = tk.Label(stat, text="Phát hiện: 0 vật", font=FONT_BASE, bg=PANEL_BG, fg=MUTED)
        self.lbl_count.pack(side=tk.LEFT)
        self.lbl_mode_hint = tk.Label(stat, text="", font=FONT_BASE, bg=PANEL_BG, fg=ACCENT)
        self.lbl_mode_hint.pack(side=tk.RIGHT)

        # ---- sidebar (phải) ----
        right = tk.Frame(body, bg=BG, width=320)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=(14, 0))
        right.pack_propagate(False)

        card_mode = self._make_card(right, "CHẾ ĐỘ GẮP")
        seg_row = tk.Frame(card_mode, bg=PANEL_BG)
        seg_row.pack(fill=tk.X, pady=(4, 10))
        self.mode_buttons = {}
        for val, text in [(1, "Tự động"), (2, "Click chọn"), (3, "Theo class")]:
            b = tk.Button(
                seg_row, text=text, font=FONT_BASE, relief=tk.FLAT, bd=0, cursor="hand2",
                command=lambda v=val: self._set_mode(v), padx=6, pady=8,
            )
            b.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
            self.mode_buttons[val] = b

        self.class_row = tk.Frame(card_mode, bg=PANEL_BG)
        tk.Label(self.class_row, text="Class cần gắp", font=FONT_BASE, bg=PANEL_BG, fg=MUTED).pack(anchor="w")
        chip_row = tk.Frame(self.class_row, bg=PANEL_BG)
        chip_row.pack(fill=tk.X, pady=(6, 0))
        self.class_buttons = {}
        for cid, name in ctrl.CLASS_NAMES.items():
            b = tk.Button(
                chip_row, text=name, font=FONT_BASE, relief=tk.FLAT, bd=0, cursor="hand2",
                command=lambda c=cid: self._set_class(c), padx=8, pady=6,
            )
            b.grid(row=cid // 2, column=cid % 2, sticky="ew", padx=2, pady=2)
            chip_row.grid_columnconfigure(cid % 2, weight=1)
            self.class_buttons[cid] = b

        self._set_mode(1, log=False)

        card_action = self._make_card(right, "THAO TÁC")
        self.btn_home = styled_button(card_action, "⌂   Về vị trí Home", self.go_home,
                                       bg="#3a3f4f", hover="#4a4f60")
        self.btn_home.pack(fill=tk.X, pady=3)
        self.btn_pick = styled_button(card_action, "▶   GẮP  (Space)", self.trigger_pick,
                                       bg=ACCENT, hover=ACCENT_HV)
        self.btn_pick.pack(fill=tk.X, pady=3)
        self.btn_estop = styled_button(card_action, "⛔   DỪNG KHẨN CẤP", self.emergency_stop,
                                        bg=DANGER, hover=DANGER_HV)
        self.btn_estop.pack(fill=tk.X, pady=(10, 3), ipady=4)

        card_log = self._make_card(right, "NHẬT KÝ HỆ THỐNG", expand=True)
        self.log_text = tk.Text(card_log, height=10, wrap="word", state=tk.DISABLED,
                                 bg="#0b0d12", fg="#8be08b", insertbackground="#8be08b",
                                 font=FONT_MONO, relief=tk.FLAT, bd=0, padx=8, pady=6)
        self.log_text.pack(fill=tk.BOTH, expand=True)

        hint = "Phím tắt: m = đổi chế độ · [ ] = đổi class · Space = gắp · q = thoát"
        tk.Label(right, text=hint, font=("Segoe UI", 8), bg=BG, fg="#565b6b",
                 wraplength=310, justify=tk.LEFT).pack(anchor="w", pady=(8, 0))

        self.root.bind("<space>", lambda e: self.trigger_pick())
        self.root.bind("m", lambda e: self._cycle_mode())
        self.root.bind("[", lambda e: self._cycle_class(-1))
        self.root.bind("]", lambda e: self._cycle_class(1))
        self.root.bind("q", lambda e: self.on_close())

    def _make_card(self, parent, title, expand=False):
        outer = tk.Frame(parent, bg=PANEL_BG, highlightbackground=BORDER, highlightthickness=1)
        outer.pack(fill=tk.BOTH if expand else tk.X, expand=expand, pady=(0, 12))
        tk.Label(outer, text=title, font=("Segoe UI", 9, "bold"), bg=PANEL_BG, fg=MUTED).pack(
            anchor="w", padx=12, pady=(10, 4))
        inner = tk.Frame(outer, bg=PANEL_BG)
        inner.pack(fill=tk.BOTH if expand else tk.X, expand=expand, padx=12, pady=(0, 12))
        return inner

    # -----------------------------------------------------------------
    # CHẾ ĐỘ / CLASS (segmented buttons kiểu "chip")
    # -----------------------------------------------------------------
    def _paint_chip(self, btn, selected):
        if selected:
            btn.config(bg=ACCENT, fg="white", activebackground=ACCENT_HV)
        else:
            btn.config(bg=PANEL_BG2, fg=MUTED, activebackground=BORDER)

    def _set_mode(self, val, log=True):
        ctrl.PICK_MODE = val
        for v, b in self.mode_buttons.items():
            self._paint_chip(b, v == val)
        if val == 3:
            self.class_row.pack(fill=tk.X, pady=(6, 0))
            if ctrl.SELECTED_CLASS_ID is None and ctrl.CLASS_NAMES:
                self._set_class(sorted(ctrl.CLASS_NAMES.keys())[0], log=False)
        else:
            self.class_row.pack_forget()
        hints = {1: "MODE: Tự động — gắp hết vật trên bàn",
                 2: "MODE: Click chọn — bấm vào vật trên video",
                 3: "MODE: Theo class — chỉ gắp class đã chọn"}
        self.lbl_mode_hint.config(text=hints[val])
        if log:
            names = {1: "Tự động", 2: "Click chọn", 3: "Theo class"}
            self._log_system(f"[GUI] Chuyển sang MODE {val} - {names[val]}.")

    def _set_class(self, class_id, log=True):
        ctrl.SELECTED_CLASS_ID = class_id
        for cid, b in self.class_buttons.items():
            self._paint_chip(b, cid == class_id)
        if log:
            self._log_system(f"[GUI] Đã chọn class: {class_id} ({ctrl.CLASS_NAMES.get(class_id)}).")

    def _cycle_mode(self):
        new_mode = ctrl.PICK_MODE + 1 if ctrl.PICK_MODE < 3 else 1
        self._set_mode(new_mode)

    def _cycle_class(self, direction):
        if ctrl.PICK_MODE != 3:
            return
        ids = sorted(ctrl.CLASS_NAMES.keys())
        if ctrl.SELECTED_CLASS_ID is None:
            new_id = ids[0] if direction > 0 else ids[-1]
        else:
            idx = ids.index(ctrl.SELECTED_CLASS_ID)
            new_id = ids[(idx + direction) % len(ids)]
        self._set_class(new_id)

    # -----------------------------------------------------------------
    # KẾT NỐI
    # -----------------------------------------------------------------
    def _on_connected(self):
        set_btn_state(self.btn_start, True)
        self._log_system("Hệ thống sẵn sàng.")

    def disconnect(self):
        self.capture_running = False
        time.sleep(0.15)
        for fn in (
            lambda: self.vision.close() if self.vision else None,
            lambda: self.truyen.disconnect() if self.truyen else None,
            lambda: self.nhan.disconnect() if self.nhan else None,
        ):
            try:
                fn()
            except Exception:
                pass
        sys.stdout = self._orig_stdout
        self.nhan = self.truyen = self.vision = None

        self.main_frame.pack_forget()
        self.start_frame.pack(fill=tk.BOTH, expand=True)
        self.start_status.config(text="Đã ngắt kết nối.", fg=MUTED)
        set_btn_state(self.btn_start, True)

    def on_close(self):
        if self.nhan or self.truyen or self.vision:
            try:
                self.disconnect()
            except Exception:
                pass
        self.root.destroy()

    # -----------------------------------------------------------------
    # VÒNG LẶP CAMERA (thread nền — KHÔNG đụng Tkinter widget ở đây)
    # -----------------------------------------------------------------
    def _capture_loop(self):
        while self.capture_running:
            try:
                frame, objects = self.vision.get_data()
            except Exception as e:
                self._log_system(f"[LỖI] Đọc camera: {e}")
                time.sleep(0.2)
                continue
            if frame is not None:
                with self.frame_lock:
                    self.latest_frame_bgr = frame
                    self.latest_objects = objects
            time.sleep(0.01)

    # -----------------------------------------------------------------
    # VÒNG LẶP CẬP NHẬT GIAO DIỆN (main thread)
    # -----------------------------------------------------------------
    def _poll_gui(self):
        if self.vision is not None:
            with self.frame_lock:
                frame = None if self.latest_frame_bgr is None else self.latest_frame_bgr.copy()
                objects = list(self.latest_objects)
            if frame is not None:
                self._render_frame(frame)
                self.lbl_count.config(text=f"Phát hiện: {len(objects)} vật")

            if ctrl.robot_is_running:
                self.lbl_robot_state.config(text="Robot: ĐANG GẮP...", fg=DANGER)
            else:
                self.lbl_robot_state.config(text="Robot: Sẵn sàng", fg=SUCCESS)

        drained = False
        while True:
            try:
                msg = self.log_queue.get_nowait()
            except queue.Empty:
                break
            drained = True
            self.log_text.config(state=tk.NORMAL)
            self.log_text.insert(tk.END, msg)
            self.log_text.config(state=tk.DISABLED)
        if drained:
            self.log_text.see(tk.END)

        self.root.after(33, self._poll_gui)

    def _render_frame(self, frame_bgr):
        canvas = self.video_canvas
        cw, ch = canvas.winfo_width(), canvas.winfo_height()
        if cw < 10 or ch < 10:
            return  # canvas chưa được vẽ (chưa có kích thước thật)

        h, w = frame_bgr.shape[:2]
        scale = min(cw / w, ch / h)
        disp_w, disp_h = max(1, int(w * scale)), max(1, int(h * scale))
        resized = cv2.resize(frame_bgr, (disp_w, disp_h))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        photo = ImageTk.PhotoImage(image=Image.fromarray(rgb))

        cx, cy = cw // 2, ch // 2
        canvas.coords(self._canvas_img_id, cx, cy)
        canvas.itemconfig(self._canvas_img_id, image=photo)
        canvas.image = photo  # giữ tham chiếu, tránh bị garbage-collect

        off_x = cx - disp_w // 2
        off_y = cy - disp_h // 2
        self._render_info = (scale, off_x, off_y, disp_w, disp_h)

    # -----------------------------------------------------------------
    # SỰ KIỆN NGƯỜI DÙNG
    # -----------------------------------------------------------------
    def _on_video_click(self, event):
        if self.vision is None or ctrl.PICK_MODE != 2 or self._render_info is None:
            return
        scale, off_x, off_y, disp_w, disp_h = self._render_info
        ix, iy = event.x - off_x, event.y - off_y
        if not (0 <= ix < disp_w and 0 <= iy < disp_h):
            return  # click rơi vào phần viền đen, bỏ qua
        orig_x, orig_y = int(ix / scale), int(iy / scale)
        self.vision.last_click = (orig_x, orig_y)
        self._log_system(f"[GUI] Đã click chọn điểm ({orig_x}, {orig_y}).")

    def trigger_pick(self):
        if self.vision is None:
            return
        if ctrl.robot_is_running:
            self._log_system("[CẢNH BÁO] Robot đang bận, xin đừng hối!")
            return
        with self.frame_lock:
            objects = list(self.latest_objects)
        ctrl.start_pick_cycle(self.nhan, self.truyen, self.vision, objects)

    def go_home(self):
        if self.truyen is None:
            return
        threading.Thread(target=self._go_home_worker, daemon=True).start()

    def _go_home_worker(self):
        try:
            self._log_system("Đang di chuyển về Home...")
            self.truyen.moveL(ctrl.Home, ctrl.speed_L, ctrl.acceleration_L)
        except Exception as e:
            self._log_system(f"[LỖI] Không về được Home: {e}")

    def emergency_stop(self):
        """Yêu cầu robot dừng chuyển động ngay. KHÔNG thay thế nút dừng khẩn
        cấp vật lý trên tủ điều khiển UR5 — luôn ưu tiên nút cứng nếu có
        nguy hiểm thực sự."""
        if self.truyen is None:
            return
        try:
            self.truyen.stopL(2.0)
            self.truyen.stopJ(2.0)
            self._log_system("[HỆ THỐNG] Đã gửi lệnh DỪNG KHẨN CẤP tới robot.")
        except Exception as e:
            self._log_system(f"[LỖI] Không gửi được lệnh dừng: {e}")
        finally:
            ctrl.robot_is_running = False

    def _log_system(self, text):
        self.log_queue.put(text.rstrip("\n") + "\n")


def main():
    root = tk.Tk()
    UR5App(root)
    root.mainloop()


if __name__ == "__main__":
    main()