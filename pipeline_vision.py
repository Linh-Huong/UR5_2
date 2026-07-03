import json
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Iterable
from collections import deque
import cv2
import numpy as np
from skimage.morphology import skeletonize

# =====================================================================
# 1. CONFIGURATION MODULE (Chứa cấu hình hệ thống)
# =====================================================================

@dataclass
class CameraConfig:
    width: int = 1280
    height: int = 720
    fps: int = 30
    crop_size: int = 1280
    depth_min_m: float = 0.10  # Đã nới lỏng khoảng cách
    depth_max_m: float = 0.50  # Đã nới lỏng khoảng cách
    enable_depth_filters: bool = True  # Bật bộ lọc phần cứng của RealSense


@dataclass
class SegmentationConfig:
    model_path: Path = Path("best.pt")
    confidence: float = 0.85
    roi: Optional[Tuple[int, int, int, int]] = None


@dataclass
class PointCloudConfig:
    sampling_step: int = 1
    erosion_px: int = 2
    plane_sample_step: int = 250
    ransac_distance_m: float = 0.01
    ransac_iterations: int = 50
    voxel_size_m: float = 0.0005
    radius_outlier_m: float = 0.003
    radius_min_neighbors: int = 10
    apply_voxel_downsample: bool = True
    apply_radius_outlier: bool = True


@dataclass
class OutputConfig:
    output_dir: Path = Path("Output_vision")
    save_overlay: bool = True
    save_masks: bool = True
    save_pointcloud: bool = True
    save_json: bool = True


@dataclass
class VisionConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    pointcloud: PointCloudConfig = field(default_factory=PointCloudConfig)
    output: OutputConfig = field(default_factory=OutputConfig)


# =====================================================================
# 2. TRACKING MODULE (Làm mượt tọa độ & chống nhảy góc 180 độ)
# =====================================================================

class PoseTracker:
    """Bộ lọc Exponential Moving Average (EMA) để giữ ổn định Pose qua các frame."""
    def __init__(self, alpha: float = 0.4):
        self.alpha = alpha  # Hệ số làm mượt (càng nhỏ càng mượt nhưng trễ hơn)
        self.tracks = {}

    def update(self, track_id: str, x: float, y: float, z: float, yaw: float) -> Tuple[float, float, float, float]:
        if track_id not in self.tracks:
            self.tracks[track_id] = {'x': x, 'y': y, 'z': z, 'yaw': yaw}
            return x, y, z, yaw

        prev = self.tracks[track_id]

        # Xử lý nhảy góc (Continuity) - Đảm bảo góc xoay luôn đi con đường ngắn nhất
        while yaw - prev['yaw'] > 90:
            yaw -= 180
        while yaw - prev['yaw'] < -90:
            yaw += 180

        # Áp dụng bộ lọc EMA
        new_x = self.alpha * x + (1 - self.alpha) * prev['x']
        new_y = self.alpha * y + (1 - self.alpha) * prev['y']
        new_z = self.alpha * z + (1 - self.alpha) * prev['z']
        new_yaw = self.alpha * yaw + (1 - self.alpha) * prev['yaw']

        self.tracks[track_id] = {'x': new_x, 'y': new_y, 'z': new_z, 'yaw': new_yaw}
        return new_x, new_y, new_z, new_yaw

    def get_last(self, track_id: str) -> Optional[dict]:
        return self.tracks.get(track_id)


# =====================================================================
# 3. YOLO SEGMENTATION MODULE
# =====================================================================

@dataclass
class InstanceMask:
    index: int
    class_id: int
    class_name: str
    confidence: float
    mask: np.ndarray
    box_xyxy: Tuple[int, int, int, int]
    centroid_xy: Tuple[int, int]


@dataclass
class SegmentationResult:
    binary_mask: np.ndarray
    instances: List[InstanceMask]
    overlay_bgr: np.ndarray
    raw_result: object


class YOLOSegmenter:
    def __init__(self, model_path: Path | str, confidence: float = 0.80):
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("Thiếu ultralytics. Cài bằng: pip install ultralytics") from exc

        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Không tìm thấy YOLO model: {self.model_path}")
        self.model = YOLO(str(self.model_path))
        self.confidence = confidence
        self.names: Dict[int, str] = self.model.names

    def predict(self, image_bgr: np.ndarray, roi: Optional[Tuple[int, int, int, int]] = None) -> SegmentationResult:
        img_h, img_w = image_bgr.shape[:2]

        if roi is not None:
            x1, y1, x2, y2 = map(int, roi)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(img_w, x2), min(img_h, y2)
            region = image_bgr[y1:y2, x1:x2].copy()
            offset = (x1, y1)
        else:
            region = image_bgr.copy()
            offset = (0, 0)

        if region.shape[0] < 32 or region.shape[1] < 32:
            return SegmentationResult(np.zeros((img_h, img_w), np.uint8), [], image_bgr.copy(), None)

        results = self.model.predict(region, conf=self.confidence, verbose=False)
        result = results[0] if results else None

        binary_mask = np.zeros((img_h, img_w), dtype=np.uint8)
        overlay = image_bgr.copy()
        instances: List[InstanceMask] = []

        if result is None or result.masks is None or result.boxes is None:
            return SegmentationResult(binary_mask, instances, overlay, result)

        masks = result.masks.data.cpu().numpy()
        boxes = result.boxes.data.cpu().numpy()
        proc_h, proc_w = region.shape[:2]
        ox, oy = offset

        colors = [
            (255, 100, 0), (0, 200, 255), (0, 255, 100), (180, 0, 255),
            (255, 0, 180), (0, 140, 255), (255, 220, 0), (0, 255, 200),
        ]

        for idx, (mask, box) in enumerate(zip(masks, boxes)):
            x1b, y1b, x2b, y2b, conf, cls = box
            class_id = int(cls)
            class_name = str(self.names.get(class_id, f"class{class_id}")).lower()
            mask_resized = cv2.resize(mask, (proc_w, proc_h), interpolation=cv2.INTER_LINEAR)
            mask_bool = mask_resized > 0.5

            full_mask_bool = np.zeros((img_h, img_w), dtype=bool)
            full_mask_bool[oy:oy + proc_h, ox:ox + proc_w] = mask_bool
            inst_mask = np.zeros((img_h, img_w), dtype=np.uint8)
            
            inst_mask[full_mask_bool] = 255
            binary_mask[full_mask_bool] = 255

            moments = cv2.moments(inst_mask)
            if moments["m00"] > 0:
                cx = int(moments["m10"] / moments["m00"])
                cy = int(moments["m01"] / moments["m00"])
            else:
                cx, cy = int((x1b + x2b) / 2 + ox), int((y1b + y2b) / 2 + oy)

            color = np.array(colors[idx % len(colors)], dtype=np.float32)
            overlay[full_mask_bool] = (overlay[full_mask_bool] * 0.55 + color * 0.45).astype(np.uint8)

            box_xyxy = (int(x1b + ox), int(y1b + oy), int(x2b + ox), int(y2b + oy))
            cv2.rectangle(overlay, box_xyxy[:2], box_xyxy[2:], tuple(int(c) for c in color.tolist()), 2)
            cv2.circle(overlay, (cx, cy), 5, (255, 255, 255), -1)
            cv2.putText(overlay, f"{class_name}-{idx} {conf:.2f}", (cx + 7, cy - 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

            instances.append(InstanceMask(
                index=idx,
                class_id=class_id,
                class_name=class_name,
                confidence=float(conf),
                mask=inst_mask,
                box_xyxy=box_xyxy,
                centroid_xy=(cx, cy),
            ))

        return SegmentationResult(binary_mask, instances, overlay, result)


# =====================================================================
# 4. CAMERA MODULE
# =====================================================================

@dataclass
class RealSenseFrame:
    color_frame: object
    depth_frame: object
    color_bgr_full: np.ndarray
    color_bgr_crop: np.ndarray
    crop_x_offset: int
    depth_intrinsics: object
    color_intrinsics: object
    depth_scale: float


class RealSenseReader:
    def __init__(self, cfg: CameraConfig):
        self.cfg = cfg
        self.rs = None
        self.pipeline = None
        self.align = None
        self.pc = None
        self.spatial_filter = None
        self.temporal_filter = None
        self.hole_filling = None
        self.depth_scale = 0.001

    def start(self) -> None:
        try:
            import pyrealsense2 as rs
        except ImportError as exc:
            raise RuntimeError("pyrealsense2 chưa được cài. Cài librealsense/pyrealsense2 trước khi chạy camera.") from exc

        self.rs = rs
        self.pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.depth, self.cfg.width, self.cfg.height, rs.format.z16, self.cfg.fps)
        config.enable_stream(rs.stream.color, self.cfg.width, self.cfg.height, rs.format.bgr8, self.cfg.fps)
        profile = self.pipeline.start(config)
        self.align = rs.align(rs.stream.color)
        self.pc = rs.pointcloud()

        sensor = profile.get_device().first_depth_sensor()
        self.depth_scale = float(sensor.get_depth_scale())

        self.spatial_filter = rs.spatial_filter()
        self.spatial_filter.set_option(rs.option.filter_magnitude, 2)
        self.spatial_filter.set_option(rs.option.filter_smooth_alpha, 0.5)
        self.spatial_filter.set_option(rs.option.filter_smooth_delta, 20)

        self.temporal_filter = rs.temporal_filter()
        self.temporal_filter.set_option(rs.option.filter_smooth_alpha, 0.4)
        self.temporal_filter.set_option(rs.option.filter_smooth_delta, 20)

        self.hole_filling = rs.hole_filling_filter()
        self.hole_filling.set_option(rs.option.holes_fill, 1)

    def stop(self) -> None:
        if self.pipeline is not None:
            self.pipeline.stop()
            self.pipeline = None

    def _apply_depth_filters(self, depth_frame):
        if not self.cfg.enable_depth_filters:
            return depth_frame
        depth_frame = self.spatial_filter.process(depth_frame)
        depth_frame = self.temporal_filter.process(depth_frame)
        depth_frame = self.hole_filling.process(depth_frame)
        return depth_frame

    def read(self, timeout_ms: int = 5000) -> RealSenseFrame:
        if self.pipeline is None:
            raise RuntimeError("Camera chưa start().")

        frames = self.pipeline.wait_for_frames(timeout_ms=timeout_ms)
        aligned = self.align.process(frames)
        depth_frame = aligned.get_depth_frame()
        color_frame = aligned.get_color_frame()
        
        if not depth_frame or not color_frame:
            raise RuntimeError("Không lấy được aligned depth/color frame.")

        depth_frame = self._apply_depth_filters(depth_frame)
        color_bgr_full = np.asanyarray(color_frame.get_data())
        h, w = color_bgr_full.shape[:2]
        crop = self.cfg.crop_size
        
        if crop >= w:
            x0 = 0
            color_bgr_crop = color_bgr_full.copy()
        else:
            x0 = (w - crop) // 2
            color_bgr_crop = color_bgr_full[0:crop, x0:x0 + crop].copy()

        depth_profile = depth_frame.profile.as_video_stream_profile()
        color_profile = color_frame.profile.as_video_stream_profile()

        return RealSenseFrame(
            color_frame=color_frame,
            depth_frame=depth_frame,
            color_bgr_full=color_bgr_full,
            color_bgr_crop=color_bgr_crop,
            crop_x_offset=x0,
            depth_intrinsics=depth_profile.intrinsics,
            color_intrinsics=color_profile.intrinsics,
            depth_scale=self.depth_scale,
        )

    @staticmethod
    def draw_center_axes(image_bgr: np.ndarray) -> np.ndarray:
        out = image_bgr.copy()
        h, w = out.shape[:2]
        cx, cy = w // 2, h // 2
        cv2.line(out, (0, cy), (w, cy), (0, 0, 220), 1)
        cv2.line(out, (cx, 0), (cx, h), (0, 220, 0), 1)
        cv2.circle(out, (cx, cy), 5, (0, 215, 255), -1)
        return out


# =====================================================================
# 5. POSE ESTIMATION (Chuyển sang dùng PCA)
# =====================================================================

@dataclass
class PoseResult:
    position_transformed_m: np.ndarray
    position_camera_m: np.ndarray
    rotation_transformed: np.ndarray
    rotation_camera: np.ndarray
    euler_zyx_deg: np.ndarray
    jaw_direction_transformed: np.ndarray


def euler_zyx_from_rotation(R: np.ndarray) -> np.ndarray:
    sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    if sy > 1e-6:
        roll = np.degrees(np.arctan2(R[2, 1], R[2, 2]))
        pitch = np.degrees(np.arctan2(-R[2, 0], sy))
        yaw = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    else:
        roll = np.degrees(np.arctan2(-R[1, 2], R[1, 1]))
        pitch = np.degrees(np.arctan2(-R[2, 0], sy))
        yaw = 0.0
    return np.array([yaw, pitch, roll], dtype=float)


def compute_yaw_from_pca(mask_uint8: np.ndarray) -> float:
    """Tính toán góc xoay dựa trên trục chính trị riêng (PCA) của mask."""
    pts = np.column_stack(np.where(mask_uint8 > 0))
    if len(pts) < 5:
        return 0.0
    
    # pts mang dạng (y, x). Chuyển thành (x, y) để tính toán PCA hệ tọa độ Descartes
    pts_xy = np.column_stack((pts[:, 1], pts[:, 0]))
    mean, eigenvectors = cv2.PCACompute(pts_xy.astype(np.float32), mean=None)
    
    # Vector chỉ hướng của trục có phương sai lớn nhất
    v = eigenvectors[0]
    yaw_rad = np.arctan2(v[1], v[0])
    return float(np.degrees(yaw_rad))


def draw_pca_line(image_bgr: np.ndarray, mask_uint8: np.ndarray, label: str = "") -> np.ndarray:
    """Vẽ trục PCA lên ảnh hiển thị."""
    out = image_bgr.copy()
    pts = np.column_stack(np.where(mask_uint8 > 0))
    if len(pts) < 5:
        return out
        
    pts_xy = np.column_stack((pts[:, 1], pts[:, 0]))
    mean, eigenvectors = cv2.PCACompute(pts_xy.astype(np.float32), mean=None)
    
    center = (int(mean[0, 0]), int(mean[0, 1]))
    vec = eigenvectors[0]
    
    scale = 40  # Độ dài hiển thị của trục
    pt1 = (int(center[0] - vec[0] * scale), int(center[1] - vec[1] * scale))
    pt2 = (int(center[0] + vec[0] * scale), int(center[1] + vec[1] * scale))
    
    cv2.line(out, pt1, pt2, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.circle(out, center, 4, (0, 0, 255), -1)
    cv2.putText(out, label, (center[0] + 7, center[1] - 7),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    return out


def compute_vision_pose(
    center_3d: np.ndarray,
    yaw_deg: float,
    rotation_table: Optional[np.ndarray] = None,
    translation_table: Optional[np.ndarray] = None,
    yaw_offset_deg: float = 0.0
) -> PoseResult:
    """Tính toán bộ pose biến đổi 3D."""
    yaw_rad = np.radians(yaw_deg)
    jaw_dir = np.array([np.cos(yaw_rad), np.sin(yaw_rad), 0.0])
    
    # Chuẩn hóa hướng để tay gắp không xoay ngược
    if jaw_dir[0] < 0:
        jaw_dir = -jaw_dir

    z_tool = np.array([0.0, 0.0, -1.0])
    x_tool = jaw_dir
    y_tool = np.cross(z_tool, x_tool)
    y_tool /= (np.linalg.norm(y_tool) + 1e-12)
    
    R_trans = np.column_stack([x_tool, y_tool, z_tool])

    if yaw_offset_deg != 0.0:
        theta = np.radians(yaw_offset_deg)
        c, s = np.cos(theta), np.sin(theta)
        R_offset = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        R_trans = R_trans @ R_offset

    if rotation_table is not None and translation_table is not None:
        M_flip = np.diag([1.0, -1.0, -1.0])
        p_rot = center_3d - translation_table
        p_flip = rotation_table.T @ p_rot
        pos_cam = M_flip @ p_flip
        R_cam = M_flip @ (rotation_table.T @ R_trans)
    else:
        pos_cam = center_3d.copy()
        R_cam = R_trans.copy()

    return PoseResult(
        position_transformed_m=center_3d,
        position_camera_m=pos_cam,
        rotation_transformed=R_trans,
        rotation_camera=R_cam,
        euler_zyx_deg=euler_zyx_from_rotation(R_cam),
        jaw_direction_transformed=jaw_dir,
    )


# =====================================================================
# 6. POINT CLOUD MODULE
# =====================================================================

@dataclass
class PointCloudPacket:
    object_pcd: object
    background_pcd: Optional[object]
    points_preprocess: np.ndarray
    colors_preprocess: np.ndarray
    pixel_mapping_720: np.ndarray


@dataclass
class TransformResult:
    pcd_transformed: object
    rotation: np.ndarray
    translation: np.ndarray
    z_offset_m: float
    plane_model: Optional[np.ndarray]


class PointCloudBuilder:
    def __init__(self, camera_cfg: CameraConfig, pcd_cfg: PointCloudConfig):
        self.camera_cfg = camera_cfg
        self.pcd_cfg = pcd_cfg
        self.rs = None
        self.pc = None

    def _ensure_rs(self):
        if self.rs is None:
            import pyrealsense2 as rs
            self.rs = rs
            self.pc = rs.pointcloud()

    @staticmethod
    def _make_pcd(points: np.ndarray, colors: Optional[np.ndarray] = None):
        import open3d as o3d
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))
        if colors is not None:
            pcd.colors = o3d.utility.Vector3dVector(colors.astype(np.float64))
        return pcd

    def from_realsense_frames(self, depth_frame, color_frame, color_bgr_full: np.ndarray, crop_x_offset: int, binary_mask_720: np.ndarray, roi: Optional[Tuple[int, int, int, int]] = None) -> PointCloudPacket:
        self._ensure_rs()
        self.pc.map_to(color_frame)
        points_rs = self.pc.calculate(depth_frame)
        verts = np.asanyarray(points_rs.get_vertices()).view(np.float32).reshape(-1, 3)
        tex = np.asanyarray(points_rs.get_texture_coordinates()).view(np.float32).reshape(-1, 2)

        h, w = color_bgr_full.shape[:2]
        px = (tex[:, 0] * w).astype(np.int32)
        py = (tex[:, 1] * h).astype(np.int32)
        z = verts[:, 2]

        valid = (px >= 0) & (px < w) & (py >= 0) & (py < h)
        valid &= (z > self.camera_cfg.depth_min_m) & (z < self.camera_cfg.depth_max_m) & (z > 0)

        crop = self.camera_cfg.crop_size
        valid &= (px >= crop_x_offset) & (px < crop_x_offset + crop) & (py >= 0) & (py < crop)

        px_crop = px - crop_x_offset
        py_crop = py
        
        crop_h, crop_w = binary_mask_720.shape[:2] 
        crop_valid = (px_crop >= 0) & (px_crop < crop_w) & (py_crop >= 0) & (py_crop < crop_h)
        valid &= crop_valid

        mask_for_object = binary_mask_720

        valid_indices = np.where(valid)[0]
        mask_values = mask_for_object[py_crop[valid_indices], px_crop[valid_indices]]
        obj_idx = valid_indices[mask_values > 0]
        bg_idx = valid_indices[mask_values == 0]

        def make_arrays(indices):
            pts = verts[indices].copy()
            pts[:, 1] *= -1
            pts[:, 2] *= -1
            cols = color_bgr_full[py[indices], px[indices]][:, [2, 1, 0]] / 255.0
            mapping = np.stack([px_crop[indices], py_crop[indices]], axis=1).astype(np.int32)
            return pts, cols, mapping

        obj_points, obj_colors, obj_mapping = make_arrays(obj_idx)
        bg_points, bg_colors, _ = make_arrays(bg_idx) if len(bg_idx) > 0 else (np.empty((0, 3)), np.empty((0, 3)), None)

        if len(obj_points) == 0:
            raise RuntimeError("Không có điểm 3D nào thuộc vùng hợp lệ.")

        return PointCloudPacket(
            object_pcd=self._make_pcd(obj_points, obj_colors),
            background_pcd=self._make_pcd(bg_points, bg_colors) if len(bg_points) > 50 else None,
            points_preprocess=obj_points,
            colors_preprocess=obj_colors,
            pixel_mapping_720=obj_mapping,
        )

    @staticmethod
    def rotation_from_plane_normal(normal: np.ndarray) -> np.ndarray:
        normal = normal / (np.linalg.norm(normal) + 1e-12)
        if normal[2] < 0: normal = -normal
        target = np.array([0.0, 0.0, 1.0])
        v = np.cross(normal, target)
        s = np.linalg.norm(v)
        c = float(np.dot(normal, target))
        if s < 1e-9: return np.eye(3)
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        return np.eye(3) + vx + vx @ vx * ((1 - c) / (s * s))

    def align_to_table_and_center(self, packet: PointCloudPacket) -> TransformResult:
        pcd = packet.object_pcd
        R, z_offset, plane_model = np.eye(3), 0.0, None

        if packet.background_pcd is not None and len(packet.background_pcd.points) >= 50:
            plane_model, inliers = packet.background_pcd.segment_plane(0.01, 3, 50)
            plane_model = np.asarray(plane_model, dtype=float)
            R = self.rotation_from_plane_normal(plane_model[:3])
            bg_pts = np.asarray(packet.background_pcd.rotate(R, center=(0,0,0)).points)
            z_offset = -float(np.percentile(bg_pts[inliers, 2], 5))

        obj_rot = pcd.rotate(R, center=(0, 0, 0))
        object_center = np.mean(np.asarray(obj_rot.points), axis=0)
        translation = np.array([-object_center[0], -object_center[1], z_offset], dtype=float)
        
        return TransformResult(
            pcd_transformed=obj_rot.translate(translation),
            rotation=R,
            translation=translation,
            z_offset_m=z_offset,
            plane_model=plane_model,
        )

    @staticmethod
    def split_instance_points(packet: PointCloudPacket, transform: TransformResult, instances: List[InstanceMask]):
        result = []
        mapping = packet.pixel_mapping_720

        for inst in instances:
            keep = np.zeros(len(packet.points_preprocess), dtype=bool)
            
            # Lấy chiều rộng (w) và chiều cao (h) thực tế từ mask của YOLO
            h, w = inst.mask.shape[:2]
            
            # Sửa lỗi hardcode 720: Thay bằng w và h
            uv_valid = (mapping[:, 0] >= 0) & (mapping[:, 0] < w) & (mapping[:, 1] >= 0) & (mapping[:, 1] < h)
            
            idx = np.where(uv_valid)[0]
            keep[idx] = inst.mask[mapping[idx, 1], mapping[idx, 0]] > 0
            
            if keep.sum() < 5:
                continue
                
            pts = packet.points_preprocess[keep].copy()
            pts = (transform.rotation @ pts.T).T + transform.translation
            result.append((inst, pts, packet.colors_preprocess[keep]))
            
        return result


# =====================================================================
# 7. MAIN VISION PIPELINE
# =====================================================================

class VisionPipeline:
    def __init__(self, cfg: VisionConfig):
        self.cfg = cfg
        self.segmenter = YOLOSegmenter(cfg.segmentation.model_path, cfg.segmentation.confidence)
        self.pcd_builder = PointCloudBuilder(cfg.camera, cfg.pointcloud)
        
        # Bổ sung bộ theo dõi Kalman/EMA
        self.tracker = PoseTracker(alpha=0.5)

    def run_segmentation(self, color_bgr_720: np.ndarray) -> tuple[SegmentationResult, Dict, np.ndarray]:
        seg = self.segmenter.predict(color_bgr_720, roi=self.cfg.segmentation.roi)
        overlay = seg.overlay_bgr.copy() 
        for inst in seg.instances:
            overlay = draw_pca_line(overlay, inst.mask, label=f"{inst.class_name}-{inst.index}")
        return seg, {}, overlay
    
    def estimate_pose_from_segmentation(self, frame: RealSenseFrame, seg: SegmentationResult):
        if len(seg.instances) == 0:
            return {"num_instances": 0, "instances": [], "plane": None}

        try:
            packet = self.pcd_builder.from_realsense_frames(
                depth_frame=frame.depth_frame,
                color_frame=frame.color_frame,
                color_bgr_full=frame.color_bgr_full,
                crop_x_offset=frame.crop_x_offset,
                binary_mask_720=seg.binary_mask,
                roi=self.cfg.segmentation.roi,
            )
            transform = self.pcd_builder.align_to_table_and_center(packet)
            split = self.pcd_builder.split_instance_points(packet, transform, seg.instances)
            has_3d = True
        except RuntimeError:
            has_3d = False
            split = [(inst, [], []) for inst in seg.instances]
            transform = None

        instance_outputs = []
        intrinsics = frame.color_intrinsics

        for inst, pts, cols in split:
            track_id = f"{inst.class_name}_{inst.index}"
            
            if has_3d and len(pts) > 0:
                center_3d = np.mean(pts, axis=0)
                # Dùng median thay vì z_max/2 để giữ ổn định cao nhất
                center_3d[2] = float(np.median(pts[:, 2]))
                raw_yaw_deg = compute_yaw_from_pca(inst.mask)
                
                # Làm mượt các chỉ số X, Y, Z, Yaw
                sx, sy, sz, syaw = self.tracker.update(track_id, center_3d[0], center_3d[1], center_3d[2], raw_yaw_deg)
                smooth_center = np.array([sx, sy, sz])

                pose = compute_vision_pose(
                    center_3d=smooth_center,
                    yaw_deg=syaw,
                    rotation_table=transform.rotation,
                    translation_table=transform.translation,
                    yaw_offset_deg=90.0
                )
            else:
                last_state = self.tracker.get_last(track_id)
                raw_yaw_deg = compute_yaw_from_pca(inst.mask)
                
                if last_state is not None:
                    # Rơi vào Fallback: nội suy Z cũ, liên tục làm mượt Yaw
                    z_cam = last_state['z']
                    prev_yaw = last_state['yaw']
                    
                    while raw_yaw_deg - prev_yaw > 90: raw_yaw_deg -= 180
                    while raw_yaw_deg - prev_yaw < -90: raw_yaw_deg += 180
                    syaw = self.tracker.alpha * raw_yaw_deg + (1 - self.tracker.alpha) * prev_yaw
                    self.tracker.tracks[track_id]['yaw'] = syaw
                else:
                    z_cam = 0.25
                    syaw = raw_yaw_deg

                cx_px, cy_px = inst.centroid_xy
                full_cx = cx_px + frame.crop_x_offset
                full_cy = cy_px
                x_cam = (full_cx - intrinsics.ppx) * z_cam / intrinsics.fx
                y_cam = (full_cy - intrinsics.ppy) * z_cam / intrinsics.fy
                
                pose = PoseResult(
                    position_transformed_m=np.array([0, 0, 0]), 
                    position_camera_m=np.array([x_cam, y_cam, z_cam]),
                    rotation_transformed=np.eye(3),
                    rotation_camera=np.eye(3),
                    euler_zyx_deg=np.array([np.degrees(np.radians(syaw + 90.0)), 0.0, 0.0]),
                    jaw_direction_transformed=np.array([0, 0, 0])
                )

            item = {
                "index": inst.index,
                "class_name": inst.class_name,
                "class_id": inst.class_id,
                "confidence": float(inst.confidence),
                "centroid_xy": list(inst.centroid_xy),
                "pose": {
                    "position_camera_m": pose.position_camera_m.tolist(),
                    "euler_zyx_deg": {
                        "yaw": float(pose.euler_zyx_deg[0]),
                        "pitch": float(pose.euler_zyx_deg[1]),
                        "roll": float(pose.euler_zyx_deg[2]),
                    },
                    "note": "Realtime pose." if has_3d else "[FALLBACK] Sử dụng Z Tracking!",
                }
            }
            instance_outputs.append(item)

        return {
            "num_instances": len(instance_outputs),
            "instances": instance_outputs,
        }

# =====================================================================
# 8. THỰC THI CHƯƠNG TRÌNH
# =====================================================================
if __name__ == "__main__":
    import traceback
    print("Đang khởi tạo hệ thống Vision Pipeline...")
    
    cfg = VisionConfig()
    camera = RealSenseReader(cfg.camera)
    pipeline = VisionPipeline(cfg)

    try:
        camera.start()
        print("Hệ thống đã sẵn sàng! Bấm phím 'q' trên cửa sổ để thoát.")

        while True:
            frame = camera.read()
            seg, skeletons, overlay = pipeline.run_segmentation(frame.color_bgr_crop)

            try:
                pose_results = pipeline.estimate_pose_from_segmentation(frame, seg)
                
                if pose_results["num_instances"] > 0:
                    for inst in pose_results["instances"]:
                        cx, cy = inst["centroid_xy"]
                        pos_cam = inst["pose"]["position_camera_m"]
                        x_m, y_m, z_m = pos_cam[0], pos_cam[1], pos_cam[2]
                        euler = inst["pose"]["euler_zyx_deg"]
                        yaw = euler["yaw"]
                        
                        cv2.putText(overlay, f"Z: {z_m * 100:.1f} cm", (cx + 10, cy + 15), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
                        cv2.putText(overlay, f"YAW:{yaw:.1f}*", (cx + 10, cy + 30), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
            except RuntimeError:
                cv2.putText(overlay, "Canh bao: Mat du lieu chieu sau!", (20, 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)

            overlay_final = camera.draw_center_axes(overlay)
            cv2.imshow("Vision Pipeline - 3D Pose Output", overlay_final)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except Exception as e:
        traceback.print_exc()
    finally:
        camera.stop()
        cv2.destroyAllWindows()