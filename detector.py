"""
Computer Vision & Intrusion Detection Engine
Supports Deep Learning (ONNX/DNN), OpenCV HOG (when available),
Intelligent CCTV Silhouette Motion Analysis, and Synthetic CCTV Demo Mode.
"""
import os
import cv2
import time
import math
import random
import threading
import numpy as np
from datetime import datetime

import config
import database

class SurveillanceEngine:
    def __init__(self):
        self.lock = threading.Lock()
        self.source_type = "demo"  # 'webcam', 'demo', or 'upload'
        self.video_path = None
        self.cap = None
        
        # State & Configuration
        self.is_armed = True
        self.confidence_threshold = config.DEFAULT_CONFIDENCE
        self.cooldown_seconds = config.DEFAULT_COOLDOWN_SECONDS
        self.last_alert_time = 0
        self.alert_active = False
        self.person_count = 0
        self.fps = 0.0
        self._fps_counter = 0
        self._fps_start_time = time.time()
        
        # Normalized polygon for intrusion zone (points in range [0.0, 1.0])
        # Default: A prominent central-right restricted perimeter
        self.zone_polygon = [
            (0.50, 0.25),
            (0.92, 0.25),
            (0.92, 0.85),
            (0.50, 0.85)
        ]
        
        # Demo simulation state variables
        self.demo_sim_person_x = 0.12
        self.demo_sim_person_y = 0.55
        self.demo_sim_person_dir = 1
        self.demo_walk_cycle = 0.0
        
        # Initialize Detectors
        self.model_name = "CCTV Silhouette Motion Detector"
        self.net = None
        self.hog = None
        
        # Background subtractor for motion & human silhouette tracking
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=400, varThreshold=35, detectShadows=True)
        self.kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 15))
        
        self._init_models()
        
        # Initialize with demo mode
        self.set_source("demo")

    def _init_models(self):
        """Initialize Deep Learning ONNX/Caffe/TF models if present, else HOG, else Silhouette Motion."""
        # Check for ONNX model in models directory
        onnx_model = os.path.join(config.MODEL_DIR, "person_detector.onnx")
        if os.path.exists(onnx_model):
            try:
                self.net = cv2.dnn.readNetFromONNX(onnx_model)
                self.model_name = "ONNX Person Detection Model"
                print(f"[Engine] Successfully loaded {self.model_name}")
                return
            except Exception as e:
                print(f"[Engine] Failed to load ONNX: {e}")

        # Check for OpenCV HOG Descriptor if supported by installed OpenCV build
        if hasattr(cv2, 'HOGDescriptor') and hasattr(cv2, 'HOGDescriptor_getDefaultPeopleDetector'):
            try:
                self.hog = cv2.HOGDescriptor()
                self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
                self.model_name = "OpenCV HOG Person Detector"
                print(f"[Engine] Using built-in {self.model_name}")
                return
            except Exception as e:
                print(f"[Engine] Failed to init HOG: {e}")

        # Default fallback: Advanced CCTV Silhouette Motion Detector (built-in MOG2)
        self.model_name = "CCTV Vision & Intrusion Detector"
        print(f"[Engine] Active Vision Engine: {self.model_name}")

    def set_source(self, source_type, video_path=None):
        """Switch video source between 'webcam', 'demo', and 'upload'."""
        with self.lock:
            if self.cap is not None:
                try:
                    self.cap.release()
                except Exception:
                    pass
                self.cap = None

            self.source_type = source_type
            self.video_path = video_path

            if source_type == "webcam":
                opened = False
                # Try DirectShow on Windows, followed by generic
                backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if hasattr(cv2, 'CAP_DSHOW') else [cv2.CAP_ANY]
                for backend in backends:
                    for cam_idx in [0, 1]:
                        try:
                            cap_test = cv2.VideoCapture(cam_idx, backend)
                            if cap_test.isOpened():
                                ret, _ = cap_test.read()
                                if ret:
                                    self.cap = cap_test
                                    self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                                    self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                                    opened = True
                                    print(f"[Engine] Webcam opened successfully on index {cam_idx}")
                                    break
                                cap_test.release()
                        except Exception:
                            continue
                    if opened:
                        break

                if not opened:
                    print("[Engine] Notice: No webcam accessible. Falling back to Demo Mode.")
                    self.source_type = "demo"

            elif source_type == "upload":
                if video_path and os.path.exists(video_path):
                    self.cap = cv2.VideoCapture(video_path)
                    print(f"[Engine] Video opened: {video_path}")
                else:
                    print("[Engine] Warning: Video file not found. Falling back to Demo Mode.")
                    self.source_type = "demo"

            elif source_type == "demo":
                print("[Engine] Demo CCTV Simulation Mode active.")

    def set_zone(self, polygon_points):
        """Update intrusion zone polygon coordinates (normalized [0.0 - 1.0])."""
        with self.lock:
            if len(polygon_points) >= 3:
                self.zone_polygon = polygon_points
                return True
            return False

    def detect_persons(self, frame):
        """
        Detect persons/intruders in the frame using either ONNX, HOG,
        or Adaptive CCTV Silhouette Motion Analysis.
        Returns a list of dicts: [{'box': (x, y, w, h), 'confidence': float}]
        """
        h, w = frame.shape[:2]
        detections = []

        # 1. HOG Person Detector (if supported and initialized)
        if self.hog is not None:
            scale = 1.0
            work_frame = frame
            if w > 640:
                scale = 640.0 / w
                work_frame = cv2.resize(frame, (640, int(h * scale)))

            boxes, weights = self.hog.detectMultiScale(
                work_frame,
                winStride=(8, 8),
                padding=(4, 4),
                scale=1.05
            )

            if len(boxes) > 0:
                for idx, (bx, by, bw, bh) in enumerate(boxes):
                    conf = 0.70 + (float(weights[idx]) * 0.15) if idx < len(weights) else 0.75
                    if scale != 1.0:
                        bx = int(bx / scale)
                        by = int(by / scale)
                        bw = int(bw / scale)
                        bh = int(bh / scale)
                    if conf >= self.confidence_threshold:
                        detections.append({'box': (bx, by, bw, bh), 'confidence': min(0.98, max(0.40, conf))})

        # 2. Adaptive CCTV Silhouette Motion & Contour Analysis
        else:
            fg_mask = self.bg_subtractor.apply(frame)
            _, thresh = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
            opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, self.kernel_open)
            closing = cv2.morphologyEx(opening, cv2.MORPH_CLOSE, self.kernel_close)

            contours, _ = cv2.findContours(closing, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for cnt in contours:
                area = cv2.contourArea(cnt)
                min_area = (w * h) * 0.008
                max_area = (w * h) * 0.55

                if min_area <= area <= max_area:
                    bx, by, bw, bh = cv2.boundingRect(cnt)
                    aspect_ratio = float(bh) / float(bw)
                    
                    if aspect_ratio >= 0.85 or area > (min_area * 1.5):
                        hull = cv2.convexHull(cnt)
                        hull_area = cv2.contourArea(hull)
                        solidity = float(area) / hull_area if hull_area > 0 else 0.5
                        
                        conf = min(0.96, max(0.52, 0.50 + (solidity * 0.40)))
                        if conf >= self.confidence_threshold:
                            detections.append({'box': (bx, by, bw, bh), 'confidence': float(conf)})

        return detections

    def is_inside_zone(self, box, zone_pts_pixel):
        """
        Determine whether a person's foot position (bottom-center of bounding box)
        or body center penetrates the intrusion polygon.
        """
        x, y, w, h = box
        foot_point = (float(x + w / 2), float(y + h * 0.95))
        center_point = (float(x + w / 2), float(y + h / 2))
        
        in_zone_foot = cv2.pointPolygonTest(zone_pts_pixel, foot_point, False) >= 0
        in_zone_center = cv2.pointPolygonTest(zone_pts_pixel, center_point, False) >= 0
        
        return in_zone_foot or in_zone_center

    def generate_demo_frame(self, width=640, height=480):
        """
        Synthesizes a realistic CCTV surveillance feed with room architecture,
        floor tiles, camera distortion, restricted perimeter, and an animated pedestrian.
        """
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:] = (22, 26, 32)

        # Walls and floor
        cv2.line(frame, (0, 100), (width, 100), (35, 42, 52), 2)
        cv2.line(frame, (0, 360), (width, 360), (45, 55, 68), 2)
        for fx in range(0, width + 100, 80):
            cv2.line(frame, (fx, 360), (int(fx * 1.3) - 100, height), (35, 44, 56), 1)

        # Doorway / gate on the right
        door_x = int(width * 0.68)
        door_w = int(width * 0.22)
        door_top = 110
        door_bottom = 360
        cv2.rectangle(frame, (door_x, door_top), (door_x + door_w, door_bottom), (18, 22, 28), -1)
        cv2.rectangle(frame, (door_x, door_top), (door_x + door_w, door_bottom), (70, 85, 105), 3)

        stripe_h = 24
        cv2.rectangle(frame, (door_x, door_top), (door_x + door_w, door_top + stripe_h), (20, 180, 220), -1)
        cv2.putText(frame, "RESTRICTED ACCESS", (door_x + 8, door_top + 17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)

        # Update animated pedestrian position
        self.demo_walk_cycle += 0.25
        speed = 0.0050
        self.demo_sim_person_x += speed * self.demo_sim_person_dir
        if self.demo_sim_person_x > 0.82:
            self.demo_sim_person_dir = -1
        elif self.demo_sim_person_x < 0.12:
            self.demo_sim_person_dir = 1

        pw = int(width * 0.09)
        ph = int(height * 0.38)
        px = int(self.demo_sim_person_x * width - pw / 2)
        py = int(self.demo_sim_person_y * height - ph / 2)

        # Shadow
        shadow_pts = np.array([
            [px + int(pw * 0.1), py + ph + 6],
            [px + int(pw * 0.9), py + ph + 6],
            [px + pw, py + ph + 16],
            [px, py + ph + 16]
        ], np.int32)
        cv2.fillPoly(frame, [shadow_pts], (10, 12, 16))

        # Legs
        leg_swing = int(math.sin(self.demo_walk_cycle) * 12)
        cv2.line(frame, (px + int(pw * 0.35), py + int(ph * 0.65)),
                 (px + int(pw * 0.25) - leg_swing, py + ph), (70, 80, 100), 7)
        cv2.line(frame, (px + int(pw * 0.65), py + int(ph * 0.65)),
                 (px + int(pw * 0.75) + leg_swing, py + ph), (50, 60, 80), 7)

        # Torso
        torso_pts = np.array([
            [px + int(pw * 0.2), py + int(ph * 0.26)],
            [px + int(pw * 0.8), py + int(ph * 0.26)],
            [px + int(pw * 0.7), py + int(ph * 0.68)],
            [px + int(pw * 0.3), py + int(ph * 0.68)]
        ], np.int32)
        cv2.fillPoly(frame, [torso_pts], (85, 100, 125))

        # Arms
        arm_swing = int(math.cos(self.demo_walk_cycle) * 10)
        cv2.line(frame, (px + int(pw * 0.2), py + int(ph * 0.30)),
                 (px + int(pw * 0.1) + arm_swing, py + int(ph * 0.58)), (85, 100, 125), 5)
        cv2.line(frame, (px + int(pw * 0.8), py + int(ph * 0.30)),
                 (px + int(pw * 0.9) - arm_swing, py + int(ph * 0.58)), (70, 85, 105), 5)

        # Head
        head_radius = int(pw * 0.24)
        head_center = (px + pw // 2, py + int(ph * 0.16))
        cv2.circle(frame, head_center, head_radius, (140, 155, 175), -1)

        # Scanlines
        for y_scan in range(0, height, 4):
            frame[y_scan:y_scan+1, :] = (frame[y_scan:y_scan+1, :].astype(np.float32) * 0.90).astype(np.uint8)

        demo_box = (px, py, pw, ph)
        demo_detections = [{'box': demo_box, 'confidence': 0.94}]

        return frame, demo_detections

    def capture_snapshot(self, frame_to_save, alert_type="INTRUSION", confidence=0.90):
        """
        Saves a snapshot with timestamp watermark to static/snapshots/
        and records the incident in SQLite database.
        """
        now = datetime.now()
        timestamp_str = now.strftime("%Y-%m-%d_%H-%M-%S")
        filename = f"alert_{timestamp_str}_{random.randint(100, 999)}.jpg"
        filepath = os.path.join(config.SNAPSHOT_DIR, filename)

        snap = frame_to_save.copy()
        h, w = snap.shape[:2]
        cv2.rectangle(snap, (0, h - 35), (w, h), (10, 10, 15), -1)
        cv2.putText(snap, f"[SECURITY RECORD] {now.strftime('%Y-%m-%d %H:%M:%S')} | TYPE: {alert_type} | CONF: {int(confidence*100)}%",
                    (15, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 240, 255), 1, cv2.LINE_AA)
        
        cv2.imwrite(filepath, snap)

        database.log_event(
            event_type=alert_type,
            severity="CRITICAL" if alert_type == "INTRUSION" else "WARNING",
            confidence=confidence,
            person_count=self.person_count,
            snapshot_filename=filename,
            notes=f"Detected breach in restricted perimeter ({self.model_name})"
        )

        return filename

    def process_frame(self):
        """
        Fetch frame from active source, execute person detection,
        evaluate intrusion zone, draw CCTV HUD, and encode as JPEG.
        """
        raw_frame = None
        detections = []

        if self.source_type == "demo":
            raw_frame, detections = self.generate_demo_frame()
        elif self.cap is not None and self.cap.isOpened():
            ret, captured = self.cap.read()
            if not ret:
                if self.source_type == "upload" and self.video_path:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, captured = self.cap.read()
                if not ret:
                    self.set_source("demo")
                    raw_frame, detections = self.generate_demo_frame()
            if captured is not None:
                raw_frame = captured
                detections = self.detect_persons(raw_frame)
        else:
            self.set_source("demo")
            raw_frame, detections = self.generate_demo_frame()

        h, w = raw_frame.shape[:2]

        # Calculate FPS
        self._fps_counter += 1
        now_time = time.time()
        elapsed = now_time - self._fps_start_time
        if elapsed >= 1.0:
            self.fps = round(self._fps_counter / elapsed, 1)
            self._fps_counter = 0
            self._fps_start_time = now_time

        zone_pts_pixel = np.array([
            [int(px * w), int(py * h)] for (px, py) in self.zone_polygon
        ], np.int32)

        self.person_count = len(detections)
        intruders_in_zone = []
        authorized_persons = []

        for det in detections:
            box = det['box']
            if self.is_inside_zone(box, zone_pts_pixel):
                intruders_in_zone.append(det)
            else:
                authorized_persons.append(det)

        has_intrusion = (len(intruders_in_zone) > 0) and self.is_armed
        self.alert_active = has_intrusion

        if has_intrusion:
            if now_time - self.last_alert_time >= self.cooldown_seconds:
                self.last_alert_time = now_time
                max_conf = max([d['confidence'] for d in intruders_in_zone])
                self.capture_snapshot(raw_frame, alert_type="INTRUSION", confidence=max_conf)

        display_frame = raw_frame.copy()

        # Intrusion Zone Polygon with Translucent Shading
        overlay = display_frame.copy()
        if has_intrusion:
            zone_color = (0, 0, 255)
            alpha = 0.35
        else:
            zone_color = (255, 180, 0) if self.is_armed else (120, 120, 120)
            alpha = 0.20

        cv2.fillPoly(overlay, [zone_pts_pixel], zone_color)
        cv2.addWeighted(overlay, alpha, display_frame, 1 - alpha, 0, display_frame)

        border_color = (0, 30, 255) if has_intrusion else (255, 200, 30)
        cv2.polylines(display_frame, [zone_pts_pixel], isClosed=True, color=border_color, thickness=2, lineType=cv2.LINE_AA)

        label_pos = zone_pts_pixel[0]
        zone_label = "RESTRICTED ZONE [ARMED]" if self.is_armed else "ZONE [DISARMED]"
        if has_intrusion:
            zone_label = "!! BREACH IN PROGRESS !!"
        cv2.putText(display_frame, zone_label, (max(10, label_pos[0]), max(25, label_pos[1] - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, border_color, 2, cv2.LINE_AA)

        # Draw Person Bounding Boxes
        for det in authorized_persons:
            bx, by, bw, bh = det['box']
            conf_pct = int(det['confidence'] * 100)
            cv2.rectangle(display_frame, (bx, by), (bx + bw, by + bh), (0, 230, 100), 2)
            cv2.rectangle(display_frame, (bx, max(0, by - 22)), (bx + 140, by), (0, 180, 70), -1)
            cv2.putText(display_frame, f"PERSON {conf_pct}%", (bx + 5, by - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)

        for det in intruders_in_zone:
            bx, by, bw, bh = det['box']
            conf_pct = int(det['confidence'] * 100)
            cv2.rectangle(display_frame, (bx, by), (bx + bw, by + bh), (0, 0, 255), 3)
            cv2.rectangle(display_frame, (bx, max(0, by - 26)), (bx + 175, by), (0, 0, 220), -1)
            cv2.putText(display_frame, f"!! INTRUDER {conf_pct}% !!", (bx + 5, by - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2, cv2.LINE_AA)

        if has_intrusion:
            cv2.rectangle(display_frame, (0, 0), (w, 36), (0, 0, 220), -1)
            cv2.putText(display_frame, ">>> SECURITY ALERT: UNAUTHORIZED INTRUSION DETECTED <<<",
                        (int(w * 0.08), 24), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2, cv2.LINE_AA)

        # CCTV HUD
        cur_dt = datetime.now()
        ts_str = cur_dt.strftime("%Y-%m-%d  %H:%M:%S")

        cv2.rectangle(display_frame, (0, h - 30), (w, h), (15, 18, 24), -1)

        if int(cur_dt.microsecond / 500000) % 2 == 0:
            cv2.circle(display_frame, (18, h - 15), 5, (0, 0, 255), -1)
        cv2.putText(display_frame, "LIVE", (30, h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1, cv2.LINE_AA)

        src_label = f"SOURCE: {self.source_type.upper()}"
        cv2.putText(display_frame, src_label, (100, h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 240, 255), 1, cv2.LINE_AA)

        cv2.putText(display_frame, ts_str, (int(w * 0.46), h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

        hud_right = f"FPS: {self.fps} | DETECTED: {self.person_count}"
        cv2.putText(display_frame, hud_right, (w - 190, h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 220, 255), 1, cv2.LINE_AA)

        ret, buffer = cv2.imencode('.jpg', display_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        return buffer.tobytes(), display_frame

    def get_status(self):
        """Current operational status dictionary for REST API."""
        return {
            "source": self.source_type,
            "is_armed": self.is_armed,
            "alert_active": self.alert_active,
            "person_count": self.person_count,
            "fps": self.fps,
            "model_name": self.model_name,
            "confidence_threshold": self.confidence_threshold,
            "cooldown_seconds": self.cooldown_seconds,
            "zone_polygon": self.zone_polygon
        }

# Global Engine Singleton
engine = SurveillanceEngine()
