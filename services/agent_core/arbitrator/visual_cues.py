"""MediaPipe FaceLandmarker and geometric lip/gaze/nod cue extractor."""

from __future__ import annotations

import importlib.util
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import structlog

logger = structlog.get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FACE_LANDMARKER_TASK = PROJECT_ROOT / "training" / "artifacts" / "face_landmarker.task"
HAS_MEDIAPIPE = importlib.util.find_spec("mediapipe") is not None


@dataclass(frozen=True)
class VisualCueFeatures:
    lip_aperture_ratio: float
    lip_velocity: float
    gaze_averted: bool
    gaze_aversion_prob: float
    head_nod_detected: bool
    head_nod_prob: float
    backend: str


class VisualCuesExtractor:
    """Extracts lip aperture velocity, gaze aversion, and rhythmic head nods.

    Uses MediaPipe FaceMesh / FaceLandmarker when installed, exposes a clean
    landmark-geometry seam (`extract_from_landmarks`) for precomputed landmarks,
    and falls back to lower-face ROI optical delta estimation when MediaPipe is absent.
    """

    # Standard MediaPipe 468/478 FaceMesh landmark indices
    UPPER_INNER_LIP = 13
    LOWER_INNER_LIP = 14
    LEFT_MOUTH_CORNER = 61
    RIGHT_MOUTH_CORNER = 291
    NOSE_TIP = 1
    LEFT_EYE_OUTER = 33
    LEFT_EYE_INNER = 133
    RIGHT_EYE_INNER = 362
    RIGHT_EYE_OUTER = 263
    LEFT_IRIS_CENTER = 468
    RIGHT_IRIS_CENTER = 473

    def __init__(
        self,
        fps: float = 2.0,
        history_len: int = 12,
        landmarker_task_path: str | Path | None = None,
    ) -> None:
        self.fps = max(0.5, fps)
        self._last_aperture: float | None = None
        self._last_ts_ms: int | None = None
        self._nose_y_history: deque[tuple[int, float]] = deque(maxlen=history_len)
        self._prev_gray_roi: np.ndarray | None = None
        self._prev_upper_mean: float | None = None
        self._roi_centroid_history: deque[tuple[int, float]] = deque(maxlen=history_len)
        self._face_mesh = None
        self._landmarker = None
        self._backend = "roi_motion_fallback"

        task_path = Path(landmarker_task_path) if landmarker_task_path is not None else DEFAULT_FACE_LANDMARKER_TASK

        if HAS_MEDIAPIPE:
            try:
                import mediapipe as mp  # type: ignore[import-not-found]

                if task_path.exists() and hasattr(mp, "tasks"):
                    from mediapipe.tasks.python import BaseOptions  # type: ignore[import-not-found]
                    from mediapipe.tasks.python.vision import (  # type: ignore[import-not-found]
                        FaceLandmarker,
                        FaceLandmarkerOptions,
                        RunningMode,
                    )

                    opts = FaceLandmarkerOptions(
                        base_options=BaseOptions(model_asset_path=str(task_path)),
                        running_mode=RunningMode.IMAGE,
                        num_faces=1,
                        min_face_detection_confidence=0.4,
                        min_face_presence_confidence=0.4,
                    )
                    self._landmarker = FaceLandmarker.create_from_options(opts)
                    self._backend = "mediapipe_facelandmarker"
                elif hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
                    self._face_mesh = mp.solutions.face_mesh.FaceMesh(
                        static_image_mode=False,
                        max_num_faces=1,
                        refine_landmarks=True,
                        min_detection_confidence=0.5,
                        min_tracking_confidence=0.5,
                    )
                    self._backend = "mediapipe_facemesh"
            except Exception as exc:
                logger.warning("mediapipe_init_failed_fallback", error=str(exc))
                self._face_mesh = None
                self._landmarker = None

    @property
    def backend(self) -> str:
        return self._backend

    def close(self) -> None:
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None
        if self._face_mesh is not None:
            try:
                self._face_mesh.close()
            except Exception:
                pass
            self._face_mesh = None

    def reset(self) -> None:
        self._last_aperture = None
        self._last_ts_ms = None
        self._nose_y_history.clear()
        self._prev_gray_roi = None
        self._prev_upper_mean = None
        self._roi_centroid_history.clear()

    def extract_from_landmarks(
        self,
        landmarks: np.ndarray,
        timestamp_ms: int,
    ) -> VisualCueFeatures:
        """Computes normalized lip aperture, lip velocity, gaze aversion, and nod probability.

        Args:
            landmarks: Array of shape (N, 2) or (N, 3) with normalized [0..1] coordinates.
                       Requires N >= 468 (478 with iris landmarks for explicit iris tracking).
            timestamp_ms: Monotonic frame timestamp in milliseconds.
        """
        if landmarks.ndim != 2 or landmarks.shape[0] < 468 or landmarks.shape[1] < 2:
            raise ValueError(f"Expected landmarks shape (>=468, >=2), got {landmarks.shape}")

        xy = landmarks[:, :2].astype(np.float32)

        mouth_height = float(np.linalg.norm(xy[self.UPPER_INNER_LIP] - xy[self.LOWER_INNER_LIP]))
        mouth_width = float(np.linalg.norm(xy[self.LEFT_MOUTH_CORNER] - xy[self.RIGHT_MOUTH_CORNER]))
        aperture_ratio = float(np.clip(mouth_height / max(mouth_width, 1e-4), 0.0, 1.0))

        lip_velocity = self._compute_lip_velocity(aperture_ratio, timestamp_ms)

        # Gaze aversion via iris horizontal offset when 478 landmarks exist, else eye-nose yaw asymmetry
        if xy.shape[0] >= 474:
            left_span = max(abs(float(xy[self.LEFT_EYE_INNER][0] - xy[self.LEFT_EYE_OUTER][0])), 1e-4)
            left_ratio = (float(xy[self.LEFT_IRIS_CENTER][0] - xy[self.LEFT_EYE_OUTER][0])) / left_span
            right_span = max(abs(float(xy[self.RIGHT_EYE_OUTER][0] - xy[self.RIGHT_EYE_INNER][0])), 1e-4)
            right_ratio = (float(xy[self.RIGHT_IRIS_CENTER][0] - xy[self.RIGHT_EYE_INNER][0])) / right_span
            avg_offset = abs(((left_ratio + right_ratio) * 0.5) - 0.5) * 2.0
            gaze_aversion_prob = float(np.clip(avg_offset * 1.8, 0.0, 1.0))
        else:
            eye_mid_x = 0.5 * (float(xy[self.LEFT_EYE_OUTER][0]) + float(xy[self.RIGHT_EYE_OUTER][0]))
            eye_span = max(abs(float(xy[self.RIGHT_EYE_OUTER][0] - xy[self.LEFT_EYE_OUTER][0])), 1e-4)
            yaw_offset = abs(float(xy[self.NOSE_TIP][0]) - eye_mid_x) / eye_span
            gaze_aversion_prob = float(np.clip(yaw_offset * 3.0, 0.0, 1.0))

        gaze_averted = gaze_aversion_prob >= 0.55

        # Rhythmic pitch-axis head nod: vertical nose displacement relative to eye line
        eye_mid_y = 0.5 * (float(xy[self.LEFT_EYE_OUTER][1]) + float(xy[self.RIGHT_EYE_OUTER][1]))
        rel_nose_y = float(xy[self.NOSE_TIP][1]) - eye_mid_y
        self._nose_y_history.append((timestamp_ms, rel_nose_y))
        head_nod_prob = self._compute_nod_probability()

        return VisualCueFeatures(
            lip_aperture_ratio=aperture_ratio,
            lip_velocity=lip_velocity,
            gaze_averted=gaze_averted,
            gaze_aversion_prob=gaze_aversion_prob,
            head_nod_detected=head_nod_prob >= 0.55,
            head_nod_prob=head_nod_prob,
            backend="mediapipe_landmarks",
        )

    def process_rgb_frame(self, rgb_array: np.ndarray, timestamp_ms: int) -> VisualCueFeatures:
        """Processes an HxWx3 RGB frame using MediaPipe FaceLandmarker/FaceMesh or ROI fallback."""
        if rgb_array.ndim != 3 or rgb_array.shape[2] != 3:
            raise ValueError(f"Expected HxWx3 RGB image, got {rgb_array.shape}")

        if self._landmarker is not None:
            import mediapipe as mp  # type: ignore[import-not-found]

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(rgb_array, dtype=np.uint8),
            )
            result = self._landmarker.detect(mp_image)
            if result.face_landmarks:
                pts = result.face_landmarks[0]
                coords = np.array([[p.x, p.y, p.z] for p in pts], dtype=np.float32)
                if coords.shape[0] >= 468:
                    return self.extract_from_landmarks(coords, timestamp_ms)

        if self._face_mesh is not None:
            results = self._face_mesh.process(rgb_array)
            if results.multi_face_landmarks:
                pts = results.multi_face_landmarks[0].landmark
                coords = np.array([[p.x, p.y, p.z] for p in pts], dtype=np.float32)
                return self.extract_from_landmarks(coords, timestamp_ms)

        # Lower-face ROI motion fallback with illumination-flicker subtraction & centroid nod heuristic
        h, w, _ = rgb_array.shape
        gray = (
            0.299 * rgb_array[:, :, 0]
            + 0.587 * rgb_array[:, :, 1]
            + 0.114 * rgb_array[:, :, 2]
        ).astype(np.float32) / 255.0

        upper_roi = gray[int(h * 0.10) : int(h * 0.35), int(w * 0.3) : int(w * 0.7)]
        mouth_roi = gray[int(h * 0.55) : int(h * 0.85), int(w * 0.3) : int(w * 0.7)]
        upper_mean = float(np.mean(upper_roi)) if upper_roi.size else 0.0

        # Vertical luminance centroid in upper face for coarse head-nod tracking
        if upper_roi.size > 0:
            row_energy = np.mean(upper_roi, axis=1)
            ys = np.linspace(0.0, 1.0, upper_roi.shape[0], dtype=np.float32)
            centroid_y = float(np.sum(row_energy * ys) / max(float(np.sum(row_energy)), 1e-5))
            self._roi_centroid_history.append((timestamp_ms, centroid_y))

        if self._prev_gray_roi is None or self._prev_gray_roi.shape != mouth_roi.shape:
            self._prev_gray_roi = mouth_roi
            self._prev_upper_mean = upper_mean
            return VisualCueFeatures(
                lip_aperture_ratio=0.0,
                lip_velocity=0.0,
                gaze_averted=False,
                gaze_aversion_prob=0.0,
                head_nod_detected=False,
                head_nod_prob=0.0,
                backend=self._backend,
            )

        ambient_shift = upper_mean - (self._prev_upper_mean or upper_mean)
        compensated_mouth = np.clip(mouth_roi - ambient_shift, 0.0, 1.0)
        diff = float(np.mean(np.abs(compensated_mouth - self._prev_gray_roi)))
        self._prev_gray_roi = mouth_roi
        self._prev_upper_mean = upper_mean
        lip_velocity = float(np.clip(diff * 8.0, 0.0, 1.0))
        aperture = float(np.clip(diff * 5.0, 0.0, 1.0))

        # Estimate coarse vertical nod from ROI centroid oscillation when MediaPipe is absent
        nod_prob = 0.0
        if len(self._roi_centroid_history) >= 4:
            self._nose_y_history.extend(self._roi_centroid_history)
            nod_prob = self._compute_nod_probability()
            self._nose_y_history.clear()

        return VisualCueFeatures(
            lip_aperture_ratio=aperture,
            lip_velocity=lip_velocity,
            gaze_averted=False,
            gaze_aversion_prob=0.1,
            head_nod_detected=nod_prob >= 0.55,
            head_nod_prob=nod_prob,
            backend=self._backend,
        )

    def _compute_lip_velocity(self, aperture_ratio: float, timestamp_ms: int) -> float:
        if self._last_aperture is None or self._last_ts_ms is None:
            self._last_aperture = aperture_ratio
            self._last_ts_ms = timestamp_ms
            return 0.0

        dt_sec = max((timestamp_ms - self._last_ts_ms) / 1000.0, 0.02)
        delta = abs(aperture_ratio - self._last_aperture)
        self._last_aperture = aperture_ratio
        self._last_ts_ms = timestamp_ms

        # Active speech at 2 FPS exhibits ~0.25-0.80 aperture/s change
        raw_vel = (delta / dt_sec) / 0.85
        return float(np.clip(raw_vel, 0.0, 1.0))

    def _compute_nod_probability(self) -> float:
        """Detects rhythmic vertical oscillation of the nose relative to eye axis."""
        if len(self._nose_y_history) < 4:
            return 0.0

        ts = np.array([item[0] for item in self._nose_y_history], dtype=np.float32) / 1000.0
        ys = np.array([item[1] for item in self._nose_y_history], dtype=np.float32)
        centered = ys - float(np.mean(ys))
        amplitude = float(np.max(centered) - np.min(centered))
        if amplitude < 0.008:
            return 0.0

        sign_changes = int(np.sum(np.diff(np.signbit(centered))))
        span_sec = max(float(ts[-1] - ts[0]), 0.25)
        oscillation_hz = (sign_changes * 0.5) / span_sec

        # Typical affirmative head nods sit between 0.8 Hz and 3.8 Hz with noticeable vertical motion
        if 0.7 <= oscillation_hz <= 4.0 and sign_changes >= 2:
            amp_score = float(np.clip(amplitude / 0.04, 0.0, 1.0))
            freq_score = 1.0 - min(1.0, abs(oscillation_hz - 2.0) / 2.2)
            return float(np.clip(0.6 * amp_score + 0.4 * freq_score, 0.0, 1.0))
        return 0.0
