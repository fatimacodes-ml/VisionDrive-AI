# `core/gesture_detector.py`

"""
VisionDrive AI
Module: Gesture Detector
Task: Task 1 - Module 3
"""

import math
from pathlib import Path

import cv2
import mediapipe as mp


# ============================================================
# Landmark indices
# ============================================================

WRIST = 0

INDEX_MCP, INDEX_PIP, INDEX_TIP = 5, 6, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP = 9, 10, 12
RING_MCP, RING_PIP, RING_TIP = 13, 14, 16
PINKY_MCP, PINKY_PIP, PINKY_TIP = 17, 18, 20


# ============================================================
# Gesture names
# ============================================================

GESTURE_INDEX_POINT = "INDEX_POINT"
GESTURE_FIST = "FIST"
GESTURE_OPEN_PALM = "OPEN_PALM"
GESTURE_NEUTRAL = "NEUTRAL"


# ============================================================
# Zones
# ============================================================

ZONE_LEFT = "LEFT"
ZONE_CENTER = "CENTER"
ZONE_RIGHT = "RIGHT"


def _dist(point1, point2):
    """Calculate distance between two landmarks."""

    return math.sqrt(
        (point1.x - point2.x) ** 2
        + (point1.y - point2.y) ** 2
    )


class GestureDetector:
    """Detect hand gestures and wrist zones."""

    def __init__(
        self,
        detection_confidence=0.7,
        tracking_confidence=0.7
    ):

        # ----------------------------------------------------
        # Horizontal zones
        # ----------------------------------------------------
        self.left_zone_end = 0.42
        self.right_zone_start = 0.58

        # ----------------------------------------------------
        # Circular steering guide
        # ----------------------------------------------------
        self.circle_center_x = 0.50
        self.circle_center_y = 0.50
        self.circle_radius = 0.35
        self.circle_dead_zone = 0.08

        # ----------------------------------------------------
        # MediaPipe Tasks API
        # ----------------------------------------------------
        base_options = mp.tasks.BaseOptions(
            model_asset_path=str(
                Path(__file__).resolve().parent.parent
                / "assets"
                / "hand_landmarker.task"
            )
        )

        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=detection_confidence,
            min_hand_presence_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence
        )

        self.hands = (
            mp.tasks.vision.HandLandmarker
            .create_from_options(options)
        )

        self.timestamp_ms = 0

    # ========================================================
    # Finger detection
    # ========================================================

    def _finger_extended(
        self,
        lm,
        mcp_idx,
        pip_idx,
        tip_idx,
        wrist
    ):
        """Determine whether a finger is extended."""

        tip_dist = _dist(
            lm[tip_idx],
            wrist
        )

        pip_dist = _dist(
            lm[pip_idx],
            wrist
        )

        return tip_dist > pip_dist * 1.10

    # ========================================================
    # Zone detection
    # ========================================================

    def _get_zone(self, wrist_x):
        """Return LEFT, CENTER, or RIGHT."""

        if wrist_x < self.left_zone_end:
            return ZONE_LEFT

        elif wrist_x > self.right_zone_start:
            return ZONE_RIGHT

        return ZONE_CENTER

    # ========================================================
    # Circular steering
    # ========================================================

    def _get_circular_steering(
        self,
        wrist_x,
        wrist_y
    ):
        """Calculate circular steering information."""

        dx = wrist_x - self.circle_center_x
        dy = wrist_y - self.circle_center_y

        distance = math.sqrt(
            dx ** 2 + dy ** 2
        )

        # Center dead zone
        if distance < self.circle_dead_zone:
            return (
                ZONE_CENTER,
                0.0,
                distance
            )

        # Horizontal steering
        if dx < 0:
            steering = ZONE_LEFT
        else:
            steering = ZONE_RIGHT

        angle = math.degrees(
            math.atan2(-dy, dx)
        )

        return (
            steering,
            angle,
            distance
        )

    # ========================================================
    # Process frame
    # ========================================================

    def process(self, frame_bgr):
        """
        Process one BGR camera frame.

        Returns gesture, zone, hand status,
        wrist position and annotated frame.
        """

        # ----------------------------------------------------
        # Copy frame for annotation
        # ----------------------------------------------------
        frame = frame_bgr.copy()

        height, width = frame.shape[:2]

        # ====================================================
        # Zone boundaries
        # ====================================================

        left_end = int(
            width * self.left_zone_end
        )

        right_start = int(
            width * self.right_zone_start
        )

        # Left boundary
        cv2.line(
            frame,
            (left_end, 0),
            (left_end, height),
            (255, 255, 255),
            1
        )

        # Right boundary
        cv2.line(
            frame,
            (right_start, 0),
            (right_start, height),
            (255, 255, 255),
            1
        )

        # ====================================================
        # Circular steering guide
        # ====================================================

        circle_center_px = (
            int(
                self.circle_center_x * width
            ),
            int(
                self.circle_center_y * height
            )
        )

        circle_radius_px = int(
            self.circle_radius
            * min(width, height)
        )

        # Main circle
        cv2.circle(
            frame,
            circle_center_px,
            circle_radius_px,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

        # Center point
        cv2.circle(
            frame,
            circle_center_px,
            5,
            (0, 255, 255),
            -1
        )

        # Dead-zone circle
        dead_zone_px = int(
            self.circle_dead_zone
            * min(width, height)
        )

        cv2.circle(
            frame,
            circle_center_px,
            dead_zone_px,
            (0, 255, 255),
            1,
            cv2.LINE_AA
        )

        # ====================================================
        # Convert BGR -> RGB
        # ====================================================

        rgb = cv2.cvtColor(
            frame_bgr,
            cv2.COLOR_BGR2RGB
        )

        # ====================================================
        # MediaPipe image
        # ====================================================

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        # VIDEO mode timestamp
        self.timestamp_ms += 1

        # ====================================================
        # Detect hand
        # ====================================================

        results = self.hands.detect_for_video(
            mp_image,
            self.timestamp_ms
        )

        # ====================================================
        # No hand found
        # ====================================================

        if not results.hand_landmarks:

            return {
                "gesture": GESTURE_NEUTRAL,
                "zone": ZONE_CENTER,
                "hand_found": False,
                "wrist_x": None,
                "annotated_frame": frame
            }

        # ====================================================
        # Get first hand
        # ====================================================

        lm = results.hand_landmarks[0]

        wrist = lm[WRIST]

        # ====================================================
        # Finger states
        # ====================================================

        index_ext = self._finger_extended(
            lm,
            INDEX_MCP,
            INDEX_PIP,
            INDEX_TIP,
            wrist
        )

        middle_ext = self._finger_extended(
            lm,
            MIDDLE_MCP,
            MIDDLE_PIP,
            MIDDLE_TIP,
            wrist
        )

        ring_ext = self._finger_extended(
            lm,
            RING_MCP,
            RING_PIP,
            RING_TIP,
            wrist
        )

        pinky_ext = self._finger_extended(
            lm,
            PINKY_MCP,
            PINKY_PIP,
            PINKY_TIP,
            wrist
        )

        # ====================================================
        # Gesture classification
        # ====================================================

        only_index = (
            index_ext
            and not middle_ext
            and not ring_ext
            and not pinky_ext
        )

        four_curled = (
            not index_ext
            and not middle_ext
            and not ring_ext
            and not pinky_ext
        )

        four_extended = (
            index_ext
            and middle_ext
            and ring_ext
            and pinky_ext
        )

        if only_index:

            gesture = GESTURE_INDEX_POINT

        elif four_curled:

            gesture = GESTURE_FIST

        elif four_extended:

            gesture = GESTURE_OPEN_PALM

        else:

            gesture = GESTURE_NEUTRAL

        # ====================================================
        # Normal horizontal zone
        # ====================================================

        wrist_x = wrist.x

        zone = self._get_zone(
            wrist_x
        )

        # ====================================================
        # Circular steering information
        # ====================================================

        (
            circular_zone,
            steering_angle,
            steering_distance
        ) = self._get_circular_steering(
            wrist.x,
            wrist.y
        )

        # ====================================================
        # Draw hand landmarks
        # ====================================================

        for landmark in lm:

            x = int(
                landmark.x * width
            )

            y = int(
                landmark.y * height
            )

            cv2.circle(
                frame,
                (x, y),
                2,
                (0, 255, 0),
                -1
            )

        # ====================================================
        # Wrist marker
        # ====================================================

        wrist_px = int(
            wrist.x * width
        )

        wrist_py = int(
            wrist.y * height
        )

        cv2.circle(
            frame,
            (wrist_px, wrist_py),
            6,
            (0, 255, 0),
            -1
        )

        # ====================================================
        # Minimal gesture information
        # ====================================================

        cv2.putText(
            frame,
            f"Gesture: {gesture}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

        cv2.putText(
            frame,
            f"Zone: {zone}",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

        # ====================================================
        # Return result
        # ====================================================

        return {
            "gesture": gesture,
            "zone": zone,
            "circular_zone": circular_zone,
            "steering_angle": steering_angle,
            "steering_distance": steering_distance,
            "hand_found": True,
            "wrist_x": wrist_x,
            "annotated_frame": frame
        }

    # ========================================================
    # Close
    # ========================================================

    def close(self):
        """Release MediaPipe resources."""

        if self.hands is not None:
            self.hands.close()
