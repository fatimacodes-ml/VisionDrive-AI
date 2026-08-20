"""
VisionDrive AI
Module: Gesture Detector
Task: Task 1 - Module 3
"""

import math
from pathlib import Path

import cv2
import mediapipe as mp


# Landmark indices

WRIST = 0

INDEX_MCP, INDEX_PIP, INDEX_TIP = 5, 6, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP = 9, 10, 12
RING_MCP, RING_PIP, RING_TIP = 13, 14, 16
PINKY_MCP, PINKY_PIP, PINKY_TIP = 17, 18, 20


# Gesture names

GESTURE_INDEX_POINT = "INDEX_POINT"
GESTURE_FIST = "FIST"
GESTURE_OPEN_PALM = "OPEN_PALM"
GESTURE_NEUTRAL = "NEUTRAL"


# Zones

ZONE_LEFT = "LEFT"
ZONE_CENTER = "CENTER"
ZONE_RIGHT = "RIGHT"


def _dist(point1, point2):
    """Calculate distance between two landmark points."""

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

        self.left_zone_end = 0.37
        self.right_zone_start = 0.63

        # MediaPipe Tasks API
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

    def _finger_extended(
        self,
        lm,
        mcp_idx,
        pip_idx,
        tip_idx,
        wrist
    ):
        """
        Check whether a finger is extended.

        A finger is considered extended when its tip is
        more than 15% farther from the wrist than its PIP joint.
        """

        tip_dist = _dist(lm[tip_idx], wrist)
        pip_dist = _dist(lm[pip_idx], wrist)

        return tip_dist > pip_dist * 1.15

    def _get_zone(self, wrist_x):
        """Return LEFT, CENTER, or RIGHT zone."""

        if wrist_x < self.left_zone_end:
            return ZONE_LEFT

        elif wrist_x > self.right_zone_start:
            return ZONE_RIGHT

        return ZONE_CENTER

    def process(self, frame_bgr):
        """
        Process one BGR camera frame.

        Returns:
            dict containing gesture, zone, hand_found,
            wrist_x, and annotated_frame.
        """

        # ------------------------------------------------
        # Use original frame for display
        # ------------------------------------------------
        frame = frame_bgr

        height, width = frame.shape[:2]

        # ------------------------------------------------
        # Zone boundaries
        # ------------------------------------------------
        left_end = int(width * self.left_zone_end)
        right_start = int(width * self.right_zone_start)

        # ------------------------------------------------
        # Lightweight zone overlay
        # ------------------------------------------------
        cv2.rectangle(
            frame,
            (0, 0),
            (left_end, height),
            (255, 100, 0),
            2
        )

        cv2.rectangle(
            frame,
            (right_start, 0),
            (width, height),
            (0, 100, 255),
            2
        )

        cv2.line(
            frame,
            (left_end, 0),
            (left_end, height),
            (255, 255, 255),
            2
        )

        cv2.line(
            frame,
            (right_start, 0),
            (right_start, height),
            (255, 255, 255),
            2
        )

        # ------------------------------------------------
        # BGR -> RGB
        # ------------------------------------------------
        rgb = cv2.cvtColor(
            frame_bgr,
            cv2.COLOR_BGR2RGB
        )

        # ------------------------------------------------
        # MediaPipe Image
        # ------------------------------------------------
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        # VIDEO mode requires increasing timestamps
        self.timestamp_ms += 1

        # ------------------------------------------------
        # Hand detection
        # ------------------------------------------------
        results = self.hands.detect_for_video(
            mp_image,
            self.timestamp_ms
        )

        # ------------------------------------------------
        # No hand found
        # ------------------------------------------------
        if not results.hand_landmarks:

            cv2.putText(
                frame,
                "Gesture: NEUTRAL",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                "Zone: CENTER",
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )

            return {
                "gesture": GESTURE_NEUTRAL,
                "zone": ZONE_CENTER,
                "hand_found": False,
                "wrist_x": None,
                "annotated_frame": frame
            }

        # ------------------------------------------------
        # Get first hand
        # ------------------------------------------------
        lm = results.hand_landmarks[0]

        wrist = lm[WRIST]

        # ------------------------------------------------
        # Finger states
        # ------------------------------------------------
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

        # ------------------------------------------------
        # Gesture classification
        # ------------------------------------------------
        four_curled = not (
            index_ext
            or middle_ext
            or ring_ext
            or pinky_ext
        )

        four_extended = (
            index_ext
            and middle_ext
            and ring_ext
            and pinky_ext
        )

        only_index = (
            index_ext
            and not (
                middle_ext
                or ring_ext
                or pinky_ext
            )
        )

        if only_index:
            gesture = GESTURE_INDEX_POINT

        elif four_curled:
            gesture = GESTURE_FIST

        elif four_extended:
            gesture = GESTURE_OPEN_PALM

        else:
            gesture = GESTURE_NEUTRAL

        # ------------------------------------------------
        # Zone
        # ------------------------------------------------
        wrist_x = wrist.x

        zone = self._get_zone(wrist_x)

        # ------------------------------------------------
        # Wrist pixel position
        # ------------------------------------------------
        wrist_px = int(wrist.x * width)
        wrist_py = int(wrist.y * height)

        # ------------------------------------------------
        # Draw landmarks
        # ------------------------------------------------
        for landmark in lm:
            x = int(landmark.x * width)
            y = int(landmark.y * height)

            cv2.circle(
                frame,
                (x, y),
                3,
                (0, 255, 0),
                -1
            )

        # Wrist marker
        cv2.circle(
            frame,
            (wrist_px, wrist_py),
            8,
            (0, 255, 0),
            -1
        )

        # ------------------------------------------------
        # Display gesture
        # ------------------------------------------------
        cv2.putText(
            frame,
            f"Gesture: {gesture}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Zone: {zone}",
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        return {
            "gesture": gesture,
            "zone": zone,
            "hand_found": True,
            "wrist_x": wrist_x,
            "annotated_frame": frame
        }

    def close(self):
        """Release MediaPipe resources."""

        if self.hands is not None:
            self.hands.close()