"""
VisionDrive AI
Module: Camera Engine
Task: Task 1 - Module 3
"""

import json
import time
from pathlib import Path

import cv2


class CameraManager:
    """
    Handles webcam initialization, frame capture,
    FPS calculation, brightness adjustment,
    auto reconnect, and camera shutdown.
    """

    def __init__(self):
        config_path = (
            Path(__file__).resolve().parent.parent
            / "configs"
            / "config.json"
        )

        with open(config_path, "r") as file:
            config = json.load(file)

        # Camera configuration
        self.camera_index = config["camera_index"]

        # Camera defaults
        self.width = 320
        self.height = 240
        self.target_fps = 30

        # Software brightness
        self.brightness = 0.5

        self.capture = None

        # FPS calculation
        self.fps = 0
        self.frame_count = 0
        self.fps_start_time = time.time()

        # Auto reconnect
        self.auto_reconnect = True
        self.reconnect_attempts = 3

    def start(self):
        """Start the webcam."""

        self.capture = cv2.VideoCapture(
            self.camera_index,
            cv2.CAP_DSHOW
        )

        self.capture.set(
            cv2.CAP_PROP_FOURCC,
            cv2.VideoWriter_fourcc(*"MJPG")
        )

        if not self.capture.isOpened():
            raise RuntimeError(
                f"Unable to open webcam "
                f"(Camera Index: {self.camera_index})"
            )

        # Set resolution
        self.capture.set(
            cv2.CAP_PROP_FRAME_WIDTH,
            self.width
        )

        self.capture.set(
            cv2.CAP_PROP_FRAME_HEIGHT,
            self.height
        )

        # Request 30 FPS
        self.capture.set(
            cv2.CAP_PROP_FPS,
            self.target_fps
        )

        # Check what camera actually accepted
        actual_width = self.capture.get(
            cv2.CAP_PROP_FRAME_WIDTH
        )

        actual_height = self.capture.get(
            cv2.CAP_PROP_FRAME_HEIGHT
        )

        actual_fps = self.capture.get(
            cv2.CAP_PROP_FPS
        )

        print(
            f"[INFO] Camera settings: "
            f"{actual_width}x{actual_height} "
            f"@ {actual_fps} FPS"
        )

        print("[INFO] Camera started successfully.")

    def read_frame(self):
        """Read one frame from the webcam."""

        if self.capture is None:
            print("[ERROR] Camera is not initialized.")
            return None

        success, frame = self.capture.read()

        if success:
            if self.brightness != 0.5:
                factor = self.brightness / 0.5

                frame = cv2.convertScaleAbs(
                    frame,
                    alpha=factor,
                    beta=0
                )

            return frame

        # Frame capture failed
        if self.auto_reconnect:
            print(
                "[WARNING] Frame capture failed. "
                "Attempting reconnect..."
            )

            if self._reconnect():
                success, frame = self.capture.read()

                if success:
                    return frame

        return None

    def _reconnect(self):
        """Attempt to reconnect to the webcam."""

        for attempt in range(
            1,
            self.reconnect_attempts + 1
        ):
            print(
                f"[INFO] Reconnect attempt "
                f"{attempt}/{self.reconnect_attempts}"
            )

            if self.capture is not None:
                self.capture.release()

            time.sleep(0.5)

            self.capture = cv2.VideoCapture(
                self.camera_index,
                cv2.CAP_DSHOW
            )

            self.capture.set(
                cv2.CAP_PROP_FOURCC,
                cv2.VideoWriter_fourcc(*"MJPG")
            )

            if self.capture.isOpened():

                self.capture.set(
                    cv2.CAP_PROP_FRAME_WIDTH,
                    self.width
                )

                self.capture.set(
                    cv2.CAP_PROP_FRAME_HEIGHT,
                    self.height
                )

                self.capture.set(
                    cv2.CAP_PROP_FPS,
                    self.target_fps
                )

                print(
                    "[INFO] Camera reconnected successfully."
                )

                return True

        print("[ERROR] Unable to reconnect to webcam.")
        return False

    def get_fps(self):
        """Calculate average FPS."""

        self.frame_count += 1

        current_time = time.time()
        elapsed_time = (
            current_time - self.fps_start_time
        )

        if elapsed_time >= 1.0:
            self.fps = (
                self.frame_count / elapsed_time
            )

            self.frame_count = 0
            self.fps_start_time = current_time

        return int(self.fps)

    def stop(self):
        """Release webcam resources."""

        if self.capture is not None:
            self.capture.release()
            self.capture = None

            print("[INFO] Camera released.")

        cv2.destroyAllWindows()