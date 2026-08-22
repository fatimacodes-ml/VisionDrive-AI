"""
VisionDrive AI
Main Entry Point
Task 1 - Module 3
"""

import collections
import json
import time
import cv2

from core.camera import CameraManager
from core.gesture_detector import (
    GestureDetector,
    GESTURE_INDEX_POINT,
    GESTURE_FIST,
    GESTURE_OPEN_PALM,
    ZONE_LEFT,
    ZONE_RIGHT,
)
from core.key_mapper import KeyMapper

def load_key_bindings(config_path):
    """Load current keyboard mappings from config.json."""

    try:
        with open(config_path, "r") as file:
            config = json.load(file)

        return config.get("keys", {})

    except (FileNotFoundError, json.JSONDecodeError):
        return None

def gesture_to_actions(gesture, zone):
    """Convert gesture + zone into controller actions."""

    actions = set()

    # Open palm = Brake
    if gesture == GESTURE_OPEN_PALM:
        actions.add("brake")

    # Fist = Accelerate + steering
    elif gesture == GESTURE_FIST:
        actions.add("accelerate")

        if zone == ZONE_LEFT:
            actions.add("left")

        elif zone == ZONE_RIGHT:
            actions.add("right")

    # Index finger = Steering
    elif gesture == GESTURE_INDEX_POINT:

        if zone == ZONE_LEFT:
            actions.add("left")

        elif zone == ZONE_RIGHT:
            actions.add("right")

    return actions

def main():

    # Load configuration
    config_path = "configs/config.json"

    with open(config_path, "r") as file:
        config = json.load(file)

    # Number of same frames required for stable gesture
    hold_frames_needed = config.get("gesture_hold_frames", 3)

    # Key bindings
    key_bindings = config.get("keys", {})

    camera = CameraManager()

    detector = GestureDetector(
        detection_confidence=config.get(
            "detection_confidence", 0.7
        ),
        tracking_confidence=config.get(
            "tracking_confidence", 0.7
        ),
    )

    key_mapper = KeyMapper(key_bindings)
    last_key_bindings = key_bindings.copy()

    # Gesture history for debounce
    gesture_history = collections.deque(
        maxlen=hold_frames_needed
    )

    try:

        camera.start()

        print("[INFO] VisionDrive AI started.")
        print("[INFO] Press Q to quit.")

        while True:

            loop_start = time.perf_counter()
                    # -------------------------
            # Runtime key mapping reload
            # -------------------------
            current_key_bindings = load_key_bindings(
                config_path
            )

            if (
                current_key_bindings is not None
                and current_key_bindings != last_key_bindings
            ):

                # Release old held keys first
                key_mapper.release_all()

                # Apply new mapping
                key_mapper.key_bindings = (
                    current_key_bindings
                )

                last_key_bindings = (
                    current_key_bindings.copy()
                )

                print(
                    "[INFO] Keyboard mapping updated."
                )
            # -------------------------
            # Camera
            # -------------------------
            capture_start = time.perf_counter()

            frame = camera.read_frame()

            capture_time = (
                time.perf_counter() - capture_start
            )

            if frame is None:
                print("[WARNING] Failed to read frame.")
                break

            # -------------------------
            # Mirror camera
            # -------------------------
            if config.get("mirror_camera", True):
                frame = cv2.flip(frame, 1)

            # -------------------------
            # Gesture detection
            # -------------------------
            detection_start = time.perf_counter()

            result = detector.process(frame)

            detection_time = (
                time.perf_counter() - detection_start
            )

            frame = result["annotated_frame"]

            gesture = result["gesture"]
            zone = result["zone"]

            # -------------------------
            # Gesture history / debounce
            # -------------------------
            gesture_history.append(gesture)

            stable_actions = set()

            if (
                len(gesture_history)
                == gesture_history.maxlen
                and len(set(gesture_history)) == 1
            ):

                stable_gesture = gesture_history[0]

                stable_actions = gesture_to_actions(
                    stable_gesture,
                    zone
                )

            # -------------------------
            # Keyboard actions
            # -------------------------
            key_mapper.set_active_actions(
                stable_actions
            )
                        # -------------------------
            # Active action / key display
            # -------------------------
            active_key_text = "None"

            if stable_actions:
                active_keys = []

                for action in stable_actions:
                    key = key_mapper.key_bindings.get(action)

                    if key:
                        active_keys.append(
                            f"{action.upper()} = {key.upper()}"
                        )

                if active_keys:
                    active_key_text = " | ".join(active_keys)

            cv2.putText(
                frame,
                f"Action: {active_key_text}",
                (20, 210),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2
            )
            # -------------------------
            # FPS calculation
            # -------------------------
            loop_time = (
                time.perf_counter() - loop_start
            )

            if loop_time > 0:
                actual_fps = 1 / loop_time
            else:
                actual_fps = 0

            # -------------------------
            # Diagnostic information
            # -------------------------
            cv2.putText(
                frame,
                f"FPS: {actual_fps:.1f}",
                (20, 110),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
            )

            cv2.putText(
                frame,
                f"Capture: {capture_time * 1000:.1f} ms",
                (20, 145),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )

            cv2.putText(
                frame,
                f"Detection: {detection_time * 1000:.1f} ms",
                (20, 175),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )

            # -------------------------
            # Display
            # -------------------------
            cv2.imshow(
                "VisionDrive AI - Camera Test",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except Exception as error:

        print(f"[ERROR] {error}")

    finally:

        # Release all held keyboard keys
        key_mapper.release_all()

        # Close MediaPipe
        detector.close()

        # Release camera
        camera.stop()

        print("[INFO] VisionDrive AI stopped.")


if __name__ == "__main__":
    main()