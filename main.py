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

    # ---------------------------------
    # INDEX POINT = BRAKE
    # ---------------------------------
    if gesture == GESTURE_INDEX_POINT:
        actions.add("brake")

    # ---------------------------------
    # FIST = ACCELERATE + STEERING
    # ---------------------------------
    elif gesture == GESTURE_FIST:

        actions.add("accelerate")

        if zone == ZONE_LEFT:
            actions.add("left")

        elif zone == ZONE_RIGHT:
            actions.add("right")

    # ---------------------------------
    # OPEN PALM = REVERSE + STEERING
    # ---------------------------------
    elif gesture == GESTURE_OPEN_PALM:

        actions.add("reverse")

        if zone == ZONE_LEFT:
            actions.add("left")

        elif zone == ZONE_RIGHT:
            actions.add("right")

    return actions


def main():

    # ---------------------------------
    # Load configuration
    # ---------------------------------
    config_path = "configs/config.json"

    with open(config_path, "r") as file:
        config = json.load(file)

    hold_frames_needed = config.get(
        "gesture_hold_frames",
        3
    )

    key_bindings = config.get(
        "keys",
        {}
    )

    # ---------------------------------
    # Camera
    # ---------------------------------
    camera = CameraManager()

    # ---------------------------------
    # Gesture Detector
    # ---------------------------------
    detector = GestureDetector(
        detection_confidence=config.get(
            "detection_confidence",
            0.7
        ),
        tracking_confidence=config.get(
            "tracking_confidence",
            0.7
        ),
    )

    # ---------------------------------
    # Keyboard Mapper
    # ---------------------------------
    key_mapper = KeyMapper(key_bindings)

    last_key_bindings = key_bindings.copy()

    # ---------------------------------
    # Gesture history
    # ---------------------------------
    gesture_history = collections.deque(
        maxlen=hold_frames_needed
    )

    try:
        camera.start()

        print("[INFO] VisionDrive AI started.")
        print("[INFO] Press Q to quit.")


        while True:
        

       

            loop_start = time.perf_counter()

            # ---------------------------------
            # Runtime key mapping reload
            # ---------------------------------
            current_key_bindings = load_key_bindings(
                config_path
            )

            if (
                current_key_bindings is not None
                and current_key_bindings != last_key_bindings
            ):

                key_mapper.release_all()

                key_mapper.key_bindings = (
                    current_key_bindings
                )

                last_key_bindings = (
                    current_key_bindings.copy()
                )

                print(
                    "[INFO] Keyboard mapping updated."
                )

            # ---------------------------------
            # Camera
            # ---------------------------------
            capture_start = time.perf_counter()

            frame = camera.read_frame()

            capture_time = (
                time.perf_counter()
                - capture_start
            )

            if frame is None:
                print(
                    "[WARNING] Failed to read frame."
                )
                break

            # ---------------------------------
            # Mirror camera
            # ---------------------------------
            if config.get(
                "mirror_camera",
                True
            ):
                frame = cv2.flip(
                    frame,
                    1
                )

            # ---------------------------------
            # Gesture detection
            # ---------------------------------
            detection_start = time.perf_counter()

            result = detector.process(frame)

            detection_time = (
                time.perf_counter()
                - detection_start
            )

            # Use detector's annotated frame
            frame = result["annotated_frame"]

            gesture = result["gesture"]
            zone = result["zone"]

            # ---------------------------------
            # Gesture history / debounce
            # ---------------------------------
            gesture_history.append(
                gesture
            )

            stable_actions = set()

            if (
                len(gesture_history)
                == gesture_history.maxlen
                and len(set(gesture_history)) == 1
            ):

                stable_gesture = (
                    gesture_history[0]
                )

                stable_actions = gesture_to_actions(
                    stable_gesture,
                    zone
                )

            # ---------------------------------
            # Keyboard actions
            # ---------------------------------
            key_mapper.set_active_actions(
                stable_actions
            )
            print(
                f"[ACTION] {stable_actions}"
            )
            # ---------------------------------
            # FPS
            # ---------------------------------
            loop_time = (
                time.perf_counter()
                - loop_start
            )

            if loop_time > 0:
                actual_fps = 1.0 / loop_time
            else:
                actual_fps = 0.0

            # ---------------------------------
            # Frame dimensions
            # ---------------------------------
            height, width = frame.shape[:2]

            # =================================================
            # CLEAN DEBUG OVERLAY
            # =================================================

            # Background panel for diagnostic information
            overlay = frame.copy()

            cv2.rectangle(
                overlay,
                (10, 10),
                (300, 125),
                (0, 0, 0),
                -1
            )

            # Make panel slightly transparent
            cv2.addWeighted(
                overlay,
                0.55,
                frame,
                0.45,
                0,
                frame
            )

            # ---------------------------------
            # FPS
            # ---------------------------------
            cv2.putText(
                frame,
                f"FPS: {actual_fps:.1f}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2,
                cv2.LINE_AA
            )

            # ---------------------------------
            # Capture time
            # ---------------------------------
            cv2.putText(
                frame,
                f"Capture: {capture_time * 1000:.1f} ms",
                (20, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

            # ---------------------------------
            # Detection time
            # ---------------------------------
            cv2.putText(
                frame,
                f"Detection: {detection_time * 1000:.1f} ms",
                (20, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

            # ---------------------------------
            # Gesture
            # ---------------------------------
            gesture_name = str(
                gesture
            ).replace(
                "_",
                " "
            ).upper()

            cv2.putText(
                frame,
                f"Gesture: {gesture_name}",
                (20, 115),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (0, 255, 255),
                1,
                cv2.LINE_AA
            )

            # ---------------------------------
            # Current action
            # ---------------------------------
            if stable_actions:

                action_text = " + ".join(
                    sorted(stable_actions)
                ).upper()

            else:

                action_text = "NONE"

            # Bottom-left action display
            cv2.rectangle(
                frame,
                (10, height - 55),
                (330, height - 10),
                (0, 0, 0),
                -1
            )

            cv2.putText(
                frame,
                f"Action: {action_text}",
                (20, height - 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2,
                cv2.LINE_AA
            )

            # =================================================
            # DISPLAY
            # =================================================

            cv2.imshow(
                "VisionDrive AI - Camera Test",
                frame
            )

            # ---------------------------------
            # Quit
            # ---------------------------------
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except Exception as error:

        print(
            f"[ERROR] {error}"
        )

    finally:

        # Release keyboard keys
        key_mapper.release_all()

        # Close detector
        detector.close()

        # Stop camera
        camera.stop()

        cv2.destroyAllWindows()

        print(
            "[INFO] VisionDrive AI stopped."
        )


if __name__ == "__main__":
    main()