"""
VisionDrive AI
Main Entry Point
Task 1 - Module 3
"""

import collections
import json
import time

import cv2
import keyboard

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


CONFIG_PATH = "configs/config.json"


def load_config(config_path):
    """Load configuration from JSON."""

    with open(config_path, "r") as file:
        return json.load(file)


def save_config(config_path, config):
    """Save configuration to JSON."""

    with open(config_path, "w") as file:
        json.dump(
            config,
            file,
            indent=4
        )


def get_key_from_user(action_name):
    """
    Wait for the user to press a key.

    Returns:
        Keyboard key name.
    """

    print()
    print(
        f"Press the key for {action_name.upper()}..."
    )

    key = keyboard.read_key()

    print(
        f"Selected: {key}"
    )

    return key.lower()


def keyboard_setup(config_path, config):
    """
    Ask the user to select keyboard controls
    before starting the camera.
    """

    print()
    print("=" * 45)
    print("        VisionDrive AI")
    print("        KEYBOARD SETUP")
    print("=" * 45)

    print()
    print(
        "Select a key for each controller action."
    )

    print(
        "Press the required key when prompted."
    )

    print()

    selected_keys = {}

    actions = [
        ("accelerate", "Accelerate"),
        ("brake", "Brake"),
        ("left", "Left"),
        ("right", "Right"),
        ("reverse", "Reverse"),
    ]

    # ---------------------------------------------
    # Ask user for every key directly
    # ---------------------------------------------

    for action_key, action_name in actions:

        while True:

            selected_key = get_key_from_user(
                action_name
            )

            # -----------------------------------------
            # Prevent duplicate keys
            # -----------------------------------------

            if selected_key in selected_keys.values():

                print()
                print(
                    "[WARNING] This key is already assigned."
                )

                print(
                    "Please choose a different key."
                )

                continue

            selected_keys[action_key] = selected_key

            break

    # ---------------------------------------------
    # Save selected mapping
    # ---------------------------------------------

    config["keys"] = selected_keys

    save_config(
        config_path,
        config
    )

    print()
    print("=" * 45)
    print("       KEYBOARD SETUP COMPLETE")
    print("=" * 45)

    print()
    print(
        f"Accelerate : {selected_keys['accelerate']}"
    )

    print(
        f"Brake      : {selected_keys['brake']}"
    )

    print(
        f"Left       : {selected_keys['left']}"
    )

    print(
        f"Right      : {selected_keys['right']}"
    )

    print(
        f"Reverse    : {selected_keys['reverse']}"
    )

    print()
    print(
        "[INFO] Keyboard mapping saved."
    )

    return config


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


def load_key_bindings(config_path):
    """Load keyboard mappings."""

    try:

        with open(config_path, "r") as file:
            config = json.load(file)

        return config.get(
            "keys",
            {}
        )

    except (
        FileNotFoundError,
        json.JSONDecodeError
    ):

        return None


def main():

    # =============================================
    # Load configuration
    # =============================================

    config = load_config(
        CONFIG_PATH
    )

    # =============================================
    # Keyboard setup BEFORE camera
    # =============================================

    config = keyboard_setup(
        CONFIG_PATH,
        config
    )

    key_bindings = config.get(
        "keys",
        {}
    )

    hold_frames_needed = config.get(
        "gesture_hold_frames",
        3
    )

    # =============================================
    # Camera
    # =============================================

    camera = CameraManager()

    # =============================================
    # Gesture Detector
    # =============================================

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

    # =============================================
    # Keyboard Mapper
    # =============================================

    key_mapper = KeyMapper(
        key_bindings
    )

    last_key_bindings = (
        key_bindings.copy()
    )

    # =============================================
    # Gesture history
    # =============================================

    gesture_history = collections.deque(
        maxlen=hold_frames_needed
    )

    try:

        camera.start()

        print()
        print(
            "[INFO] VisionDrive AI started."
        )

        print(
            "[INFO] Press Q to quit."
        )

        # =========================================
        # Main loop
        # =========================================

        while True:

            loop_start = (
                time.perf_counter()
            )

            # -------------------------------------
            # Runtime key mapping reload
            # -------------------------------------

            current_key_bindings = (
                load_key_bindings(
                    CONFIG_PATH
                )
            )

            if (
                current_key_bindings is not None
                and current_key_bindings
                != last_key_bindings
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

            # -------------------------------------
            # Camera
            # -------------------------------------

            capture_start = (
                time.perf_counter()
            )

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

            # -------------------------------------
            # Mirror camera
            # -------------------------------------

            if config.get(
                "mirror_camera",
                True
            ):

                frame = cv2.flip(
                    frame,
                    1
                )

            # -------------------------------------
            # Gesture detection
            # -------------------------------------

            detection_start = (
                time.perf_counter()
            )

            result = detector.process(
                frame
            )

            detection_time = (
                time.perf_counter()
                - detection_start
            )

            frame = result[
                "annotated_frame"
            ]

            gesture = result[
                "gesture"
            ]

            zone = result[
                "zone"
            ]

            # -------------------------------------
            # Gesture history / debounce
            # -------------------------------------

            gesture_history.append(
                gesture
            )

            stable_actions = set()

            if (
                len(gesture_history)
                == gesture_history.maxlen
                and len(set(gesture_history))
                == 1
            ):

                stable_gesture = (
                    gesture_history[0]
                )

                stable_actions = (
                    gesture_to_actions(
                        stable_gesture,
                        zone
                    )
                )

            # -------------------------------------
            # Keyboard actions
            # -------------------------------------

            key_mapper.set_active_actions(
                stable_actions
            )

            # -------------------------------------
            # Debug
            # -------------------------------------

            print(
                f"[DEBUG] Gesture: {gesture}, "
                f"Zone: {zone}"
            )

            print(
                f"[ACTION] {stable_actions}"
            )

            # -------------------------------------
            # FPS
            # -------------------------------------

            loop_time = (
                time.perf_counter()
                - loop_start
            )

            if loop_time > 0:

                actual_fps = (
                    1.0 / loop_time
                )

            else:

                actual_fps = 0.0

            # -------------------------------------
            # Frame dimensions
            # -------------------------------------

            height, width = (
                frame.shape[:2]
            )

            # =====================================
            # Clean debug overlay
            # =====================================

            overlay = frame.copy()

            cv2.rectangle(
                overlay,
                (10, 10),
                (300, 125),
                (0, 0, 0),
                -1
            )

            cv2.addWeighted(
                overlay,
                0.55,
                frame,
                0.45,
                0,
                frame
            )

            # -------------------------------------
            # FPS
            # -------------------------------------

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

            # -------------------------------------
            # Capture time
            # -------------------------------------

            cv2.putText(
                frame,
                f"Capture: "
                f"{capture_time * 1000:.1f} ms",
                (20, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

            # -------------------------------------
            # Detection time
            # -------------------------------------

            cv2.putText(
                frame,
                f"Detection: "
                f"{detection_time * 1000:.1f} ms",
                (20, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

            # -------------------------------------
            # Gesture
            # -------------------------------------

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

            # -------------------------------------
            # Current action
            # -------------------------------------

            if stable_actions:

                action_text = (
                    " + ".join(
                        sorted(
                            stable_actions
                        )
                    ).upper()
                )

            else:

                action_text = "NONE"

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

            # =====================================
            # Display
            # =====================================

            cv2.imshow(
                "VisionDrive AI - Camera Test",
                frame
            )

            # -------------------------------------
            # Quit
            # -------------------------------------

            if (
                cv2.waitKey(1) & 0xFF
                == ord("q")
            ):

                break

    except Exception as error:

        print(
            f"[ERROR] {error}"
        )

    finally:

        key_mapper.release_all()

        detector.close()

        camera.stop()

        cv2.destroyAllWindows()

        print(
            "[INFO] VisionDrive AI stopped."
        )


if __name__ == "__main__":
    main()