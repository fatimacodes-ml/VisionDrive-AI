"""
VisionDrive AI
Module: Key Mapper
"""

import keyboard


class KeyMapper:
    """Maps controller actions to keyboard keys."""

    def __init__(self, key_bindings):
        self.key_bindings = key_bindings
        self._held = set()

    def set_active_actions(self, actions):
        """Press new actions and release inactive actions."""

        actions = {
            action
            for action in actions
            if action in self.key_bindings
        }

        to_release = self._held - actions
        to_press = actions - self._held

        for action in to_release:
            keyboard.release(self.key_bindings[action])
            self._held.discard(action)

        for action in to_press:
            keyboard.press(self.key_bindings[action])
            self._held.add(action)

    def release_all(self):
        """Release all currently held keys."""

        for action in list(self._held):
            key = self.key_bindings.get(action)

            if key:
                keyboard.release(key)

        self._held.clear()