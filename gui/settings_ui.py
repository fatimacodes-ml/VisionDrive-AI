"""
VisionDrive AI
Module: Settings UI
Task: Runtime Key Mapping
"""

import json
import tkinter as tk
from tkinter import ttk, messagebox
from pathlib import Path


CONFIG_PATH = (
    Path(__file__).resolve().parent.parent
    / "configs"
    / "config.json"
)


AVAILABLE_KEYS = [
    "w",
    "a",
    "s",
    "d",
    "up",
    "down",
    "left",
    "right",
    "space",
    "shift",
    "ctrl",
]


class SettingsUI:
    """Runtime keyboard mapping settings."""

    def __init__(self, root):
        self.root = root

        self.root.title(
            "VisionDrive AI - Key Mapping"
        )

        self.root.geometry(
            "450x400"
        )

        self.root.resizable(
            False,
            False
        )

        self.config = self.load_config()

        self.key_vars = {}

        self.create_ui()

    def load_config(self):
        """Load current configuration."""

        try:
            with open(
                CONFIG_PATH,
                "r"
            ) as file:
                return json.load(file)

        except (
            FileNotFoundError,
            json.JSONDecodeError
        ):
            return {
                "keys": {
                    "accelerate": "w",
                    "brake": "space",
                    "left": "a",
                    "right": "d",
                    "reverse": "s",
                }
            }

    def create_ui(self):

        title = tk.Label(
            self.root,
            text="VisionDrive AI",
            font=("Arial", 18, "bold")
        )

        title.pack(
            pady=(20, 5)
        )

        subtitle = tk.Label(
            self.root,
            text="Select keyboard keys for each action",
            font=("Arial", 10)
        )

        subtitle.pack(
            pady=(0, 20)
        )

        frame = tk.Frame(
            self.root
        )

        frame.pack()

        # IMPORTANT:
        # These action names must match
        # main.py and KeyMapper.

        actions = [
            ("Accelerate", "accelerate"),
            ("Brake", "brake"),
            ("Left", "left"),
            ("Right", "right"),
            ("Reverse", "reverse"),
        ]

        for row, (
            label_text,
            action
        ) in enumerate(actions):

            label = tk.Label(
                frame,
                text=f"{label_text}:",
                width=15,
                anchor="w",
                font=("Arial", 11)
            )

            label.grid(
                row=row,
                column=0,
                padx=10,
                pady=8
            )

            current_key = (
                self.config
                .get("keys", {})
                .get(action, "")
            )

            variable = tk.StringVar(
                value=current_key
            )

            self.key_vars[action] = variable

            dropdown = ttk.Combobox(
                frame,
                textvariable=variable,
                values=AVAILABLE_KEYS,
                state="readonly",
                width=15
            )

            dropdown.grid(
                row=row,
                column=1,
                padx=10,
                pady=8
            )

        save_button = tk.Button(
            self.root,
            text="Save & Continue",
            command=self.save_config,
            width=20,
            font=("Arial", 10, "bold")
        )

        save_button.pack(
            pady=25
        )

    def save_config(self):
        """Save selected keyboard mappings."""

        if "keys" not in self.config:
            self.config["keys"] = {}

        for action, variable in self.key_vars.items():

            selected_key = variable.get().strip()

            if not selected_key:
                messagebox.showwarning(
                    "Missing Key",
                    f"Please select a key for {action}."
                )
                return

            self.config["keys"][action] = (
                selected_key
            )

        try:

            with open(
                CONFIG_PATH,
                "w"
            ) as file:

                json.dump(
                    self.config,
                    file,
                    indent=4
                )

            messagebox.showinfo(
                "Saved",
                "Keyboard mapping saved successfully."
            )

            self.root.destroy()

        except OSError as error:

            messagebox.showerror(
                "Save Error",
                f"Unable to save configuration:\n{error}"
            )


def main():

    root = tk.Tk()

    SettingsUI(root)

    root.mainloop()


if __name__ == "__main__":
    main()