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
        self.root.title("VisionDrive AI - Key Mapping")
        self.root.geometry("420x350")
        self.root.resizable(False, False)

        self.config = self.load_config()

        self.key_vars = {}

        self.create_ui()

    def load_config(self):

        with open(CONFIG_PATH, "r") as file:
            return json.load(file)

    def create_ui(self):

        title = tk.Label(
            self.root,
            text="VisionDrive AI",
            font=("Arial", 18, "bold")
        )
        title.pack(pady=(15, 5))

        subtitle = tk.Label(
            self.root,
            text="Select keyboard keys for each action",
            font=("Arial", 10)
        )
        subtitle.pack(pady=(0, 15))

        frame = tk.Frame(self.root)
        frame.pack()

        actions = [
            ("Accelerate", "up"),
            ("Brake", "brake"),
            ("Left", "left"),
            ("Right", "right"),
            ("Reverse", "reverse"),
        ]

        for row, (label_text, action) in enumerate(actions):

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
                pady=7
            )

            current_key = self.config.get(
                "keys", {}
            ).get(action, "")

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
                pady=7
            )

        save_button = tk.Button(
            self.root,
            text="Save Key Mapping",
            command=self.save_config,
            width=20,
            font=("Arial", 10, "bold")
        )
        save_button.pack(pady=20)

    def save_config(self):

        for action, variable in self.key_vars.items():

            self.config["keys"][action] = (
                variable.get()
            )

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


def main():

    root = tk.Tk()

    SettingsUI(root)

    root.mainloop()


if __name__ == "__main__":
    main()