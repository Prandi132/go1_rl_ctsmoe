"""Live body-frame velocity sliders for the MuJoCo policy viewer."""

import numpy as np


class VelocityCommandPanel:
    """Poll a Tk panel from the simulation thread and expose its velocity command."""

    def __init__(self, initial_command: np.ndarray, limits: np.ndarray) -> None:
        try:
            import tkinter as tk
        except ImportError as exc:
            raise RuntimeError("--interactive requires Tkinter in the deployment Python environment.") from exc

        try:
            self.window = tk.Tk()
        except tk.TclError as exc:
            raise RuntimeError("--interactive requires a graphical display for the velocity panel.") from exc

        self.window.title("MuJoCo velocity command")
        self.window.protocol("WM_DELETE_WINDOW", self.request_close)
        self.active = True
        self.values = []
        labels = ("Forward vx (m/s)", "Lateral vy (m/s)", "Yaw rate (rad/s)")
        for label, limit, initial in zip(labels, limits, initial_command):
            value = tk.DoubleVar(self.window)
            slider = tk.Scale(
                self.window, label=label, from_=-float(limit), to=float(limit),
                resolution=-1, digits=3, orient=tk.HORIZONTAL, variable=value, length=320,
            )
            slider.pack(fill="x", padx=12, pady=4)
            slider.set(float(np.clip(initial, -limit, limit)))
            self.values.append(value)
        tk.Button(self.window, text="Zero command", command=self.zero).pack(pady=8)

    def command(self) -> np.ndarray:
        return np.array([value.get() for value in self.values], dtype=np.float32)

    def zero(self) -> None:
        for value in self.values:
            value.set(0.0)

    def update(self) -> bool:
        self.window.update()
        return self.active

    def request_close(self) -> None:
        self.active = False

    def close(self) -> None:
        self.window.destroy()
