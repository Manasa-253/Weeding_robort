"""Laptop demonstration of real targeting logic with simulated crop detections."""

import argparse
import json

from ai_validation.targeting import (
    Detection, TargetingConfig, assign_crop_complement_targets,
)

WIDTH, HEIGHT = 800, 400
POLICY = TargetingConfig()
SCENARIOS = {
    "1. Open working area": [],
    "2. Crop in zone 2": [Detection("crop", 0.92, 280, 270, 320, 355)],
    "3. Crops in zones 2 and 4": [
        Detection("crop", 0.92, 280, 270, 320, 355),
        Detection("crop", 0.88, 680, 270, 720, 355),
    ],
    "4. Guard margin near crop": [Detection("crop", 0.85, 250, 270, 275, 355)],
    "5. Low-confidence crop": [Detection("crop", 0.30, 280, 270, 320, 355)],
}


def evaluate(detections):
    targets = assign_crop_complement_targets(detections, WIDTH, HEIGHT, POLICY)
    available = {target.zone_index + 1 for target in targets}
    return {
        "mode": "SIMULATION — sample detections, real targeting logic",
        "actuators_connected": False,
        "protected_zones": [zone for zone in range(1, 5) if zone not in available],
        "targets": [
            {"zone": target.zone_index + 1, "label": "not_crop",
             "x": target.center_x, "y": target.center_y}
            for target in targets
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="Print all scenario results.")
    args = parser.parse_args()
    if args.headless:
        for name, detections in SCENARIOS.items():
            print(json.dumps({"scenario": name, **evaluate(detections)}))
        return

    import tkinter as tk
    from tkinter import ttk

    root = tk.Tk()
    root.title("Weeding Robot | Laptop Demo")
    root.configure(bg="#101b2a")
    tk.Label(root, text="WEEDING ROBOT", font=("Helvetica", 25, "bold"),
             bg="#101b2a", fg="white").pack(pady=(18, 3))
    tk.Label(root, text="SIMULATION • Sample crop boxes → real protection and targeting logic",
             bg="#101b2a", fg="#9fd8e8").pack()
    tk.Label(root, text="Green = crop   •   Dashed box = 32 px guard   •   Red cross = ~crop validation point",
             bg="#101b2a", fg="white").pack(pady=10)
    canvas = tk.Canvas(root, width=WIDTH, height=HEIGHT, bg="#362c22", highlightthickness=0)
    canvas.pack(padx=20)
    controls = ttk.Frame(root)
    controls.pack(pady=12)
    status = tk.StringVar()
    tk.Label(root, textvariable=status, bg="#101b2a", fg="white",
             font=("Helvetica", 13), wraplength=800).pack(pady=5)
    output = tk.Text(root, height=9, width=100, bg="#182638", fg="#c8e6ed")
    output.pack(padx=20, pady=10)
    tk.Label(root, text="Validation only. ~crop does not confirm a weed. Motors and extraction are not connected.",
             bg="#101b2a", fg="#f4c77a").pack(pady=(0, 16))

    def show(name):
        detections = SCENARIOS[name]
        result = evaluate(detections)
        canvas.delete("all")
        roi_y = HEIGHT * POLICY.working_roi_top
        canvas.create_rectangle(0, roi_y, WIDTH, HEIGHT, fill="#453c29", outline="")
        canvas.create_line(0, roi_y, WIDTH, roi_y, fill="#79b9db", width=2)
        canvas.create_text(12, 24, text=name, anchor="w", fill="white", font=("Helvetica", 17, "bold"))
        canvas.create_text(12, roi_y - 15, text="Working region starts below this line", anchor="w", fill="#a5d8f2")
        for zone in range(4):
            x = zone * WIDTH / 4
            canvas.create_line(x, roi_y, x, HEIGHT, fill="#8c8667")
            protected = zone + 1 in result["protected_zones"]
            canvas.create_text(x + 100, roi_y + 24,
                               text=f"ZONE {zone + 1}: " + ("PROTECTED" if protected else "OPEN"),
                               fill="#89eda4" if protected else "#ffcf91")
        for crop in detections:
            g = POLICY.crop_guard_px
            canvas.create_rectangle(crop.x1-g, crop.y1-g, crop.x2+g, crop.y2+g,
                                    outline="#8fe8a3", dash=(6, 4), width=2)
            canvas.create_rectangle(crop.x1, crop.y1, crop.x2, crop.y2, fill="#41875a", outline="#9effb1", width=2)
            canvas.create_text(crop.x1, crop.y1-g-12, anchor="w",
                               text=f"crop {crop.confidence:.0%}", fill="#a5ffc0")
        for target in result["targets"]:
            x, y = target["x"], target["y"]
            canvas.create_line(x-12, y, x+12, y, fill="#ff786d", width=3)
            canvas.create_line(x, y-12, x, y+12, fill="#ff786d", width=3)
            canvas.create_text(x, y+30, text="~crop", fill="#ffaaa3")
        status.set(f"{len(result['targets'])} validation points | Protected zones: {result['protected_zones']} | No actuator commands")
        output.configure(state="normal")
        output.delete("1.0", "end")
        output.insert("end", json.dumps(result, indent=2))
        output.configure(state="disabled")

    for index, name in enumerate(SCENARIOS):
        ttk.Button(controls, text=name, command=lambda n=name: show(n)).grid(row=index // 3, column=index % 3, padx=4, pady=4)
    show(next(iter(SCENARIOS)))
    root.mainloop()


if __name__ == "__main__":
    main()
