# Laptop presentation demo

## Website demo

Open https://weeding-rover-manas-demo.themusharaff.chatgpt.site
The published Site is public; anyone with the link can view it.
It includes five sample scenarios and downloadable Python targeting results.
It uses prepared backend outputs, not a live camera or a running Python API.

For a local browser demo, run `python3 -m http.server 8080 --directory website/dist`
from the project folder, then open http://localhost:8080.

## Desktop demo

From the project folder, run:

```bash
python3 -m scripts.demo_project
```

This native desktop demo needs Python with Tkinter. It does not need a camera,
model dependencies, internet, or robot hardware. It uses sample crop detections
and the actual `assign_crop_complement_targets` backend function.

## Two-minute presentation

1. Introduce the project: “Our rover aims to protect selected crops while
   identifying working points for four extraction modules.”
2. Select **Open working area**. Explain the four zones and red validation points.
3. Select **Crop in zone 2**. The backend suppresses that zone's point.
4. Select **Crops in zones 2 and 4**. Both crop zones are protected.
5. Select **Guard margin near crop**. The point is outside the crop box but
   within the 32-pixel protection margin, so zone 2 remains protected.
6. Select **Low-confidence crop**. A 30% confidence crop still blocks the point
   because the protection threshold is 25%.
7. Show the JSON output: these are the backend decisions for the displayed scene.
8. State the boundary: “This demonstrates targeting with simulated detections.
   The repository also contains trained YOLO weights and a camera inference
   script. Hardware timing, calibration, and actuation are future integration.”

`~crop` means a point outside the detected crop protection area; it is not a
confirmed weed classification or permission to actuate.

For a terminal rehearsal:

```bash
python3 -m scripts.demo_project --headless
python3 -m unittest discover -s tests -v
```
