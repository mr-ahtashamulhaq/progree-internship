# Task 4 — Mini Project: Computer-Vision Object Detector and Frame-by-Frame Segmentation Pipeline

This task implements a lightweight computer-vision pipeline that extracts foreground shapes from video frames, tracks them across time, overlays a dynamic count vector, and exports frame-level performance metrics. It uses OpenCV rather than downloading a large neural-network checkpoint, which keeps the project reproducible in a clean environment and makes the image-processing stages visible.

## Pipeline

Each frame passes through grayscale conversion, Gaussian smoothing, and adaptive Gaussian thresholding. External contours are filtered by pixel area. Polygon approximation and contour circularity provide a practical shape label such as `circle`, `triangle`, `square`, `rectangle`, or `polygon`. A greedy nearest-centroid tracker assigns persistent IDs to detections in successive frames. The output overlay includes each bounding box, class label, confidence heuristic, track ID, frame index, object count, and shape-count vector.

| Stage | Purpose |
|---|---|
| Gaussian filter | Reduce high-frequency image noise before segmentation |
| Adaptive threshold | Separate locally bright foreground objects from the background |
| Contour extraction | Produce candidate object regions and pixel bounds |
| Area filtering | Remove regions below the configured minimum size |
| Shape classification | Combine polygon vertex count and circularity |
| Centroid tracking | Associate detections between adjacent frames |
| Metrics export | Store detection counts, processing times, shape totals, and IDs |

## Run the demo

From this directory, run the deterministic synthetic stream:

```bash
python3 demo.py --output-dir outputs
```

This creates an annotated MP4, `summary.json`, and `frame_metrics.csv`. To process a real video file instead:

```bash
python3 demo.py --input path/to/video.mp4 --output-dir outputs --max-frames 300
```

For webcam use, call `ShapeObjectDetector.process_video(0, output_path="outputs/webcam.mp4")` from a Python script. The implementation does not open GUI windows, so it is suitable for headless execution.

## Limitations and extension path

This is a classical contour-based detector, not a trained semantic detector. It works best when target objects have clear contrast against their background and remain within the configured pixel-area range. The tracker is intentionally simple and can lose identity when objects overlap, disappear for several frames, or move farther than the matching radius in one frame. A production system can replace `detect` with YOLO or another model while preserving the frame metrics, overlay, and tracking interfaces.

The accompanying [`whitepaper.md`](whitepaper.md) describes the design, experimental protocol, metrics, failure modes, and deployment considerations in detail.

## References

[1]: https://docs.opencv.org/4.x/d7/d4d/tutorial_py_thresholding.html "OpenCV thresholding tutorial"
[2]: https://docs.opencv.org/4.x/d4/d86/group__imgproc__filter.html "OpenCV image filtering"
[3]: https://docs.opencv.org/4.x/d3/dc0/group__imgproc__shape.html "OpenCV structural analysis and shape descriptors"
[4]: https://docs.opencv.org/4.x/d0/d4d/tutorial_py_colorspaces.html "OpenCV color-space conversion"

The implementation uses the OpenCV APIs documented for [thresholding][1], [filtering][2], [contour and shape analysis][3], and [color conversion][4].
