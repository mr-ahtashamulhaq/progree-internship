# Task 4: Computer Vision Object Detector

This task processes video frames with OpenCV. It detects simple shapes, tracks them, draws an overlay, and writes frame metrics.

The pipeline does not download model weights. It uses image-processing steps that are visible in the source code.

## Pipeline

The pipeline converts each frame to gray scale. It applies a Gaussian filter. It then applies adaptive thresholding.

The pipeline finds external contours in the binary image. It removes contours outside the configured pixel-area range.

The pipeline uses polygon points and contour circularity to assign a shape label. The labels include `circle`, `triangle`, `square`, `rectangle`, and `polygon`.

The tracker compares current centroids with centroids from the previous frame. It gives each matching object a persistent track ID.

The overlay shows the frame number, object count, shape-count vector, bounding boxes, labels, confidence values, and track IDs.

| Stage | Result |
|---|---|
| Gaussian filter | A smoother gray-scale image |
| Adaptive threshold | A binary foreground mask |
| Contour search | Candidate object regions |
| Area filter | Regions within the pixel limits |
| Shape analysis | A shape label and a geometric confidence value |
| Centroid tracking | A track ID for each object |
| Metrics export | JSON and CSV frame data |

## Run the demo

Change to this task folder.

```bash
cd task-4-object-detector
```

Run the synthetic video demo.

```bash
python3 demo.py --output-dir outputs --max-frames 24
```

The command writes an annotated MP4 file, `summary.json`, and `frame_metrics.csv`.

Process a video file.

```bash
python3 demo.py \
  --input path/to/video.mp4 \
  --output-dir outputs \
  --max-frames 300
```

The Python API also accepts a webcam index. Use `0` as the input value for the first webcam.

```python
from object_detector import ShapeObjectDetector

detector = ShapeObjectDetector(min_area=450)
metrics, video_path = detector.process_video(0, output_path="outputs/webcam.mp4")
```

## Metrics

The summary contains frame count, mean processing time, 95th-percentile processing time, detection counts, unique track IDs, and shape totals.

The CSV file contains one row for each frame. Use the file in a spreadsheet or a plotting program.

## Limits

This detector works best when objects have clear contrast against the background. Texture, shadows, and touching objects can create incorrect contours.

The tracker can change an object ID after an occlusion. It can also create a new ID when an object moves too far between frames.

A trained detector and a stronger multi-object tracker can replace the contour detector. The frame metric format can remain the same.

Read [`whitepaper.md`](whitepaper.md) for the method, evaluation plan, limits, and deployment notes.

## References

[1]: https://docs.opencv.org/4.x/d7/d4d/tutorial_py_thresholding.html "OpenCV thresholding"
[2]: https://docs.opencv.org/4.x/d4/d86/group__imgproc__filter.html "OpenCV image filtering"
[3]: https://docs.opencv.org/4.x/d3/dc0/group__imgproc__shape.html "OpenCV shape analysis"
[4]: https://docs.opencv.org/4.x/d0/d4d/tutorial_py_colorspaces.html "OpenCV color conversion"

The code follows the public OpenCV references for thresholding [1], filtering [2], contour analysis [3], and color conversion [4].
