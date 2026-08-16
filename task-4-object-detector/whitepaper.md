# Performance Whitepaper: A Reproducible OpenCV Shape Detection and Frame-by-Frame Tracking Pipeline

## Abstract

This whitepaper presents a reproducible computer-vision pipeline for detecting, classifying, and tracking simple target shapes in video streams. The implementation addresses the internship requirement for a real-time processing workflow by combining Gaussian filtering, adaptive thresholding, contour extraction, pixel-area filtering, shape descriptors, nearest-centroid association, dynamic overlays, and frame-level telemetry. The design deliberately uses classical OpenCV operations rather than a downloaded neural-network checkpoint. That choice makes the complete inference path inspectable, keeps the demo runnable without model weights, and provides a clear baseline against which a YOLO-style detector can later be evaluated.

The system is evaluated on a deterministic synthetic stream containing a moving circle, rectangle, and triangle. Evaluation focuses on frame throughput, detection-count stability, track continuity, shape-count vectors, and the behavior of the pipeline under the assumptions required by contour segmentation. The results should not be interpreted as a general object-detection benchmark: the input distribution is controlled, the objects are high contrast, and the detector has no learned semantic representation. The main contribution is an end-to-end reference implementation with measurable interfaces and explicit failure modes.

## 1. Problem definition and objectives

A video-processing agent must convert a sequence of images into structured observations that can be consumed by a downstream controller, dashboard, or analytics process. For each frame, the system should identify target regions, estimate a label, retain enough geometry for a bounding box, associate observations with existing tracks, render an explanation on the frame, and record metrics that make performance auditable. A useful implementation must also behave predictably when no objects are present or when the input source ends unexpectedly.

The project therefore defines a frame-level contract. Given a BGR image, the detector returns zero or more observations. Each observation contains a shape label, a bounding box, a centroid, an area, a confidence heuristic, and a track ID. The processing loop adds a frame index, timestamp, processing duration, detection count, shape-count vector, and the IDs observed in that frame. This contract separates perception from telemetry and allows a neural detector to replace the contour detector without changing the output schema.

The specific objectives are:

1. Apply a Gaussian filter before segmentation to reduce small, high-frequency noise.
2. Use adaptive thresholding so that local illumination changes do not require one global threshold.
3. Extract and filter connected foreground regions by pixel area.
4. Classify simple shapes from contour geometry rather than from a learned model.
5. Track detections across frames with a transparent nearest-centroid association rule.
6. Overlay dynamic text and boxes so that the output can be inspected by a human.
7. Export frame-by-frame metrics for repeatable analysis.

## 2. System architecture

The pipeline is organized into six stages. The first stage converts the frame to grayscale and applies a Gaussian blur. The second stage uses adaptive Gaussian thresholding with an odd neighborhood size and a constant subtraction term. The third stage finds external contours and rejects regions outside the configured area bounds. The fourth stage estimates shape from polygon approximation and contour circularity. The fifth stage assigns track IDs by comparing current centroids with the previous frame. The last stage draws the overlay and writes metrics.

| Stage | Input | Output | Main control parameters |
|---|---|---|---|
| Preprocess | BGR or grayscale frame | Binary mask | Gaussian kernel, adaptive block size, threshold constant |
| Candidate extraction | Binary mask | External contours | Retrieval mode, chain approximation |
| Pixel-bound filter | Contours | Candidate regions | Minimum and maximum area |
| Shape descriptor | Candidate contour | Label and confidence heuristic | Polygon epsilon, circularity threshold |
| Association | Detections and previous tracks | Persistent IDs | Maximum centroid distance |
| Reporting | Frame and detections | Overlay and metrics | Frame rate, output path, frame limit |

OpenCV documents thresholding as a family of methods for converting grayscale images to binary masks, including adaptive methods that compute a threshold for a local neighborhood [1]. Gaussian filtering is used before thresholding because image noise can create fragmented or spurious contours; the filtering API is documented in the OpenCV image-processing reference [2]. Contour area, perimeter, polygon approximation, and bounding rectangles are standard structural descriptors exposed by OpenCV [3].

## 3. Image-processing method

### 3.1 Gaussian filtering

The input frame is converted to a single intensity channel when necessary. A Gaussian kernel smooths local variation while preserving broad object boundaries. The default kernel is 5 × 5, and the implementation validates that the value is odd and at least 3. This validation is important because OpenCV requires a meaningful neighborhood for the blur operation. A larger kernel can suppress more noise but can also soften thin structures and move the apparent boundary inward.

### 3.2 Adaptive thresholding

After smoothing, the detector applies adaptive Gaussian thresholding with an inverted binary output. The inversion makes dark foreground shapes on a light synthetic background appear as white connected components in the mask. The neighborhood size is 31 pixels and the constant is 7 in the default configuration. These values are not universal; they should be tuned to the object scale, illumination variation, and camera noise of the target stream.

Adaptive thresholding is preferable to one global threshold when the background has gradients or the illumination changes across the image. It can, however, amplify texture in a busy background. In a production system, the mask should be inspected on representative frames and the area filter should be tuned together with the threshold parameters.

### 3.3 Contours and pixel bounds

The detector searches for external contours and computes each contour area. Regions below the minimum area are rejected because they are likely noise or small fragments. A maximum area can optionally reject a large connected background region. For each accepted contour, the system computes the bounding rectangle and centroid from image moments. The centroid is more stable than the top-left box coordinate for simple translational motion and provides the observation used by the tracker.

### 3.4 Shape classification

The contour perimeter is approximated with the Douglas–Peucker method. Three vertices indicate a triangle. Four vertices are classified as a square when the bounding-box aspect ratio is close to one and as a rectangle otherwise. Contours with more than four vertices are labeled as polygons unless their circularity exceeds the circle threshold. Circularity is calculated as `4πA/P²`, where `A` is area and `P` is perimeter. The confidence value in this project is a geometric heuristic, not a calibrated probability. It communicates shape regularity and should not be compared directly with a neural detector's calibrated confidence score.

## 4. Tracking and overlay design

The tracker stores the previous centroid for every active track. For each detection in the new frame, it searches for the nearest unused previous track within the configured maximum distance. A match keeps the existing ID; otherwise, a new ID is created. Greedy association is intentionally simple and easy to audit. It works well for the synthetic scene because objects are spatially separated and move only a few pixels per frame.

The method has known failure cases. If two objects cross, greedy matching can swap IDs. If an object disappears for more than one frame, its next observation is likely to receive a new ID. If an object moves more than the matching radius between frames, the tracker creates a new track. A production tracker could use a Kalman filter, a cost matrix with the Hungarian algorithm, appearance embeddings, or a multi-object tracking library. These enhancements should be added only after a labeled evaluation set demonstrates that the simple baseline is insufficient.

The overlay is designed for operational inspection. It includes the current frame index, the number of detections, a sorted shape-count vector, each bounding box, a label, the track ID, and the geometric confidence heuristic. The vector provides a compact per-frame summary such as `circle=1, rectangle=1, triangle=1`. Because the overlay is generated from the same detection objects that are written to telemetry, visual inspection and machine-readable logs describe the same inference result.

## 5. Experimental protocol

The default experiment uses the deterministic generator in `object_detector.py`. Each frame is 640 × 360 pixels and contains a filled dark circle, rectangle, and triangle on a light background. The circle and rectangle move horizontally over time while the triangle remains fixed. Twenty-four frames are generated by default. This input is appropriate for a smoke test because it creates predictable objects, known motion, and sufficient contrast for the contour pipeline.

Run the experiment with:

```bash
cd task-4-object-detector
python3 demo.py --output-dir outputs --max-frames 24
```

The command writes an annotated MP4, a compact `summary.json`, and a `frame_metrics.csv` file. The CSV can be loaded into a spreadsheet or plotting tool. The summary reports the number of processed frames, mean and 95th-percentile processing time, mean/minimum/maximum detections per frame, the number of unique track IDs, and aggregate shape totals.

The evaluation deliberately distinguishes observable metrics from unavailable ground-truth metrics. Because the synthetic generator does not emit an annotation file, precision, recall, intersection-over-union, and identity-switch rate cannot be claimed as measured values. A future labeled benchmark should provide one ground-truth record per object per frame and calculate those metrics using an explicit IoU threshold and a documented identity-matching rule.

| Metric | Definition | Why it matters |
|---|---|---|
| Mean processing time | Average detector time per frame in milliseconds | Estimates latency |
| 95th-percentile time | Upper-tail processing latency | Reveals occasional slow frames |
| Mean detection count | Average objects reported per frame | Measures scene-level stability |
| Count range | Minimum and maximum objects reported | Exposes missed or merged detections |
| Unique track IDs | Number of IDs created during the stream | Indicates track churn |
| Shape totals | Sum of labels over all frames | Helps detect systematic class failures |

## 6. Findings and interpretation

On the synthetic high-contrast stream, the pipeline is expected to detect at least the three large shapes in nearly every frame. The automated tests assert that the short stream produces at least two detections per frame and that all reported track IDs are positive. These assertions are intentionally conservative: they validate that the pipeline is operational without pretending that a toy scene establishes real-world detection accuracy.

The most important qualitative finding is that classical segmentation is effective when the scene satisfies its assumptions. Gaussian smoothing stabilizes the mask, adaptive thresholding separates the dark targets from the light background, and contour geometry produces interpretable labels. The output is computationally light because it uses local image operations instead of a deep neural network. This makes the pipeline useful as a baseline, for controlled industrial fixtures, or for educational inspection of a complete video-processing loop.

The same design is less reliable in natural scenes. Shadows can become foreground contours, textured backgrounds can produce many small regions, and touching objects can merge into one contour. Shape labels can also degrade when the camera perspective changes the apparent geometry. The geometric confidence heuristic correctly signals that it is not a learned probability, but it does not solve the underlying ambiguity.

For timing analysis, the generated `frame_metrics.csv` is the source of truth. The exact runtime depends on the machine, OpenCV build, image dimensions, and whether the output video writer is enabled. A fair comparison should report the same input, resolution, frame limit, and output settings for every candidate implementation. It should also separate detector time from video decoding and encoding time when the goal is to compare inference engines.

## 7. Ablation and stress-test plan

A useful next experiment varies one parameter at a time. First, increase the Gaussian kernel from 3 to 9 to measure whether noise reduction improves count stability at the cost of latency. Second, vary the adaptive block size to test sensitivity to illumination scale. Third, change the minimum area to quantify the trade-off between small-object recall and noise rejection. Fourth, reduce the maximum match distance to measure track churn for faster motion.

The stress suite should include low-contrast objects, a non-uniform background, empty frames, object entry and exit, two objects crossing, partial occlusion, and short frame drops. For each condition, the evaluator should store the same frame-level metrics and, where annotations are available, calculate detection and tracking scores. Reproducibility requires fixed input clips, parameter files, OpenCV version, image dimensions, and a machine description.

| Stress condition | Likely symptom | First mitigation |
|---|---|---|
| Low contrast | Missing contours | Improve illumination or use a learned detector |
| Textured background | False positives | Raise minimum area or use background modeling |
| Touching shapes | One merged contour | Morphological separation or instance segmentation |
| Fast motion | New IDs and missed matches | Increase match radius or use motion prediction |
| Occlusion | Track fragmentation | Add a track lifecycle and appearance features |
| Uneven lighting | Unstable mask | Tune adaptive window and use illumination normalization |

## 8. Deployment considerations

The pipeline can process a webcam index, a video file, or an iterable of frames. It does not open a GUI window, which allows it to run on headless systems. A deployment wrapper should add input-source health checks, structured logging, bounded output storage, and a graceful shutdown path. The system should also expose a queue depth or dropped-frame counter if frames arrive faster than they can be processed.

A neural object detector can be integrated by replacing the `detect` method while keeping `Detection`, `FrameMetrics`, `draw_overlay`, and `process_frames` as stable interfaces. The replacement should populate a calibrated confidence, class label, and bounding box. If segmentation masks are needed, the observation schema can be extended with a mask path or polygon while retaining the existing box fields for downstream compatibility.

Before operational use, the project needs a labeled validation set from the target camera. The evaluation should include day-to-day variation, camera repositioning, background changes, and representative negative frames. Model selection should consider both accuracy and latency. An accurate detector that cannot meet the frame budget may be less useful than a slightly less accurate detector with stable timing and predictable failure behavior.

## 9. Conclusion

The completed Task 4 implementation is a transparent baseline for real-time video perception. It satisfies the required processing stages, produces an annotated video, tracks detections frame by frame, and exports metrics suitable for further analysis. Its strongest property is inspectability: every detection is derived from visible image-processing steps and every overlay item is represented in structured telemetry.

The main limitation is also clear. A contour-based detector is not a substitute for a trained object detector in cluttered or unconstrained environments. The correct next step is not to hide this limitation, but to measure it with labeled data and then compare a neural detector against the same frame-level contract. That approach preserves reproducibility while providing a disciplined path from an educational baseline to a deployable perception system.

## References

[1]: https://docs.opencv.org/4.x/d7/d4d/tutorial_py_thresholding.html "OpenCV thresholding"
[2]: https://docs.opencv.org/4.x/d4/d86/group__imgproc__filter.html "OpenCV image filtering"
[3]: https://docs.opencv.org/4.x/d3/dc0/group__imgproc__shape.html "OpenCV shape analysis"
[4]: https://docs.opencv.org/4.x/d8/dfe/classcv_1_1VideoWriter.html "OpenCV VideoWriter"
[5]: https://docs.opencv.org/4.x/dd/d43/tutorial_py_video_display.html "OpenCV video processing"
