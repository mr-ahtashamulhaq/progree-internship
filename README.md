# Progree Internship — Artificial Intelligence Tasks

A focused, reproducible implementation of **Tasks 2–4** from the Artificial Intelligence internship brief. Task 1 was intentionally excluded as requested. Each completed task is isolated in its own folder, includes task-specific documentation, and exposes a runnable demonstration plus automated tests where appropriate.

> The repository is designed to be understandable before it is executed: each task README explains the method, assumptions, command-line interface, outputs, and extension path.

## Project map

| Folder | Internship task | Main deliverable |
|---|---|---|
| [`task2_sentiment_classifier`](task2_sentiment_classifier/) | Intelligent Multi-Class Natural Language Text Sentiment Classifier | TF-IDF + balanced logistic regression with F1 metrics and a confusion matrix |
| [`task3_pathfinding_agent`](task3_pathfinding_agent/) | Heuristic Graph Pathfinding Agent Search Engine | A\*, Dijkstra, and tabular Q-learning with path, runtime, and expansion metrics |
| [`task4_object_detector`](task4_object_detector/) | Computer Vision Object Detector and Frame-by-Frame Segmentation Pipeline | OpenCV filtering, adaptive thresholding, contour detection, tracking, overlays, and whitepaper |
| [`tests`](tests/) | Cross-task regression tests | Seven deterministic unit tests covering the implemented behaviors |

## Why this structure

The project keeps the three tasks independent so that a reviewer can run or replace one solution without changing the others. Shared project configuration is limited to the dependency file, ignore rules, and the test suite. Generated files are written to task-local `outputs/` directories and are excluded from version control.

The implementations favor transparent baselines. Task 2 uses a classical sparse text representation and an interpretable linear classifier. Task 3 makes the difference between informed and uninformed graph search measurable. Task 4 uses OpenCV image-processing primitives instead of hiding the full workflow behind a large checkpoint download. Each baseline includes a clear upgrade path for larger datasets, weighted graphs, neural embeddings, YOLO-style detection, or stronger multi-object tracking.

## Quick start

Create an isolated environment and install the dependencies:

```bash
git clone https://github.com/mr-ahtashamulhaq/progree-internship.git
cd progree-internship
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the full regression suite:

```bash
python3 -m unittest discover -s tests -v
```

Run the individual demonstrations:

```bash
python3 task2_sentiment_classifier/demo.py \
  --csv task2_sentiment_classifier/sample_data.csv \
  --output-dir task2_sentiment_classifier/outputs

python3 task3_pathfinding_agent/demo.py \
  --output-dir task3_pathfinding_agent/outputs

python3 task4_object_detector/demo.py \
  --output-dir task4_object_detector/outputs \
  --max-frames 24
```

## Outputs

The sentiment demo writes a JSON evaluation summary and a confusion-matrix image. The pathfinding demo writes comparable algorithm metrics and a side-by-side path plot. The computer-vision demo writes an annotated MP4, frame-level CSV telemetry, and an aggregate JSON summary. These outputs make the implementations easy to inspect without changing source code.

| Task | Representative generated files |
|---|---|
| Task 2 | `metrics.json`, `confusion_matrix.png` |
| Task 3 | `metrics.json`, `paths.png` |
| Task 4 | `annotated_demo.mp4`, `frame_metrics.csv`, `summary.json` |

## Quality checks

The automated suite verifies three-class classifier training, input validation, equal-cost A\* and Dijkstra paths, Q-learning success on a small map, unreachable-goal behavior, synthetic object detection, persistent track IDs, and invalid-frame handling. The built-in corpora and synthetic frames are smoke-test fixtures; real evaluation should use a larger labeled dataset or representative video clips.

## Implementation highlights

| Concern | Solution |
|---|---|
| Reproducibility | Fixed random seeds for text splitting and Q-learning; deterministic synthetic vision frames |
| Observability | JSON and CSV metrics plus visual plots and annotated video |
| Robustness | Input validation for CSV columns, grid symbols, endpoints, image dimensions, and algorithm parameters |
| Extensibility | Small reusable modules with public functions and dataclasses rather than notebook-only code |
| Documentation | Root README, one README per task, and a detailed Task 4 whitepaper |

## References

[1]: https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction "scikit-learn text feature extraction"
[2]: https://scikit-learn.org/stable/modules/model_evaluation.html "scikit-learn model evaluation"
[3]: https://en.wikipedia.org/wiki/A*_search_algorithm "A* search algorithm"
[4]: https://en.wikipedia.org/wiki/Q-learning "Q-learning"
[5]: https://docs.opencv.org/4.x/d7/d4d/tutorial_py_thresholding.html "OpenCV thresholding"
[6]: https://docs.opencv.org/4.x/d3/dc0/group__imgproc__shape.html "OpenCV shape analysis"

The project draws on the public documentation for [TF-IDF text features][1], [classification evaluation][2], [A\* search][3], [Q-learning][4], and the OpenCV [thresholding][5] and [shape-analysis][6] APIs. See each task folder for more focused references.
