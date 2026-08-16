# Progree Internship AI Tasks

This repository contains Tasks 2, 3, and 4 from the internship brief. Task 1 is not included, as requested.

Each task has its own folder. Each folder contains source code, a demo, and a task README.

## Project map

| Folder | Task | Main result |
|---|---|---|
| [`task-2-sentiment-classifier`](task-2-sentiment-classifier/) | Multi-class text sentiment classifier | TF-IDF features, logistic regression, F1 scores, and a confusion matrix |
| [`task-3-pathfinding-agent`](task-3-pathfinding-agent/) | Grid pathfinding search engine | A*, Dijkstra, and Q-learning with path and search metrics |
| [`task-4-object-detector`](task-4-object-detector/) | Video object detector and tracker | OpenCV filtering, shape detection, tracking, overlays, and frame metrics |

## Install the project

Create a virtual environment.

```bash
python3 -m venv .venv
```

Activate the environment.

```bash
source .venv/bin/activate
```

Install the Python packages.

```bash
pip install -r requirements.txt
```

## Use the demos

Use the Task 2 demo.

```bash
python3 task-2-sentiment-classifier/demo.py \
  --csv task-2-sentiment-classifier/sample_data.csv \
  --output-dir task-2-sentiment-classifier/outputs
```

Use the Task 3 demo.

```bash
python3 task-3-pathfinding-agent/demo.py \
  --output-dir task-3-pathfinding-agent/outputs
```

Use the Task 4 demo.

```bash
python3 task-4-object-detector/demo.py \
  --output-dir task-4-object-detector/outputs \
  --max-frames 24
```

## Output files

The Task 2 demo writes `metrics.json` and `confusion_matrix.png`.

The Task 3 demo writes `metrics.json` and `paths.png`.

The Task 4 demo writes an annotated video, `frame_metrics.csv`, and `summary.json`.

Generated output folders are not part of the Git history. The `.gitignore` file excludes them.

## Validation

Use the three demo commands to validate the main workflows.

Use Python compilation to find syntax errors.

```bash
python3 -m compileall -q \
  task-2-sentiment-classifier \
  task-3-pathfinding-agent \
  task-4-object-detector
```

The sample data and synthetic video frames provide repeatable smoke checks. Use larger data sets and real video clips for full evaluation.

## Design choices

Task 2 uses a TF-IDF vectorizer and a balanced logistic regression classifier. The classifier reports a score for each sentiment class.

Task 3 compares informed search, uniform-cost search, and reinforcement learning. Each result contains the path, step count, expanded-node count, runtime, and success state.

Task 4 uses Gaussian filtering, adaptive thresholding, contour analysis, and nearest-centroid tracking. The pipeline also writes frame-level metrics.

The task folders use hyphens in their names. Python demo files use local module imports from their own folders.

## References

[1]: https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction "scikit-learn text feature extraction"
[2]: https://scikit-learn.org/stable/modules/model_evaluation.html "scikit-learn model evaluation"
[3]: https://en.wikipedia.org/wiki/A*_search_algorithm "A* search algorithm"
[4]: https://en.wikipedia.org/wiki/Q-learning "Q-learning"
[5]: https://docs.opencv.org/4.x/d7/d4d/tutorial_py_thresholding.html "OpenCV thresholding"
[6]: https://docs.opencv.org/4.x/d3/dc0/group__imgproc__shape.html "OpenCV shape analysis"

The project uses the methods described in the public references for text features [1], model evaluation [2], A* search [3], Q-learning [4], OpenCV thresholding [5], and OpenCV shape analysis [6].
