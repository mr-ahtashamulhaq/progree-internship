"""Run the Task 4 detector on a synthetic stream or a supplied video."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from object_detector import ShapeObjectDetector, summarize_metrics, synthetic_frames


def write_frame_metrics(path: Path, metrics: list) -> None:
    """Write compact per-frame metrics for spreadsheet analysis."""

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["frame_index", "timestamp_ms", "processing_ms", "detection_count", "shape_counts", "tracked_ids"],
        )
        writer.writeheader()
        for item in metrics:
            writer.writerow(
                {
                    "frame_index": item.frame_index,
                    "timestamp_ms": f"{item.timestamp_ms:.3f}",
                    "processing_ms": f"{item.processing_ms:.3f}",
                    "detection_count": item.detection_count,
                    "shape_counts": json.dumps(item.shape_counts, sort_keys=True),
                    "tracked_ids": json.dumps(item.tracked_ids),
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=None, help="Optional video file; synthetic stream is the default")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--max-frames", type=int, default=24)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    detector = ShapeObjectDetector(min_area=450)
    video_path = args.output_dir / "annotated_demo.mp4"
    if args.input is None:
        metrics, saved_video = detector.process_frames(
            synthetic_frames(frame_count=args.max_frames), output_path=video_path, fps=10
        )
    else:
        metrics, saved_video = detector.process_video(args.input, output_path=video_path, max_frames=args.max_frames)

    summary = summarize_metrics(metrics)
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_frame_metrics(args.output_dir / "frame_metrics.csv", metrics)
    print(f"Processed frames: {summary['frames']}")
    print(f"Mean detections/frame: {summary['mean_detection_count']:.2f}")
    print(f"Mean processing time: {summary['mean_processing_ms']:.2f} ms")
    print(f"Unique tracks: {summary['unique_track_ids']}")
    print(f"Annotated video: {saved_video}")
    print(f"Summary: {summary_path}")
    print(f"Frame metrics: {args.output_dir / 'frame_metrics.csv'}")


if __name__ == "__main__":
    main()
