"""Run and compare the Task 3 pathfinding agents."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pathfinding import GridWorld, compare_algorithms, plot_paths

DEFAULT_MAP = """
S...#.......
.##.#.#####.
....#.....#.
.######.#.#.
......#.#.#.
.####.#.#.#.
....#...#..G
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    grid, start, goal = GridWorld.from_ascii(DEFAULT_MAP)
    results = compare_algorithms(grid, start, goal)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    image_path = plot_paths(grid, start, goal, results, args.output_dir / "paths.png")
    summary = {
        "grid": {"rows": grid.rows, "cols": grid.cols, "obstacles": len(grid.obstacles)},
        "start": list(start),
        "goal": list(goal),
        "results": [result.to_dict() for result in results],
    }
    metrics_path = args.output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Algorithm comparison")
    for result in results:
        print(
            f"{result.algorithm:10} success={result.success} steps={result.steps:2} "
            f"expanded={result.expanded_nodes:4} runtime_ms={result.runtime_ms:.3f}"
        )
    print(f"Path visualization: {image_path}")
    print(f"Metrics: {metrics_path}")


if __name__ == "__main__":
    main()
