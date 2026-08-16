"""Heuristic pathfinding and Q-learning on a two-dimensional obstacle grid."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from heapq import heappop, heappush
from pathlib import Path
from random import Random
from time import perf_counter
from typing import Iterable, Iterator

import matplotlib.pyplot as plt
import numpy as np

Position = tuple[int, int]


@dataclass
class PathResult:
    """Comparable output from one search method."""

    algorithm: str
    path: list[Position]
    expanded_nodes: int
    runtime_ms: float
    success: bool

    @property
    def steps(self) -> int:
        return max(0, len(self.path) - 1)

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["path"] = [list(point) for point in self.path]
        payload["steps"] = self.steps
        return payload


class GridWorld:
    """Four-connected grid where ``#`` is blocked and ``.`` is traversable."""

    ACTIONS: tuple[Position, ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))

    def __init__(self, rows: int, cols: int, obstacles: Iterable[Position] = ()) -> None:
        if rows <= 0 or cols <= 0:
            raise ValueError("rows and cols must be positive")
        self.rows = rows
        self.cols = cols
        self.obstacles = {tuple(point) for point in obstacles}
        if any(not self.in_bounds(point) for point in self.obstacles):
            raise ValueError("all obstacles must be inside the grid")

    @classmethod
    def from_ascii(cls, text: str) -> tuple["GridWorld", Position, Position]:
        """Parse a map containing ``S`` for start, ``G`` for goal, and ``#``."""

        lines = [line.strip() for line in text.strip("\n").splitlines() if line.strip()]
        if not lines or len({len(line) for line in lines}) != 1:
            raise ValueError("ASCII map must contain equally sized non-empty rows")
        start: Position | None = None
        goal: Position | None = None
        obstacles: set[Position] = set()
        for row, line in enumerate(lines):
            for col, symbol in enumerate(line):
                if symbol == "#":
                    obstacles.add((row, col))
                elif symbol == "S":
                    start = (row, col)
                elif symbol == "G":
                    goal = (row, col)
                elif symbol != ".":
                    raise ValueError(f"unsupported map symbol: {symbol!r}")
        if start is None or goal is None:
            raise ValueError("ASCII map must contain one S and one G")
        return cls(len(lines), len(lines[0]), obstacles), start, goal

    def in_bounds(self, point: Position) -> bool:
        return 0 <= point[0] < self.rows and 0 <= point[1] < self.cols

    def passable(self, point: Position) -> bool:
        return self.in_bounds(point) and point not in self.obstacles

    def neighbors(self, point: Position) -> Iterator[Position]:
        for delta_row, delta_col in self.ACTIONS:
            candidate = (point[0] + delta_row, point[1] + delta_col)
            if self.passable(candidate):
                yield candidate

    def manhattan(self, first: Position, second: Position) -> int:
        return abs(first[0] - second[0]) + abs(first[1] - second[1])


def _reconstruct(came_from: dict[Position, Position], start: Position, goal: Position) -> list[Position]:
    if goal != start and goal not in came_from:
        return []
    path = [goal]
    while path[-1] != start:
        path.append(came_from[path[-1]])
    path.reverse()
    return path


def _validate_endpoints(grid: GridWorld, start: Position, goal: Position) -> None:
    if not grid.passable(start) or not grid.passable(goal):
        raise ValueError("start and goal must be passable positions")


def _best_first_search(grid: GridWorld, start: Position, goal: Position, algorithm: str, use_heuristic: bool) -> PathResult:
    _validate_endpoints(grid, start, goal)
    began = perf_counter()
    queue: list[tuple[int, int, Position]] = []
    counter = 0
    heappush(queue, (0, counter, start))
    came_from: dict[Position, Position] = {}
    cost_so_far = {start: 0}
    expanded = 0
    while queue:
        _, _, current = heappop(queue)
        expanded += 1
        if current == goal:
            break
        for neighbor in grid.neighbors(current):
            new_cost = cost_so_far[current] + 1
            if new_cost < cost_so_far.get(neighbor, np.inf):
                cost_so_far[neighbor] = new_cost
                came_from[neighbor] = current
                counter += 1
                priority = new_cost + (grid.manhattan(neighbor, goal) if use_heuristic else 0)
                heappush(queue, (priority, counter, neighbor))
    path = _reconstruct(came_from, start, goal)
    return PathResult(algorithm, path, expanded, (perf_counter() - began) * 1000, bool(path))


def a_star(grid: GridWorld, start: Position, goal: Position) -> PathResult:
    """Find a shortest path using cost-so-far plus Manhattan distance."""

    return _best_first_search(grid, start, goal, "A*", use_heuristic=True)


def dijkstra(grid: GridWorld, start: Position, goal: Position) -> PathResult:
    """Find a shortest path using uniform-cost search."""

    return _best_first_search(grid, start, goal, "Dijkstra", use_heuristic=False)


def q_learning(
    grid: GridWorld,
    start: Position,
    goal: Position,
    episodes: int = 800,
    max_steps: int | None = None,
    alpha: float = 0.25,
    gamma: float = 0.95,
    epsilon: float = 1.0,
    epsilon_decay: float = 0.995,
    seed: int = 42,
) -> PathResult:
    """Learn a policy from scratch and extract its greedy path.

    Each move has reward ``-1`` and reaching the goal has reward ``+100``.  A
    small revisit penalty encourages the learned agent to avoid loops.
    """

    _validate_endpoints(grid, start, goal)
    if episodes <= 0 or not 0 < alpha <= 1 or not 0 <= gamma <= 1:
        raise ValueError("episodes must be positive; alpha and gamma must be in valid ranges")
    max_steps = max_steps or grid.rows * grid.cols * 4
    rng = Random(seed)
    q_values: dict[tuple[Position, Position], float] = {}
    began = perf_counter()

    def q_value(state: Position, action: Position) -> float:
        return q_values.get((state, action), 0.0)

    for _ in range(episodes):
        state = start
        visited = {state}
        for _ in range(max_steps):
            actions = list(grid.neighbors(state))
            if not actions:
                break
            explore = rng.random() < epsilon
            if explore:
                action = rng.choice(actions)
            else:
                action = max(actions, key=lambda candidate: q_value(state, candidate))
            reward = 100.0 if action == goal else (-2.0 if action in visited else -1.0)
            next_actions = list(grid.neighbors(action))
            best_next = max((q_value(action, candidate) for candidate in next_actions), default=0.0)
            target = reward if action == goal else reward + gamma * best_next
            old_value = q_value(state, action)
            q_values[(state, action)] = old_value + alpha * (target - old_value)
            state = action
            visited.add(state)
            if state == goal:
                break
        epsilon = max(0.05, epsilon * epsilon_decay)

    path = [start]
    current = start
    visited = {start}
    for _ in range(max_steps):
        if current == goal:
            break
        actions = [candidate for candidate in grid.neighbors(current) if candidate not in visited]
        if not actions:
            break
        current = max(actions, key=lambda candidate: (q_value(path[-1], candidate), -grid.manhattan(candidate, goal)))
        path.append(current)
        visited.add(current)
    success = path[-1] == goal
    return PathResult("Q-learning", path if success else [], len(q_values), (perf_counter() - began) * 1000, success)


def compare_algorithms(grid: GridWorld, start: Position, goal: Position) -> list[PathResult]:
    """Run all three algorithms using consistent endpoints."""

    return [a_star(grid, start, goal), dijkstra(grid, start, goal), q_learning(grid, start, goal)]


def plot_paths(
    grid: GridWorld,
    start: Position,
    goal: Position,
    results: Iterable[PathResult],
    output_path: str | Path,
) -> Path:
    """Save side-by-side path visualizations for the supplied search results."""

    result_list = list(results)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(result_list), figsize=(5 * len(result_list), 4), squeeze=False)
    for axis, result in zip(axes[0], result_list):
        canvas = np.zeros((grid.rows, grid.cols), dtype=float)
        for obstacle in grid.obstacles:
            canvas[obstacle] = 1
        axis.imshow(canvas, cmap="Greys", vmin=0, vmax=1)
        if result.path:
            rows, cols = zip(*result.path)
            axis.plot(cols, rows, color="#1f77b4", linewidth=2.5, marker="o", markersize=3)
        axis.scatter([start[1]], [start[0]], marker="s", s=70, color="#2ca02c", label="start")
        axis.scatter([goal[1]], [goal[0]], marker="*", s=110, color="#d62728", label="goal")
        axis.set_title(f"{result.algorithm}\n{result.steps} steps | {result.expanded_nodes} expanded")
        axis.set_xticks(range(grid.cols))
        axis.set_yticks(range(grid.rows))
        axis.grid(color="lightgray", linewidth=0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path
