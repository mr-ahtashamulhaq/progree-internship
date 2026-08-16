# Task 3 — Heuristic Graph Pathfinding Agent Search Engine

This task implements three virtual-agent search strategies over a four-connected obstacle grid: **A\***, **Dijkstra’s algorithm**, and a tabular **Q-learning** agent trained from scratch. Each method returns a common result object with the selected path, step count, expanded-node count, runtime, and success status, which makes the algorithms straightforward to compare.

## Algorithms

A\* uses the Manhattan distance as an admissible heuristic for four-connected unit-cost movement. Dijkstra’s algorithm uses the same priority-queue infrastructure but sets the heuristic contribution to zero, providing a uniform-cost baseline. Q-learning stores state-action values in a table and learns through repeated episodes with a reward of `-1` per move, `+100` at the goal, and a small revisit penalty to discourage loops.

| Metric | Meaning |
|---|---|
| Steps | Number of moves in the returned path |
| Expanded nodes | Search states removed from the priority queue; Q-learning reports learned state-action entries |
| Runtime | Wall-clock time measured during the algorithm call |
| Success | Whether a complete start-to-goal path was found |

## Run the demo

From this directory, run:

```bash
python3 demo.py --output-dir outputs
```

The demo uses the readable map embedded in `demo.py`, where `S` is the start, `G` is the goal, `#` is an obstacle, and `.` is free space. It writes `outputs/metrics.json` and `outputs/paths.png`.

The reusable API is available as follows:

```python
from task3_pathfinding_agent.pathfinding import GridWorld, compare_algorithms

world, start, goal = GridWorld.from_ascii("""
S....
.##..
...#G
""")
for result in compare_algorithms(world, start, goal):
    print(result.algorithm, result.success, result.steps)
```

## Engineering notes

The grid parser validates row widths, symbols, endpoints, and obstacle bounds. A\* and Dijkstra’s algorithm return an empty path when the goal is unreachable. Q-learning is stochastic by nature, so the implementation exposes a seed and training parameters; the demo uses a deterministic seed for repeatable behavior. For larger or weighted maps, use a more expressive state representation and tune the reward schedule against a validation suite.

## References

[1]: https://en.wikipedia.org/wiki/A*_search_algorithm "A* search algorithm"
[2]: https://en.wikipedia.org/wiki/Dijkstra%27s_algorithm "Dijkstra's algorithm"
[3]: https://en.wikipedia.org/wiki/Q-learning "Q-learning"
[4]: https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.imshow.html "Matplotlib image display"

The implementation follows the standard definitions of [A\* search][1], [Dijkstra’s algorithm][2], and [Q-learning][3], with [Matplotlib][4] used for the path plots.
