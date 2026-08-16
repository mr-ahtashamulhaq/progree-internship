# Task 3: Grid Pathfinding Agent

This task implements three search methods on a four-direction grid. The methods are A*, Dijkstra, and tabular Q-learning.

Each method returns a common result. The result contains the path, step count, expanded-node count, runtime, and success state.

## Search methods

A* adds the Manhattan distance to the search cost. This distance guides the search toward the goal.

Dijkstra uses only the search cost. It provides a uniform-cost reference.

Q-learning stores state-action values in a table. The agent learns from repeated moves. A move has a reward of `-1`. A move to the goal has a reward of `+100`. A revisit has an extra penalty.

| Metric | Meaning |
|---|---|
| Steps | Number of moves in the returned path |
| Expanded nodes | States removed from the search queue |
| Runtime | Time for the algorithm call, in milliseconds |
| Success | `true` when the method reaches the goal |

## Map format

Use `S` for the start. Use `G` for the goal. Use `#` for an obstacle. Use `.` for an open cell.

```text
S....
.##..
...#G
```

The parser checks row size, symbols, endpoints, and obstacle positions.

## Run the demo

Change to this task folder.

```bash
cd task-3-pathfinding-agent
```

Run the demo.

```bash
python3 demo.py --output-dir outputs
```

The command writes `outputs/metrics.json` and `outputs/paths.png`.

## Python API

Import the grid and search functions.

```python
from pathfinding import GridWorld, compare_algorithms

world, start, goal = GridWorld.from_ascii("""
S....
.##..
...#G
""")

for result in compare_algorithms(world, start, goal):
    print(result.algorithm, result.success, result.steps)
```

A* and Dijkstra return an empty path when the goal is not reachable.

Q-learning uses a random seed. The seed makes the demo result repeatable. Change the training values for larger maps.

## References

[1]: https://en.wikipedia.org/wiki/A*_search_algorithm "A* search algorithm"
[2]: https://en.wikipedia.org/wiki/Dijkstra%27s_algorithm "Dijkstra algorithm"
[3]: https://en.wikipedia.org/wiki/Q-learning "Q-learning"
[4]: https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.imshow.html "Matplotlib image display"

The code follows the standard descriptions of A* search [1], Dijkstra algorithm [2], and Q-learning [3]. Matplotlib writes the path image [4].
