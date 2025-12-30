"""
Hinger Project

Implements BFS, DFS, IDDFS, and A* to find safe paths plus a weighted min_safe function,
with complete tests, a CLI, and performance benchmarking/plotting.
"""

from hinger.state import State, NEIGHBOURS
from collections import deque
from heapq import heappush, heappop
from typing import Optional, Callable
import matplotlib.pyplot as plt
import statistics
import time


#  --- search algorithms ---
def path_BFS(start: State, end: State) -> Optional[list[tuple[int, int]]]:
    """Return safe path of moves between start and end binary states using Breadth-First Search algorithm

    Safe means that no intermediate state will contain a hinger cell.
    If no such path is possible this will return None.
    The path is returned as a list of (i, j) moves.
    """
    _assert_binary_and_safe(start, end)

    if start == end:
        return []

    # build a FIFO queue to maintain the frontier of unvisited states
    frontier = deque([start])

    # maintain visited states so we do not reexplore nodes, and can avoid cycles
    visited: set[State] = set([start])

    # maps child to (parent, move) for reconstructing the sequence of (i,j) moves
    came_from: dict[State, tuple[State, tuple[int, int]]] = {}

    while frontier:
        current: State = frontier.popleft()

        for nxt, move in current.moves_with_action():
            if nxt in visited:
                continue
            if not nxt.is_safe():
                continue
            if _impossible_move(nxt, end):
                continue
            visited.add(nxt)

            # record parent pointer for path reconstruction
            came_from[nxt] = (current, move)

            if nxt == end:
                return _rebuild_moves_path(came_from, nxt)

            frontier.append(nxt)

    return None


def path_DFS(start: State, end: State) -> Optional[list[tuple[int, int]]]:
    """Return safe path of moves between start and end binary states using iterative Depth-First Search (DFS) algorithm

    Safe means that no intermediate state will contain a hinger cell.
    If no such path is possible this will return None.
    The path is returned as a list of (i, j) moves.
    """
    _assert_binary_and_safe(start, end)

    if start == end:
        return []

    # build a LIFO stack to add latest children to explore to the front of the search space.
    frontier: list[State] = [start]

    # maintain visited states so we do not reexplore nodes, and can avoid cycles
    visited: set[State] = set([start])

    # maps child to (parent, move) for reconstructing the sequence of (i,j) moves
    came_from: dict[State, tuple[State, tuple[int, int]]] = {}

    while frontier:
        current = frontier.pop()

        for nxt, move in current.moves_with_action():
            if nxt in visited:
                continue
            if not nxt.is_safe():
                continue
            if _impossible_move(nxt, end):
                continue
            visited.add(nxt)

            # record parent pointer for path reconstruction
            came_from[nxt] = (current, move)

            if nxt == end:
                return _rebuild_moves_path(came_from, nxt)

            frontier.append(nxt)

    return None


def path_IDDFS(start: State, end: State) -> Optional[list[tuple[int, int]]]:
    """Return safe path of moves between start and end binary states using Iterative Deepening Depth-First Search (IDDFS)

    The depth limit is set to the exact number of required decrements from start to end for binary states, as no more moves than this can be made.
    Uses a per-branch on_path set rather than a global visited set to avoid incorrect pruning.
    Safe means that no intermediate state will contain a hinger cell.
    If no such path is possible this will return None.
    The path is returned as a list of (i, j) moves.
    """
    _assert_binary_and_safe(start, end)

    if start == end:
        return []

    # set max_depth to exact number of moves required to reach end state
    max_depth = _expected_moves(start, end)

    # iteratively deepen the DFS limit from 1 to max_depth
    for limit in range(1, max_depth + 1):

        # stack: (state, depth_remaining, on_path)
        frontier: list[tuple[State, int, set[State]]] = [(start, limit, {start})]

        # maps child to (parent, move) for reconstructing the sequence of (i,j) moves
        came_from: dict[State, tuple[State, tuple[int, int]]] = {}

        while frontier:
            current, depth_remaining, on_path = frontier.pop()

            if depth_remaining == 0:
                # reached current iteration's depth cap
                continue

            # if _expected_moves > depth_remaining, a solution can not finish in this iteration so prune
            if _expected_moves(current, end) > depth_remaining:
                continue

            for nxt, move in current.moves_with_action():
                # avoid cycles only along this current branch
                if nxt in on_path:
                    continue
                if not nxt.is_safe():
                    continue
                if _impossible_move(nxt, end):
                    continue

                # record parent pointer for path reconstruction
                came_from[nxt] = (current, move)

                if nxt == end:
                    return _rebuild_moves_path(came_from, nxt)

                # push child with decremented depth and updated path set
                new_path = set(on_path)
                new_path.add(nxt)
                frontier.append((nxt, depth_remaining - 1, new_path))

    return None


def _heuristic(current: State, end: State) -> int:
    """
    Return an admissible and consistent estimate of remaining moves.

    Using _expected_moves(current, end), which gives the sum of positive per-cell differences
    from current to end. For binary states this equals the count of 1 to 0 tile changes still required.

    This is admissible because each legal move decrements exactly one cell by 1, so we cannot reach end
    in fewer moves than this count.
    This is consistent because each legal move removes exactly one tile.
    """
    return _expected_moves(current, end)


# This A* implementation uses the heuristic function h(n) defined above, for f(n) = g(n) + h(n)
# Uses a clear admissible lower bound to never overestimate by summing per-cell differences from current to end.
# For binary states this equals the number of 1 to 0 tile decrements still required.
# In Hinger, each legal move decrements exactly one cell by 1, so cannot finish in fewer moves than h(n).
# Therefore, h is admissible and consistent as each move reduces the count by at most 1, so h never decreases by more than this in a move.
def path_astar(start: State, end: State) -> Optional[list[tuple[int, int]]]:
    """Return safe path of moves between start and end binary states using the A* Search algorithm

    Heuristic function h(n) = sum of positive per-cell differences.
    For binary states this equals the number of cells where current==1 and end==0.

    Safe means that no intermediate state will contain a hinger cell.
    If no such path is possible this will return None.
    The path is returned as a list of (i, j) moves.
    """
    _assert_binary_and_safe(start, end)

    if start == end:
        return []

    # open_heap is priority queue (min-heap) with entries: (f(n) = g(n) + h(n), push_count, state)
    open_heap: list[tuple[int, int, State]] = []

    # used to make sure heap ordering is consistent and stable if f(n) values tie for multiple states
    push_count = 0

    # heapq can’t update priorities in place, so we push a new entry when a better priority appears.
    # g maps each state to its best known g(n), letting us skip stale heap entries.
    g: dict[State, int] = {start: 0}

    # maps child to (parent, move) for reconstructing the sequence of (i,j) moves
    came_from: dict[State, tuple[State, tuple[int, int]]] = {}

    # closed is states that have been fully expanded so prevents re-exploring and skips the stale heap entries
    closed: set[State] = set()

    # push start state: (f(n) = 0 + h(n), 0, state)
    heappush(open_heap, (_heuristic(start, end), push_count, start))
    push_count += 1  # keep next items with unique numbers

    while open_heap:
        # pop state with lowest f(n) value as best so far
        f_current, _, current = heappop(open_heap)

        if current in closed:
            continue
        if current == end:
            return _rebuild_moves_path(came_from, current)

        closed.add(current)
        g_cur = g[current]  # get the current path cost from the g map for this state

        for nxt, move in current.moves_with_action():
            if nxt in closed:
                continue
            if not nxt.is_safe():
                continue
            if _impossible_move(nxt, end):
                continue

            # the cost to reach this neighbour node is parent's g + 1, since it is just one extra move
            tentative_g = g_cur + 1

            # Multiple-Path Pruning: if we've seen this state before but have a cheaper or equal state, ignore this new, worse state.
            if nxt in g and tentative_g >= g[nxt]:
                continue

            # have new cheapest path so far, so save to map to make other paths stale
            g[nxt] = tentative_g
            # record parent pointer for path reconstruction
            came_from[nxt] = (current, move)

            f_nxt = tentative_g + _heuristic(nxt, end)  # new f(n) cost

            heappush(open_heap, (f_nxt, push_count, nxt))
            push_count += 1

    return None


# --- helper functions ---
def _assert_binary_and_safe(start: State, end: State) -> None:
    """Precondition checks for binary and safe states"""
    assert start.is_binary(), "start is not a binary state"
    assert end.is_binary(), "end is not a binary state"
    assert start.is_safe(), "start is not a safe state: it has hinger cells"
    assert end.is_safe(), "end is not a safe state: it has hinger cells"


def _impossible_move(state: State, goal: State) -> bool:
    """Return True if state can never reach goal state due to it having fewer tiles than end in any cell"""
    for i in range(state.rows):
        for j in range(state.cols):
            if state.grid[i][j] < goal.grid[i][j]:
                return True
    return False


def _rebuild_moves_path(
    came_from: dict[State, tuple[State, tuple[int, int]]], current: State
) -> list[tuple[int, int]]:
    """Rebuild the path of moves (i,j) from start to current state using a (child: (parent, move)) map"""
    # starting at current node and building our way back to the root node, following child: parent references.
    moves: list[tuple[int, int]] = []
    while current in came_from:
        parent, move = came_from[current]
        moves.append(move)
        current = parent
    moves.reverse()
    return moves


def _apply_moves(start: State, moves: list[tuple[int, int]]) -> State:
    """Return a new State by applying a sequence of (i, j) moves to decrement tiles, starting from the inputted state, and ensuring each intermediate state remains safe"""
    current = start
    for i, j in moves:
        assert current.grid[i][j] > 0, f"Attempted move {(i, j)} on cell with 0 tiles"

        # build next state with the move applied (tile decremented)
        new_grid = [row[:] for row in current.grid]
        new_grid[i][j] = new_grid[i][j] - 1
        current = State(new_grid)

        assert current.is_safe(), f"While applying moves an unsafe state was detected"

    return current


def _validate_path(start: State, end: State, moves: list[tuple[int, int]]) -> bool:
    """Validate that applying moves transforms start into end state, and all intermediates are safe"""
    try:
        final_state = _apply_moves(start, moves)
    except AssertionError:
        # catch any failed assertions: if an illegal move was attempted or a state is not safe
        return False

    return final_state == end


def _expected_moves(start: State, end: State) -> int:
    """Total required decrements from start to end state.
    For binary states this equals the count of cells where start > end.
    In general, it is the sum of positive per-cell differences, which equals the number of moves.
    """
    total = 0
    for i in range(start.rows):
        for j in range(start.cols):
            if start.grid[i][j] > end.grid[i][j]:
                total += start.grid[i][j] - end.grid[i][j]
    return total


# --- test harness & performance measurements ---
ALGORITHMS: dict[str, Callable[[State, State], Optional[list[tuple[int, int]]]]] = {
    "BFS": path_BFS,
    "DFS": path_DFS,
    "IDDFS": path_IDDFS,
    "A*": path_astar,
}

# since BFS, IDDFS and A* guarantee the shortest path, we can enforce this to ensure correctness
ENFORCE_SHORTEST_ON = {"BFS", "IDDFS", "A*"}

# array of safe binary states to run tests and performance comparisons
CASES: list[tuple[str, list[list[int]], list[list[int]]]] = [
    ("Empty to Empty: 0 moves", [[0, 0], [0, 0]], [[0, 0], [0, 0]]),
    ("start == end: 0 moves", [[1, 0], [0, 1]], [[1, 0], [0, 1]]),
    ("1 move", [[1, 0], [0, 0]], [[0, 0], [0, 0]]),
    ("2 moves", [[1, 1], [0, 0]], [[0, 0], [0, 0]]),
    ("2x2 full to empty: 4 moves", [[1, 1], [1, 1]], [[0, 0], [0, 0]]),
    (
        "Impossible target: No path",
        [[1, 0], [0, 0]],
        [[0, 1], [0, 0]],
    ),
    (
        "3x3 full to empty: 9 moves",
        [[1, 1, 1], [1, 1, 1], [1, 1, 1]],
        [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
    ),
    (
        "3x3 corners: 4 moves",
        [[1, 0, 1], [0, 0, 0], [1, 0, 1]],
        [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
    ),
    (
        "3x3 keep a cross: 4 moves",
        [[1, 1, 1], [1, 1, 1], [1, 1, 1]],
        [[0, 1, 0], [1, 1, 1], [0, 1, 0]],
    ),
    (
        "4x4 corners: 4 moves",
        [[1, 0, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 1]],
        [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
    ),
    # (  # Heavy case takes a while to process
    #     "4x4 clear border - large search space: 12 moves",
    #     [[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]],
    #     [[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]],
    # ),
]


def _run_case(
    name: str,
    start_grid: list[list[int]],
    end_grid: list[list[int]],
) -> None:
    """Run a test case across all four algorithms to validate correctness and print results"""
    start = State(start_grid)
    end = State(end_grid)

    # if any cell in start is less than end at that position, a safe path is impossible
    expect_found = not _impossible_move(start, end)

    print(f"\nCase: {name}")
    print("Algorithm        Found   Moves   Time (ms)")
    print("-------------------------------------------")

    for label, fn in ALGORITHMS.items():  # run test function on each algorithm
        start_time = time.perf_counter()
        moves = fn(start, end)
        time_taken_ms = (time.perf_counter() - start_time) * 1000.0

        if expect_found:
            assert moves is not None, f"{label}: expected a path but got None"

            # enforce that the generated moves does indeed lead from start to end state
            valid_path = _validate_path(start, end, moves)
            assert (
                valid_path
            ), f"{label}: expected moves to lead start to end state but resulting end state does not match expected end"

            if label in ENFORCE_SHORTEST_ON:
                expected_moves = _expected_moves(start, end)
                assert (
                    len(moves) == expected_moves
                ), f"{label}: expected {expected_moves} moves, got {len(moves)}"

            print(f"{label:<16} Yes     {len(moves):<6} {time_taken_ms:>9.3f}")

        else:
            assert moves is None, f"{label}: expected no path but got moves={moves}"
            print(f"{label:<16} No      -       {time_taken_ms:>9.3f}")


def _measure_performance(
    name: str,
    start_grid: list[list[int]],
    end_grid: list[list[int]],
    repeats: int,
    stats: list[dict],
) -> None:
    """
    Run all four search algorithms multiple times for a single case

    Prints a table showing median/mean/standard deviation across a number of runs and validates algorithm correctness.
    """
    start = State(start_grid)
    end = State(end_grid)
    expect_found = not _impossible_move(start, end)

    print(f"\nCase: {name}")
    print("Algorithm        Found   Moves   Median ms   Mean ms  Std ms")
    print("---------------------------------------------------------------")
    for label, fn in ALGORITHMS.items():
        times_ms: list[float] = []

        # store the moves from the final run to use for validating correctness. Any run would work as algorithm is deterministic for same inputs
        last_moves: Optional[list[tuple[int, int]]] = None

        # run the current algorithm multiple times and store the run times
        for _ in range(repeats):
            start_time = time.perf_counter()
            moves = fn(start, end)
            time_taken_ms = (time.perf_counter() - start_time) * 1000.0
            times_ms.append(time_taken_ms)
            last_moves = moves

        assert (
            last_moves is not None
        ) == expect_found, (
            f"{label}: expect_found={expect_found}, got {last_moves is not None}"
        )

        med = statistics.median(times_ms)
        mean = statistics.mean(times_ms)
        std = statistics.pstdev(times_ms)

        if last_moves is None:
            print(f"{label:<16} No      -       {med:>9.3f} {mean:>9.3f} {std:>6.3f}")
            stats.append(
                {
                    "case": name,
                    "algo": label,
                    "median": med,
                    "mean": mean,
                    "std": std,
                    "moves": None,
                }
            )
            continue

        assert _validate_path(
            start, end, last_moves
        ), f"{label}: invalid path for case {name}"

        if label in ENFORCE_SHORTEST_ON:
            expected_moves = _expected_moves(start, end)
            assert (
                len(last_moves) == expected_moves
            ), f"{label}: expected {expected_moves} moves but got {len(last_moves)}"

        print(
            f"{label:<16} Yes     {len(last_moves):<6} {med:>9.3f} {mean:>9.3f} {std:>6.3f}"
        )
        stats.append(
            {
                "case": name,
                "algo": label,
                "median": med,
                "mean": mean,
                "std": std,
                "moves": len(last_moves),
            }
        )


def tester() -> None:
    """Test BFS, DFS, IDDFS, and A* search algorithm implementations across safe binary cases to ensure correct functionality

    The test function verifies:
     - a path is returned if a path exists
     - applying the generated moves transforms start to end with all intermediate states being safe
     - algorithms that guarantee optimality (BFS/IDDFS/A*) return the shortest path
    """
    print("\nRunning tests for the four core algorithms (BFS, DFS, IDDFS, A*)...")
    for name, start, end in CASES:
        _run_case(name, start, end)
    print("\nAll tests passed.")


def compare() -> None:
    """
    Compare the performance and correctness of BFS, DFS, IDDFS, and A* across safe binary cases

    Runs each algorithm multiple times per case to calculate timing statistics (median, mean, standard deviation), while
    still ensuring correctness.

    Outputs table for each case to illustrate algorithm efficiency and scalability as case size increases, and plots visually on a graph.
    """
    repeats: int = 3
    stats: list[dict] = []

    print("\nRunning performance comparison for the four core algorithms...")
    for name, start, end in CASES:
        _measure_performance(name, start, end, repeats, stats)
    print("\nPerformance comparison complete. Plotting graph of results...")

    _plot_performance(stats, repeats)


# Matplotlib helper
def _plot_performance(stats: list[dict], repeats: int) -> None:
    """Plot a grouped bar chart of median time (ms) per algorithm per case"""

    # collect unique case and algorithm names
    case_names: list[str] = []
    algo_names: list[str] = []
    for row in stats:
        if row["case"] not in case_names:
            case_names.append(row["case"])
        if row["algo"] not in algo_names:
            algo_names.append(row["algo"])

    # build a matrix of median times with each row being an algorithm, each column being a test case,
    # and each cell value being the median runtime (ms) for that algorithm on that case
    medians: list[list[float]] = [[0.0 for _ in case_names] for _ in algo_names]
    for row in stats:
        algo_index = algo_names.index(row["algo"])
        case_index = case_names.index(row["case"])
        medians[algo_index][case_index] = float(row["median"])

    # on a log scale, values at or near zero disappear
    epsilon = 0.01  # clamp to a tiny epsilon so bars remain visible
    was_clamped: list[list[bool]] = [[False for _ in case_names] for _ in algo_names]
    for a in range(len(algo_names)):
        for c in range(len(case_names)):
            if medians[a][c] <= 0.0 or medians[a][c] < epsilon:
                was_clamped[a][c] = True
                medians[a][c] = epsilon

    # compute bar positions for a grouped bar chart
    # x_positions are group centers and within each group, bars are offset by bar_width
    x_positions = list(range(len(case_names)))
    group_width = 0.8
    bar_width = group_width / max(1, len(algo_names))
    first_bar_offsets = [x - group_width / 2 + bar_width / 2 for x in x_positions]

    # make the plot
    fig = plt.figure()
    ax = plt.gca()

    # draw one set of bars per algorithm
    for algo_index, algo_name in enumerate(algo_names):
        x_for_algo = [x0 + algo_index * bar_width for x0 in first_bar_offsets]
        ax.bar(x_for_algo, medians[algo_index], width=bar_width, label=algo_name)

    # set up axes, log scale helps show both small and large times together
    ax.set_yscale("log")
    ax.set_ylabel(f"Median time (ms) over {repeats} runs (log scale)")
    ax.set_xlabel("Case")
    ax.set_title("Hinger Pathfinding Performance Comparison")
    ax.set_xticks(x_positions, case_names, rotation=45, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    plt.show()


# --- min_safe function with test harness ---


# Helper functions
def _move_cost(state: State, move: tuple[int, int]) -> int:
    """Return the cost of decrementing the tile at (row, col) in the given state

    The cost is 1 + the number of active neighbour tiles around (row, col),
    where a tile is active if its value > 0.
    """
    row, col = move
    rows, cols = state.rows, state.cols

    active_neighbours = 0
    for offset_row, offset_col in NEIGHBOURS:
        neighbour_row = row + offset_row
        neighbour_col = col + offset_col

        # check neighbour is within the grid, and is active
        if (
            0 <= neighbour_row < rows
            and 0 <= neighbour_col < cols
            and state.grid[neighbour_row][neighbour_col] > 0
        ):
            active_neighbours += 1

    return 1 + active_neighbours


def _compute_total_cost(start: State, moves: list[tuple[int, int]]) -> int:
    """Apply moves one by one to start and sum the cost at each step"""
    total = 0
    current = start
    for row, col in moves:
        # cost is computed on the parent state before applying the decrement
        total += _move_cost(current, (row, col))

        # make a deep copy of the grid and apply the move
        new_grid = [grid_row[:] for grid_row in current.grid]
        assert new_grid[row][col] > 0, f"Illegal move {(row, col)} on zero tile"
        new_grid[row][col] -= 1
        current = State(new_grid)

        assert current.is_safe(), "Intermediate state became unsafe"
    return total


# Test harness
def _run_min_safe_case(
    name: str,
    start_grid: list[list[int]],
    end_grid: list[list[int]],
    expected_found: bool = True,
    expected_len: Optional[int] = None,
    expected_total_cost: Optional[int] = None,
):
    """Run a case to test the functionality of min_safe"""
    start = State(start_grid)
    end = State(end_grid)
    print(f"\nCase: {name}")

    assert start.is_safe(), "start must be safe"
    assert end.is_safe(), "end must be safe"

    moves = min_safe(start, end)

    if not expected_found:
        assert moves is None, f"Expected None but got moves={moves}"
        print("End state unreachable as expected.")
        return

    assert moves is not None, "Expected a safe path but got None"

    # validate that moves safely transform start to end
    assert _validate_path(
        start, end, moves
    ), "Returned moves do not produce the end state safely"

    total_cost = _compute_total_cost(start, moves)

    # validate that the length of moves and the cost are expected
    if expected_len is not None:
        assert (
            len(moves) == expected_len
        ), f"Expected length {expected_len} but got {len(moves)}"
    if expected_total_cost is not None:
        assert (
            total_cost == expected_total_cost
        ), f"Expected total cost {expected_total_cost} but got {total_cost}"

    print(f"Found path: length={len(moves)}, total_cost={total_cost}")


MIN_SAFE_CASES: list[dict] = [
    {
        "name": "start == end returns empty path",
        "start": [[2, 0], [0, 1]],
        "end": [[2, 0], [0, 1]],
        "expected_len": 0,
        "expected_total_cost": 0,
    },
    {
        "name": "Impossible target returns None",
        "start": [[0, 0], [0, 0]],
        "end": [[1, 0], [0, 0]],
        "expected_found": False,
    },
    {
        "name": "Non-binary to zero",
        "start": [[2, 1], [0, 0]],
        "end": [[0, 0], [0, 0]],
        "expected_len": 3,
        "expected_total_cost": 4,
    },
    {
        "name": "Non-binary to non-zero",
        "start": [[3, 2], [1, 0]],
        "end": [[1, 1], [0, 0]],
        "expected_len": 4,
        "expected_total_cost": 9,
    },
    {
        "name": "3x3 grid",
        "start": [[1, 1, 0], [1, 1, 0], [0, 0, 0]],
        "end": [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
        "expected_len": 4,
        "expected_total_cost": 10,
    },
    {
        "name": "4x4 mixed non-binary",
        "start": [[2, 2, 1, 1], [1, 2, 1, 0], [0, 1, 2, 1], [0, 0, 1, 0]],
        "end": [[0, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 0], [0, 0, 0, 0]],
        "expected_len": 11,
        "expected_total_cost": 39,
    },
]


def test_min_safe() -> None:
    """Run all test cases for min_safe"""
    print("\nRunning tests for min_safe...")
    for case in MIN_SAFE_CASES:
        _run_min_safe_case(
            name=case["name"],
            start_grid=case["start"],
            end_grid=case["end"],
            expected_found=case.get("expected_found", True),
            expected_len=case.get("expected_len"),
            expected_total_cost=case.get("expected_total_cost"),
        )
    print("\nAll tests completed for min_safe.")


# We have non-uniform and non-negative move costs that depend on the state, so problem is a least-cost path over the safe subgraph.
# Need optimal weighted shortest-path algorithm like Dijkstra, but this only looks at g(n) which is cost so far.
# A* is also optimal and can expand fewer nodes when using an admissible, consistent heuristic as it considers h(n) which is estimated cost to goal.
# Admissible heuristic would be the number of how many tiles still need to be removed to reach the goal state because every required decrement costs at least 1.
def min_safe(start: State, end: State) -> Optional[list[tuple[int, int]]]:
    """Return a safe path from start to end with minimum total cost using the A* search algorithm,
    whilst accepting non-binary states.

    Heuristic function h(n) = sum of positive per-cell differences.
    The cost of a move at cell (i, j) is one plus the number of active cells adjacent to (i, j).
    Safe means that no intermediate state will contain a hinger cell.
    If no such path is possible this will return None.
    The path is returned as a list of (i, j) moves.
    """
    assert start.is_safe(), "start is not safe"
    assert end.is_safe(), "end is not safe"

    if start == end:
        return []

    # open_heap is priority queue (min-heap) with entries: (f(n) = g(n) + h(n), push_count, state)
    open_heap: list[tuple[int, int, State]] = []

    # g maps each state to its best known g(n), letting us skip stale heap entries.
    g_cost: dict[State, int] = {start: 0}

    # maps child to (parent, move) for reconstructing the sequence of (i,j) moves
    came_from: dict[State, tuple[State, tuple[int, int]]] = {}

    # closed is states that have been fully expanded so prevents re-exploring and skips the stale heap entries
    closed: set[State] = set()

    # used to make sure heap ordering is consistent and stable if f(n) values tie for multiple states
    push_count = 0

    # push start state: (f(n) = 0 + h(n), 0, state)
    heappush(open_heap, (_heuristic(start, end), push_count, start))
    push_count += 1

    while open_heap:
        f_current, _, current = heappop(open_heap)

        if current in closed:
            continue
        if current == end:
            return _rebuild_moves_path(came_from, current)

        closed.add(current)
        g_cur = g_cost[current]

        for nxt, move in current.moves_with_action():
            if nxt in closed:
                continue
            if not nxt.is_safe():
                continue
            if _impossible_move(nxt, end):
                continue

            # instead of simply increasing g by 1, we are considering the cost of a move
            step_cost = _move_cost(current, move)
            tentative_g = g_cur + step_cost

            # multiple-path pruning
            if nxt in g_cost and tentative_g >= g_cost[nxt]:
                continue

            # have new cheapest path so far, so save to map to make other paths stale
            g_cost[nxt] = tentative_g
            came_from[nxt] = (current, move)

            f_nxt = tentative_g + _heuristic(nxt, end)  # new f(n) cost
            heappush(open_heap, (f_nxt, push_count, nxt))
            push_count += 1

    return None


if __name__ == "__main__":
    print(
        """
Hinger Pathfinding Runner
-------------------------
Choose what you want to run:
  1) Run tests for the four core algorithms (BFS, DFS, IDDFS, A*)
  2) Run performance comparison stats for the four core algorithms, and plot visually on a graph
  3) Run tests for the min_safe function (minimal-cost safe path)
"""
    )
    choice = (
        input("Enter an option [1/2/3] (or type 'test', 'compare', 'min_safe'): ")
        .strip()
        .lower()
    )

    if choice in {"1", "test", "t", "core", "base"}:
        tester()
    elif choice in {"2", "compare", "c", "stats", "perf", "performance"}:
        compare()
    elif choice in {"3", "min_safe", "m"}:
        test_min_safe()
    else:
        print("Unrecognised option. Defaulting to core tests (BFS, DFS, IDDFS, A*).")
        tester()
