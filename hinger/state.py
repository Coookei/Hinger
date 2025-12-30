"""
Hinger Project

Provides the core grid representation and logic needed for search algorithms,
game-playing strategies, and for the game logic itself.
"""

from __future__ import annotations
from typing import Iterable, Optional


# --- constants ---
#  all 8 possible directions
NEIGHBOURS: tuple[tuple[int, int], ...] = (
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
)


class State:
    """Grid state for the Hinger game"""

    def __init__(self, grid: list[list[int]]) -> None:
        """Initialise a state class with a 2D matrix of integers, representing the game board"""
        # validate that the inputted grid is legal
        assert isinstance(grid, list) and grid, "grid must be a non-empty list of rows"
        first_len = len(grid[0])
        assert first_len > 0, "grid must have at least one column"
        for row in grid:
            assert (
                isinstance(row, list) and len(row) == first_len
            ), "grid must be rectangular"
            for val in row:
                assert (
                    isinstance(val, int) and val >= 0
                ), "grid values must be non-negative integers"

        self.grid = grid

        # cache the heavy functions for performance. State is treated as immutable, so cache is safe
        self._regions_cache: Optional[int] = None
        self._hingers_cache: Optional[int] = None

    # --- display and equality ---
    def __str__(self) -> str:
        """Readable string representation of the state grid, one row per line"""
        row_strings: list[str] = []
        for row in self.grid:
            row_strings.append(" ".join(str(num) for num in row))
        return "\n".join(row_strings)

    def __eq__(self, other: object) -> bool:
        """Content equality by grid values"""
        return isinstance(other, State) and self.grid == other.grid

    def __hash__(self) -> int:
        """Hash by grid content so can store state objects in sets/dicts"""
        return hash(tuple(tuple(row) for row in self.grid))

    #  --- read-only properties ---
    @property
    def rows(self) -> int:
        """Number of rows in the grid"""
        return len(self.grid)

    @property
    def cols(self) -> int:
        """Number of columns in the grid"""
        return len(self.grid[0]) if self.rows > 0 else 0

    # --- private helpers ---
    def _legal_moves(self) -> Iterable[tuple[int, int]]:
        """Yield all next legal moves

        A legal move is to decrement exactly one cell with a value > 0.
        This does not mutate the grid. it only returns coordinates
        Yields: (i, j) for each cell where grid[i][j] > 0
        """
        for i in range(self.rows):
            for j in range(self.cols):
                if self.grid[i][j] > 0:
                    yield (i, j)

    def _apply_move(self, i: int, j: int) -> State:
        """Return a new State with cell (i, j) decremented by 1"""
        # shallow copy the outer list
        new_grid = list(self.grid)
        # copy just the affected row
        row = self.grid[i]
        new_row = list(row)
        new_row[j] = new_row[j] - 1
        # place the updated row back into the copied grid
        new_grid[i] = new_row
        return State(new_grid)

    # --- public methods ---
    def moves(self) -> Iterable[State]:
        """Generate all next states reachable in one legal move

        Yields: each immediate next state after one decrement
        """
        for i, j in self._legal_moves():
            yield self._apply_move(i, j)

    def moves_with_action(self) -> Iterable[tuple[State, tuple[int, int]]]:
        """Yield (state, move) pairs for all legal moves, where each move is represented by coordinates (i, j)

        The resulting state is a new State object with that cell decremented by one
        """
        for i, j in self._legal_moves():
            yield self._apply_move(i, j), (i, j)

    def numRegions(self) -> int:
        """Return the number of active regions in the current state"""
        # uses camelCase function name as this method is a project requirement whereas Python convention is snake_case
        if self._regions_cache is not None:
            return self._regions_cache

        visited = [[False for _ in range(self.cols)] for _ in range(self.rows)]

        def dfs(row: int, col: int) -> None:
            """Depth first search to mark all connected cells in this region as visited"""
            visited[row][col] = True
            for delta_row, delta_col in NEIGHBOURS:
                neighbour_row = row + delta_row
                neighbour_col = col + delta_col
                # check neighbour is within the grid, not been visited, and is active
                if (
                    0 <= neighbour_row < self.rows
                    and 0 <= neighbour_col < self.cols
                    and not visited[neighbour_row][neighbour_col]
                    and self.grid[neighbour_row][neighbour_col] > 0
                ):
                    dfs(neighbour_row, neighbour_col)

        regions = 0
        # scan every cell and if find an active cell that has not been visited: new region
        for row in range(self.rows):
            for col in range(self.cols):
                if self.grid[row][col] > 0 and not visited[row][col]:
                    regions += 1
                    dfs(row, col)

        self._regions_cache = regions
        return regions

    def numHingers(self) -> int:
        """Return the number of hingers in the current state"""
        if self._hingers_cache is not None:
            return self._hingers_cache

        original_regions = self.numRegions()
        hingers = 0

        for row in range(self.rows):
            for col in range(self.cols):
                if self.grid[row][col] == 1:
                    new_grid = list(self.grid)  # copy outer list
                    new_row = list(self.grid[row])  # copy just the affected row
                    new_row[col] = 0  # remove the tile
                    new_grid[row] = new_row

                    # compute regions on new State, after removing a tile
                    new_state = State(new_grid)
                    new_regions = new_state.numRegions()

                    # if removing increases the number of regions, it's a hinger
                    if new_regions > original_regions:
                        hingers += 1

        self._hingers_cache = hingers
        return hingers

    def is_binary(self) -> bool:
        """Return True if all cells are empty or have 1 tile on them, so either a 0 or 1"""
        return all(v in (0, 1) for row in self.grid for v in row)

    def is_safe(self) -> bool:
        """Return whether this state is safe. A state is safe if it contains no hinger cells"""
        return self.numHingers() == 0

    def is_valid_move(self, row: int, column: int) -> bool:
        """Return True if (row, column) is a legal decrement move for this state"""
        if not isinstance(row, int) or not isinstance(column, int):
            return False

        if not (0 <= row < self.rows and 0 <= column < self.cols):
            return False

        return self.grid[row][column] > 0

    def is_winning_move(self, next_state: State) -> bool:
        """Return True if transitioning from the current state to next_state causes
        the number of regions on the board to increase.
        This is a winning move as a hinger cell will have been removed"""
        return next_state.numRegions() > self.numRegions()

    def is_terminal(self) -> bool:
        """Return if no more moves are possible"""
        return not any(self.moves())


#  --- test harness ---
CASES: list[tuple[str, list[list[int]], int, int]] = [
    (
        "Testing example State A",
        [[1, 1, 0, 0, 2], [1, 1, 0, 0, 0], [0, 0, 1, 1, 1], [0, 0, 0, 1, 1]],
        2,  # exp_regions
        2,  # exp_hingers
    ),
    (
        "Testing binary grid with a single region",
        [[1, 1], [1, 1]],
        1,
        0,
    ),
    (
        "Testing empty grid",
        [[0, 0], [0, 0]],
        0,
        0,
    ),
    (
        "Testing 1x3 line where middle is a hinger",
        [[1, 1, 1]],
        1,
        1,
    ),
    (
        "Testing diagonal cross where center is a hinger",
        [[1, 0, 1], [0, 1, 0], [1, 0, 1]],
        1,
        1,
    ),
    (
        "Testing 5x5 grid with 3 hingers at center",
        [
            [1, 1, 0, 0, 0],
            [1, 1, 0, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 1, 1],
            [0, 0, 0, 1, 1],
        ],
        1,
        3,
    ),
    (
        "Testing four isolated corners with no hingers",
        [[1, 0, 1], [0, 0, 0], [1, 0, 1]],
        4,
        0,
    ),
    (
        "Testing two separated single regions with no hingers",
        [[1, 0, 0, 1]],
        2,
        0,
    ),
    (
        "Testing higher tile stacks with a hinger",
        [[2, 1, 2]],
        1,
        1,
    ),
    (
        "Testing all zeros on a larger grid",
        [[0, 0, 0], [0, 0, 0]],
        0,
        0,
    ),
    (
        "Testing hollow region with no hingers",
        [[1, 1, 1], [1, 0, 1], [1, 1, 1]],
        1,
        0,
    ),
    (
        "Testing diagonal connections with no hingers",
        [[1, 1, 0], [0, 1, 1], [1, 1, 0]],
        1,
        0,
    ),
]


def _test_case(
    title: str,
    grid: list[list[int]],
    exp_regions: int,
    exp_hingers: int,
) -> None:
    """Run test case to validate correct implementation for State class"""
    state = State(grid)
    print(f"\n{title}:")
    print(state)
    regions = state.numRegions()
    hingers = state.numHingers()
    print("regions:", regions, "hingers:", hingers)

    assert (
        regions == exp_regions
    ), f"{title}: expected regions={exp_regions}, got {regions}"

    assert (
        hingers == exp_hingers
    ), f"{title}: expected hingers={exp_hingers}, got {hingers}"


def tester() -> None:
    """Validate the implementation of the State class with a series of test cases"""

    # make an example grid A, named sa, and print
    sa = State([[1, 1, 0, 0, 2], [1, 1, 0, 0, 0], [0, 0, 1, 1, 1], [0, 0, 0, 1, 1]])
    print(f"State A:\n{sa}")

    # additional testing cases
    for title, grid, exp_regions, exp_hingers in CASES:
        _test_case(title, grid, exp_regions=exp_regions, exp_hingers=exp_hingers)
    print("\nAll tests passed.")


if __name__ == "__main__":
    tester()
