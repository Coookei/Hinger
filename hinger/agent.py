"""
Hinger Project

Implements a strategy interface and three strategies (MiniMax, AlphaBeta, MCTS), with
an Agent wrapper that can play using any of the strategies, a win method, and tests.
"""

from __future__ import annotations
from typing import Optional
from hinger.state import State
from abc import ABC, abstractmethod
from functools import cache
from enum import Enum
import random
import math
import time


class Strategy(ABC):
    """Abstract base for agent strategies"""

    @staticmethod
    @abstractmethod
    def execute(state: State) -> Optional[tuple[int, int]]:
        """Return (row, col) or None if no legal move"""
        ...


class MiniMax(Strategy):
    """Minimax strategy implementation"""

    DEPTH_LIMIT: int = 3  # maximum search depth for minimax

    @staticmethod
    def _evaluate(state: State) -> float:
        """Heuristic evaluation that estimates how good a state is for the current player,
        when we cant afford to continue down the search tree to reach an end state"""
        # Fewer hingers means safer and better positions, whereas more regions add a small bonus.
        # The -numHingers term dominates, while the 0.04*regions term only breaks ties.
        return -(state.numHingers()) + 0.04 * state.numRegions()

    @staticmethod
    def _minimax(state: State, depth: int, is_maximising: bool) -> float:
        """Recursive MiniMax search

        Args:
            state: the simulated game state at this node.
            depth: how far down the search tree we are.
            is_maximising: True if it is our turn at this node; False if opponent.

        Returns:
            Numeric utility under optimal play:
                +1.0 for a win for the player to move at the parent,
                0.0 for a draw (no legal moves),
                -1.0 for a loss.
            If a depth limit is reached, returns a heuristic evaluation of the state
            where higher is better for the current player.
        """
        # this is base case: reached an end state, so return terminal utility
        if state.is_terminal():
            return 0.0

        # another base case: hit recursive depth limit, so return an approximation of how good this position is
        if depth >= MiniMax.DEPTH_LIMIT:
            return MiniMax._evaluate(state)

        # recursive case: evaluate child states and select the best via max/min
        if is_maximising:
            # our turn so choose the child with the highest value
            max_score: float = -math.inf
            for next_state in state.moves():
                if state.is_winning_move(next_state):
                    return 1.0  # win for maximiser
                # recursively call minimax for next turn, changing to minimising
                score = MiniMax._minimax(next_state, depth + 1, False)
                if score > max_score:
                    max_score = score
            return max_score
        else:
            # opponents turn so assume they minimize our outcome
            min_score: float = math.inf
            for next_state in state.moves():
                if state.is_winning_move(next_state):
                    return -1.0  # win for minimiser
                # recursively call minimax for next turn, changing to maximising
                score = MiniMax._minimax(next_state, depth + 1, True)
                if score < min_score:
                    min_score = score
            return min_score

    @staticmethod
    def execute(state: State) -> Optional[tuple[int, int]]:
        """Return the best (row, col) move using MiniMax.

        If multiple moves are equally good, returns one of them.
        If no moves are available (terminal state), returns None.
        """
        # if the game is already over, there is no move to play
        if state.is_terminal():
            return None

        best_score: float = -math.inf
        best_move: Optional[tuple[int, int]] = None
        depth = 0

        for next_state, move in state.moves_with_action():
            # immediate win possible, return that move without checking recursively
            if state.is_winning_move(next_state):
                return move

            # after we move, it's the opponent's turn, so minimizing branch
            score: float = MiniMax._minimax(next_state, depth + 1, False)

            # keep the move that yields the highest score for us
            if score > best_score:
                best_score = score
                best_move = move

        return best_move


class AlphaBeta(Strategy):
    """Alpha-Beta pruning strategy implementation"""

    DEPTH_LIMIT: int = 4  # maximum search depth for alpha-beta

    @staticmethod
    def _evaluate(state: State) -> float:
        """Heuristic evaluation that estimates how good a state is for the current player,
        when we cant afford to continue down the search tree to reach an end state"""
        # Fewer hingers means safer and better positions, whereas more regions add a small bonus.
        # The -numHingers term dominates, while the 0.04*regions term only breaks ties.
        return -(state.numHingers()) + 0.04 * state.numRegions()

    @staticmethod
    def _alphabeta(
        state: State, depth: int, is_maximising: bool, alpha: float, beta: float
    ) -> float:
        """Recursive Alpha-Beta search

        Args:
            state: the simulated game state at this node.
            depth: how far down the search tree we are.
            is_maximising: True if it is our turn at this node; False if opponent.
            alpha: Lower bound on the best value the maximising player can guarantee so far.
            beta: Upper bound on the best value the minimising player can guarantee so far.

        Returns:
            Numeric utility under optimal play:
                +1.0 for a win for the player to move at the parent,
                0.0 for a draw (no legal moves),
                -1.0 for a loss.
            If a depth limit is reached, returns a heuristic evaluation of the state
            where higher is better for the current player.
        """
        # this is base case: reached an end state, so return terminal utility
        if state.is_terminal():
            return 0.0

        # another base case: hit recursive depth limit, so return an approximation of how good this position is
        if depth >= AlphaBeta.DEPTH_LIMIT:
            return AlphaBeta._evaluate(state)

        # recursive case: evaluate children, updating alpha/beta and pruning when alpha >= beta
        # select the best child via max/min for the current player
        if is_maximising:
            # our turn so choose the child with the highest value
            max_score: float = -math.inf
            for next_state in state.moves():
                if state.is_winning_move(next_state):
                    return 1.0  # win for maximiser
                # recursively call alpha-beta for next turn, changing to minimising
                score = AlphaBeta._alphabeta(next_state, depth + 1, False, alpha, beta)
                max_score = max(max_score, score)
                alpha = max(alpha, max_score)
                if alpha >= beta:
                    break  # prune remaining branches
            return max_score
        else:
            # opponents turn so assume they minimize our outcome
            min_score: float = math.inf
            for next_state in state.moves():
                if state.is_winning_move(next_state):
                    return -1.0  # win for minimiser
                # recursively call alpha-beta for next turn, changing to maximising
                score = AlphaBeta._alphabeta(next_state, depth + 1, True, alpha, beta)
                min_score = min(min_score, score)
                beta = min(beta, min_score)
                if alpha >= beta:
                    break  # prune remaining branches
            return min_score

    @staticmethod
    def execute(state: State) -> Optional[tuple[int, int]]:
        """Return the best (row, col) move using Alpha-Beta.

        If multiple moves are equally good, returns one of them.
        If no moves are available (terminal state), returns None.
        """
        # if the game is already over, there is no move to play
        if state.is_terminal():
            return None

        best_score: float = -math.inf
        best_move: Optional[tuple[int, int]] = None
        depth = 0

        for next_state, move in state.moves_with_action():
            # immediate win possible, return that move without checking recursively
            if state.is_winning_move(next_state):
                return move

            # after we move, it's the opponent's turn, so minimizing branch
            score: float = AlphaBeta._alphabeta(
                next_state, depth + 1, False, -math.inf, math.inf
            )

            # keep the move that yields the highest score for us
            if score > best_score:
                best_score = score
                best_move = move

        return best_move


class MCTS(Strategy):
    """Monte Carlo Tree Search strategy implementation"""

    # lower these constants if MCTS is causing crashing
    EXPLORATION_CONST: float = math.sqrt(2)  # MCTS exploration parameter
    SIMULATION_LIMIT: int = 1000  # limit of total simulations
    TIME_LIMIT: float = 5.0  # in seconds, optional stop condition
    MAX_DEPTH = 100  # simulation depth limit

    class Node:
        """Tree node representing a state and stats for MCTS\n
        Each node stores:
            - state: the game state associated with this node
            - parent: a reference to the parent node
            - move: the move that led to this node
            - children: its child nodes (expanded moves)
            - visits: number of visits used for UCT selection
            - value: node value used for UCT selection
            - untried_moves: a list of (next_state, move) pairs still available for expansion
        """

        def __init__(
            self,
            state: State,
            parent: Optional[MCTS.Node] = None,
            move: Optional[tuple[int, int]] = None,
            player_to_move: bool = True,
        ) -> None:
            self.state: State = state
            self.parent: Optional[MCTS.Node] = parent
            self.move: Optional[tuple[int, int]] = move
            self.children: list[MCTS.Node] = []
            self.visits: int = 0
            self.value: float = 0.0
            # populate list of untried moves
            self.untried_moves: list[tuple[State, tuple[int, int]]] = list(
                state.moves_with_action()
            )
            self.player_to_move = player_to_move

        # -- node helper methods --
        def is_fully_expanded(self) -> bool:
            return len(self.untried_moves) == 0

        def best_child(self, exploration: float) -> MCTS.Node:
            """Select the best child using UCT formula"""

            def uct(node: MCTS.Node) -> float:
                if node.visits == 0:
                    return math.inf  # ensure unvisited child is visited first
                exploit: float = node.value / node.visits

                # convert child's mean value into this node's perspective
                if node.player_to_move != self.player_to_move:
                    exploit = -exploit

                explore: float = exploration * math.sqrt(
                    math.log(self.visits + 1e-9)  # small value to prevent log(1) = 0
                    / (
                        node.visits + 1e-9
                    )  # small value added to divisor to avoid division by 0
                )
                return exploit + explore

            return max(self.children, key=uct)  # return child with highest UCT score

        def add_child(self, next_state: State, move: tuple[int, int]) -> MCTS.Node:
            """Add a child node for a new move"""
            child = MCTS.Node(
                next_state,
                parent=self,
                move=move,
                player_to_move=not self.player_to_move,
            )
            self.children.append(child)
            # remove this move from untried moves
            self.untried_moves = [(s, m) for s, m in self.untried_moves if m != move]
            return child

        def update(self, reward: float) -> None:
            """Update this node's statistics after running a simulation"""
            self.visits += 1
            self.value += reward

    @staticmethod
    def _backpropagate(node: MCTS.Node, reward: float) -> None:
        """Propagate reward values back up the tree"""
        current = node

        first = True
        while current is not None:
            shaped = reward
            # apply safety penalty only once, to the simulation start node
            if first and not current.state.is_safe():
                if (
                    current.player_to_move
                ):  # player to  move on an unsafe state - essentially a win
                    shaped += 1.5
                else:  # opponent to move on an unsafe state - essentially a loss
                    shaped -= 1.5
            first = False

            current.update(shaped)

            # invert reward value for opponent perspective
            reward = -reward
            current = current.parent

    @staticmethod
    def _simulate(state: State, player_turn: bool) -> float:
        """
        Run a random playout until terminal or max steps reached.
        Returns +1.0 for win, 0.0 for draw, -1.0 for loss.
        """
        current: State = state
        for _ in range(MCTS.MAX_DEPTH):
            if current.is_terminal():
                return 0.0

            # pick random move
            next_states: list[State] = list(current.moves())
            if not next_states:  # no more states (terminal)
                return 0.0
            next_state: State = random.choice(next_states)
            # if this move is a winning move, return accordingly
            if current.is_winning_move(next_state):
                return 1.0 if player_turn else -1.0
            # continue with next turn
            current = next_state
            player_turn = not player_turn  # flip player_turn bool value
        return 0.0

    @staticmethod
    def execute(state: State) -> Optional[tuple[int, int]]:
        """Return the best (row, col) move using Monte Carlo Tree Search.

        If multiple moves are equally good, returns one of them.
        If no moves are available (terminal state), returns None.
        """
        # no possible moves, return None
        if state.is_terminal():
            return None

        # detect immediate wins
        for next_state, move in state.moves_with_action():
            if state.is_winning_move(next_state):
                return move

        root: MCTS.Node = MCTS.Node(state)
        start_time: float = time.time()
        simulations: int = 0

        while (
            time.time() - start_time < MCTS.TIME_LIMIT
            and simulations < MCTS.SIMULATION_LIMIT
        ):
            node: MCTS.Node = root

            # Core MCTS operations:
            # 1. Selection - select best child node
            while node.is_fully_expanded() and node.children:
                node = node.best_child(MCTS.EXPLORATION_CONST)

            # 2. Expansion - expand selected node
            if node.untried_moves:
                next_state, move = random.choice(node.untried_moves)
                node = node.add_child(next_state, move)

            # 3. Simulation - run random playout of state's moves
            reward: float = MCTS._simulate(node.state, node.player_to_move)

            # 4. Backpropagation - propagate reward values back up the tree
            MCTS._backpropagate(node, reward)

            # increment simulations counter
            simulations += 1

        # No moves available, return None
        if not root.children:
            return None
        # When all simulations are done, choose the best move by avg value
        best_child: MCTS.Node = max(
            root.children,
            key=lambda c: c.value / c.visits if c.visits > 0 else -math.inf,
        )
        return best_child.move


class AgentStrategy(Enum):
    """Agent Strategy Enumeration with associated class implementation"""

    MINIMAX = ("minimax", MiniMax)
    ALPHABETA = ("alphabeta", AlphaBeta)
    MCTS = ("mcts", MCTS)

    def __init__(self, label: str, strategy_class: type[Strategy]) -> None:
        self.label = label
        self.strategy_class = strategy_class

    def __str__(self) -> str:
        return self.label

    def execute(self, state: State) -> Optional[tuple[int, int]]:
        return self.strategy_class.execute(state)


class Agent:
    """Agent class that models a player capable of making strategic decisions in the Hinger game"""

    def __init__(self, size: tuple[int, int], name: str) -> None:
        """Initialise an instance of Agent

        Args:
            size: (rows, cols) of the game board this agent will play on.
            name: Display name for the agent.
        """
        self.size: tuple[int, int] = size
        self.name: str = name
        self.modes: list[AgentStrategy] = list(AgentStrategy)

    def __str__(self) -> str:
        """String representation of the Agent"""
        rows, cols = self.size
        modes_str = ", ".join(str(m) for m in self.modes)
        return f"Agent(name='{self.name}', size={rows}x{cols}, modes=[{modes_str}])"

    def move(
        self, state: State, mode: AgentStrategy = AgentStrategy.ALPHABETA
    ) -> Optional[tuple[int, int]]:
        """Choose and return a valid move using the selected mode.

        Args:
            state: Current game state which must match the agents configured size.
            mode: Strategy to use (defaults to ALPHABETA).

        Returns:
            (row, col) of the chosen move, or None if no valid moves.
        """
        if not isinstance(state, State):
            raise TypeError("state must be an instance of State")
        if not isinstance(mode, AgentStrategy):
            raise TypeError("mode must be an AgentStrategy")
        if mode not in self.modes:
            raise ValueError(f"Unsupported strategy: {mode}")

        if (state.rows, state.cols) != self.size:
            raise ValueError("Agent trying to make move on state with mismatching size")

        return mode.execute(state)

    @staticmethod
    @cache
    def win(state: State, agent_turn: bool = True) -> bool:
        """Return whether this is a winning position for the player whose turn it is to move. Always returns bools from perspective of original recursive caller (Agent)"""
        # terminal = no win possible
        if state.is_terminal():
            return False

        # immediate win (acting on a hinger)
        for next_state in state.moves():
            if state.is_winning_move(next_state):
                return True if agent_turn else False

        # recursive check
        if agent_turn:
            # Agent's turn: look for a move that guarantees eventual win
            for next_state in state.moves():
                # If any of the opponent's replies from this next_state
                # can avoid our win (either by forcing a draw or their own win),
                # then this move is not a guaranteed win.
                opponent_can_block = False
                if next_state.is_terminal():
                    continue  # this state is a draw, continue to next state
                for opp_state in next_state.moves():
                    # opp_state is all possible states that can be reached by opponent moving in response to agent's move
                    if next_state.is_winning_move(opp_state):
                        opponent_can_block = True  # opponent wins, set flag to True
                        break
                        # if opponent has a reply where we cannot guarantee a win later
                    if not Agent.win(opp_state, agent_turn=True):
                        opponent_can_block = True  # we cannot guarantee a win from this state, set flag to True
                        break
                # if flag is False, opponent cannot block us from winning, this move is a forced win
                if not opponent_can_block:
                    return True
            # opponent can make moves that prevent a guaranteed win
            return False

        else:
            # Opponent's turn: assume they play optimally to block our win
            # if opponent has a move that results in us NOT having a forced win,
            # then this state is not a win for us.
            for next_state in state.moves():
                # recursive call to check next states after opponent's turn
                if Agent.win(next_state, agent_turn=True):
                    # opponent can choose a move that gives us a forced win,
                    # so from their perspective this move is bad (from ours it's good)
                    continue
                else:
                    # opponent found a blocking move
                    return False
            # if all their moves still let us eventually win, this is a forced win
            return True


def tester() -> None:
    """Function to test implementation of Agent class"""
    # Test 1: immediate winning move should be chosen by all strategies
    print("\n--- Test 1: Immediate winning move detection --- ")
    # Create a simple 3x3 board with 1 hinger cell
    grid_win: list[list[int]] = [
        [1, 1, 0],
        [1, 1, 0],
        [0, 0, 1],
    ]
    state_win: State = State(grid_win)
    print(f"Initial grid:\n{state_win}")
    print(f"Regions: {state_win.numRegions()} | Hingers: {state_win.numHingers()}")

    # create instance of Agent with size set to 3x3 grid
    test_agent: Agent = Agent((3, 3), "test_agent")

    move_minimax: tuple[int, int] | None = test_agent.move(
        state_win, AgentStrategy.MINIMAX
    )
    move_alphabeta: tuple[int, int] | None = test_agent.move(
        state_win, AgentStrategy.ALPHABETA
    )
    move_mcts: tuple[int, int] | None = test_agent.move(state_win, AgentStrategy.MCTS)

    print("\nStrateies chosen moves:")
    print(f"  MiniMax:   {move_minimax}")
    print(f"  AlphaBeta: {move_alphabeta}")
    print(f"  MCTS:      {move_mcts}")

    assert (
        move_minimax == move_alphabeta == move_mcts
    ), "All strategies should find same winning move"

    next_state, _ = next(
        (s, m) for s, m in state_win.moves_with_action() if m == move_minimax
    )
    assert (
        next_state.numRegions() > state_win.numRegions()
    ), "Chosen move should increase region count (winning move)"

    print("Test 1 result: PASSED")

    # Test 2: avoid move that allows opponent to immediately win
    print("\n--- Test 2: Avoid moves that let opponent immediately win ---")
    grid_avoid: list[list[int]] = [
        [1, 1, 0],
        [1, 1, 1],
        [0, 0, 1],
    ]
    state_avoid: State = State(grid_avoid)
    print(f"Initial grid:\n{state_avoid}")
    print(f"Regions: {state_avoid.numRegions()} | Hingers: {state_avoid.numHingers()}")

    safe_move_minimax: tuple[int, int] | None = test_agent.move(
        state_avoid, AgentStrategy.MINIMAX
    )
    safe_move_alphabeta: tuple[int, int] | None = test_agent.move(
        state_avoid, AgentStrategy.ALPHABETA
    )
    safe_move_mcts: tuple[int, int] | None = test_agent.move(
        state_avoid, AgentStrategy.MCTS
    )

    print("\nStrateies chosen moves:")
    print(f"  MiniMax:   {safe_move_minimax}")
    print(f"  AlphaBeta: {safe_move_alphabeta}")
    print(f"  MCTS:      {safe_move_mcts}")

    next_state_mm, _ = next(
        (s, m) for s, m in state_avoid.moves_with_action() if m == safe_move_minimax
    )
    next_state_ab, _ = next(
        (s, m) for s, m in state_avoid.moves_with_action() if m == safe_move_alphabeta
    )

    assert (
        next_state_mm.is_safe()
    ), "MiniMax chosen move should leave a safe state (no exposed hinger)"
    assert (
        next_state_ab.is_safe()
    ), "AlphaBeta chosen move should leave a safe state (no exposed hinger)"

    print("Test 2 result: PASSED")

    # Test 3: Agent should not calculate move on state with a different size than its own
    print(
        "\n--- Test 3: Agent should not calculate move on state with a different size than its own ---"
    )
    wrong_size_grid: list[list[int]] = [
        [1, 1, 1, 1],
        [0, 0, 0, 0],
        [1, 1, 1, 1],
    ]
    wrong_size_state: State = State(wrong_size_grid)
    try:
        test_agent.move(wrong_size_state)
    except ValueError:
        print(
            "Trying to calculate move on state with mismatching size successfully raised a ValueError exception"
        )
        print("Test 3 result: PASSED")
    else:
        raise AssertionError("Expected ValueError was not raised")

    # Test 4: Test win() method.
    print("\n--- Test 4: Win should return correct value ---")
    # winning move is (1,1 - middle tile)
    winning_position_grid: list[list[int]] = [
        [0, 1, 1],
        [1, 0, 1],
        [1, 1, 1],
    ]
    winning_position_state: State = State(winning_position_grid)
    assert test_agent.win(
        winning_position_state
    ), "win() should return True when given winning position"

    not_guaranteed_win_grid: list[list[int]] = [
        [0, 1, 1],
        [1, 0, 1],
        [1, 1, 0],
    ]
    not_guaranteed_win_state: State = State(not_guaranteed_win_grid)
    assert not test_agent.win(
        not_guaranteed_win_state
    ), "win() should return False when given a position where a win is possible but not guaranteed"

    losing_position_grid: list[list[int]] = [
        [0, 1, 0],
        [1, 0, 1],
        [0, 1, 0],
    ]
    losing_position_state: State = State(losing_position_grid)
    assert not test_agent.win(
        losing_position_state
    ), "win() should return False when given losing position"

    draw_position_grid: list[list[int]] = [
        [1, 1],
        [1, 1],
    ]
    draw_position_state: State = State(draw_position_grid)
    assert not test_agent.win(
        draw_position_state
    ), "win() should return False when given a drawing position"

    print("Test 4 result: PASSED")


if __name__ == "__main__":
    tester()
