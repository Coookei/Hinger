"""
Hinger Project

Implements the core gameplay loop for the Hinger game, allowing Human vs AI or AI vs AI
where players take turns making moves on a shared game state.
Includes a Pygame GUI for visualising the board, with enhancements such as timers, move counters,
and difficulty settings.
"""

from hinger.agent import Agent, AgentStrategy
from hinger.state import State
from typing import Optional
import pygame
import random
import enum
import time
import sys


WINDOW_SIZE = (1280, 720)
BG_COLOR = (25, 25, 35)
ACTIVE_COLOR = (0, 200, 255)
EMPTY_COLOR = (60, 60, 90)
TEXT_COLOR = (230, 230, 230)
BUTTON_COLOR = (50, 90, 150)
BUTTON_HOVER = (70, 130, 200)
CELL_SIZE = 80
FPS = 30

pygame.init()
screen = pygame.display.set_mode(WINDOW_SIZE)
pygame.display.set_caption("Hinger")
clock = pygame.time.Clock()

font_large = pygame.font.SysFont("arial", 64)
font_medium = pygame.font.SysFont("arial", 36)
font_small = pygame.font.SysFont("arial", 24)


def _quit() -> None:
    pygame.quit()
    sys.exit()


def draw_text_center(text: str, y: int, font, color=TEXT_COLOR) -> None:
    """Centered text drawing helper"""
    surf = font.render(text, True, color)
    rect = surf.get_rect(center=(WINDOW_SIZE[0] // 2, y))
    screen.blit(surf, rect)


def _board_offsets(state: State) -> tuple[int, int]:
    grid_width = state.cols * CELL_SIZE
    grid_height = state.rows * CELL_SIZE
    offset_x = (WINDOW_SIZE[0] - grid_width) // 2
    offset_y = (WINDOW_SIZE[1] - grid_height) // 2
    return offset_x, offset_y


def _draw_board(
    state: State, offsets: Optional[tuple[int, int]] = None
) -> tuple[int, int]:
    screen.fill(BG_COLOR)
    offset_x, offset_y = offsets or _board_offsets(state)

    for row in range(state.rows):
        for col in range(state.cols):
            val = state.grid[row][col]
            color = ACTIVE_COLOR if val > 0 else EMPTY_COLOR
            rect = pygame.Rect(
                offset_x + col * CELL_SIZE,
                offset_y + row * CELL_SIZE,
                CELL_SIZE - 4,
                CELL_SIZE - 4,
            )
            pygame.draw.rect(screen, color, rect, border_radius=6)
            if val > 0:
                num_text = font_small.render(str(val), True, TEXT_COLOR)
                text_rect = num_text.get_rect(center=rect.center)
                screen.blit(num_text, text_rect)

    return offset_x, offset_y


def draw_grid(state: State) -> tuple[int, int]:
    """Draw the board and return its offsets"""
    offsets = _draw_board(state)
    pygame.display.flip()
    return offsets


def draw_move_counter(
    player1_name: str, player2_name: str, move_count1: int, move_count2: int
) -> None:
    """Draw move counter panel on the right side of the screen"""
    panel_x = WINDOW_SIZE[0] - 220
    panel_y = 80
    panel_width = 200
    panel_height = 150

    pygame.draw.rect(
        screen,
        (35, 35, 45),
        pygame.Rect(panel_x - 10, panel_y - 10, panel_width, panel_height),
        border_radius=15,
    )

    title = font_small.render("Moves", True, (150, 150, 150))
    screen.blit(title, (panel_x + 70, panel_y + 5))

    player1_text = font_small.render(player1_name, True, TEXT_COLOR)
    screen.blit(player1_text, (panel_x + 10, panel_y + 45))

    moves1_text = font_medium.render(str(move_count1), True, ACTIVE_COLOR)
    screen.blit(moves1_text, (panel_x + 140, panel_y + 35))

    pygame.draw.line(
        screen, (60, 60, 70), (panel_x, panel_y + 85), (panel_x + 180, panel_y + 85), 1
    )

    player2_text = font_small.render(player2_name, True, TEXT_COLOR)
    screen.blit(player2_text, (panel_x + 10, panel_y + 100))

    moves2_text = font_medium.render(str(move_count2), True, ACTIVE_COLOR)
    screen.blit(moves2_text, (panel_x + 140, panel_y + 90))


def _draw_status(
    player_names: list[str],
    move_counts: list[int],
    current_turn: int,
    y: int,
    remaining_seconds: Optional[int] = None,
) -> None:
    draw_text_center(f"Turn: {player_names[current_turn]}", y, font_medium)
    draw_move_counter(player_names[0], player_names[1], move_counts[0], move_counts[1])
    if remaining_seconds is not None:
        timer_surf = font_medium.render(
            f"Time left: {remaining_seconds}", True, TEXT_COLOR
        )
        screen.blit(
            timer_surf,
            (WINDOW_SIZE[0] // 2 - timer_surf.get_width() // 2, 70),
        )


def _show_end_screen(
    state: State,
    player_names: list[str],
    move_counts: list[int],
    message: str,
) -> None:
    _draw_board(state)
    draw_move_counter(player_names[0], player_names[1], move_counts[0], move_counts[1])
    draw_text_center(message, 100, font_medium)
    pygame.display.flip()
    time.sleep(3)


def _menu_choice(
    title: str,
    options: list[tuple[str, str]],
    title_y: int,
    start_y: int,
    button_width: int = 300,
    button_height: int = 60,
) -> str:
    while True:
        screen.fill(BG_COLOR)
        draw_text_center(title, title_y, font_large)

        buttons: dict[str, pygame.Rect] = {}
        mouse = pygame.mouse.get_pos()
        for i, (key, label) in enumerate(options):
            y = start_y + i * (button_height + 20)
            rect = pygame.Rect(
                (WINDOW_SIZE[0] - button_width) // 2, y, button_width, button_height
            )
            buttons[key] = rect
            color = BUTTON_HOVER if rect.collidepoint(mouse) else BUTTON_COLOR
            pygame.draw.rect(screen, color, rect, border_radius=10)
            text = font_medium.render(label, True, TEXT_COLOR)
            screen.blit(
                text,
                (
                    rect.centerx - text.get_width() // 2,
                    rect.centery - text.get_height() // 2,
                ),
            )

        pygame.display.flip()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                _quit()
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                for key, rect in buttons.items():
                    if rect.collidepoint(event.pos):
                        return key

        clock.tick(FPS)


def main_menu() -> str:
    """Menu screen selecting game mode or quitting"""
    return _menu_choice(
        "HINGER",
        [("human_vs_ai", "Human vs AI"), ("ai_vs_ai", "AI vs AI"), ("quit", "Quit")],
        title_y=180,
        start_y=320,
    )


def choose_difficulty() -> str:
    """Display difficulty selection menu and return chosen level"""
    return _menu_choice(
        "Choose Difficulty",
        [("easy", "Easy"), ("medium", "Medium"), ("hard", "Hard")],
        title_y=180,
        start_y=320,
    )


def generate_random_state(rows: int, cols: int, max_val: int = 2) -> State:
    """Generate a random starting state with given dimensions"""
    grid = [[random.randint(0, max_val) for _ in range(cols)] for _ in range(rows)]
    return State(grid)


class Difficulty(enum.Enum):
    EASY = (1, 30.0)
    MEDIUM = (3, 20.0)
    HARD = (5, 10.0)


def _strategy_label(strategy: AgentStrategy) -> str:
    name_raw = strategy.name
    special = {
        "MINIMAX": "MiniMax",
        "ALPHABETA": "Alpha-Beta",
        "MCTS": "MCTS",
    }
    fallback = name_raw.replace("_", " ").title()
    return special.get(name_raw.upper(), fallback)


def select_strategy() -> AgentStrategy:
    """Let player choose any AI strategy"""
    strategies = list(AgentStrategy)
    btn_w, btn_h = 400, 60
    gap = 20
    start_y = 200
    selected = 0

    while True:
        screen.fill(BG_COLOR)
        draw_text_center("Choose AI Strategy", 120, font_large)

        rects: list[pygame.Rect] = []
        for i, strat in enumerate(strategies):
            y = start_y + i * (btn_h + gap)
            rect = pygame.Rect((WINDOW_SIZE[0] - btn_w) // 2, y, btn_w, btn_h)
            rects.append(rect)
            color = (
                BUTTON_HOVER
                if rect.collidepoint(pygame.mouse.get_pos())
                else BUTTON_COLOR
            )
            pygame.draw.rect(screen, color, rect, border_radius=10)
            text = font_medium.render(_strategy_label(strat), True, TEXT_COLOR)
            screen.blit(
                text,
                (
                    rect.centerx - text.get_width() // 2,
                    rect.centery - text.get_height() // 2,
                ),
            )

        pygame.display.flip()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                _quit()
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                for i, rect in enumerate(rects):
                    if rect.collidepoint(event.pos):
                        return strategies[i]
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_DOWN:
                    selected = (selected + 1) % len(strategies)
                elif event.key == pygame.K_UP:
                    selected = (selected - 1) % len(strategies)
                elif event.key == pygame.K_RETURN:
                    return strategies[selected]

        clock.tick(FPS)


def _apply_move(state: State, row: int, col: int) -> State:
    new_grid = [r[:] for r in state.grid]
    new_grid[row][col] -= 1
    return State(new_grid)


def handle_human_move(
    state: State,
    offset_x: int,
    offset_y: int,
    max_time: float = float("inf"),
    player1_name: str = "",
    player2_name: str = "",
    move_count1: int = 0,
    move_count2: int = 0,
    current_turn: int = 0,
) -> Optional[State]:
    """Wait for the human player to click a valid cell"""
    start_time = time.time()
    player_names = [player1_name, player2_name]
    move_counts = [move_count1, move_count2]

    while True:
        elapsed = time.time() - start_time
        if elapsed > max_time:
            return None

        offset_x, offset_y = _board_offsets(state)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                _quit()
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                mx, my = event.pos
                col = (mx - offset_x) // CELL_SIZE
                row = (my - offset_y) // CELL_SIZE

                if (
                    0 <= row < state.rows
                    and 0 <= col < state.cols
                    and state.is_valid_move(row, col)
                ):
                    return _apply_move(state, row, col)

        _draw_board(state, (offset_x, offset_y))
        remaining = None
        if max_time != float("inf"):
            remaining = int(max_time - elapsed + 0.99)
        _draw_status(
            player_names, move_counts, current_turn, y=20, remaining_seconds=remaining
        )
        pygame.display.flip()
        clock.tick(FPS)


def handle_ai_move(
    state: State, agent: Agent, strategy: AgentStrategy = AgentStrategy.ALPHABETA
) -> tuple[State, bool]:
    """AI makes a move using its strategy. Returns (new_state, illegal_move_flag)"""
    move = agent.move(state, mode=strategy)
    if move is None:
        return state, True
    row, col = move
    if not state.is_valid_move(row, col):
        return state, True

    time.sleep(0.5)
    return _apply_move(state, row, col), False


def is_game_over(state: State) -> bool:
    return all(val == 0 for row in state.grid for val in row)


def play(
    state: State,
    player1,
    player2,
    render: bool = True,
    time_lim: float = float("inf"),
    ai_strat: AgentStrategy = AgentStrategy.ALPHABETA,
) -> tuple[State, Optional[str]]:
    """Run the game loop and return (final_state, winner_name)"""
    players = [player1, player2]
    player_names = [
        "Human" if player1 is None else player1.name,
        "Human" if player2 is None else player2.name,
    ]
    current_turn = 0
    move_counts = [0, 0]

    while True:
        if render:
            _draw_board(state)
            _draw_status(player_names, move_counts, current_turn, y=50)
            pygame.display.flip()

        old_regions = state.numRegions()
        current_player = players[current_turn]

        if current_player is None:
            new_state = handle_human_move(
                state,
                0,
                0,
                max_time=time_lim,
                player1_name=player_names[0],
                player2_name=player_names[1],
                move_count1=move_counts[0],
                move_count2=move_counts[1],
                current_turn=current_turn,
            )
            if new_state is None:
                winner = player_names[1 - current_turn]
                if render:
                    _show_end_screen(
                        state, player_names, move_counts, f"Time's up! {winner} wins!"
                    )
                return state, winner
            state = new_state
        else:
            state, illegal = handle_ai_move(state, current_player, strategy=ai_strat)
            if illegal:
                winner = player_names[1 - current_turn]
                if render:
                    _show_end_screen(
                        state,
                        player_names,
                        move_counts,
                        f"Illegal move! {winner} wins!",
                    )
                return state, winner

        move_counts[current_turn] += 1

        new_regions = state.numRegions()
        if new_regions > old_regions:
            winner = player_names[current_turn]
            if render:
                _show_end_screen(
                    state, player_names, move_counts, f"Hinger! {winner} wins!"
                )
            return state, winner

        if is_game_over(state):
            if render:
                _show_end_screen(
                    state, player_names, move_counts, "Draw! No hingers hit."
                )
            return state, None

        current_turn = 1 - current_turn


def game_loop() -> None:
    """Run the interactive menu flow and start a match"""
    while True:
        mode = main_menu()
        if mode == "quit":
            _quit()
        difficulty_str = choose_difficulty()
        ai_strat = select_strategy()

        difficulty = {
            "easy": Difficulty.EASY,
            "medium": Difficulty.MEDIUM,
            "hard": Difficulty.HARD,
        }[difficulty_str]
        _, time_lim = difficulty.value

        board_sizes = {
            Difficulty.EASY: (3, 4),
            Difficulty.MEDIUM: (4, 5),
            Difficulty.HARD: (5, 6),
        }
        max_counters = {Difficulty.EASY: 1, Difficulty.MEDIUM: 2, Difficulty.HARD: 3}
        board_size = board_sizes[difficulty]
        max_counter = max_counters[difficulty]

        start_state = generate_random_state(
            board_size[0], board_size[1], max_val=max_counter
        )

        if mode == "human_vs_ai":
            p1 = None
            p2 = Agent(board_size, "AI")
        else:
            p1 = Agent(board_size, "AI 1")
            p2 = Agent(board_size, "AI 2")

        play(start_state, p1, p2, render=True, time_lim=time_lim, ai_strat=ai_strat)


def tester() -> None:
    """Tests for the play function"""
    grid_win = [
        [1, 1, 0],
        [1, 1, 0],
        [0, 0, 1],
    ]
    state_win = State(grid_win)
    agent1 = Agent((3, 3), "AI_1")
    agent2 = Agent((3, 3), "AI_2")

    _, winner = play(state_win, agent1, agent2, render=False)
    assert winner in ["AI_1", "AI_2"], "Test 1 Failed: A winner should be declared"
    print("Test 1 Passed: Win detected correctly.")

    grid_draw = [
        [1, 1],
        [1, 1],
    ]
    state_draw = State(grid_draw)
    agent1 = Agent((2, 2), "AI_1")
    agent2 = Agent((2, 2), "AI_2")

    _, winner = play(state_draw, agent1, agent2, render=False)
    assert winner is None, "Test 2 Failed: Game should end in a draw"
    print("Test 2 Passed: Draw correctly detected.")

    class BadAgent(Agent):
        """Agent that always attempts an illegal move"""

        def move(self, state: State, mode=None):
            return (-1, -1)

    bad_agent = BadAgent((3, 3), "BadAgent")
    good_agent = Agent((3, 3), "GoodAgent")
    illegal_state = State([[1, 1, 1], [1, 1, 1], [1, 1, 1]])

    _, winner = play(illegal_state, bad_agent, good_agent, render=False)
    assert winner == "GoodAgent", "Test 3 Failed: Opponent should win on illegal move"
    print("Test 3 Passed: Illegal move handled correctly.")

    print("\nAll tests passed.")


if __name__ == "__main__":
    print("Welcome to Hinger\n")
    print("1) Play Game")
    print("2) Run Tests")
    print("3) Quit")

    choice = input("\nSelect an option: ").strip().lower()

    if choice == "1":
        game_loop()
    elif choice == "2":
        tester()
    else:
        print("Goodbye!")
