"""
Ultimate Tic Tac Toe — Two-player implementation with RL-ready game state.

Rules:
  - 3x3 grid of small tic-tac-toe boards (macro board)
  - A move in cell (r, c) of a small board sends the opponent to small board (r, c)
  - If the target board is already won or full, the opponent may play anywhere
  - Winning three small boards in a row wins the game
"""
""""""

import pygame
import sys
from enum import IntEnum

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

WINDOW_W, WINDOW_H = 720, 780
BOARD_OFFSET_X, BOARD_OFFSET_Y = 60, 100
BOARD_PX = 600               # pixel size of the full board
MACRO_CELL = BOARD_PX // 3   # 200 px per small board
MINI_CELL = MACRO_CELL // 3  # ~66 px per cell inside a small board

LINE_W_THICK = 4
LINE_W_THIN = 2

# Colours
BG          = (30,  30,  40)
GRID_DARK   = (80,  80, 100)
GRID_LIGHT  = (140, 140, 160)
X_COL       = (220,  70,  70)
O_COL       = (70,  130, 220)
ACTIVE_HL   = (255, 255, 120, 80)   # active-board highlight (RGBA)
WON_X_COL   = (180,  50,  50, 160)
WON_O_COL   = (50,   80, 180, 160)
DRAW_COL    = (100, 100, 110, 160)
TEXT_COL    = (230, 230, 240)
SHADOW_COL  = (20,  20,  28)

PLAYER_NAMES = {1: "X", 2: "O"}
PLAYER_COLS  = {1: X_COL, 2: O_COL}


class Cell(IntEnum):
    EMPTY = 0
    X     = 1
    O     = 2
    DRAW  = 3   # used only in board_winner grid


# ---------------------------------------------------------------------------
# Game logic (pure, no pygame) — suitable for RL wrapping
# ---------------------------------------------------------------------------

WIN_LINES = [
    (0, 1, 2), (3, 4, 5), (6, 7, 8),   # rows
    (0, 3, 6), (1, 4, 7), (2, 5, 8),   # cols
    (0, 4, 8), (2, 4, 6),              # diagonals
]


def check_winner_flat(cells: list[int]) -> int:
    """Return 1 (X), 2 (O), 3 (draw), or 0 (ongoing) for a flat 9-cell list."""
    for a, b, c in WIN_LINES:
        if cells[a] == cells[b] == cells[c] != 0:
            return cells[a]
    if all(v != 0 for v in cells):
        return Cell.DRAW
    return 0


class UltimateTTT:
    """
    State representation
    --------------------
    cells[br][bc][r][c]  : int — Cell value (0/1/2) for the mini board at macro (br,bc)
    board_winner[br][bc] : int — 0 ongoing, 1 X won, 2 O won, 3 draw
    current_player       : 1 or 2
    active_board         : (br, bc) | None  — None means "any valid board"
    winner               : 0 / 1 / 2 / 3
    done                 : bool
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.cells: list[list[list[list[int]]]] = [
            [[[0] * 3 for _ in range(3)] for _ in range(3)]
            for _ in range(3)
        ]
        self.board_winner: list[list[int]] = [[0] * 3 for _ in range(3)]
        self.current_player: int = 1
        self.active_board: tuple[int, int] | None = None  # None = any
        self.winner: int = 0
        self.done: bool = False
        self.move_history: list[tuple] = []

    # ------------------------------------------------------------------
    # Query helpers
    # ------------------------------------------------------------------

    def is_board_active(self, br: int, bc: int) -> bool:
        if self.board_winner[br][bc] != 0:
            return False
        if self.active_board is None:
            return True
        return self.active_board == (br, bc)

    def valid_moves(self) -> list[tuple[int, int, int, int]]:
        """Return list of (br, bc, r, c) tuples that are legal right now."""
        moves = []
        for br in range(3):
            for bc in range(3):
                if not self.is_board_active(br, bc):
                    continue
                for r in range(3):
                    for c in range(3):
                        if self.cells[br][bc][r][c] == 0:
                            moves.append((br, bc, r, c))
        return moves

    def is_valid_move(self, br: int, bc: int, r: int, c: int) -> bool:
        if self.done:
            return False
        if not self.is_board_active(br, bc):
            return False
        if self.cells[br][bc][r][c] != 0:
            return False
        return True

    # ------------------------------------------------------------------
    # Move application
    # ------------------------------------------------------------------

    def apply_move(self, br: int, bc: int, r: int, c: int) -> bool:
        """Apply a move. Returns True on success, False if invalid."""
        if not self.is_valid_move(br, bc, r, c):
            return False

        self.cells[br][bc][r][c] = self.current_player
        self.move_history.append((br, bc, r, c, self.current_player))

        # Update mini-board winner
        flat = [self.cells[br][bc][i][j] for i in range(3) for j in range(3)]
        bw = check_winner_flat(flat)
        if bw:
            self.board_winner[br][bc] = bw

        # Check macro winner
        macro_flat = [self.board_winner[i][j] for i in range(3) for j in range(2 + 1)]
        # Only count 1/2 wins (not draws) for macro lines
        for a, b, cv in WIN_LINES:
            vals = [macro_flat[a], macro_flat[b], macro_flat[cv]]
            if vals[0] == vals[1] == vals[2] and vals[0] in (1, 2):
                self.winner = vals[0]
                self.done = True
                return True

        if all(self.board_winner[i][j] != 0 for i in range(3) for j in range(3)):
            # Count won macro cells
            x_cnt = sum(self.board_winner[i][j] == 1 for i in range(3) for j in range(3))
            o_cnt = sum(self.board_winner[i][j] == 2 for i in range(3) for j in range(3))
            self.winner = 1 if x_cnt > o_cnt else (2 if o_cnt > x_cnt else Cell.DRAW)
            self.done = True
            return True

        # Determine next active board
        next_br, next_bc = r, c
        if self.board_winner[next_br][next_bc] != 0:
            self.active_board = None   # free choice
        else:
            self.active_board = (next_br, next_bc)

        self.current_player = 2 if self.current_player == 1 else 1
        return True

    # ------------------------------------------------------------------
    # RL interface helpers
    # ------------------------------------------------------------------

    def get_state_dict(self) -> dict:
        """Return a JSON-serialisable snapshot of the full game state."""
        return {
            "cells": self.cells,
            "board_winner": self.board_winner,
            "current_player": self.current_player,
            "active_board": self.active_board,
            "winner": self.winner,
            "done": self.done,
            "valid_moves": self.valid_moves(),
        }


# ---------------------------------------------------------------------------
# Renderer
# ---------------------------------------------------------------------------

class Renderer:
    def __init__(self, surface: pygame.Surface):
        self.surf = surface
        self.font_big   = pygame.font.SysFont("segoeui", 36, bold=True)
        self.font_med   = pygame.font.SysFont("segoeui", 22)
        self.font_small = pygame.font.SysFont("segoeui", 16)

    # ------------------------------------------------------------------
    # Coordinate helpers
    # ------------------------------------------------------------------

    @staticmethod
    def board_rect(br: int, bc: int) -> pygame.Rect:
        x = BOARD_OFFSET_X + bc * MACRO_CELL
        y = BOARD_OFFSET_Y + br * MACRO_CELL
        return pygame.Rect(x, y, MACRO_CELL, MACRO_CELL)

    @staticmethod
    def cell_rect(br: int, bc: int, r: int, c: int) -> pygame.Rect:
        bx = BOARD_OFFSET_X + bc * MACRO_CELL
        by = BOARD_OFFSET_Y + br * MACRO_CELL
        return pygame.Rect(bx + c * MINI_CELL, by + r * MINI_CELL, MINI_CELL, MINI_CELL)

    @staticmethod
    def pixel_to_move(mx: int, my: int) -> tuple[int, int, int, int] | None:
        rx = mx - BOARD_OFFSET_X
        ry = my - BOARD_OFFSET_Y
        if not (0 <= rx < BOARD_PX and 0 <= ry < BOARD_PX):
            return None
        bc, br = rx // MACRO_CELL, ry // MACRO_CELL
        lx, ly = rx % MACRO_CELL, ry % MACRO_CELL
        c,  r  = lx // MINI_CELL,  ly // MINI_CELL
        return int(br), int(bc), int(r), int(c)

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------

    def draw(self, game: UltimateTTT, hover: tuple | None):
        self.surf.fill(BG)
        self._draw_header(game)
        self._draw_active_highlights(game)
        self._draw_grid()
        self._draw_cells(game, hover)
        self._draw_won_boards(game)
        self._draw_macro_grid()
        if game.done:
            self._draw_game_over(game)
        pygame.display.flip()

    def _draw_header(self, game: UltimateTTT):
        if game.done:
            return
        player = game.current_player
        name = PLAYER_NAMES[player]
        col  = PLAYER_COLS[player]
        label = self.font_med.render(f"Player {name}'s turn", True, col)
        self.surf.blit(label, (BOARD_OFFSET_X, 55))

        if game.active_board is not None:
            br, bc = game.active_board
            info = self.font_small.render(
                f"Must play in board ({br+1},{bc+1})", True, TEXT_COL)
        else:
            info = self.font_small.render("Free choice — play anywhere", True, TEXT_COL)
        self.surf.blit(info, (BOARD_OFFSET_X, 78))

        title = self.font_big.render("Ultimate Tic-Tac-Toe", True, TEXT_COL)
        self.surf.blit(title, (BOARD_OFFSET_X, 12))

    def _draw_active_highlights(self, game: UltimateTTT):
        hl = pygame.Surface((MACRO_CELL, MACRO_CELL), pygame.SRCALPHA)
        hl.fill((255, 255, 120, 50))
        for br in range(3):
            for bc in range(3):
                if game.is_board_active(br, bc):
                    self.surf.blit(hl, self.board_rect(br, bc).topleft)

    def _draw_grid(self):
        # Mini cell lines (thin) inside each macro cell
        for br in range(3):
            for bc in range(3):
                bx = BOARD_OFFSET_X + bc * MACRO_CELL
                by = BOARD_OFFSET_Y + br * MACRO_CELL
                for i in range(1, 3):
                    pygame.draw.line(self.surf, GRID_LIGHT,
                                     (bx + i * MINI_CELL, by + 2),
                                     (bx + i * MINI_CELL, by + MACRO_CELL - 2), LINE_W_THIN)
                    pygame.draw.line(self.surf, GRID_LIGHT,
                                     (bx + 2, by + i * MINI_CELL),
                                     (bx + MACRO_CELL - 2, by + i * MINI_CELL), LINE_W_THIN)

    def _draw_macro_grid(self):
        # Heavy lines separating the 3×3 macro cells
        for i in range(4):
            x = BOARD_OFFSET_X + i * MACRO_CELL
            y = BOARD_OFFSET_Y + i * MACRO_CELL
            pygame.draw.line(self.surf, GRID_DARK,
                             (x, BOARD_OFFSET_Y), (x, BOARD_OFFSET_Y + BOARD_PX), LINE_W_THICK)
            pygame.draw.line(self.surf, GRID_DARK,
                             (BOARD_OFFSET_X, y), (BOARD_OFFSET_X + BOARD_PX, y), LINE_W_THICK)

    def _draw_cells(self, game: UltimateTTT, hover: tuple | None):
        pad = 10
        for br in range(3):
            for bc in range(3):
                if game.board_winner[br][bc] != 0:
                    continue  # drawn as big symbol later
                for r in range(3):
                    for c in range(3):
                        rect = self.cell_rect(br, bc, r, c)
                        val  = game.cells[br][bc][r][c]

                        # hover highlight
                        if hover == (br, bc, r, c) and game.is_valid_move(br, bc, r, c):
                            pygame.draw.rect(self.surf, (60, 60, 80), rect)

                        if val == Cell.X:
                            self._draw_x(rect, X_COL, pad)
                        elif val == Cell.O:
                            self._draw_o(rect, O_COL, pad)

    def _draw_won_boards(self, game: UltimateTTT):
        for br in range(3):
            for bc in range(3):
                w = game.board_winner[br][bc]
                if w == 0:
                    continue
                rect = self.board_rect(br, bc)
                overlay = pygame.Surface((MACRO_CELL, MACRO_CELL), pygame.SRCALPHA)
                if w == Cell.X:
                    overlay.fill((180, 50, 50, 150))
                elif w == Cell.O:
                    overlay.fill((50, 80, 180, 150))
                else:
                    overlay.fill((80, 80, 90, 150))
                self.surf.blit(overlay, rect.topleft)

                if w == Cell.X:
                    self._draw_x(rect, (255, 200, 200), 18)
                elif w == Cell.O:
                    self._draw_o(rect, (180, 210, 255), 18)
                else:
                    lbl = self.font_med.render("Draw", True, (180, 180, 190))
                    self.surf.blit(lbl, lbl.get_rect(center=rect.center))

    def _draw_game_over(self, game: UltimateTTT):
        overlay = pygame.Surface((WINDOW_W, WINDOW_H), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 160))
        self.surf.blit(overlay, (0, 0))

        if game.winner in (1, 2):
            msg = f"Player {PLAYER_NAMES[game.winner]} wins!"
            col = PLAYER_COLS[game.winner]
        else:
            msg = "It's a draw!"
            col = TEXT_COL

        txt   = self.font_big.render(msg, True, col)
        again = self.font_med.render("Press R to play again  |  Q to quit", True, TEXT_COL)
        cx = WINDOW_W // 2
        cy = WINDOW_H // 2
        self.surf.blit(txt,   txt.get_rect(center=(cx, cy - 30)))
        self.surf.blit(again, again.get_rect(center=(cx, cy + 20)))

    # ------------------------------------------------------------------
    # Shape helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _draw_x(rect: pygame.Rect, col: tuple, pad: int):
        x1, y1 = rect.left + pad, rect.top + pad
        x2, y2 = rect.right - pad, rect.bottom - pad
        pygame.draw.line(pygame.display.get_surface(), col, (x1, y1), (x2, y2), 3)
        pygame.draw.line(pygame.display.get_surface(), col, (x2, y1), (x1, y2), 3)

    @staticmethod
    def _draw_o(rect: pygame.Rect, col: tuple, pad: int):
        cx, cy = rect.centerx, rect.centery
        radius = rect.width // 2 - pad
        pygame.draw.circle(pygame.display.get_surface(), col, (cx, cy), radius, 3)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main():
    pygame.init()
    screen  = pygame.display.set_mode((WINDOW_W, WINDOW_H))
    pygame.display.set_caption("Ultimate Tic-Tac-Toe")
    clock   = pygame.time.Clock()

    game     = UltimateTTT()
    renderer = Renderer(screen)
    hover: tuple | None = None

    while True:
        clock.tick(60)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_q, pygame.K_ESCAPE):
                    pygame.quit()
                    sys.exit()
                if event.key == pygame.K_r:
                    game.reset()

            if event.type == pygame.MOUSEMOTION:
                hover = Renderer.pixel_to_move(*event.pos)

            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                move = Renderer.pixel_to_move(*event.pos)
                if move:
                    game.apply_move(*move)

        renderer.draw(game, hover)


if __name__ == "__main__":
    main()
