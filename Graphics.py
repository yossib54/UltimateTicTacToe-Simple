import pygame
from State import State

# FPS limit
FPS = 60

# Window dimensions
WINDOW_W, WINDOW_H = 720, 780
BOARD_OFFSET_X, BOARD_OFFSET_Y = 60, 100
BOARD_PX = 600               # pixel size of the full board
MACRO_CELL = BOARD_PX // 3   # 200 px per small board
MINI_CELL = MACRO_CELL // 3  # ~66 px per cell inside a small board

LINE_W_THICK = 4
LINE_W_THIN = 2

# Colors
BG          = (30,  30,  40)
GRID_DARK   = (80,  80, 100)
GRID_LIGHT  = (140, 140, 160)
X_COL       = (220,  70,  70)
O_COL       = (70,  130, 220)
TEXT_COL    = (230, 230, 240)

PLAYER_NAMES = {1: "X", -1: "O"}
PLAYER_COLS  = {1: X_COL, -1: O_COL}

class Graphics:
    """
    Handles all visual rendering using Pygame for Ultimate Tic-Tac-Toe.
    """
    def __init__(self):
        self.screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
        pygame.display.set_caption("Ultimate Tic-Tac-Toe")
        
        # Initialize fonts
        pygame.font.init()
        self.font_big   = pygame.font.SysFont("segoeui", 36, bold=True)
        self.font_med   = pygame.font.SysFont("segoeui", 22)
        self.font_small = pygame.font.SysFont("segoeui", 16)

    def draw(self, state: State, hover: tuple = None):
        """
        Clears the surface, draws the header, grids, pieces, won boards,
        and handles game-over screen overlay.
        
        Args:
            state (State): Game state to draw.
            hover (tuple): Currently hovered cell (br, bc, r, c) or None.
        """
        self.screen.fill(BG)
        self._draw_header(state)
        self._draw_active_highlights(state)
        self._draw_grid()
        self._draw_cells(state, hover)
        self._draw_won_boards(state)
        self._draw_macro_grid()
        
        if state.end_of_game != 0:
            self._draw_game_over(state)
            
        pygame.display.flip()

    def _draw_header(self, state: State):
        if state.end_of_game != 0:
            return
            
        player = state.player
        name = PLAYER_NAMES[player]
        col  = PLAYER_COLS[player]
        label = self.font_med.render(f"Player {name}'s turn", True, col)
        self.screen.blit(label, (BOARD_OFFSET_X, 55))

        if state.active_board is not None:
            br, bc = state.active_board
            info = self.font_small.render(
                f"Must play in board ({br+1},{bc+1})", True, TEXT_COL)
        else:
            info = self.font_small.render("Free choice — play anywhere", True, TEXT_COL)
        self.screen.blit(info, (BOARD_OFFSET_X, 78))

        title = self.font_big.render("Ultimate Tic-Tac-Toe", True, TEXT_COL)
        self.screen.blit(title, (BOARD_OFFSET_X, 12))

    def _draw_active_highlights(self, state: State):
        hl = pygame.Surface((MACRO_CELL, MACRO_CELL), pygame.SRCALPHA)
        hl.fill((255, 255, 120, 50))
        for br in range(3):
            for bc in range(3):
                # Highlight if active
                if state.end_of_game == 0:
                    if state.active_board is None:
                        if state.board_winner[br, bc] == 0:
                            self.screen.blit(hl, self.board_rect(br, bc).topleft)
                    elif state.active_board == (br, bc):
                        self.screen.blit(hl, self.board_rect(br, bc).topleft)

    def _draw_grid(self):
        # Mini cell lines (thin) inside each macro cell
        for br in range(3):
            for bc in range(3):
                bx = BOARD_OFFSET_X + bc * MACRO_CELL
                by = BOARD_OFFSET_Y + br * MACRO_CELL
                for i in range(1, 3):
                    pygame.draw.line(self.screen, GRID_LIGHT,
                                     (bx + i * MINI_CELL, by + 2),
                                     (bx + i * MINI_CELL, by + MACRO_CELL - 2), LINE_W_THIN)
                    pygame.draw.line(self.screen, GRID_LIGHT,
                                     (bx + 2, by + i * MINI_CELL),
                                     (bx + MACRO_CELL - 2, by + i * MINI_CELL), LINE_W_THIN)

    def _draw_macro_grid(self):
        # Heavy lines separating the 3×3 macro cells
        for i in range(4):
            x = BOARD_OFFSET_X + i * MACRO_CELL
            y = BOARD_OFFSET_Y + i * MACRO_CELL
            pygame.draw.line(self.screen, GRID_DARK,
                             (x, BOARD_OFFSET_Y), (x, BOARD_OFFSET_Y + BOARD_PX), LINE_W_THICK)
            pygame.draw.line(self.screen, GRID_DARK,
                             (BOARD_OFFSET_X, y), (BOARD_OFFSET_X + BOARD_PX, y), LINE_W_THICK)

    def _draw_cells(self, state: State, hover: tuple | None):
        pad = 10
        for br in range(3):
            for bc in range(3):
                if state.board_winner[br, bc] != 0:
                    continue  # drawn as big symbol later
                for r in range(3):
                    for c in range(3):
                        rect = self.cell_rect(br, bc, r, c)
                        val  = state.board[br, bc, r, c]

                        # hover highlight
                        if hover == (br, bc, r, c) and state.board[br, bc, r, c] == 0:
                            # Verify if it is active board
                            is_active = False
                            if state.active_board is None:
                                is_active = (state.board_winner[br, bc] == 0)
                            else:
                                is_active = (state.active_board == (br, bc))
                            
                            if is_active and state.end_of_game == 0:
                                pygame.draw.rect(self.screen, (60, 60, 80), rect)

                        if val == 1:
                            self._draw_x(rect, X_COL, pad)
                        elif val == -1:
                            self._draw_o(rect, O_COL, pad)

    def _draw_won_boards(self, state: State):
        for br in range(3):
            for bc in range(3):
                w = state.board_winner[br, bc]
                if w == 0:
                    continue
                rect = self.board_rect(br, bc)
                overlay = pygame.Surface((MACRO_CELL, MACRO_CELL), pygame.SRCALPHA)
                if w == 1:
                    overlay.fill((180, 50, 50, 150))
                elif w == -1:
                    overlay.fill((50, 80, 180, 150))
                else:
                    overlay.fill((80, 80, 90, 150))
                self.screen.blit(overlay, rect.topleft)

                if w == 1:
                    self._draw_x(rect, (255, 200, 200), 18)
                elif w == -1:
                    self._draw_o(rect, (180, 210, 255), 18)
                else:
                    lbl = self.font_med.render("Draw", True, (180, 180, 190))
                    self.screen.blit(lbl, lbl.get_rect(center=rect.center))

    def _draw_game_over(self, state: State):
        overlay = pygame.Surface((WINDOW_W, WINDOW_H), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 160))
        self.screen.blit(overlay, (0, 0))

        if state.end_of_game in (1, -1):
            msg = f"Player {PLAYER_NAMES[state.end_of_game]} wins!"
            col = PLAYER_COLS[state.end_of_game]
        else:
            msg = "It's a draw!"
            col = TEXT_COL

        txt   = self.font_big.render(msg, True, col)
        again = self.font_med.render("Press R to play again  |  Q to quit", True, TEXT_COL)
        cx = WINDOW_W // 2
        cy = WINDOW_H // 2
        self.screen.blit(txt,   txt.get_rect(center=(cx, cy - 30)))
        self.screen.blit(again, again.get_rect(center=(cx, cy + 20)))

    # ------------------------------------------------------------------
    # Shape & Coordinate helpers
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

    def calc_row_col(self, pos):
        """Translates a mouse click coordinate (x, y) into board (br, bc, r, c) indices."""
        x, y = pos
        rx = x - BOARD_OFFSET_X
        ry = y - BOARD_OFFSET_Y
        if not (0 <= rx < BOARD_PX and 0 <= ry < BOARD_PX):
            return None
        bc, br = rx // MACRO_CELL, ry // MACRO_CELL
        lx, ly = rx % MACRO_CELL, ry % MACRO_CELL
        c,  r  = lx // MINI_CELL,  ly // MINI_CELL
        return int(br), int(bc), int(r), int(c)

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

    def __call__(self, state, hover=None):
        self.draw(state, hover)
