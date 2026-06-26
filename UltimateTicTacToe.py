import numpy as np
from State import State

class UltimateTicTacToe:
    """
    Implements the rules and state transitions of the Ultimate Tic-Tac-Toe game.
    Uses X = 1, O = -1, Draw = 2, Ongoing = 0.
    """
    WIN_LINES = [
        (0, 1, 2), (3, 4, 5), (6, 7, 8),   # rows
        (0, 3, 6), (1, 4, 7), (2, 5, 8),   # cols
        (0, 4, 8), (2, 4, 6),              # diagonals
    ]

    def __init__(self, state: State = None):
        if state:
            self.state = state
        else:
            self.state = State()

    def move(self, action):
        """
        Executes a move on the game board in-place.
        
        Args:
            action (tuple): (br, bc, r, c) coordinates of the cell to move to.
        """
        br, bc, r, c = action
        self.state.board[br, bc, r, c] = self.state.player
        
        # Check and update the winner of this mini-board
        self.check_mini_board_winner(self.state, br, bc)
        
        # Determine the next active board
        next_br, next_bc = r, c
        if self.state.board_winner[next_br, next_bc] != 0:
            self.state.active_board = None  # Free choice
        else:
            self.state.active_board = (next_br, next_bc)
            
        # Switch player turn and check if game ended
        self.switch_players(self.state)
        self.end_of_game(self.state)

    def check_mini_board_winner(self, state: State, br: int, bc: int):
        """Checks if a mini-board has been won or drawn, and updates state.board_winner."""
        sub_board = state.board[br, bc]
        row_sums = np.sum(sub_board, axis=1)
        col_sums = np.sum(sub_board, axis=0)
        diags = [np.trace(sub_board), np.trace(np.fliplr(sub_board))]
        
        if 3 in row_sums or 3 in col_sums or 3 in diags:
            state.board_winner[br, bc] = 1
            return
        if -3 in row_sums or -3 in col_sums or -3 in diags:
            state.board_winner[br, bc] = -1
            return
            
        # Check for draw in this mini-board (all 9 cells filled)
        if np.count_nonzero(sub_board) == 9:
            state.board_winner[br, bc] = 2

    def legal(self, state: State, action):
        """
        Checks if a specific action is legal in the given state.
        
        Args:
            state (State): Current game state.
            action (tuple): (br, bc, r, c) coordinates.
        Returns:
            bool: True if the action is legal, False otherwise.
        """
        if state.end_of_game != 0:
            return False
            
        br, bc, r, c = action
        
        # Check active board constraint
        if state.active_board is not None:
            if (br, bc) != state.active_board:
                return False
        else:
            # Must play in an ongoing mini-board
            if state.board_winner[br, bc] != 0:
                return False
                
        # Cell must be empty
        if state.board[br, bc, r, c] != 0:
            return False
            
        return True

    def legal_actions(self, state: State):
        """
        Returns a list of all legal actions (br, bc, r, c) in the current state.
        
        Args:
            state (State): Current game state.
        Returns:
            list: List of (br, bc, r, c) tuples.
        """
        actions = []
        if state.end_of_game != 0:
            return actions
            
        if state.active_board is not None:
            br, bc = state.active_board
            # Check if this board is somehow already won (shouldn't happen under standard rules, but safe check)
            if state.board_winner[br, bc] == 0:
                sub = state.board[br, bc]
                empty_indices = np.where(sub == 0)
                for r, c in zip(empty_indices[0], empty_indices[1]):
                    actions.append((br, bc, int(r), int(c)))
        else:
            # Free choice
            for br in range(3):
                for bc in range(3):
                    if state.board_winner[br, bc] == 0:
                        sub = state.board[br, bc]
                        empty_indices = np.where(sub == 0)
                        for r, c in zip(empty_indices[0], empty_indices[1]):
                            actions.append((br, bc, int(r), int(c)))
        return actions

    def next_state(self, state: State, action):
        """
        Computes the next state and corresponding reward without altering the current state.
        
        Args:
            state (State): Current game state.
            action (tuple): (br, bc, r, c) coordinates of the move.
        Returns:
            tuple: (State, int) representing the next State and the immediate reward.
        """
        next_state = state.copy()
        br, bc, r, c = action
        next_state.board[br, bc, r, c] = state.player
        
        self.check_mini_board_winner(next_state, br, bc)
        
        # Determine next active board
        next_br, next_bc = r, c
        if next_state.board_winner[next_br, next_bc] != 0:
            next_state.active_board = None
        else:
            next_state.active_board = (next_br, next_bc)
            
        next_state.switch_players()
        self.end_of_game(next_state)
        
        if next_state.end_of_game == 2:
            reward = 0
        else:
            reward = next_state.end_of_game
            
        return next_state, reward

    def end_of_game(self, state: State):
        """
        Checks if the game has ended by checking rows, columns, and diagonals of board_winner.
        Also handles the case where all 9 boards are won or drawn.
        Updates the `state.end_of_game` property with the result.
        
        Args:
            state (State): Game state to check.
        Returns:
            bool: True if the game is over, False otherwise.
        """
        bw = state.board_winner
        # Check rows, columns, diagonals of the macro-board
        row_sum = np.sum(bw == 1, axis=1) - np.sum(bw == -1, axis=1)
        col_sum = np.sum(bw == 1, axis=0) - np.sum(bw == -1, axis=0)
        
        # We need to check if 3 in a row/col/diagonal is won by same player (excluding draws/ongoing)
        # Standard check:
        flat_bw = bw.flatten()
        for a, b, c in self.WIN_LINES:
            if flat_bw[a] == flat_bw[b] == flat_bw[c] and flat_bw[a] in (1, -1):
                state.end_of_game = int(flat_bw[a])
                return True
                
        # If all 9 boards are won or drawn
        if np.all(bw != 0):
            x_cnt = np.sum(bw == 1)
            o_cnt = np.sum(bw == -1)
            if x_cnt > o_cnt:
                state.end_of_game = 1
            elif o_cnt > x_cnt:
                state.end_of_game = -1
            else:
                state.end_of_game = 2  # Tie
            return True
            
        return False

    def switch_players(self, state: State):
        """Switches player turn on a specific State instance."""
        state.switch_players()
