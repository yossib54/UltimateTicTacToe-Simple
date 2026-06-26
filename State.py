import numpy as np
import torch

class State:
    """
    Represents the state of an Ultimate Tic-Tac-Toe game.
    
    Attributes:
        board (np.ndarray): A 3x3x3x3 numpy array representing the board.
                            board[br, bc, r, c] represents the cell (r, c) within the small board at macro (br, bc).
                            0 for empty, 1 for Player X, -1 for Player O.
        board_winner (np.ndarray): A 3x3 numpy array representing the winner of each small board.
                                   0 for ongoing, 1 for X won, -1 for O won, 2 for draw.
        active_board (tuple or None): (br, bc) representing the active small board where the next move must be made.
                                      None means "any active/non-won small board".
        player (int): The current player's turn (1 for X, -1 for O).
        end_of_game (int): Status of the game:
                           0 = ongoing, 1 = Player X wins, -1 = Player O wins, 2 = Draw.
    """
    def __init__(self, board=None, board_winner=None, active_board=None, player=1):
        if board is not None:
            self.board = board
        else:
            self.board = self.init_board()

        if board_winner is not None:
            self.board_winner = board_winner
        else:
            self.board_winner = np.zeros((3, 3), dtype=np.int32)

        self.active_board = active_board
        self.player = player
        self.end_of_game = 0

    def init_board(self):
        """Initializes an empty 3x3x3x3 board representation with zeros."""
        return np.zeros((3, 3, 3, 3), dtype=np.int32)
    
    def reset(self):
        """Resets the state to an empty board, starting with Player 1 (X)."""
        self.board = self.init_board()
        self.board_winner = np.zeros((3, 3), dtype=np.int32)
        self.active_board = None
        self.player = 1
        self.end_of_game = 0

    def switch_players(self):
        """Switches the current player turn from 1 to -1 or vice versa."""
        if self.player == 1:
            self.player = -1
        else:
            self.player = 1

    def toTensor(self, device=torch.device('cpu')):
        """
        Converts the state representation into a flat 1D PyTorch tensor.
        Size: 99 (81 cell values + 9 active board mask + 9 board winner values)
        
        Args:
            device (torch.device): Device to place the tensor on.
        Returns:
            torch.Tensor: A 1D tensor of size 99.
        """
        board_flat = self.board.reshape(-1).astype(np.float32)
        
        # Construct active board mask
        active_mask = np.zeros(9, dtype=np.float32)
        if self.active_board is None:
            for br in range(3):
                for bc in range(3):
                    if self.board_winner[br, bc] == 0:
                        active_mask[br * 3 + bc] = 1.0
        else:
            br, bc = self.active_board
            active_mask[br * 3 + bc] = 1.0

        winner_flat = self.board_winner.reshape(-1).astype(np.float32)
        
        state_array = np.concatenate([board_flat, active_mask, winner_flat])
        return torch.tensor(state_array, dtype=torch.float32, device=device)
    
    @staticmethod
    def tensorToState(state_tensor, player=1):
        """
        Reconstructs a State object from a flat 99-element state tensor.
        
        Args:
            state_tensor (torch.Tensor): A flat tensor representing the state.
            player (int): Player whose turn it is.
        Returns:
            State: A new State instance.
        """
        arr = state_tensor.cpu().numpy()
        board = arr[:81].reshape((3, 3, 3, 3)).astype(np.int32)
        active_mask = arr[81:90]
        board_winner = arr[90:].reshape((3, 3)).astype(np.int32)
        
        # Reconstruct active board from mask
        active_indices = np.where(active_mask == 1.0)[0]
        if len(active_indices) == 1:
            idx = active_indices[0]
            active_board = (int(idx // 3), int(idx % 3))
        else:
            active_board = None
            
        return State(board=board, board_winner=board_winner, active_board=active_board, player=player)

    def __eq__(self, other) -> bool:
        """Compares two State objects based on board, board_winner, active_board, and player."""
        if not isinstance(other, State):
            return False
        return (np.equal(self.board, other.board).all() and 
                np.equal(self.board_winner, other.board_winner).all() and 
                self.active_board == other.active_board and 
                self.player == other.player)

    def __hash__(self) -> int:
        """Generates a hash for the State object."""
        return hash((repr(self.board), repr(self.board_winner), self.active_board, self.player))
    
    def copy(self):
        """Creates a deep copy of the State object."""
        new_board = np.copy(self.board)
        new_winner = np.copy(self.board_winner)
        return State(board=new_board, board_winner=new_winner, 
                     active_board=self.active_board, player=self.player)
    
    def __str__(self) -> str:
        res = []
        for br in range(3):
            row_str_list = []
            for r in range(3):
                line = []
                for bc in range(3):
                    sub_line = []
                    for c in range(3):
                        val = self.board[br, bc, r, c]
                        sub_line.append("X" if val == 1 else ("O" if val == -1 else "."))
                    line.append(" ".join(sub_line))
                row_str_list.append(" | ".join(line))
            res.append("\n".join(row_str_list))
        separator = "\n" + "-" * 29 + "\n"
        return separator.join(res)
