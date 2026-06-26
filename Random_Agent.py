import random
from UltimateTicTacToe import UltimateTicTacToe
from State import State

class Random_Agent:
    """
    An agent that plays Ultimate Tic-Tac-Toe by making completely random legal moves.
    """
    def __init__(self, player, env: UltimateTicTacToe, graphics=None):
        self.env = env
        self.player = player
        self.graphics = graphics

    def get_action(self, events=None, state=None, epoch=None, train=None):
        """
        Randomly chooses a legal action coordinates (br, bc, r, c) from the board.
        
        Args:
            state (State): Current board state. Defaults to environment state if None.
        Returns:
            tuple: (br, bc, r, c) coordinates of the chosen move.
        """
        if state is None:
            state = self.env.state
            
        actions = self.env.legal_actions(state)
        if len(actions) == 0:
            return None
        return random.choice(actions)

    def get_state_action(self, state, epoch=None):
        """Gets the action and performs a simulated step to get the next state and reward."""
        action = self.get_action(state=state)
        next_state, reward = self.env.next_state(state, action)
        return action, reward, next_state

    def __call__(self, events=None, state=None):
        """Allows calling the agent object as a function (interface compatibility)."""
        return self.get_action(events=events, state=state)
