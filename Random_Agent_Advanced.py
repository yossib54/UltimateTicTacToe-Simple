import random
import numpy as np
import matplotlib.pyplot as plt
import torch
from UltimateTicTacToe import UltimateTicTacToe
from State import State

class Random_Agent_Advanced:
    """
    An advanced heuristic/random agent for Ultimate Tic-Tac-Toe.
    
    In certain epochs (based on `random_step`), it will perform winning moves or block the
    opponent's winning/mini-board moves. Otherwise, it makes random moves.
    Also contains graphing utilities to plot moving average trends of training results.
    """
    def __init__(self, player, env: UltimateTicTacToe, graphics=None):
        self.env = env
        self.player = player
        self.graphics = graphics

    def get_action(self, events=None, state=None, epoch=100, train=False, random_step=5):
        """
        Selects an action based on heuristics or random choice.
        If `epoch` is divisible by `random_step`, the agent checks for:
          1. Immediate game-winning moves
          2. Immediate game-blocking moves (preventing opponent from winning the game)
          3. Immediate mini-board winning moves
          4. Immediate mini-board blocking moves (preventing opponent from winning a mini-board)
        Otherwise, it falls back to a purely random legal move.
        
        Args:
            state (State): Current state. Defaults to environment state if None.
            epoch (int): Current epoch number.
            train (bool): Unused.
            random_step (int): Frequency at which heuristic checks are performed.
        Returns:
            tuple: (br, bc, r, c) action selected.
        """
        if state is None:
            state = self.env.state
            
        actions = self.env.legal_actions(state)
        if len(actions) == 0:
            return None
            
        # Apply heuristics conditionally based on the epoch number
        if epoch % random_step == 0:
            # 1. Look for immediate game-winning move
            for act in actions:
                next_st, _ = self.env.next_state(state, act)
                if next_st.end_of_game == self.player:
                    return act
                    
            # 2. Look for immediate game-blocking move
            temp_state = state.copy()
            temp_state.player = -self.player
            opponent_actions = self.env.legal_actions(temp_state)
            for opp_act in opponent_actions:
                next_st, _ = self.env.next_state(temp_state, opp_act)
                if next_st.end_of_game == -self.player:
                    if self.env.legal(state, opp_act):
                        return opp_act
                        
            # 3. Look for immediate mini-board winning move
            for act in actions:
                br, bc, r, c = act
                next_st, _ = self.env.next_state(state, act)
                if next_st.board_winner[br, bc] == self.player:
                    return act
                    
            # 4. Look for immediate mini-board blocking move
            for opp_act in opponent_actions:
                br, bc, r, c = opp_act
                next_st, _ = self.env.next_state(temp_state, opp_act)
                if next_st.board_winner[br, bc] == -self.player:
                    if self.env.legal(state, opp_act):
                        return opp_act
                        
        # Fall back to random action
        return random.choice(actions)

    def get_state_action(self, state, epoch=None):
        """Gets action and computes next state and reward."""
        action = self.get_action(state=state)
        next_state, reward = self.env.next_state(state, action)
        return action, reward, next_state

    def plot_normalized_results(self, results, figure=1, alpha=0.3):
        """
        Smooths and plots training statistics (wins, losses, ties).
        
        Args:
            results (list): List of [wins, losses, ties] sublists.
            figure (int): Matplotlib figure identifier.
            alpha (float): Smoothing factor for exponential moving average.
        """
        if not results:
            return
            
        results_copy = list(results)
        if results_copy[0] == [0, 0, 0]:
            results_copy.pop(0)

        # Transpose the data to get columns as separate lists: wins, losses, ties
        columns = list(zip(*results_copy))

        # Apply exponential moving average to smooth the curves
        columns[0] = self.exponential_moving_average(columns[0], alpha)
        columns[1] = self.exponential_moving_average(columns[1], alpha)
        columns[2] = self.exponential_moving_average(columns[2], alpha)

        # Plot each category
        x = range(len(results_copy))  # X-axis values (row indices representing blocks of games)
        
        plt.figure(figure)
        plt.plot(x, columns[0], label="wins")
        plt.plot(x, columns[1], label="losses")
        plt.plot(x, columns[2], label="ties")

        plt.legend()
        plt.xlabel("Games (100)")
        plt.ylabel("Results")
        plt.title("Results for every 100 Games")
    
    def exponential_moving_average(self, data, alpha=0.3):
        """Computes exponential moving average (EMA) to smooth noisy plotting data."""
        ema = [data[0]]  # Start with the first value
        for value in data[1:]:
            ema.append(alpha * value + (1 - alpha) * ema[-1])
        return ema

    def __call__(self, events=None, state=None):
        return self.get_action(events=events, state=state)

if __name__ == '__main__':
    # Script entry point to plot results files directly
    player = Random_Agent_Advanced(player=-1, env=None)
    results = torch.load("Data/results_2.pth")
    player.plot_normalized_results(results, alpha=0.1)
    plt.show()
