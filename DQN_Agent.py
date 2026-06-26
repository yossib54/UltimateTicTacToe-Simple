import math
import random
import torch
import torch.nn as nn
import numpy as np
from DQN import DQN
from State import State

# Epsilon-greedy exploration parameters
epsilon_start = 1.0
epsilon_final = 0.01
epsilon_decay = 50000  # Ultimate TTT has larger state space, decay slower

class DQN_Agent:
    """
    DQN Agent that plays Ultimate Tic-Tac-Toe.
    Uses epsilon-greedy exploration and selects moves based on Q-values predicted by its DQN.
    """
    def __init__(self, player=1, parametes_path=None, train=True, env=None) -> None:
        self.DQN = DQN()
        if parametes_path:
            self.DQN.load_params(parametes_path)
        
        self.is_training = train
        self.train(train)
        self.player = player
        self.env = env

    def train(self, mode: bool):
        """
        Sets the training mode of the agent and the underlying DQN model.
        
        Args:
            mode (bool): True for training mode, False for evaluation mode.
        """
        self.is_training = mode
        if mode:
            self.DQN.train()
        else:
            self.DQN.eval()

    def get_action(self, state: State, epoch=0, events=None, train=True):
        """
        Selects an action using an epsilon-greedy strategy.
        If greedy, evaluates all legal moves and chooses the one with the highest estimated Q-value.
        
        Args:
            state (State): Current game state.
            epoch (int): The current training epoch (used for decaying epsilon).
            events: Pygame events (unused here, but included for interface compatibility).
            train (bool): If True, allows random exploration.
        Returns:
            tuple: (br, bc, r, c) action selected.
        """
        epsilon = self.epsilon_greedy(epoch)
        rnd = random.random()
        actions = self.env.legal_actions(state)
        
        if len(actions) == 0:
            return None
            
        # Epsilon-greedy exploration step
        if train and self.is_training and rnd < epsilon:
            return random.choice(actions)
        
        # Greedy step: Query DQN for all legal actions
        state_tensor = state.toTensor(device=self.DQN.device)
        action_np = np.array(actions, dtype=np.float32)
        action_tensor = torch.from_numpy(action_np).to(self.DQN.device)
        
        # Replicate the state tensor to match the number of legal actions
        expand_state_tensor = state_tensor.unsqueeze(0).repeat((len(action_tensor), 1))
        
        with torch.no_grad():
            # Get Q(s, a) for all legal actions in the current state
            Q_values = self.DQN(expand_state_tensor, action_tensor)
            
        max_index = torch.argmax(Q_values).item()
        return actions[max_index]

    def get_actions(self, states, dones):
        """
        Given a batch of states, returns the action chosen by the policy for each state.
        If a state is terminal (done), returns a dummy action (0,0,0,0).
        Used for SARSA target calculation during training.
        
        Args:
            states (torch.Tensor): Tensor of shape (batch_size, 99) representing board states.
            dones (torch.Tensor): Tensor of shape (batch_size, 1) indicating if game ended.
        Returns:
            torch.Tensor: Tensor of shape (batch_size, 4) containing selected actions.
        """
        actions = []
        for i, state in enumerate(states):
            if dones[i].item():
                actions.append((0, 0, 0, 0))
            else:
                actions.append(self.get_action(State.tensorToState(state), train=True))
        return torch.tensor(actions, dtype=torch.float32)

    def epsilon_greedy(self, epoch, start=epsilon_start, final=epsilon_final, decay=epsilon_decay):
        """Calculates decayed epsilon value based on current epoch using exponential decay."""
        return final + (start - final) * math.exp(-1.0 * epoch / decay)
    
    def save_param(self, path):
        """Saves weights of the underlying DQN."""
        self.DQN.save_params(path)

    def load_params(self, path):
        """Loads weights of the underlying DQN."""
        self.DQN.load_params(path)

    def __call__(self, events=None, state=None, train=True, env=None):
        return self.get_action(state=state, train=train)
