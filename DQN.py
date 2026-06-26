import math
import random
from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F

# Parameters
input_size = 103  # 99 state elements + 4 action elements (br, bc, r, c)
layer1 = 256
layer2 = 128
output_size = 1
gamma = 0.99
MSELoss = nn.MSELoss()

class DQN(nn.Module):
    """
    Deep Q-Network (DQN) model for Ultimate Tic-Tac-Toe.
    Approximates the action-value function Q(s, a).
    """
    def __init__(self) -> None:
        super().__init__()
        # Use GPU if available, else default to CPU
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.linear1 = nn.Linear(input_size, layer1)
        self.linear2 = nn.Linear(layer1, layer2)
        self.output = nn.Linear(layer2, output_size)
        self.to(self.device)
        
    def forward(self, x):
        """
        Defines the forward pass of the network.
        
        Args:
            x (torch.Tensor): Tensor of shape (batch_size, 103) containing [state, action].
        Returns:
            torch.Tensor: Q-value of shape (batch_size, 1) for each input transition.
        """
        x = self.linear1(x)
        x = F.relu(x)
        x = self.linear2(x)
        x = F.relu(x)
        x = self.output(x)
        return x
    
    def load_params(self, path):
        """Loads saved weights into the model."""
        self.load_state_dict(torch.load(path, map_location=self.device))

    def save_params(self, path):
        """Saves current model weights to a file."""
        torch.save(self.state_dict(), path)

    def copy(self):
        """Creates a copy of the DQN network with identical weights (used for target network)."""
        new_DQN = DQN()
        new_DQN.load_state_dict(self.state_dict())
        return new_DQN
    
    def loss(self, Q_value, rewards, Q_next_Values, Dones):
        """
        Calculates the Mean Squared Error (MSE) Q-learning/SARSA loss.
        Target Q-value is computed as: Q_new = reward + gamma * Q_next_value * (1 - done)
        
        Args:
            Q_value (torch.Tensor): Current estimated Q-values Q(s, a).
            rewards (torch.Tensor): Batch of rewards.
            Q_next_Values (torch.Tensor): Estimated Q-values for the next state-action pairs.
            Dones (torch.Tensor): Batch of boolean flags (1 for terminal state, 0 otherwise).
        Returns:
            torch.Tensor: MSE Loss.
        """
        Q_new = rewards + gamma * Q_next_Values * (1 - Dones)
        return MSELoss(Q_value, Q_new)

    def __call__(self, states, actions):
        """
        Convenience method to query the model for given states and actions.
        Concatenates state and action tensors along the feature dimension.
        
        Args:
            states (torch.Tensor): States tensor of shape (batch_size, 99).
            actions (torch.Tensor): Actions tensor of shape (batch_size, 4).
        Returns:
            torch.Tensor: Forward pass outputs.
        """
        # Ensure input tensors are on the same device as the network
        states = states.to(self.device)
        actions = actions.to(self.device)
        state_action = torch.cat((states, actions), dim=1)
        return self.forward(state_action)
