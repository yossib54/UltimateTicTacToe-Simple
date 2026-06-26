# Deep Q-Network (DQN) for Ultimate Tic-Tac-Toe

Build a complete DQN project to train a PyTorch-based RL agent to play Ultimate Tic-Tac-Toe. The implementation is based on the architecture of the `Tic_Tac_Toe_DQN` project, adapted for the larger state-space and complex rules of Ultimate Tic-Tac-Toe.



> [!IMPORTANT]
> **State Representation & Action Space**
> - The board state size increases from 9 (3x3) to 81 (9x9).
> - Since Ultimate Tic-Tac-Toe has an active board constraint, we include a 9-element **active board mask** and a 9-element **macro board winner status** in the input tensor.
> - The total state tensor size is **99 elements**.
> - The action is represented as a 4-tuple `(br, bc, r, c)` (board row, board col, mini-board cell row, cell col) to map to PyGame's coordinates and rule constraints.
> - The network input size is **103 elements** (99 state + 4 action).

> [!NOTE]
> **Training Target & Reward Structure**
> - The reward matches `Tic_Tac_Toe_DQN`: `1` for a win, `-1` for a loss, and `0` for draws and intermediate steps.
> - The training loop uses **SARSA-style target updates** matching the original `Tic_Tac_Toe_DQN` training loop structure.

## Proposed Changes

We will create a set of files in [UltimateTicTacToe_DQN]mirror-matching the structure of `Tic_Tac_Toe_DQN`.

---

### Core Logic & Environment

#### [NEW] [State.py]
Represents the state of the Ultimate Tic-Tac-Toe game.
- `board`: NumPy array of shape `(3, 3, 3, 3)` containing `1` (X), `-1` (O), or `0` (empty).
- `board_winner`: NumPy array of shape `(3, 3)` containing `1` (X won), `-1` (O won), `2` (draw), or `0` (ongoing).
- `active_board`: `(br, bc)` tuple or `None` (if player has free choice).
- `player`: `1` (X) or `-1` (O).
- `end_of_game`: `0` (ongoing), `1` (X wins), `-1` (O wins), `2` (draw).
- `toTensor()`: Flattens and concatenates the board (81), active board mask (9), and board winners (9) into a 99-element PyTorch tensor.
- `tensorToState()`: Reconstructs a `State` object from the 99-element tensor.

#### [NEW] [UltimateTicTacToe.py]
Implements the rules of Ultimate Tic-Tac-Toe, translating `ultimate_ttt.py` logic into the standard API:
- `move(action)`: Applies action `(br, bc, r, c)` in-place.
- `legal(state, action)`: Checks if a specific action is legal in the current state.
- `legal_actions(state)`: Returns a list of all legal actions `(br, bc, r, c)`.
- `next_state(state, action)`: Computes the next state and corresponding reward without altering the current state.
- `end_of_game(state)`: Checks if the game has ended, updating `state.end_of_game` and returning the status.
- `switch_players(state)`: Toggles player turn.

---

### Reinforcement Learning Components

#### [NEW] [DQN.py]
- PyTorch model estimating $Q(s, a)$.
- Input size: 103 (99 for state tensor, 4 for action coordinates).
- Hidden layers: Linear layers (e.g. 256 -> 128) with ReLU activation.
- Output: Single scalar Q-value.

#### [NEW] [ReplayBuffer.py]
- Experience replay buffer storing transitions `(s, a, r, s', done)`.
- Reuses the deque structure of the original `ReplayBuffer.py`.

#### [NEW] [DQN_Agent.py]
- Epsilon-greedy action selection using the Q-network.
- Selects the legal move with the highest predicted Q-value.

#### [NEW] [DQN_Trainer.py]
- Training loop running for multiple epochs (e.g., 100,000 to 500,000).
- Trains the agent playing as Player X (1) against a heuristic opponent playing as Player O (-1).
- Regularly updates the target network and saves weights to `Data/DQN_PARAM.pth`.

---

### Opponents & Humans

#### [NEW] [Random_Agent.py]
- Plays completely random legal moves.

#### [NEW] [Random_Agent_Advanced.py]
- An advanced opponent implementing heuristic checks:
  1. Immediately wins the game (macro-board win) if possible.
  2. Blocks opponent's immediate game-winning move if possible.
  3. Wins the active mini-board if possible.
  4. Blocks opponent's win in the active mini-board if possible.
  5. Falls back to random moves.

#### [NEW] [Human_Agent.py]
- Translates click coordinates on the Pygame interface to valid board moves.

---

### Interface & Interactive Play

#### [NEW] [Graphics.py]
- Pygame rendering class using coordinates and rendering logic from `ultimate_ttt.py`.
- Fits the `Graphics` class interface from `Tic_Tac_Toe_DQN` (taking a `State` object to draw).

#### [NEW] [Game.py]
- Main loop to play interactively against the trained DQN agent.

---

## Verification Plan

### Automated Tests
- Write a quick validation script to ensure `State` conversions (`toTensor` -> `tensorToState`) are perfectly loss-less.
- Validate that the environment transitions are correct and detect game over conditions (wins, draws).
- Train the agent for 1000 epochs to verify training loop runs without exceptions.

### Manual Verification
- Launch `Game.py` to play against the trained agent and verify PyGame UI and click registration work perfectly.
