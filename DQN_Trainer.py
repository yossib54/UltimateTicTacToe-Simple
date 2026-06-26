import os
import time
import torch
from DQN import DQN
from DQN_Agent import DQN_Agent
from Random_Agent import Random_Agent
from Random_Agent_Advanced import Random_Agent_Advanced
from UltimateTicTacToe import UltimateTicTacToe
from ReplayBuffer import ReplayBuffer
from State import State

# Training Hyperparameters
epochs = 500000                 # Number of training epochs (can be increased for full training)
C = 300                        # Target network update frequency
batch = 64                     # Mini-batch size
learning_rate = 0.05           # SGD learning rate (slightly adjusted for stability)
path = "Data/DQN_PARAM_Yossi.pth"     # Output path for trained network weights
CHECKPOINT_PATH = "Data/checkpoint.pth"
CHECKPOINT_INTERVAL = 30 * 60  # seconds between checkpoints


def save_checkpoint(epoch, Q, Q_hat, optim, results, result):
    torch.save({
        'epoch': epoch,
        'Q_state_dict': Q.state_dict(),
        'Q_hat_state_dict': Q_hat.state_dict(),
        'optim_state_dict': optim.state_dict(),
        'results': results,
        'result': result,
    }, CHECKPOINT_PATH)
    print(f"\n[Checkpoint saved at epoch {epoch}]")


def load_checkpoint(Q, Q_hat, optim):
    if not os.path.exists(CHECKPOINT_PATH):
        return 0, [], [0, 0, 0]
    ckpt = torch.load(CHECKPOINT_PATH, weights_only=False)
    Q.load_state_dict(ckpt['Q_state_dict'])
    Q_hat.load_state_dict(ckpt['Q_hat_state_dict'])
    optim.load_state_dict(ckpt['optim_state_dict'])
    print(f"[Resumed from checkpoint at epoch {ckpt['epoch']}]")
    return ckpt['epoch'], ckpt['results'], ckpt['result']

def main():
    """
    Advanced training loop for Ultimate Tic-Tac-Toe.
    
    Plays the DQN agent against Random_Agent_Advanced.
    Accumulates wins, losses, and ties in blocks of 100 games and saves these statistics
    to `Data/results_2.pth` for evaluation.
    """
    os.makedirs("Data", exist_ok=True)
    
    env = UltimateTicTacToe()
    player1 = DQN_Agent(1, env=env)
    player2 = Random_Agent_Advanced(player=-1, env=env)
    replay = ReplayBuffer(capacity=20000) # Increased capacity for larger state space
    
    Q = player1.DQN
    Q_hat: DQN = Q.copy()
    Q_hat.eval() # Target network is used in evaluation mode

    optim = torch.optim.SGD(Q.parameters(), lr=learning_rate)

    start_epoch, results, result = load_checkpoint(Q, Q_hat, optim)

    loss = torch.tensor(0.0)
    last_checkpoint_time = time.time()

    print("Starting training...")
    for epoch in range(start_epoch, epochs):
        # Print progress status dynamically
        print(f"Epoch {epoch}/{epochs}", end="\r")
        state = State()
        
        # Track the game winner/outcome
        reward = 0
        
        while not env.end_of_game(state):
            action = player1.get_action(state, epoch=epoch)
            if action is None:
                break
                
            after_state, reward = env.next_state(state, action)
            if env.end_of_game(after_state):
                replay.push(state, action, reward, after_state, env.end_of_game(after_state))
                break
                
            after_action = player2.get_action(state=after_state, epoch=epoch)
            if after_action is None:
                # If no actions legal, treat as a draw/end of game
                replay.push(state, action, 0, after_state, 2)
                break
                
            next_state, reward = env.next_state(after_state, after_action)
            replay.push(state, action, reward, next_state, env.end_of_game(next_state))
            state = next_state

            # Warm up replay buffer before training
            if epoch < 1000:
                continue
                
            states, actions, rewards, next_states, dones = replay.sample(batch)
            
            # Move data to the appropriate device
            states = states.to(Q.device)
            actions = actions.to(Q.device)
            rewards = rewards.to(Q.device)
            next_states = next_states.to(Q.device)
            dones = dones.to(Q.device)
            
            Q_values = Q(states, actions)
            
            # Predict next actions using target or current network
            # Here we get next actions from the policy network (SARSA style)
            next_actions = player1.get_actions(next_states, dones).to(Q.device)
            
            with torch.no_grad():
                Q_hat_Values = Q_hat(next_states, next_actions)
            
            loss = Q.loss(Q_values, rewards, Q_hat_Values, dones)
            
            loss.backward()
            optim.step()
            optim.zero_grad()
            
        if epoch % C == 0:
            Q_hat.load_state_dict(Q.state_dict())

        if time.time() - last_checkpoint_time >= CHECKPOINT_INTERVAL:
            save_checkpoint(epoch, Q, Q_hat, optim, results, result)
            last_checkpoint_time = time.time()
        
        # Periodically log loss and performance stats to console
        if epoch > 0 and epoch % 100 == 0:
            print(f"Epoch {epoch}, Loss: {loss.item():.4f}, result (wins/losses/ties in last 100): {result} ")
            results.append(result)
            result = [0, 0, 0]
        else:
            # Accumulate results
            # reward is 1 if DQN agent won, -1 if opponent won, 0 if draw
            if reward == 1:
                result[0] += 1  # Player 1 wins
            elif reward < 0: 
                result[1] += 1  # Player 1 loses
            else: 
                result[2] += 1  # Tie

    # Save trained model parameters and historical performance results
    player1.save_param(path)
    torch.save(results, "Data/results_2.pth")
    print("\nTraining completed successfully! Model weights saved.")

if __name__ == '__main__':
    main()
