import pygame
import os
import sys
from Graphics import Graphics, FPS
from UltimateTicTacToe import UltimateTicTacToe
from State import State
from Human_Agent import Human_Agent
from DQN_Agent import DQN_Agent

# Path to loaded neural network parameters
PATH = "Data/DQN_PARAM_Yossi.pth"

# Ensure Data folder exists
os.makedirs("Data", exist_ok=True)

# Initialize Pygame and game environment components
pygame.init()
clock = pygame.time.Clock()
graphics = Graphics()
env = UltimateTicTacToe(State())

# Setup players
# Player 1 (X) is the trained DQN agent, set in evaluation mode (train=False)
# If the trained parameters file exists, load it; otherwise, it will initialize randomly.
param_path = PATH if os.path.exists(PATH) else None
if param_path is None:
    print("Warning: Trained network parameters not found. Running with random initialization.")

player1 = DQN_Agent(player=1, parametes_path=param_path, train=False, env=env)
# Player 2 (O) is the interactive Human agent
player2 = Human_Agent(-1, env=env, graphics=graphics)

def main():
    """
    Main interactive game loop where a human plays against the trained DQN.
    """
    player = player1
    run = True
    
    while run:
        events = pygame.event.get()
        # Handle window closure
        for event in events:
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_q, pygame.K_ESCAPE):
                    pygame.quit()
                    sys.exit()

        # Request action from active player
        action = player(events=events, state=env.state, train=False)
        
        if action:
            # Apply action to environment
            env.move(action)
            
            # Switch turn to the other player
            player = switch_players(player)
            
            # Check if game ended (1 for X win, -1 for O win, 2 for Tie)
            if env.state.end_of_game != 0:
                graphics(env.state)       # Update screen to show final move
                pygame.time.wait(2000)     # Display final state for 2 seconds
                env.state.reset()          # Reset board
                player = player1           # Set Player X to start the next game
                
        # Draw the current board state on the screen
        # Calculate hover cell only if it's human player's turn
        hover = None
        if player == player2 and env.state.end_of_game == 0:
            hover = graphics.calc_row_col(pygame.mouse.get_pos())
            
        graphics(env.state, hover)
        
        # Limit frame rate
        clock.tick(FPS)
    
def switch_players(player):
    """Utility to toggle between player agents."""
    if player == player1:
        return player2
    else:
        return player1

if __name__ == '__main__':
    main()
