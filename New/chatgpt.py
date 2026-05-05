import numpy as np
import random
import matplotlib.pyplot as plt

# Grid parameters
GRID_SIZE = 5
ACTIONS = ['N', 'S', 'E', 'W']

# Rewards
GOAL_REWARD = 10
STEP_REWARD = -1
JUMP_REWARD = 5

# Positions
START = (1, 0)  # [2,1] in 0-index
GOAL = (4, 4)
JUMP_FROM = (1, 3)
JUMP_TO = (3, 3)

# Obstacles (example - adjust if needed)
OBSTACLES = [(2, 2), (3, 1)]

# Q-table
Q = np.zeros((GRID_SIZE, GRID_SIZE, 4))

# Hyperparameters
alpha = 1.0
gamma = 0.9
epsilon = 1.0
epsilon_decay = 0.99
epsilon_min = 0.05

# Action mapping
action_map = {
    0: (-1, 0),  # North
    1: (1, 0),  # South
    2: (0, 1),  # East
    3: (0, -1)  # West
}


def step(state, action):
    """Take action and return next_state, reward"""

    # Special jump
    if state == JUMP_FROM:
        return JUMP_TO, JUMP_REWARD

    move = action_map[action]
    next_state = (state[0] + move[0], state[1] + move[1])

    # Boundary check
    if not (0 <= next_state[0] < GRID_SIZE and 0 <= next_state[1] < GRID_SIZE):
        return state, STEP_REWARD

    # Obstacle check
    if next_state in OBSTACLES:
        return state, STEP_REWARD

    # Goal check
    if next_state == GOAL:
        return next_state, GOAL_REWARD

    return next_state, STEP_REWARD


def epsilon_greedy(state):
    """Choose action using epsilon-greedy"""
    if random.uniform(0, 1) < epsilon:
        return random.randint(0, 3)
    else:
        return np.argmax(Q[state[0], state[1]])


def train(episodes=100):
    global epsilon

    rewards_history = []

    for ep in range(episodes):
        state = START
        total_reward = 0

        while True:
            action = epsilon_greedy(state)
            next_state, reward = step(state, action)

            # Q-learning update
            best_next = np.max(Q[next_state[0], next_state[1]])
            Q[state[0], state[1], action] += alpha * (
                    reward + gamma * best_next - Q[state[0], state[1], action]
            )

            state = next_state
            total_reward += reward

            if state == GOAL:
                break

        rewards_history.append(total_reward)

        # Early stopping condition
        if len(rewards_history) > 30:
            avg_reward = np.mean(rewards_history[-30:])
            if avg_reward > 10:
                print(f"Early stopping at episode {ep}")
                break

        # Decay epsilon
        epsilon = max(epsilon_min, epsilon * epsilon_decay)

    return rewards_history


def get_state_values():
    """Compute V(s) = max_a Q(s,a)"""
    V = np.max(Q, axis=2)
    return V


def visualize(V):
    """Plot grid values"""
    plt.imshow(V, cmap='coolwarm')
    plt.colorbar()
    plt.title("State Values")

    for i in range(GRID_SIZE):
        for j in range(GRID_SIZE):
            plt.text(j, i, f"{V[i, j]:.1f}", ha='center', va='center', color='black')

    plt.show()


# Run training
rewards = train(episodes=100)

# Get value function
V = get_state_values()

# Visualise
visualize(V)