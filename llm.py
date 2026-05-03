import numpy as np
import matplotlib.pyplot as plt
import random

# 1. Environment Configuration
GRID_SIZE = 5
START_STATE = (1, 0)  # Cell [2, 1] in 0-indexing
GOAL_STATE = (4, 4)  # Cell [5, 5] in 0-indexing
JUMP_FROM = (1, 3)  # Cell [2, 4]
JUMP_TO = (3, 3)  # Cell [4, 4]
OBSTACLES = [(2, 2), (2, 3), (2, 4), (3, 2)]  # Black cells based on image

ACTIONS = [0, 1, 2, 3]  # 0: North, 1: South, 2: East, 3: West
ACTION_MAP = {0: (-1, 0), 1: (1, 0), 2: (0, 1), 3: (0, -1)}

# Hyperparameters
alpha = 0.5  # Learning rate
gamma = 0.9  # Discount factor
epsilon = 0.1  # Exploration rate
episodes = 100

# Initialize Q-table [rows, cols, actions]
q_table = np.zeros((GRID_SIZE, GRID_SIZE, len(ACTIONS)))


def get_next_state(state, action):
    # Check for special jump
    if state == JUMP_FROM:
        return JUMP_TO, 5

    row_change, col_change = ACTION_MAP[action]
    next_state = (state[0] + row_change, state[1] + col_change)

    # Boundary and Obstacle check
    if (0 <= next_state[0] < GRID_SIZE and
            0 <= next_state[1] < GRID_SIZE and
            next_state not in OBSTACLES):

        if next_state == GOAL_STATE:
            return next_state, 10
        return next_state, -1

    return state, -1  # Stay in place if move is invalid


# 2. Training Loop
reward_history = []
for episode in range(episodes):
    state = START_STATE
    total_reward = 0
    done = False

    while not done:
        # Epsilon-greedy selection
        if random.uniform(0, 1) < epsilon:
            action = random.choice(ACTIONS)
        else:
            action = np.argmax(q_table[state[0], state[1]])

        next_state, reward = get_next_state(state, action)

        # Q-Learning Update
        old_value = q_table[state[0], state[1], action]
        next_max = np.max(q_table[next_state[0], next_state[1]])

        # Temporal Difference update
        q_table[state[0], state[1], action] = old_value + alpha * (reward + gamma * next_max - old_value)

        state = next_state
        total_reward += reward

        if state == GOAL_STATE:
            done = True

    reward_history.append(total_reward)

# 3. Visualisation of State Values V(s)
state_values = np.max(q_table, axis=2)

plt.figure(figsize=(8, 6))
plt.imshow(state_values, cmap='coolwarm')
for i in range(GRID_SIZE):
    for j in range(GRID_SIZE):
        plt.text(j, i, f'{state_values[i, j]:.1f}', ha='center', va='center', color='black')
plt.title("State Values V(s) After 100 Episodes")
plt.colorbar(label='Value')
plt.show()