import numpy as np
import matplotlib.pyplot as plt

# =============================
# Grid World Configuration
# =============================
GRID_SIZE = 5
START_STATE = (1, 0)      # [2,1] (0-indexed)
TERMINAL_STATE = (4, 4)   # [5,5]
JUMP_FROM = (1, 3)        # [2,4]
JUMP_TO = (3, 3)          # [4,4]
ACTIONS = ['N', 'S', 'E', 'W']

alpha = 1.0               # Learning rate
gamma = 0.9               # Discount factor
epsilon = 0.2             # Exploration rate
episodes = 100

# Q-table: row, col, action
Q = np.zeros((GRID_SIZE, GRID_SIZE, len(ACTIONS)))

episode_rewards = []

# =============================
# Helper Functions
# =============================
def take_action(state, action):
    r, c = state

    if action == 0 and r > 0:             # North
        r -= 1
    elif action == 1 and r < GRID_SIZE-1: # South
        r += 1
    elif action == 2 and c < GRID_SIZE-1: # East
        c += 1
    elif action == 3 and c > 0:           # West
        c -= 1

    next_state = (r, c)

    # Jump condition
    if next_state == JUMP_FROM:
        return JUMP_TO, 5

    if next_state == TERMINAL_STATE:
        return next_state, 10

    return next_state, -1


def choose_action(state):
    if np.random.rand() < epsilon:
        return np.random.randint(len(ACTIONS))
    return np.argmax(Q[state])


# =============================
# Training Loop (Q-Learning)
# =============================
for episode in range(episodes):
    state = START_STATE
    total_reward = 0

    while state != TERMINAL_STATE:
        action = choose_action(state)
        next_state, reward = take_action(state, action)

        best_next_action = np.max(Q[next_state])
        Q[state][action] += alpha * (
            reward + gamma * best_next_action - Q[state][action]
        )

        state = next_state
        total_reward += reward

    episode_rewards.append(total_reward)

# =============================
# Plot 1: Training Rewards
# =============================
plt.figure()
plt.plot(episode_rewards)
plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.title("Q-Learning Training Rewards")
plt.grid(True)
plt.show()

# =============================
# Plot 2: State Value Heatmap
# =============================
state_values = np.max(Q, axis=2)

plt.figure()
plt.imshow(state_values, cmap='viridis')
plt.colorbar(label="State Value")
plt.title("Learned State Values")
plt.xlabel("Column")
plt.ylabel("Row")

for i in range(GRID_SIZE):
    for j in range(GRID_SIZE):
        plt.text(j, i, f"{state_values[i, j]:.1f}",
                 ha='center', va='center', color='white')

plt.show()