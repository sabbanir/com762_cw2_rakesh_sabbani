import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Grid settings
GRID_SIZE = 5
ACTIONS = ['N', 'S', 'E', 'W']
ACTION_IDX = {a: i for i, a in enumerate(ACTIONS)}

# Hyperparameters

alpha = 0.5        # learning rate (try 1.0, 0.5, 0.1)
gamma = 0.9        # discount factor
epsilon = 0.1      # exploration
episodes = 10000

# Special states
start_state = (1, 0)   # [2,1] -> zero indexed
goal_state = (4, 4)
jump_from = (1, 3)
jump_to = (3, 3)

# Obstacles (example)
obstacles = [(2, 2), (3, 2), (2, 3), (2, 4)]

# Q-table
Q = np.zeros((GRID_SIZE, GRID_SIZE, len(ACTIONS)))


def step(state, action):
    r, c = state

    # Jump condition
    if state == jump_from:
        return jump_to, 5

    if action == 'N':
        r = max(r - 1, 0)
    elif action == 'S':
        r = min(r + 1, GRID_SIZE - 1)
    elif action == 'E':
        c = min(c + 1, GRID_SIZE - 1)
    elif action == 'W':
        c = max(c - 1, 0)

    next_state = (r, c)

    # Obstacle check
    if next_state in obstacles:
        next_state = state

    if next_state == goal_state:
        return next_state, 10

    return next_state, -1


##def step(state, action):
    r, c = state

    # Normal movement
    if action == 'N':
        r = max(r - 1, 0)
    elif action == 'S':
        r = min(r + 1, GRID_SIZE - 1)
    elif action == 'E':
        c = min(c + 1, GRID_SIZE - 1)
    elif action == 'W':
        c = max(c - 1, GRID_SIZE - 1)

    next_state = (r, c)

    # Obstacle check
    if next_state in obstacles:
        next_state = state

    # 🔥 Special jump logic (CORRECT)
    if next_state == jump_from:
        return jump_to, 5

    # Goal check
    if next_state == goal_state:
        return next_state, 10

    # Default step cost
    return next_state, -1

def choose_action(state):
    if np.random.rand() < epsilon:
        return np.random.choice(ACTIONS)
    r, c = state
    return ACTIONS[np.argmax(Q[r, c])]


# Training
rewards = []

for ep in range(episodes):
    state = start_state
    total_reward = 0

    while state != goal_state:
        action = choose_action(state)
        next_state, reward = step(state, action)

        r, c = state
        nr, nc = next_state

        # Q-learning update
        Q[r, c, ACTION_IDX[action]] += alpha * (
            reward + gamma * np.max(Q[nr, nc]) - Q[r, c, ACTION_IDX[action]]
        )



        state = next_state
        total_reward += reward

    rewards.append(total_reward)

print("Training complete")

print("\nPolicy:")
for i in range(GRID_SIZE):
    for j in range(GRID_SIZE):
        if (i, j) == goal_state:
            print(" G ", end=" ")
        elif (i, j) in obstacles:
            print(" X ", end=" ")
        else:
            best_action = ACTIONS[np.argmax(Q[i, j])]
            print(f" {best_action} ", end=" ")
    print()
print("\nState Value Function (V):")
V = np.max(Q, axis=2)
for i in range(GRID_SIZE):
    for j in range(GRID_SIZE):
        if (i, j) in obstacles:
            print("  X   ", end=" ")
        else:
            print(f"{V[i, j]:6.2f}", end=" ")
    print()
# Compute state values
V = np.max(Q, axis=2)

plt.figure(figsize=(6, 5))
sns.heatmap(V, annot=True, cmap="coolwarm", cbar=True)
plt.title("State Value Function")
plt.xlabel("Column")
plt.ylabel("Row")
plt.savefig("value_heatmap.png", dpi=300)
plt.show()

policy_grid = np.full((GRID_SIZE, GRID_SIZE), '', dtype=object)

arrow_map = {
    'N': '↑',
    'S': '↓',
    'E': '→',
    'W': '←'
}

for i in range(GRID_SIZE):
    for j in range(GRID_SIZE):
        if (i, j) == goal_state:
            policy_grid[i, j] = 'G'
        elif (i, j) in obstacles:
            policy_grid[i, j] = 'X'
        else:
            best_action = ACTIONS[np.argmax(Q[i, j])]
            policy_grid[i, j] = arrow_map[best_action]

plt.figure(figsize=(6, 5))
sns.heatmap(np.zeros((GRID_SIZE, GRID_SIZE)), annot=policy_grid, fmt='', cbar=False)
plt.title("Optimal Policy")
plt.savefig("policy.png", dpi=300)
plt.show()

plt.figure()
plt.plot(rewards)
plt.title("Training Rewards per Episode")
plt.xlabel("Episode")
plt.ylabel("Reward")
plt.savefig("training_curve.png", dpi=300)
plt.show()

# Compute state values
# V = np.max(Q, axis=2)
#
# plt.figure(figsize=(6, 5))
#
# ax = sns.heatmap(V, annot=True, cmap="coolwarm", cbar=True, linewidths=0.5)
#
# # Overlay special cells
# for (i, j) in obstacles:
#     ax.add_patch(plt.Rectangle((j, i), 1, 1, fill=True, color='black'))
#
# # Start state (red)
# ax.add_patch(plt.Rectangle((start_state[1], start_state[0]), 1, 1,
#                            fill=True, color='red', alpha=0.6))
#
# # Goal state (green)
# ax.add_patch(plt.Rectangle((goal_state[1], goal_state[0]), 1, 1,
#                            fill=True, color='green', alpha=0.6))
#
# # Jump annotation
# ax.annotate('+5 jump',
#             xy=(jump_to[1] + 0.5, jump_to[0] + 0.5),
#             xytext=(jump_from[1] + 0.5, jump_from[0] + 0.5),
#             arrowprops=dict(arrowstyle='->', color='blue', lw=2),
#             color='blue', fontsize=10)
#
# plt.title("State Value Function with Obstacles")
# plt.xlabel("Column")
# plt.ylabel("Row")
#
# plt.savefig("value_heatmap.png", dpi=300, bbox_inches='tight')
# plt.show()
# Compute state values
V = np.max(Q, axis=2)

# Mask obstacles (hide values)
mask = np.zeros_like(V, dtype=bool)
for (i, j) in obstacles:
    mask[i, j] = True

plt.figure(figsize=(6, 5))

ax = sns.heatmap(
    V,
    annot=True,
    cmap="coolwarm",
    cbar=True,
    linewidths=0.5,
    mask=mask   # ✅ hides obstacle values
)

# Draw obstacles (solid black)
for (i, j) in obstacles:
    ax.add_patch(plt.Rectangle((j, i), 1, 1, color='black'))

# Start state
ax.add_patch(plt.Rectangle(
    (start_state[1], start_state[0]),
    1, 1, color='red', alpha=0.6
))

# Goal state
ax.add_patch(plt.Rectangle(
    (goal_state[1], goal_state[0]),
    1, 1, color='green', alpha=0.6
))

# Jump arrow
ax.annotate(
    '+5 jump',
    xy=(jump_to[1] + 0.5, jump_to[0] + 0.5),
    xytext=(jump_from[1] + 0.5, jump_from[0] + 0.5),
    arrowprops=dict(arrowstyle='->', color='blue', lw=2),
    color='blue'
)

plt.title("State Value Function with Obstacles")
plt.xlabel("Column")
plt.ylabel("Row")

plt.savefig("value_heatmap.png", dpi=300, bbox_inches='tight')
plt.show()
