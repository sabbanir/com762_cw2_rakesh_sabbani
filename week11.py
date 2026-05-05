import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym

# Plot settings
plt.rcParams['figure.dpi'] = 300
plt.rcParams.update({'font.size': 17})

# Create environment
environment = gym.make("FrozenLake-v1", is_slippery=True)

# Q-table initialization
qtable = np.zeros((environment.observation_space.n,
                   environment.action_space.n))

# Hyperparameters
episodes = 1000
alpha = 0.5
gamma = 0.9

# Track outcomes
outcomes = []

print('Q-table before training:')
print(qtable)

# ---------------- TRAINING ---------------- #
for episode in range(episodes):

    state, _ = environment.reset()
    done = False

    # Default outcome
    outcomes.append(0)  # 0 = failure, 1 = success

    while not done:

        # Choose action (greedy or random)
        if np.max(qtable[state]) > 0:
            action = np.argmax(qtable[state])
        else:
            action = environment.action_space.sample()

        # Take action
        new_state, reward, terminated, truncated, _ = environment.step(action)
        done = terminated or truncated

        # Q-learning update
        qtable[state, action] = qtable[state, action] + \
            alpha * (reward + gamma * np.max(qtable[new_state]) - qtable[state, action])

        # Move to next state
        state = new_state

        # If success (reached goal)
        if reward == 1:
            outcomes[-1] = 1

# ---------------- RESULTS ---------------- #
print('\n===========================================')
print('Q-table after training:')
print(qtable)

# ---------------- PLOT ---------------- #
plt.figure(figsize=(12, 5))
plt.xlabel("Episode")
plt.ylabel("Outcome (1=Success, 0=Failure)")

ax = plt.gca()
ax.set_facecolor('#efeeea')

plt.bar(range(len(outcomes)), outcomes, color="#0A047A", width=1.0)

plt.title("Training Performance on FrozenLake")
plt.show()