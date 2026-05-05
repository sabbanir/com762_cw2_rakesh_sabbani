"""
Q-Learning Agent for a 5x5 Grid World Environment

Configuration:
- Grid size: 5 x 5
- Start state: [2,1] -> Python index (1,0)
- Goal/terminal state: [5,5] -> Python index (4,4), reward +10
- Special jump: [2,4] -> [4,4], reward +5
- Obstacles: blocked cells
- Other valid/invalid actions: reward -1

Actions:
0 = North
1 = South
2 = East
3 = West

This script trains a Q-learning agent using epsilon-greedy exploration and
prints the learned Q-table, state-value table, and greedy policy.
"""

import numpy as np
import random


# ---------------- GRID SETUP ---------------- #
ROWS = 5
COLS = 5

START = (1, 0)      # [2,1]
GOAL = (4, 4)       # [5,5]

OBSTACLES = [(2, 2), (2, 3), (2, 4), (3, 2)]

JUMP_FROM = (1, 3)  # [2,4]
JUMP_TO = (3, 3)    # [4,4]

# Actions: North = 1, South = 2, East = 3, West = 4 in problem statement
# Python indexes are 0, 1, 2, 3 internally.
ACTIONS = {
    0: "North",
    1: "South",
    2: "East",
    3: "West"
}

ACTION_SYMBOLS = {
    0: "↑",
    1: "↓",
    2: "→",
    3: "←"
}


# ---------------- ENVIRONMENT ---------------- #
class GridWorld:
    def __init__(self):
        self.state = START

    def reset(self):
        """Reset environment to start state."""
        self.state = START
        return self.state

    def step(self, action):
        """
        Apply action and return:
        next_state, reward, done
        """
        # Special jump treatment:
        # If the agent is currently on JUMP_FROM, it jumps to JUMP_TO and receives +5.
        if self.state == JUMP_FROM:
            self.state = JUMP_TO
            return self.state, 5, False

        r, c = self.state

        if action == 0:      # North
            r -= 1
        elif action == 1:    # South
            r += 1
        elif action == 2:    # East
            c += 1
        elif action == 3:    # West
            c -= 1
        else:
            raise ValueError("Invalid action. Use 0=North, 1=South, 2=East, 3=West.")

        # Boundary check
        if r < 0 or r >= ROWS or c < 0 or c >= COLS:
            return self.state, -1, False

        # Obstacle check
        if (r, c) in OBSTACLES:
            return self.state, -1, False

        self.state = (r, c)

        # Terminal goal check
        if self.state == GOAL:
            return self.state, 10, True

        return self.state, -1, False


# ---------------- Q-LEARNING AGENT ---------------- #
class QLearningAgent:
    def __init__(self, alpha=1.0, gamma=0.9, epsilon=0.3):
        """
        alpha   = learning rate
        gamma   = discount factor
        epsilon = exploration probability
        """
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon

        # Q-table: one row for each state and four action values per state
        self.Q = {
            (r, c): np.zeros(len(ACTIONS))
            for r in range(ROWS)
            for c in range(COLS)
        }

    def choose_action(self, state):
        """Choose an action using epsilon-greedy exploration."""
        if random.random() < self.epsilon:
            return random.choice(list(ACTIONS.keys()))

        return int(np.argmax(self.Q[state]))

    def learn(self, state, action, reward, next_state, done):
        """
        Q-learning update:
        Q(s,a) <- Q(s,a) + alpha * [r + gamma * max_a Q(s',a) - Q(s,a)]

        If next_state is terminal, future value is 0.
        """
        current_q = self.Q[state][action]
        next_max_q = 0 if done else np.max(self.Q[next_state])

        target = reward + self.gamma * next_max_q
        self.Q[state][action] += self.alpha * (target - current_q)

    def state_value(self, state):
        """Return V(s) = max_a Q(s,a)."""
        return np.max(self.Q[state])

    def best_action(self, state):
        """Return best action index for a state."""
        return int(np.argmax(self.Q[state]))


# ---------------- TRAINING ---------------- #
def train(agent, env, episodes=100, max_steps_per_episode=1000):
    """
    Train agent for a fixed number of episodes.

    Each episode starts at START and ends when:
    - the terminal GOAL state is reached, or
    - max_steps_per_episode is reached.

    Early stopping condition:
    Stop if average cumulative reward over the last 30 episodes is greater than 10.
    """
    episode_rewards = []

    for episode in range(episodes):
        state = env.reset()
        total_reward = 0

        for step in range(max_steps_per_episode):
            action = agent.choose_action(state)
            next_state, reward, done = env.step(action)

            agent.learn(state, action, reward, next_state, done)

            state = next_state
            total_reward += reward

            if done:
                break

        episode_rewards.append(total_reward)

        if episode % 10 == 0:
            print(f"Episode {episode:3d} | Total reward: {total_reward:6.2f}")

        if len(episode_rewards) >= 30:
            avg_reward = np.mean(episode_rewards[-30:])
            if avg_reward > 10:
                print(f"Early stopping at episode {episode}")
                print(f"Average reward over last 30 episodes: {avg_reward:.2f}")
                break

    return episode_rewards


# ---------------- VISUALISATION ---------------- #
def print_q_table(agent):
    """Print Q-values for each non-obstacle state."""
    print("\nQ-Table:")
    print("State       North      South       East       West")
    print("--------------------------------------------------")

    for r in range(ROWS):
        for c in range(COLS):
            state = (r, c)
            if state in OBSTACLES:
                print(f"{state}     OBSTACLE")
            else:
                q_values = agent.Q[state]
                print(
                    f"{state}  "
                    f"{q_values[0]:9.2f} "
                    f"{q_values[1]:10.2f} "
                    f"{q_values[2]:10.2f} "
                    f"{q_values[3]:10.2f}"
                )


def print_state_values(agent):
    """Print board layout using V(s) = max_a Q(s,a)."""
    print("\nState-Value Table V(s) = max_a Q(s,a):")
    print("Legend: S=Start, G=Goal, X=Obstacle, J=Jump start")

    for r in range(ROWS):
        print("+----------" * COLS + "+")
        for c in range(COLS):
            state = (r, c)

            if state in OBSTACLES:
                cell = "    X    "
            elif state == START:
                cell = f"S {agent.state_value(state):6.2f}"
            elif state == GOAL:
                cell = f"G {agent.state_value(state):6.2f}"
            elif state == JUMP_FROM:
                cell = f"J {agent.state_value(state):6.2f}"
            else:
                cell = f"  {agent.state_value(state):6.2f}  "

            print(f"|{cell}", end="")
        print("|")
    print("+----------" * COLS + "+")


def print_policy(agent):
    """Print greedy policy arrows for each grid cell."""
    print("\nGreedy Policy:")
    print("Legend: S=Start, G=Goal, X=Obstacle, J=Jump start")

    for r in range(ROWS):
        print("+-----" * COLS + "+")
        for c in range(COLS):
            state = (r, c)

            if state in OBSTACLES:
                cell = "  X  "
            elif state == GOAL:
                cell = "  G  "
            elif state == START:
                best = ACTION_SYMBOLS[agent.best_action(state)]
                cell = f"S {best} "
            elif state == JUMP_FROM:
                cell = "  J  "
            else:
                best = ACTION_SYMBOLS[agent.best_action(state)]
                cell = f"  {best}  "

            print(f"|{cell}", end="")
        print("|")
    print("+-----" * COLS + "+")


# ---------------- MAIN ---------------- #
def main():
    random.seed(42)
    np.random.seed(42)

    learning_rates = [1.0, 0.5, 0.1]

    for alpha in learning_rates:
        print("\n" + "=" * 60)
        print(f"Training Q-learning agent with alpha = {alpha}")
        print("=" * 60)

        env = GridWorld()
        agent = QLearningAgent(alpha=alpha, gamma=0.9, epsilon=0.3)

        rewards = train(
            agent=agent,
            env=env,
            episodes=100,
            max_steps_per_episode=1000
        )

        print(f"\nTraining completed for alpha = {alpha}")
        print(f"Number of episodes run: {len(rewards)}")
        print(f"Final episode reward: {rewards[-1]:.2f}")
        print(f"Average reward over last 30 episodes: {np.mean(rewards[-30:]):.2f}")

        print_q_table(agent)
        print_state_values(agent)
        print_policy(agent)
        plot_state_values(agent)

import matplotlib.pyplot as plt
import numpy as np

def plot_state_values(agent):
    """
    Visualise state values V(s) = max_a Q(s,a)
    using a heatmap.
    """

    V = np.zeros((ROWS, COLS))

    for r in range(ROWS):
        for c in range(COLS):
            state = (r, c)

            if state in OBSTACLES:
                V[r, c] = np.nan
            else:
                V[r, c] = np.max(agent.Q[state])

    plt.figure(figsize=(7, 6))
    plt.imshow(V, cmap='coolwarm')

    plt.colorbar(label="State Value V(s)")
    plt.title("Grid World State Values")
    plt.xlabel("Column")
    plt.ylabel("Row")

    # Add value labels inside each cell
    for r in range(ROWS):
        for c in range(COLS):
            state = (r, c)

            if state in OBSTACLES:
                text = "X"
            elif state == START:
                text = f"S\n{V[r, c]:.2f}"
            elif state == GOAL:
                text = "G"
            elif state == JUMP_FROM:
                text = f"J\n{V[r, c]:.2f}"
            elif state == JUMP_TO:
                text = f"JT\n{V[r, c]:.2f}"
            else:
                text = f"{V[r, c]:.2f}"

            plt.text(
                c,
                r,
                text,
                ha="center",
                va="center",
                color="black",
                fontsize=10
            )

    # Draw grid lines
    plt.xticks(np.arange(COLS))
    plt.yticks(np.arange(ROWS))
    plt.grid(which="both", color="black", linewidth=1)

    plt.show()


if __name__ == "__main__":
    main()
