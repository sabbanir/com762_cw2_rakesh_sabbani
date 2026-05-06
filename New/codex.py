"""
COM762 Coursework 2
Q-learning agent for a 5x5 Grid World

This program trains a tabular Q-learning agent to solve the grid world
described in the coursework brief. The agent starts at cell [2,1], must
reach the terminal cell [5,5], receives a reward for using the special
jump from [2,4] to [4,4], and cannot move through obstacle cells.
"""

import warnings

import numpy as np

warnings.filterwarnings("ignore")

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    from matplotlib import cm
    from matplotlib.colors import Normalize
except ImportError:
    plt = None
    patches = None
    cm = None
    Normalize = None


# The code uses zero-based indexing internally.
# For example, coursework cell [2,1] is stored as (1, 0).
GRID_ROWS = 5
GRID_COLS = 5

START = (1, 0)          # [2,1]
TERMINAL = (4, 4)       # [5,5]
JUMP_FROM = (1, 3)      # [2,4]
JUMP_TO = (3, 3)        # [4,4]

OBSTACLES = {
    (2, 2),             # [3,3]
    (2, 3),             # [3,4]
    (2, 4),             # [3,5]
    (3, 2),             # [4,3]
}

REWARD_TERMINAL = 10
REWARD_JUMP = 5
REWARD_STEP = -1

ACTIONS = {
    0: ("North", (-1, 0)),
    1: ("South", (1, 0)),
    2: ("East", (0, 1)),
    3: ("West", (0, -1)),
}

ACTION_ARROWS = {0: '↑', 1: '↓', 2: '→', 3: '←'}


def state_to_index(state):
    """Convert a grid position such as (row, col) into a Q-table row."""
    row, col = state
    return row * GRID_COLS + col


def index_to_state(index):
    """Convert a Q-table row back into a grid position."""
    return index // GRID_COLS, index % GRID_COLS


class GridWorld:
    """Small deterministic grid world used by the Q-learning agent."""

    def __init__(self):
        self.state = START

    def reset(self):
        self.state = START
        return self.state

    def step(self, action):
        """
        Apply one action and return: next_state, reward, done.

        The agent stays where it is if it hits the border or an obstacle.
        The jump is treated as an immediate transition from [2,4] to [4,4].
        """
        row, col = self.state
        _, (change_row, change_col) = ACTIONS[action]
        next_state = (row + change_row, col + change_col)

        if self._outside_grid(next_state) or next_state in OBSTACLES:
            return self.state, REWARD_STEP, False

        self.state = next_state

        if self.state == JUMP_FROM:
            self.state = JUMP_TO
            return self.state, REWARD_JUMP, False

        if self.state == TERMINAL:
            return self.state, REWARD_TERMINAL, True

        return self.state, REWARD_STEP, False

    @staticmethod
    def _outside_grid(state):
        row, col = state
        return row < 0 or row >= GRID_ROWS or col < 0 or col >= GRID_COLS


class QLearningAgent:
    """Tabular Q-learning agent with epsilon-greedy exploration."""

    def __init__(
        self,
        alpha=0.5,
        gamma=0.9,
        epsilon=1.0,
        epsilon_min=0.01,
        epsilon_decay=0.99,
    ):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.q_table = np.zeros((GRID_ROWS * GRID_COLS, len(ACTIONS)))

    def choose_action(self, state):
        """
        Use epsilon-greedy action selection.

        Exploration means taking a random action. Exploitation means using the
        best action currently stored in the Q-table.
        """
        if np.random.random() < self.epsilon:
            return np.random.randint(len(ACTIONS))

        return int(np.argmax(self.q_table[state_to_index(state)]))

    def learn(self, state, action, reward, next_state, done):
        """Update one Q-value using the standard Q-learning rule."""
        state_index = state_to_index(state)
        next_state_index = state_to_index(next_state)

        current_q = self.q_table[state_index, action]
        future_q = 0 if done else np.max(self.q_table[next_state_index])
        target = reward + self.gamma * future_q

        self.q_table[state_index, action] = current_q + self.alpha * (target - current_q)

    def reduce_exploration(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def state_values(self):
        """Return V(s), where V(s) is the best action value in each state."""
        return np.max(self.q_table, axis=1).reshape(GRID_ROWS, GRID_COLS)


def explain_problem():
    """Print short report-style notes for tasks (a) and (b)."""
    print("\nTask (a): exploration and exploitation")
    print(
        "At the start of training the agent does not know which actions are useful, "
        "so it needs exploration. In this program exploration is handled by epsilon: "
        "with probability epsilon the agent chooses a random action. This helps it "
        "discover the jump reward and possible paths around the obstacles."
    )
    print(
        "Exploitation means choosing the action with the highest Q-value in the "
        "current state. As epsilon decays, the agent gradually changes from mostly "
        "exploring to mostly exploiting the learned policy."
    )

    print("\nTask (b): formulation")
    print(
        "The environment is a deterministic 5x5 grid. A state is the current cell "
        "(row, column). The four actions are North, South, East and West. The policy "
        "is obtained from the Q-table by selecting the action with the largest "
        "Q-value in each state."
    )
    print(
        "The reward is +10 at the terminal cell [5,5], +5 for the jump from [2,4] "
        "to [4,4], and -1 for every other action. Obstacle and border collisions "
        "also receive -1 and leave the agent in the same state."
    )


def train_agent(
    agent,
    environment,
    episodes=100,
    max_steps=500,
    reward_window=30,
    reward_target=10,
):
    """
    Train the agent and return the cumulative reward from each episode.

    The coursework asks for 100 episodes, with the option to stop early when
    the average reward is greater than 10 over 30 consecutive episodes.
    """
    rewards = []

    for episode in range(episodes):
        state = environment.reset()
        total_reward = 0

        for _ in range(max_steps):
            action = agent.choose_action(state)
            next_state, reward, done = environment.step(action)

            agent.learn(state, action, reward, next_state, done)

            state = next_state
            total_reward += reward

            if done:
                break

        agent.reduce_exploration()
        rewards.append(total_reward)

        if len(rewards) >= reward_window:
            recent_average = np.mean(rewards[-reward_window:])
            if recent_average > reward_target:
                print(
                    f"Early stopping at episode {episode + 1}. "
                    f"Average reward over last {reward_window} episodes: "
                    f"{recent_average:.2f}"
                )
                break

    return rewards


def print_q_table(agent):
    print("\nQ-table for the best agent")
    print(f"{'Cell':<8}{'North':>10}{'South':>10}{'East':>10}{'West':>10}{'Best':>10}")
    print("-" * 58)

    for index in range(GRID_ROWS * GRID_COLS):
        row, col = index_to_state(index)
        q_values = agent.q_table[index]
        best_action = int(np.argmax(q_values))
        best_name = ACTIONS[best_action][0]

        print(
            f"[{row + 1},{col + 1}]"
            f"{q_values[0]:>10.2f}"
            f"{q_values[1]:>10.2f}"
            f"{q_values[2]:>10.2f}"
            f"{q_values[3]:>10.2f}"
            f"{best_name:>10}"
        )


def print_value_grid(agent):
    """Print V(s) values in the same shape as the board."""
    values = agent.state_values()

    print("\nState-value table, V(s) = max_a Q(s,a)")
    for row in range(GRID_ROWS):
        row_values = []
        for col in range(GRID_COLS):
            if (row, col) in OBSTACLES:
                row_values.append("  #### ")
            else:
                row_values.append(f"{values[row, col]:7.2f}")
        print(" ".join(row_values))


def plot_training_rewards(results):
    """Save a simple reward plot for the different learning rates."""
    if plt is None:
        print("\nmatplotlib is not available, so the reward plot was skipped.")
        return

    plt.figure(figsize=(8, 4))

    for label, rewards in results.items():
        plt.plot(rewards, label=label)

    plt.axhline(10, color="black", linestyle="--", linewidth=1, label="target")
    plt.xlabel("Episode")
    plt.ylabel("Cumulative reward")
    plt.title("Training rewards")
    plt.grid(True, linestyle=":")
    plt.legend()
    plt.tight_layout()
    plt.savefig("training_rewards_ieee.png", dpi=300)
    plt.show()

    print("Reward plot saved as training_rewards_ieee.png")


def visualise_grid(agent, title="Grid world state values"):
    """Draw the board with learned state values and greedy action arrows."""
    if plt is None:
        print("\nmatplotlib is not available, so the grid visualisation was skipped.")
        return

    values = agent.state_values()
    display_values = values.copy()

    for obstacle in OBSTACLES:
        display_values[obstacle] = np.nan

    valid_values = display_values[~np.isnan(display_values)]
    norm = Normalize(vmin=valid_values.min(), vmax=valid_values.max())
    colour_map = cm.get_cmap("RdYlGn")

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_title(title, fontsize=14, fontweight="bold")

    for row in range(GRID_ROWS):
        for col in range(GRID_COLS):
            x = col
            y = GRID_ROWS - 1 - row
            state = (row, col)

            if state in OBSTACLES:
                colour = "#222222"
                label = "X"
                text_colour = "white"
            elif state == TERMINAL:
                colour = "#1565C0"
                label = "GOAL\n+10"
                text_colour = "white"
            elif state == START:
                colour = "#880E4F"
                best_action = int(np.argmax(agent.q_table[state_to_index(state)]))
                label = f"START\nV={values[row, col]:.1f}\n{ACTION_ARROWS[best_action]}"
                text_colour = "white"
            elif state == JUMP_FROM:
                colour = "#E65100"
                label = f"JUMP\n+5\nV={values[row, col]:.1f}"
                text_colour = "white"
            elif state == JUMP_TO:
                colour = "#BF360C"
                best_action = int(np.argmax(agent.q_table[state_to_index(state)]))
                label = f"LAND\nV={values[row, col]:.1f}\n{ACTION_ARROWS[best_action]}"
                text_colour = "white"
            else:
                colour = colour_map(norm(values[row, col]))
                best_action = int(np.argmax(agent.q_table[state_to_index(state)]))
                label = f"V={values[row, col]:.1f}\n{ACTION_ARROWS[best_action]}"
                text_colour = "black"

            rectangle = patches.Rectangle((x, y), 1, 1, facecolor=colour, edgecolor="white")
            ax.add_patch(rectangle)
            ax.text(x + 0.5, y + 0.5, label, ha="center", va="center", color=text_colour)

            ax.text(
                x + 0.05,
                y + 0.93,
                f"[{row + 1},{col + 1}]",
                ha="left",
                va="top",
                fontsize=7,
                color=text_colour,
            )

    legend_items = [
        patches.Patch(color="#880E4F", label="Start [2,1]"),
        patches.Patch(color="#E65100", label="Jump from [2,4]"),
        patches.Patch(color="#BF360C", label="Jump to [4,4]"),
        patches.Patch(color="#1565C0", label="Terminal [5,5]"),
        patches.Patch(color="#222222", label="Obstacle"),
    ]

    ax.legend(handles=legend_items, loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=2)
    ax.set_xlim(0, GRID_COLS)
    ax.set_ylim(0, GRID_ROWS)
    ax.set_aspect("equal")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig("grid_state_values.png", dpi=300, bbox_inches="tight")
    plt.show()

    print("Grid visualisation saved as grid_state_values.png")


def show_greedy_path(agent, environment):
    """Run the final policy once from the start and print the path."""
    state = environment.reset()
    path = [state]
    total_reward = 0

    for _ in range(30):
        action = int(np.argmax(agent.q_table[state_to_index(state)]))
        state, reward, done = environment.step(action)

        path.append(state)
        total_reward += reward

        if done:
            break

    readable_path = " -> ".join(f"[{row + 1},{col + 1}]" for row, col in path)
    print("\nGreedy policy path from start")
    print(readable_path)
    print(f"Total reward: {total_reward}")


def main():
    np.random.seed(42)

    explain_problem()

    learning_rates = [1.0, 0.5, 0.1]
    reward_results = {}
    best_agent = None
    best_alpha = None
    best_average_reward = -np.inf

    print("\nTraining with different learning rates")
    for alpha in learning_rates:
        environment = GridWorld()
        agent = QLearningAgent(
            alpha=alpha,
            gamma=0.9,
            epsilon=1.0,
            epsilon_min=0.01,
            epsilon_decay=0.99,
        )

        rewards = train_agent(agent, environment)
        reward_results[f"alpha={alpha}"] = rewards

        recent_average = np.mean(rewards[-30:]) if len(rewards) >= 30 else np.mean(rewards)
        print(
            f"alpha={alpha}: episodes={len(rewards)}, "
            f"recent average reward={recent_average:.2f}, "
            f"final epsilon={agent.epsilon:.3f}"
        )

        if recent_average > best_average_reward:
            best_average_reward = recent_average
            best_alpha = alpha
            best_agent = agent

    print(f"\nBest learning rate: alpha={best_alpha}")

    print_q_table(best_agent)
    print_value_grid(best_agent)
    plot_training_rewards(reward_results)
    visualise_grid(best_agent, title=f"State values and greedy policy, alpha={best_alpha}")
    show_greedy_path(best_agent, GridWorld())


if __name__ == "__main__":
    main()




