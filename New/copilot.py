"""
COM762 Coursework 2
Q-learning agent for a 5-by-5 Grid World environment.

Rules:
1. Grid world is 5x5.
2. Actions: North=1, South=2, East=3, West=4.
3. Start state: [2, 1].
4. Terminal state: [5, 5], reward +10.
5. Special jump: [2, 4] -> [4, 4], reward +5.
6. Obstacles block movement.
7. All other valid/invalid actions receive reward -1.
8. Q-learning with epsilon-greedy exploration.
9. Train for up to 100 episodes and stop if average cumulative reward > 10
   over 30 consecutive episodes.
10. Visualise learned state values on the grid.
"""

import random
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# 1. Environment configuration
# ============================================================

GRID_ROWS = 5
GRID_COLS = 5

START_STATE = (2, 1)
TERMINAL_STATE = (5, 5)

JUMP_FROM = (2, 4)
JUMP_TO = (4, 4)
JUMP_REWARD = 5

TERMINAL_REWARD = 10
STEP_REWARD = -1

# -----------------------------------------------------------------
# IMPORTANT:
# Replace these coordinates with the black obstacle cells from
# your coursework diagram if they are different.
#
# Coordinates use: (row, column), with row 1 at the top.
# -----------------------------------------------------------------
OBSTACLES = [(2, 2), (3, 2), (2, 3), (2, 4)]

# If your lecturer expects an episode to stop immediately after the jump,
# set this to True. In the original BasicGridWorld, the jump is usually
# a transition, not a terminal condition.
END_EPISODE_ON_JUMP = False


# Actions: North=1, South=2, East=3, West=4
ACTIONS = {
    1: (-1, 0),   # North
    2: (1, 0),    # South
    3: (0, 1),    # East
    4: (0, -1)    # West
}

ACTION_NAMES = {
    1: "N",
    2: "S",
    3: "E",
    4: "W"
}


# ============================================================
# 2. Grid World Environment
# ============================================================

class GridWorld:
    def __init__(self):
        self.rows = GRID_ROWS
        self.cols = GRID_COLS
        self.start_state = START_STATE
        self.terminal_state = TERMINAL_STATE
        self.obstacles = OBSTACLES
        self.state = self.start_state

    def reset(self):
        """Reset the agent to the starting position."""
        self.state = self.start_state
        return self.state

    def is_inside_grid(self, state):
        """Check whether a state is inside the grid boundaries."""
        row, col = state
        return 1 <= row <= self.rows and 1 <= col <= self.cols

    def is_obstacle(self, state):
        """Check whether a state is an obstacle."""
        return state in self.obstacles

    def is_terminal(self, state):
        """Check whether a state is terminal."""
        return state == self.terminal_state

    def step(self, action):
        """
        Take an action and return:
        next_state, reward, done
        """

        current_state = self.state

        # Special jump treatment
        if current_state == JUMP_FROM:
            self.state = JUMP_TO
            done = END_EPISODE_ON_JUMP
            return self.state, JUMP_REWARD, done

        # Normal movement
        dr, dc = ACTIONS[action]
        next_state = (current_state[0] + dr, current_state[1] + dc)

        # If movement hits wall or obstacle, stay in same state
        if not self.is_inside_grid(next_state) or self.is_obstacle(next_state):
            next_state = current_state

        self.state = next_state

        # Reward and terminal condition
        if self.is_terminal(next_state):
            reward = TERMINAL_REWARD
            done = True
        else:
            reward = STEP_REWARD
            done = False

        return next_state, reward, done

    def get_all_states(self):
        """Return all non-obstacle states."""
        states = []
        for row in range(1, self.rows + 1):
            for col in range(1, self.cols + 1):
                state = (row, col)
                if state not in self.obstacles:
                    states.append(state)
        return states


# ============================================================
# 3. Q-learning Agent
# ============================================================

class QLearningAgent:
    def __init__(
        self,
        states,
        actions,
        alpha=1.0,
        gamma=0.95,
        epsilon=0.20,
        epsilon_decay=0.98,
        min_epsilon=0.01
    ):
        self.states = states
        self.actions = list(actions.keys())

        self.alpha = alpha
        self.gamma = gamma

        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon

        # Q-table representation:
        # dictionary where key = state and value = action-value array
        self.q_table = {
            state: {action: 0.0 for action in self.actions}
            for state in self.states
        }

    def choose_action(self, state):
        """
        Epsilon-greedy action selection.

        Exploration:
            With probability epsilon, choose a random action.

        Exploitation:
            With probability 1 - epsilon, choose the action with
            the highest Q-value for the current state.
        """

        if random.random() < self.epsilon:
            return random.choice(self.actions)

        q_values = self.q_table[state]
        max_q = max(q_values.values())

        # Tie-breaking among actions with the same max Q-value
        best_actions = [
            action for action, value in q_values.items()
            if value == max_q
        ]

        return random.choice(best_actions)

    def update(self, state, action, reward, next_state, done):
        """
        Q-learning update rule:

        Q(s,a) <- Q(s,a) + alpha *
                  [reward + gamma * max_a' Q(s',a') - Q(s,a)]

        If next state is terminal, future value is 0.
        """

        old_q = self.q_table[state][action]

        if done:
            next_max_q = 0.0
        else:
            next_max_q = max(self.q_table[next_state].values())

        target = reward + self.gamma * next_max_q

        new_q = old_q + self.alpha * (target - old_q)

        self.q_table[state][action] = new_q

    def decay_epsilon(self):
        """Reduce epsilon after every episode."""
        self.epsilon = max(
            self.min_epsilon,
            self.epsilon * self.epsilon_decay
        )

    def get_policy(self):
        """Return best action for every state."""
        policy = {}

        for state in self.states:
            q_values = self.q_table[state]
            best_action = max(q_values, key=q_values.get)
            policy[state] = best_action

        return policy

    def get_state_values(self):
        """
        Convert Q-table to state-value table:
        V(s) = max_a Q(s,a)
        """
        values = {}

        for state in self.states:
            values[state] = max(self.q_table[state].values())

        return values


# ============================================================
# 4. Training function
# ============================================================

def train_agent(
    alpha=1.0,
    gamma=0.95,
    epsilon=0.20,
    max_episodes=100,
    max_steps_per_episode=10000,
    stop_average_reward=10,
    average_window=30,
    verbose=True
):
    """
    Train a Q-learning agent.

    max_steps_per_episode is set very high to approximate "unlimited paths".
    A safety limit is still needed to prevent infinite loops during early
    random exploration.
    """

    env = GridWorld()
    states = env.get_all_states()

    agent = QLearningAgent(
        states=states,
        actions=ACTIONS,
        alpha=alpha,
        gamma=gamma,
        epsilon=epsilon
    )

    episode_rewards = []
    episode_steps = []

    for episode in range(1, max_episodes + 1):
        state = env.reset()
        total_reward = 0
        done = False

        for step in range(1, max_steps_per_episode + 1):
            action = agent.choose_action(state)

            next_state, reward, done = env.step(action)

            agent.update(state, action, reward, next_state, done)

            state = next_state
            total_reward += reward

            if done:
                break

        agent.decay_epsilon()

        episode_rewards.append(total_reward)
        episode_steps.append(step)

        # Calculate average reward over last 30 episodes
        if len(episode_rewards) >= average_window:
            recent_average = np.mean(episode_rewards[-average_window:])
        else:
            recent_average = np.mean(episode_rewards)

        if verbose:
            print(
                f"Episode {episode:3d} | "
                f"Reward: {total_reward:6.2f} | "
                f"Steps: {step:5d} | "
                f"Average Reward: {recent_average:6.2f} | "
                f"Epsilon: {agent.epsilon:.3f}"
            )

        # Early stopping condition
        if (
            len(episode_rewards) >= average_window
            and recent_average > stop_average_reward
        ):
            print(
                f"\nEarly stopping at episode {episode}: "
                f"average reward over last {average_window} episodes "
                f"is {recent_average:.2f}"
            )
            break

    return env, agent, episode_rewards, episode_steps


# ============================================================
# 5. Display Q-table and value table
# ============================================================

def print_q_table(agent):
    """Print Q-table in readable format."""

    print("\n==================== Q-TABLE ====================")
    print("State\t\tNorth\t\tSouth\t\tEast\t\tWest")

    for state in sorted(agent.q_table.keys()):
        q_values = agent.q_table[state]
        print(
            f"{state}\t"
            f"{q_values[1]:8.2f}\t"
            f"{q_values[2]:8.2f}\t"
            f"{q_values[3]:8.2f}\t"
            f"{q_values[4]:8.2f}"
        )


def print_value_table(agent):
    """Print V(s) = max_a Q(s,a)."""

    values = agent.get_state_values()

    print("\n================ STATE-VALUE TABLE ================")

    for row in range(1, GRID_ROWS + 1):
        row_values = []

        for col in range(1, GRID_COLS + 1):
            state = (row, col)

            if state in OBSTACLES:
                row_values.append("  ####  ")
            elif state == TERMINAL_STATE:
                row_values.append("  +10   ")
            else:
                row_values.append(f"{values.get(state, 0):7.2f}")

        print(" | ".join(row_values))


# ============================================================
# 6. Visualisation
# ============================================================

def visualise_state_values(env, agent, title="Learned State Values"):
    """
    Visualise V(s) = max_a Q(s,a) in each grid cell.
    Obstacles are black.
    Terminal state is blue.
    Start state is red.
    Jump cells are highlighted.
    """

    values = agent.get_state_values()

    fig, ax = plt.subplots(figsize=(7, 7))

    # Draw grid cells
    for row in range(1, GRID_ROWS + 1):
        for col in range(1, GRID_COLS + 1):
            state = (row, col)

            # Convert to plotting coordinates
            x = col - 1
            y = GRID_ROWS - row

            if state in OBSTACLES:
                face_color = "black"
                text_color = "white"
                label = "Obstacle"
            elif state == TERMINAL_STATE:
                face_color = "lightskyblue"
                text_color = "black"
                label = f"Terminal\n+10"
            elif state == START_STATE:
                face_color = "lightcoral"
                text_color = "black"
                label = f"Start\n{values.get(state, 0):.2f}"
            elif state == JUMP_FROM:
                face_color = "gold"
                text_color = "black"
                label = f"Jump from\n{values.get(state, 0):.2f}"
            elif state == JUMP_TO:
                face_color = "palegreen"
                text_color = "black"
                label = f"Jump to\n{values.get(state, 0):.2f}"
            else:
                face_color = "white"
                text_color = "black"
                label = f"{values.get(state, 0):.2f}"

            rectangle = plt.Rectangle(
                (x, y),
                1,
                1,
                facecolor=face_color,
                edgecolor="black"
            )

            ax.add_patch(rectangle)

            ax.text(
                x + 0.5,
                y + 0.5,
                label,
                ha="center",
                va="center",
                fontsize=9,
                color=text_color
            )

    ax.set_xlim(0, GRID_COLS)
    ax.set_ylim(0, GRID_ROWS)

    ax.set_xticks(np.arange(0.5, GRID_COLS + 0.5))
    ax.set_yticks(np.arange(0.5, GRID_ROWS + 0.5))

    ax.set_xticklabels([str(i) for i in range(1, GRID_COLS + 1)])
    ax.set_yticklabels([str(i) for i in range(GRID_ROWS, 0, -1)])

    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    ax.set_title(title)

    ax.set_aspect("equal")
    plt.tight_layout()
    plt.show()


def visualise_training_rewards(episode_rewards):
    """Plot cumulative reward per episode."""

    plt.figure(figsize=(8, 4))
    plt.plot(episode_rewards, marker="o")
    plt.xlabel("Episode")
    plt.ylabel("Cumulative Reward")
    plt.title("Training Reward per Episode")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# ============================================================
# 7. Run experiments with different learning rates
# ============================================================

def run_learning_rate_experiments():
    """
    Task (c):
    Run the Q-learning agent with learning rate alpha = 1
    and other values between [0, 1].
    """

    learning_rates = [1.0, 0.75, 0.50, 0.25, 0.10]

    results = {}

    for alpha in learning_rates:
        print("\n" + "=" * 70)
        print(f"Training Q-learning agent with learning rate alpha = {alpha}")
        print("=" * 70)

        env, agent, rewards, steps = train_agent(
            alpha=alpha,
            gamma=0.95,
            epsilon=0.20,
            max_episodes=100,
            max_steps_per_episode=10000,
            stop_average_reward=10,
            average_window=30,
            verbose=False
        )

        results[alpha] = {
            "agent": agent,
            "rewards": rewards,
            "steps": steps,
            "final_average_reward": np.mean(rewards[-30:])
            if len(rewards) >= 30 else np.mean(rewards)
        }

        print(
            f"Alpha: {alpha} | "
            f"Episodes completed: {len(rewards)} | "
            f"Final average reward: {results[alpha]['final_average_reward']:.2f}"
        )

    print("\n============ LEARNING RATE COMPARISON ============")
    for alpha, result in results.items():
        print(
            f"alpha={alpha:4.2f} | "
            f"episodes={len(result['rewards']):3d} | "
            f"average reward={result['final_average_reward']:7.2f}"
        )

    return results


# ============================================================
# 8. Main program
# ============================================================

if __name__ == "__main__":

    # Fix random seed for reproducibility
    random.seed(0)
    np.random.seed(0)

    # ------------------------------------------------------------
    # Train one main Q-learning agent
    # ------------------------------------------------------------
    env, agent, rewards, steps = train_agent(
        alpha=1.0,
        gamma=0.95,
        epsilon=0.20,
        max_episodes=100,
        max_steps_per_episode=10000,
        stop_average_reward=10,
        average_window=30,
        verbose=True
    )

    # Print learned Q-table and state-value table
    print_q_table(agent)
    print_value_table(agent)

    # Visualise training performance and final state values
    visualise_training_rewards(rewards)
    visualise_state_values(env, agent, title="Q-learning Grid World State Values")

    # ------------------------------------------------------------
    # Run additional learning-rate experiments for coursework task c
    # ------------------------------------------------------------
    experiment_results = run_learning_rate_experiments()