"""
Q-learning agent for the 5-by-5 Basic Grid World coursework problem.

Tasks covered:
    (a) Explains exploration and exploitation.
    (b) Formulates policy, environment, state/observation, actions, rewards.
    (c) Builds Q-tables and compares learning-rate values in [0, 1].
    (d) Uses epsilon-greedy exploration.
    (e) Trains for up to 100 episodes with an early stopping rule.
    (f) Visualises learned state values using the grid layout.

Run:
    python q_learning_grid_world.py
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
from typing import Dict, List, Tuple

import numpy as np

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    Image = ImageDraw = ImageFont = None


State = Tuple[int, int]  # 1-based grid coordinate: (row, column)


@dataclass(frozen=True)
class StepResult:
    next_state: State
    reward: float
    done: bool
    event: str


class GridWorld:
    """Deterministic 5-by-5 grid world with obstacles and a special jump."""

    ACTIONS: Dict[int, Tuple[str, Tuple[int, int]]] = {
        1: ("North", (-1, 0)),
        2: ("South", (1, 0)),
        3: ("East", (0, 1)),
        4: ("West", (0, -1)),
    }

    def __init__(self, stop_on_jump_end: bool = False) -> None:
        self.rows = 5
        self.cols = 5
        self.start_state: State = (2, 1)
        self.terminal_state: State = (5, 5)
        self.jump_from: State = (2, 4)
        self.jump_to: State = (4, 4)
        self.obstacles = {(3, 3), (3, 4), (3, 5), (4, 3)}
        self.stop_on_jump_end = stop_on_jump_end
        self.state = self.start_state

        self.states: List[State] = [
            (r, c)
            for r in range(1, self.rows + 1)
            for c in range(1, self.cols + 1)
            if (r, c) not in self.obstacles
        ]
        self.state_to_index = {state: idx for idx, state in enumerate(self.states)}

    def reset(self) -> State:
        self.state = self.start_state
        return self.state

    def valid_state(self, state: State) -> bool:
        row, col = state
        return (
            1 <= row <= self.rows
            and 1 <= col <= self.cols
            and state not in self.obstacles
        )

    def step(self, action: int) -> StepResult:
        """Apply action and return next state, reward and episode status."""
        if self.state == self.terminal_state:
            return StepResult(self.state, 0.0, True, "already_terminal")

        if self.state == self.jump_from:
            self.state = self.jump_to
            return StepResult(
                next_state=self.state,
                reward=5.0,
                done=self.stop_on_jump_end,
                event="jump",
            )

        if action not in self.ACTIONS:
            raise ValueError(f"Unknown action {action}. Use 1=N, 2=S, 3=E, 4=W.")

        _, (dr, dc) = self.ACTIONS[action]
        row, col = self.state
        candidate = (row + dr, col + dc)

        if not self.valid_state(candidate):
            candidate = self.state

        self.state = candidate

        if self.state == self.terminal_state:
            return StepResult(self.state, 10.0, True, "terminal")

        return StepResult(self.state, -1.0, False, "move")


class QLearningAgent:
    """Tabular Q-learning agent with epsilon-greedy exploration."""

    def __init__(
        self,
        env: GridWorld,
        learning_rate: float = 1.0,
        discount_factor: float = 0.95,
        epsilon: float = 0.25,
        epsilon_decay: float = 0.98,
        min_epsilon: float = 0.02,
        seed: int = 7,
    ) -> None:
        self.env = env
        self.alpha = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        self.rng = random.Random(seed)
        self.q_table = np.zeros((len(env.states), len(env.ACTIONS)), dtype=float)

    def choose_action(self, state: State, training: bool = True) -> int:
        """Epsilon-greedy policy: explore randomly, otherwise exploit best Q."""
        if training and self.rng.random() < self.epsilon:
            return self.rng.choice(list(self.env.ACTIONS.keys()))

        state_index = self.env.state_to_index[state]
        best_action_index = int(np.argmax(self.q_table[state_index]))
        return best_action_index + 1

    def update(self, state: State, action: int, reward: float, next_state: State) -> None:
        """Q-learning update rule."""
        state_index = self.env.state_to_index[state]
        next_state_index = self.env.state_to_index[next_state]
        action_index = action - 1

        old_q = self.q_table[state_index, action_index]
        best_next_q = float(np.max(self.q_table[next_state_index]))
        target = reward + self.gamma * best_next_q
        self.q_table[state_index, action_index] = old_q + self.alpha * (target - old_q)

    def train(
        self,
        episodes: int = 100,
        max_steps_per_episode: int = 10_000,
        early_stop_average: float = 10.0,
        early_stop_window: int = 30,
    ) -> List[float]:
        """Train up to 100 episodes, stopping if recent average reward is high."""
        episode_rewards: List[float] = []

        for episode in range(1, episodes + 1):
            state = self.env.reset()
            cumulative_reward = 0.0

            for _ in range(max_steps_per_episode):
                action = self.choose_action(state, training=True)
                result = self.env.step(action)
                self.update(state, action, result.reward, result.next_state)

                cumulative_reward += result.reward
                state = result.next_state

                if result.done:
                    break

            episode_rewards.append(cumulative_reward)
            self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

            if len(episode_rewards) >= early_stop_window:
                recent_average = float(np.mean(episode_rewards[-early_stop_window:]))
                if recent_average > early_stop_average:
                    print(
                        f"Early stop at episode {episode}: "
                        f"average reward over last {early_stop_window} episodes = "
                        f"{recent_average:.2f}"
                    )
                    break

        return episode_rewards

    def state_values(self) -> np.ndarray:
        """Convert Q-table to V(s) = max_a Q(s,a) for each grid cell."""
        values = np.full((self.env.rows, self.env.cols), np.nan)
        for state, state_index in self.env.state_to_index.items():
            row, col = state
            values[row - 1, col - 1] = float(np.max(self.q_table[state_index]))
        return values

    def greedy_path(self, max_steps: int = 50) -> List[State]:
        """Follow the learned greedy policy from start until termination."""
        state = self.env.reset()
        path = [state]

        for _ in range(max_steps):
            action = self.choose_action(state, training=False)
            result = self.env.step(action)
            path.append(result.next_state)
            state = result.next_state
            if result.done:
                break

        return path


def print_task_notes() -> None:
    print("\n(a) Exploration and exploitation")
    print(
        "The agent must explore by trying different moves, including moves that may "
        "initially look poor, so that it discovers the jump and the route around "
        "obstacles. It exploits by choosing the action with the largest current "
        "Q-value once useful experience has been learned. Epsilon-greedy control "
        "balances both: with probability epsilon the agent explores randomly, and "
        "otherwise it exploits the best-known action."
    )

    print("\n(b) Grid world formulation")
    print(
        "Environment: a deterministic 5x5 bounded grid. Observation/state: the "
        "agent's current cell (row, column). Actions: 1=North, 2=South, 3=East, "
        "4=West. Policy: a mapping from each state to an action, derived from the "
        "Q-table. Rewards: +10 for [5,5], +5 for the jump [2,4]->[4,4], and -1 "
        "for other valid, blocked, or border actions. Obstacles cannot be entered."
    )


def print_q_table(agent: QLearningAgent) -> None:
    headers = "State       North      South       East       West"
    print(headers)
    print("-" * len(headers))
    for state, index in agent.env.state_to_index.items():
        q_values = agent.q_table[index]
        print(
            f"{str(state):<9}"
            f"{q_values[0]:>8.2f}"
            f"{q_values[1]:>11.2f}"
            f"{q_values[2]:>11.2f}"
            f"{q_values[3]:>11.2f}"
        )


def print_value_grid(env: GridWorld, values: np.ndarray) -> None:
    print("\nState-value grid V(s) = max Q(s,a)")
    for row in range(1, env.rows + 1):
        cells = []
        for col in range(1, env.cols + 1):
            state = (row, col)
            if state in env.obstacles:
                cells.append("  #### ")
            elif state == env.terminal_state:
                cells.append(f"{values[row - 1, col - 1]:6.2f}T")
            elif state == env.jump_from:
                cells.append(f"{values[row - 1, col - 1]:6.2f}J")
            else:
                cells.append(f"{values[row - 1, col - 1]:7.2f}")
        print(" ".join(cells))


def visualise_values(
    env: GridWorld,
    values: np.ndarray,
    title: str,
    output_path: str = "grid_world_state_values.png",
) -> None:
    if plt is None:
        save_value_grid_png(env, values, title, output_path)
        return

    display_values = np.nan_to_num(values, nan=0.0)
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(display_values, cmap="YlGnBu")

    for row in range(env.rows):
        for col in range(env.cols):
            state = (row + 1, col + 1)
            if state in env.obstacles:
                ax.add_patch(plt.Rectangle((col - 0.5, row - 0.5), 1, 1, color="black"))
                label = "BLOCK"
                color = "white"
            elif state == env.start_state:
                label = f"S\n{values[row, col]:.1f}"
                color = "black"
            elif state == env.terminal_state:
                label = f"T\n{values[row, col]:.1f}"
                color = "black"
            elif state == env.jump_from:
                label = f"J\n{values[row, col]:.1f}"
                color = "black"
            elif state == env.jump_to:
                label = f"END\n{values[row, col]:.1f}"
                color = "black"
            else:
                label = f"{values[row, col]:.1f}"
                color = "black"
            ax.text(col, row, label, ha="center", va="center", color=color, fontsize=9)

    ax.set_xticks(np.arange(env.cols))
    ax.set_yticks(np.arange(env.rows))
    ax.set_xticklabels(np.arange(1, env.cols + 1))
    ax.set_yticklabels(np.arange(1, env.rows + 1))
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    ax.set_title(title)

    ax.set_xticks(np.arange(-0.5, env.cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, env.rows, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", bottom=False, left=False)
    fig.colorbar(image, ax=ax, label="State value")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    print(f"\nSaved visualisation to {Path(output_path).resolve()}")
    plt.show()


def save_value_grid_png(
    env: GridWorld,
    values: np.ndarray,
    title: str,
    output_path: str,
) -> None:
    """Pillow fallback so task (f) still creates a visual board without matplotlib."""
    if Image is None:
        print("\nNeither matplotlib nor Pillow is installed, so only the text grid is shown.")
        return

    cell = 105
    margin_x = 70
    margin_y = 95
    width = margin_x * 2 + env.cols * cell
    height = margin_y + 55 + env.rows * cell
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)

    try:
        title_font = ImageFont.truetype("arial.ttf", 22)
        cell_font = ImageFont.truetype("arial.ttf", 18)
        small_font = ImageFont.truetype("arial.ttf", 14)
    except OSError:
        title_font = cell_font = small_font = ImageFont.load_default()

    draw.text((margin_x, 25), title, fill="black", font=title_font)
    draw.text((margin_x, 58), "S=start, J=jump start, END=jump end, T=terminal", fill="black", font=small_font)

    finite_values = values[np.isfinite(values)]
    min_value = float(np.min(finite_values))
    max_value = float(np.max(finite_values))

    def cell_color(value: float) -> Tuple[int, int, int]:
        if max_value == min_value:
            ratio = 0.5
        else:
            ratio = (value - min_value) / (max_value - min_value)
        low = np.array([245, 247, 250])
        high = np.array([88, 166, 255])
        rgb = low + ratio * (high - low)
        return tuple(int(channel) for channel in rgb)

    for row in range(1, env.rows + 1):
        for col in range(1, env.cols + 1):
            x0 = margin_x + (col - 1) * cell
            y0 = margin_y + (row - 1) * cell
            x1 = x0 + cell
            y1 = y0 + cell
            state = (row, col)

            if state in env.obstacles:
                fill = "black"
                text = "BLOCK"
                text_fill = "white"
            else:
                value = values[row - 1, col - 1]
                fill = cell_color(float(value))
                marker = ""
                if state == env.start_state:
                    marker = "S"
                elif state == env.terminal_state:
                    marker = "T"
                elif state == env.jump_from:
                    marker = "J"
                elif state == env.jump_to:
                    marker = "END"
                text = f"{marker}\n{value:.1f}" if marker else f"{value:.1f}"
                text_fill = "black"

            draw.rectangle((x0, y0, x1, y1), fill=fill, outline="white", width=3)
            bbox = draw.multiline_textbbox((0, 0), text, font=cell_font, spacing=4)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            draw.multiline_text(
                (x0 + (cell - tw) / 2, y0 + (cell - th) / 2),
                text,
                fill=text_fill,
                font=cell_font,
                align="center",
                spacing=4,
            )

    image.save(output_path)
    print(f"\nSaved visualisation to {Path(output_path).resolve()}")


def run_learning_rate_experiments() -> QLearningAgent:
    print_task_notes()

    learning_rates = [1.0, 0.75, 0.5, 0.25, 0.1]
    best_agent = None
    best_recent_average = -float("inf")

    print("\n(c)-(e) Training results for different learning rates")
    for alpha in learning_rates:
        env = GridWorld(stop_on_jump_end=False)
        agent = QLearningAgent(
            env=env,
            learning_rate=alpha,
            discount_factor=0.95,
            epsilon=0.30,
            epsilon_decay=0.97,
            min_epsilon=0.02,
            seed=7,
        )
        rewards = agent.train(episodes=100)
        recent_average = float(np.mean(rewards[-30:])) if len(rewards) >= 30 else float(np.mean(rewards))
        print(
            f"alpha={alpha:<4} | episodes={len(rewards):<3} | "
            f"last reward={rewards[-1]:>6.2f} | recent average={recent_average:>6.2f}"
        )

        if recent_average > best_recent_average:
            best_recent_average = recent_average
            best_agent = agent

    assert best_agent is not None
    return best_agent


def main() -> None:
    np.set_printoptions(precision=2, suppress=True)
    best_agent = run_learning_rate_experiments()

    print("\nBest learned Q-table")
    print_q_table(best_agent)

    values = best_agent.state_values()
    print_value_grid(best_agent.env, values)

    path = best_agent.greedy_path()
    print("\nGreedy path from start using learned policy:")
    print(" -> ".join(str(state) for state in path))

    visualise_values(
        best_agent.env,
        values,
        title="Q-learning State Values for 5x5 Grid World",
    )


if __name__ == "__main__":
    main()




