import numpy as np


class GridWorldEnv:
    def __init__(self):
        self.height = 5
        self.width = 5

        self.start_state = (1, 0)
        self.goal_state = (4, 4)

        self.jump_start = (1, 3)
        self.jump_end = (3, 3)

        self.obstacles = [(2, 2), (2, 3), (2, 4), (3, 2)]

        # 0=North, 1=South, 2=East, 3=West
        self.actions = [0, 1, 2, 3]

    def step(self, state, action):
        r, c = state

        # Special jump (NOT terminal)
        if state == self.jump_start:
            return self.jump_end, 5, False

        if action == 0:  # North
            nr, nc = max(r - 1, 0), c
        elif action == 1:  # South
            nr, nc = min(r + 1, self.height - 1), c
        elif action == 2:  # East
            nr, nc = r, min(c + 1, self.width - 1)
        else:  # West
            nr, nc = r, max(c - 1, 0)

        if (nr, nc) in self.obstacles:
            nr, nc = r, c

        if (nr, nc) == self.goal_state:
            return (nr, nc), 10, True

        return (nr, nc), -1, False


def run_q_learning():
    env = GridWorldEnv()

    # Q-table: 5x5 states, 4 actions
    q_table = np.zeros((5, 5, 4))
    v_table = np.zeros((5, 5))

    alpha = 0.3
    gamma = 0.9
    epsilon = 0.5

    episodes = 500
    reward_history = []

    for ep in range(episodes):
        state = env.start_state
        total_reward = 0

        while True:
            # epsilon-greedy
            if np.random.rand() < epsilon:
                action = np.random.choice(env.actions)
            else:
                action = np.argmax(q_table[state[0], state[1]])

            next_state, reward, done = env.step(state, action)

            r, c = state
            nr, nc = next_state

            # Q-learning update
            q_table[r, c, action] += alpha * (
                reward + gamma * np.max(q_table[nr, nc]) - q_table[r, c, action]
            )

            # derive V from Q
            v_table[r, c] = np.max(q_table[r, c])

            state = next_state
            total_reward += reward

            if done:
                break

        reward_history.append(total_reward)

        # epsilon decay
        epsilon *= 0.995

        # convergence check (fixed)
        if len(reward_history) >= 30:
            avg_reward = np.mean(reward_history[-30:])
            if avg_reward > 6:   # realistic threshold
                print(f"Converged at episode {ep}, avg reward = {avg_reward:.2f}")
                break

    print("\nFinal Value Table:")
    for i in range(5):
        print("-------------------------------------------")
        row = ""
        for j in range(5):
            if (i, j) in env.obstacles:
                row += " X ".ljust(8)
            else:
                row += str(round(v_table[i, j], 2)).ljust(8)
        print(row)

    return q_table, v_table


if __name__ == "__main__":
    run_q_learning()