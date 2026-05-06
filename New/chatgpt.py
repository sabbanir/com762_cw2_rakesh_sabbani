import numpy as np

# Grid setup
ROWS, COLS = 5, 5

START = (1, 0)
TERMINAL = (4, 4)
JUMP_FROM = (1, 3)
JUMP_TO = (3, 3)
OBSTACLES = {(2, 2), (2, 3), (2, 4), (3, 2)}

ACTIONS = ["up", "down", "right", "left"]
# ACTIONS = ACTION_NAMES = {0: "North", 1: "South", 2: "East", 3: "West"}

# rewards
R_TERMINAL = 10
R_JUMP = 5
R_STEP = -1


def state_to_idx(s):
    return s[0] * COLS + s[1]


class State:
    def __init__(self, state=START):
        self.state = state
        self.isEnd = False

    def giveReward(self):
        if self.state == TERMINAL:
            return R_TERMINAL
        return R_STEP

    def isEndFunc(self):
        if self.state == TERMINAL:
            self.isEnd = True

    def nxtPosition(self, action):
        r, c = self.state

        if action == "up":
            nxt = (r-1, c)
        elif action == "down":
            nxt = (r+1, c)
        elif action == "right":
            nxt = (r, c+1)
        else:
            nxt = (r, c-1)

        # check valid move
        if (0 <= nxt[0] < ROWS and
            0 <= nxt[1] < COLS and
            nxt not in OBSTACLES):

            if nxt == JUMP_FROM:
                return JUMP_TO

            return nxt

        return self.state


class Agent:
    def __init__(self):
        self.State = State()
        self.lr = 0.5
        self.gamma = 0.9
        self.epsilon = 1.0
        self.epsilon_decay = 0.99
        self.epsilon_min = 0.01

        # Q-table (25 states × 4 actions)
        self.Q = np.zeros((ROWS * COLS, len(ACTIONS)))

    def chooseAction(self):
        s = state_to_idx(self.State.state)

        # epsilon-greedy
        if np.random.rand() < self.epsilon:
            return np.random.choice(len(ACTIONS))
        return np.argmax(self.Q[s])

    def takeAction(self, action_idx):
        action = ACTIONS[action_idx]
        nxt = self.State.nxtPosition(action)
        return State(state=nxt)

    def reset(self):
        self.State = State()

    def play(self, episodes=100):
        rewards = []

        for ep in range(episodes):
            self.reset()
            total = 0

            while True:
                s = state_to_idx(self.State.state)

                action = self.chooseAction()
                next_state = self.takeAction(action)

                reward = next_state.giveReward()

                # handle jump reward
                if self.State.nxtPosition(ACTIONS[action]) == JUMP_TO:
                    reward = R_JUMP

                s_ = state_to_idx(next_state.state)

                # Q-learning update
                best_next = np.max(self.Q[s_])
                self.Q[s, action] += self.lr * (
                    reward + self.gamma * best_next - self.Q[s, action]
                )

                self.State = next_state
                total += reward

                self.State.isEndFunc()
                if self.State.isEnd:
                    break

            # decay epsilon
            self.epsilon = max(self.epsilon_min,
                               self.epsilon * self.epsilon_decay)

            rewards.append(total)

            # early stopping
            if len(rewards) >= 30:
                if np.mean(rewards[-30:]) > 10:
                    print(f"Early stop at episode {ep+1}")
                    break

        return rewards

    def showValues(self):
        print("\nState Values (V = max Q):\n")
        values = np.max(self.Q, axis=1).reshape(ROWS, COLS)

        for i in range(ROWS):
            print("-----------------------------")
            for j in range(COLS):
                if (i, j) in OBSTACLES:
                    print("  XXX ", end=" ")
                else:
                    print(f"{values[i,j]:6.2f}", end=" ")
            print()
        print("-----------------------------")

    def showPolicy(self):
        print("\nOptimal Policy:\n")
        arrows = ["↑", "↓", "→", "←"]

        for i in range(ROWS):
            print("-----------------------------")
            for j in range(COLS):
                if (i, j) in OBSTACLES:
                    print("  X  ", end=" ")
                elif (i, j) == TERMINAL:
                    print("  G  ", end=" ")
                else:
                    s = state_to_idx((i, j))
                    best = np.argmax(self.Q[s])
                    print(f"  {arrows[best]}  ", end=" ")
            print()
        print("-----------------------------")


if __name__ == "__main__":
    agent = Agent()
    rewards = agent.play(100)

    agent.showValues()
    agent.showPolicy()