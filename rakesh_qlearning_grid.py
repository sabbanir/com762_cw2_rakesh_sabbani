import numpy as np

# Grid setup
BOARD_ROWS = 5
BOARD_COLS = 5

START = (1, 0)
WIN_STATE = (4, 4)

JUMP_FROM = (1, 3)
JUMP_TO = (3, 3)

# ✅ Updated obstacles
OBSTACLES = [(2, 2), (3, 2), (2, 3), (2, 4)]

ACTIONS = ["North", "South", "East", "West"]


class State:
    def __init__(self, state=START):
        self.state = state
        self.isEnd = False

    def giveReward(self):
        if self.state == WIN_STATE:
            return 10
        elif self.state == JUMP_FROM:
            return 5
        else:
            return -1

    def isEndFunc(self):
        if self.state == WIN_STATE:
            self.isEnd = True

    def nxtPosition(self, action):
        # special jump
        if self.state == JUMP_FROM:
            return JUMP_TO

        if action == "North":
            nxtState = (self.state[0] - 1, self.state[1])
        elif action == "South":
            nxtState = (self.state[0] + 1, self.state[1])
        elif action == "East":
            nxtState = (self.state[0], self.state[1] + 1)
        else:  # West
            nxtState = (self.state[0], self.state[1] - 1)

        # boundary + obstacle check
        if (0 <= nxtState[0] < BOARD_ROWS and
            0 <= nxtState[1] < BOARD_COLS and
            nxtState not in OBSTACLES):
            return nxtState

        return self.state


class Agent:
    def __init__(self):
        self.lr = 0.2
        self.gamma = 0.9
        self.exp_rate = 0.05

        # Q-table
        self.Q = {}
        for i in range(BOARD_ROWS):
            for j in range(BOARD_COLS):
                self.Q[(i, j)] = {}
                for a in ACTIONS:
                    self.Q[(i, j)][a] = 0

        self.State = State()

    def chooseAction(self):
        if np.random.uniform(0, 1) < self.exp_rate:
            return np.random.choice(ACTIONS)
        else:
            return max(self.Q[self.State.state], key=self.Q[self.State.state].get)

    def takeAction(self, action):
        next_state = self.State.nxtPosition(action)
        return State(state=next_state)

    def reset(self):
        self.State = State()

    def play(self, episodes=1000):
        for _ in range(episodes):
            self.reset()

            while True:
                action = self.chooseAction()
                current_state = self.State.state

                next_state_obj = self.takeAction(action)
                next_state = next_state_obj.state

                reward = next_state_obj.giveReward()

                # Q-learning update
                max_next_Q = max(self.Q[next_state].values())

                self.Q[current_state][action] += self.lr * (
                    reward + self.gamma * max_next_Q - self.Q[current_state][action]
                )

                self.State = next_state_obj
                self.State.isEndFunc()

                if self.State.isEnd:
                    break

    # ---------------------------
    # Visualization
    # ---------------------------

    def getStateValues(self):
        return {s: max(self.Q[s].values()) for s in self.Q}

    def showRewards(self):
        print("\nReward Map:\n")
        for i in range(BOARD_ROWS):
            print("-----------------------------")
            row = "| "
            for j in range(BOARD_COLS):
                s = (i, j)

                if s in OBSTACLES:
                    row += " X  | "
                elif s == WIN_STATE:
                    row += "+10 | "
                elif s == JUMP_TO:
                    row += "+5  | "
                else:
                    row += "-1  | "
            print(row)
        print("-----------------------------")

    def showValues(self):
        print("\nState Values:\n")
        V = self.getStateValues()

        for i in range(BOARD_ROWS):
            print("------------------------------------------------")
            row = "| "
            for j in range(BOARD_COLS):
                val = round(V[(i, j)], 2)
                row += str(val).ljust(6) + " | "
            print(row)
        print("------------------------------------------------")

    def showPolicy(self):
        print("\nOptimal Policy:\n")

        symbols = {
            "North": "↑",
            "South": "↓",
            "East": "→",
            "West": "←"
        }

        for i in range(BOARD_ROWS):
            print("-----------------------------")
            row = "| "
            for j in range(BOARD_COLS):
                s = (i, j)

                if s in OBSTACLES:
                    row += " X  | "
                elif s == WIN_STATE:
                    row += " G  | "
                elif s == JUMP_FROM:
                    row += " J  | "
                else:
                    best_action = max(self.Q[s], key=self.Q[s].get)
                    row += f" {symbols[best_action]}  | "
            print(row)
        print("-----------------------------")


# ---------------------------
# RUN
# ---------------------------
if __name__ == "__main__":
    agent = Agent()
    agent.play(1000)

    agent.showRewards()
    agent.showValues()
    agent.showPolicy()