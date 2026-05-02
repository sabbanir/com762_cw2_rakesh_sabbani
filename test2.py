import numpy as np

# Grid settings
BOARD_ROWS = 5
BOARD_COLS = 5

START = (1, 0)        # [2,1] in 1-based indexing
TERMINAL = (4, 4)     # [5,5]
JUMP_FROM = (1, 3)    # [2,4]
JUMP_TO = (3, 3)      # [4,4]

# Obstacles (edit if needed)
OBSTACLES = [(2, 2), (3, 2), (2, 3), (2, 4)]

ACTIONS = ["up", "down", "left", "right"]


class State:
    def __init__(self, state=START):
        self.state = state
        self.isEnd = False

    def giveReward(self):
        if self.state == TERMINAL:
            return 10
        elif self.state == JUMP_TO:
            return 5
        else:
            return -1

    def isEndFunc(self):
        if self.state == TERMINAL:
            self.isEnd = True

    def nxtPosition(self, action):
        # Special jump
        if self.state == JUMP_FROM:
            return JUMP_TO

        row, col = self.state

        if action == "up":
            row -= 1
        elif action == "down":
            row += 1
        elif action == "left":
            col -= 1
        elif action == "right":
            col += 1

        # Boundary check
        if (row < 0 or row >= BOARD_ROWS or
            col < 0 or col >= BOARD_COLS or
            (row, col) in OBSTACLES):
            return self.state

        return (row, col)


class Agent:
    def __init__(self):
        self.State = State()
        self.lr = 0.2
        self.exp_rate = 0.3

        # State value table
        self.state_values = {}
        for i in range(BOARD_ROWS):
            for j in range(BOARD_COLS):
                self.state_values[(i, j)] = 0

    def chooseAction(self):
        # epsilon-greedy
        if np.random.uniform(0, 1) <= self.exp_rate:
            return np.random.choice(ACTIONS)

        # greedy
        max_value = -999
        best_action = None

        for action in ACTIONS:
            nxt = self.State.nxtPosition(action)
            value = self.state_values[nxt]

            if value > max_value:
                max_value = value
                best_action = action

        return best_action

    def reset(self):
        self.State = State()

    def play(self, episodes=10):
        for ep in range(episodes):
            self.reset()
            step = 0

            while True:
                step += 1
                action = self.chooseAction()
                nxt_pos = self.State.nxtPosition(action)

                nxt_state = State(nxt_pos)
                reward = nxt_state.giveReward()

                # TD(0) update
                old_value = self.state_values[self.State.state]
                next_value = self.state_values[nxt_pos]

                # self.state_values[self.State.state] += self.lr * (
                #     next_value - old_value
                # )
                # self.state_values[self.State.state] += self.lr * (
                #         reward + next_value - old_value
                # )
                self.gamma = 0.9
                self.state_values[self.State.state] += self.lr * (
                        reward + self.gamma * next_value - old_value
                )

                # move
                self.State = nxt_state
                self.State.isEndFunc()

                if self.State.isEnd:
                    # terminal update
                    self.state_values[self.State.state] = reward
                    break

            print(f"Episode {ep+1} finished in {step} steps")

    def showValues(self):
        print("\nState Values:\n")
        for i in range(BOARD_ROWS):
            print("-------------------------------------------")
            out = "| "
            for j in range(BOARD_COLS):
                val = round(self.state_values[(i, j)], 2)
                out += str(val).ljust(6) + " | "
            print(out)
        print("-------------------------------------------")


if __name__ == "__main__":
    agent = Agent()
    agent.play(100)
    agent.showValues()