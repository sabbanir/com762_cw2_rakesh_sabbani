import numpy as np

# Grid settings
BOARD_ROWS = 5
BOARD_COLS = 5

START = (1, 0)        # [2,1]
GOAL = (4, 4)         # [5,5]
JUMP_FROM = (1, 3)    # [2,4]
JUMP_TO = (3, 3)      # [4,4]

OBSTACLES = [(2, 2), (2, 3), (2, 4), (3, 2)]

ACTIONS = ["up", "down", "left", "right"]


class State:
    def __init__(self, state=START):
        self.state = state
        self.isEnd = False

    def isEndFunc(self):
        if self.state == GOAL:
            self.isEnd = True

    def nxtPosition(self, action):
        # Special jump
        if self.state == JUMP_FROM:
            return JUMP_TO

        r, c = self.state

        if action == "up":
            r -= 1
        elif action == "down":
            r += 1
        elif action == "left":
            c -= 1
        elif action == "right":
            c += 1

        # boundary + obstacle check
        if (r < 0 or r >= BOARD_ROWS or
            c < 0 or c >= BOARD_COLS or
            (r, c) in OBSTACLES):
            return self.state

        return (r, c)


class Agent:
    def __init__(self):
        self.actions = ACTIONS
        self.State = State()
        self.lr = 0.2
        self.exp_rate = 0.3

        # state value table
        self.state_values = {}
        for i in range(BOARD_ROWS):
            for j in range(BOARD_COLS):
                if (i, j) not in OBSTACLES:
                    self.state_values[(i, j)] = 0

    def chooseAction(self):
        if np.random.uniform(0, 1) <= self.exp_rate:
            return np.random.choice(self.actions)

        # greedy
        max_value = -999
        best_action = None

        for a in self.actions:
            nxt = self.State.nxtPosition(a)
            value = self.state_values.get(nxt, 0)

            if value > max_value:
                max_value = value
                best_action = a

        return best_action

    def getReward(self, current, next_state):
        if current == JUMP_FROM and next_state == JUMP_TO:
            return 5
        elif next_state == GOAL:
            return 10
        else:
            return -1

    def reset(self):
        self.State = State()

    def play(self, episodes=500):
        for ep in range(episodes):
            self.reset()

            while True:
                action = self.chooseAction()
                current_state = self.State.state
                next_state = self.State.nxtPosition(action)

                reward = self.getReward(current_state, next_state)

                # TD(0) update (coursework formula style)
                old_value = self.state_values[current_state]
                next_value = self.state_values.get(next_state, 0)

                self.state_values[current_state] += self.lr * (
                    next_value - old_value
                )

                self.State = State(next_state)
                self.State.isEndFunc()

                if self.State.isEnd:
                    self.state_values[next_state] = 10
                    break

            if (ep + 1) % 50 == 0:
                print(f"Episode {ep+1} complete")

    def showValues(self):
        print("\nState Values:\n")
        for i in range(BOARD_ROWS):
            print("-------------------------------------------")
            row = "| "
            for j in range(BOARD_COLS):
                if (i, j) in OBSTACLES:
                    row += "X".ljust(6) + " | "
                else:
                    val = round(self.state_values.get((i, j), 0), 2)
                    row += str(val).ljust(6) + " | "
            print(row)
        print("-------------------------------------------")


if __name__ == "__main__":
    ag = Agent()
    ag.play(500)
    ag.showValues()