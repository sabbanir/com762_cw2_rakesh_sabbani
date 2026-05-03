import numpy as np

# global variables
BOARD_ROWS = 5
BOARD_COLS = 5
WIN_STATE = (4, 4)
START = (1, 0)
DETERMINISTIC = True
JUMP_FROM = (1, 3)
JUMP_TO = (3, 3)

# 🚫 blocked cells (obstacles)
BLOCKED_STATES =  [(2, 2), (3, 2), (2, 3), (2, 4)]


class State:
    def __init__(self, state=START):
        self.board = np.zeros([BOARD_ROWS, BOARD_COLS])
        self.START = 0
        self.state = state
        self.isEnd = False
        self.determine = DETERMINISTIC

    def giveReward(self):
        if self.state == WIN_STATE:
            return 10
        elif self.state == JUMP_TO:  # jump landing
            return 5
        else:
            return -1

    def isEndFunc(self):
        if self.state == WIN_STATE:
            self.isEnd = True

    def nxtPosition(self, action):
        """
        action: up, down, left, right
        -------------
        0 | 1 | 2| 3| 4
        1 |
        2 |
        3 |
        4 |
        return next position
        """
        if self.determine:
            if action == "up":
                nxtState = (self.state[0] - 1, self.state[1])
            elif action == "down":
                nxtState = (self.state[0] + 1, self.state[1])
            elif action == "left":
                nxtState = (self.state[0], self.state[1] - 1)
            else:
                nxtState = (self.state[0], self.state[1] + 1)

            # check bounds
            if 0 <= nxtState[0] < BOARD_ROWS and 0 <= nxtState[1] < BOARD_COLS:

                # 🚫 block check
                if nxtState in BLOCKED_STATES:
                    return self.state

                # 🔁 jump condition
                if nxtState == JUMP_FROM:
                    return JUMP_TO

                return nxtState

            return self.state


class Agent:
    def __init__(self):
        self.actions = ["up", "down", "left", "right"]
        self.State = State()
        self.lr = 0.2
        self.gamma = 0.9
        self.exp_rate = 0.3

        # Q-table
        self.Q = {}
        for i in range(BOARD_ROWS):
            for j in range(BOARD_COLS):
                self.Q[(i, j)] = {a: 0 for a in self.actions}

    def chooseAction(self):
        if np.random.uniform(0, 1) <= self.exp_rate:
            return np.random.choice(self.actions)
        else:
            return max(self.Q[self.State.state], key=self.Q[self.State.state].get)

    def takeAction(self, action):
        position = self.State.nxtPosition(action)
        return State(state=position)

    def reset(self):
        self.State = State()

    # def play(self, rounds=10):
    #     for _ in range(rounds):
    #         self.reset()
    #
    #         while not self.State.isEnd:
    #             action = self.chooseAction()
    #             current_state = self.State.state
    #
    #             next_state_obj = self.takeAction(action)
    #             next_state = next_state_obj.state
    #             reward = next_state_obj.giveReward()
    #
    #             # ✅ Q-learning update
    #             self.Q[current_state][action] += self.lr * (
    #                 reward
    #                 + self.gamma * max(self.Q[next_state].values())
    #                 - self.Q[current_state][action]
    #             )
    #
    #             self.State = next_state_obj
    #             self.State.isEndFunc()
    def play(self, rounds=10):
        i = 0
        while i < rounds:
            # to the end of game back propagate reward
            if self.State.isEnd:
                # back propagate
                reward = self.State.giveReward()
                # explicitly assign end state to reward values
                self.state_values[self.State.state] = reward  # this is optional
                print("Game End Reward", reward)
                for s in reversed(self.states):
                    reward = self.state_values[s] + self.lr * (reward - self.state_values[s])
                    self.state_values[s] = round(reward, 3)
                self.reset()
                i += 1
            else:
                action = self.chooseAction()
                # append trace
                self.states.append(self.State.nxtPosition(action))
                print("current position {} action {}".format(self.State.state, action))
                # by taking the action, it reaches the next state
                self.State = self.takeAction(action)
                # mark is end
                self.State.isEndFunc()
                print("nxt state", self.State.state)
                print("---------------------")
    def showValues(self):
        print("\nState Values (max Q per state):\n")
        for i in range(BOARD_ROWS):
            print("----------------------------------")
            out = "| "
            for j in range(BOARD_COLS):
                if (i, j) in BLOCKED_STATES:
                    out += "XXXX  | "
                else:
                    v = max(self.Q[(i, j)].values())
                    out += str(round(v, 2)).ljust(6) + " | "
            print(out)
        print("----------------------------------")


if __name__ == "__main__":
    ag = Agent()
    ag.play(100)
    ag.showValues()