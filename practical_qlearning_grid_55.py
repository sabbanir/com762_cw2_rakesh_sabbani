import numpy as np

BOARD_ROWS = 5
BOARD_COLS = 5

START = (1, 0)
GOAL = (4, 4)
JUMP_FROM = (1, 3)
JUMP_TO = (3, 3)

OBSTACLES = [(2, 2), (3, 2), (2, 3), (2, 4)]

ACTIONS = ['North', 'South', 'East', 'West']


class State:
    def __init__(self, state=START):
        self.state = state
        self.isEnd = False

    def isEndFunc(self):
        if self.state == GOAL:
            self.isEnd = True

    def nxtPosition(self, action):
        if self.state == JUMP_FROM:
            return JUMP_TO

        r, c = self.state

        if action == "North":
            r -= 1
        elif action == "South":
            r += 1
        elif action == "East":
            c += 1
        elif action == "West":
            c -= 1

        nxt = (r, c)

        if r < 0 or r >= BOARD_ROWS or c < 0 or c >= BOARD_COLS:
            return self.state

        if nxt in OBSTACLES:
            return self.state

        return nxt


class Agent:
    def __init__(self):
        self.actions = ACTIONS
        self.lr = 0.2
        self.gamma = 0.9
        self.exp_rate = 0.2

        self.Q = {(i, j): {a: 0 for a in ACTIONS}
                  for i in range(BOARD_ROWS)
                  for j in range(BOARD_COLS)}

        self.V = {(i, j): 0 for i in range(BOARD_ROWS)
                                for j in range(BOARD_COLS)}

        self.reset()

    def reset(self):
        self.State = State()

    def chooseAction(self):
        if np.random.uniform(0, 1) < self.exp_rate:
            return np.random.choice(self.actions)

        # tie-breaking fix
        state_actions = self.Q[self.State.state]
        max_val = max(state_actions.values())
        best_actions = [a for a in state_actions if state_actions[a] == max_val]
        return np.random.choice(best_actions)

    def getReward(self, current, next_state):
        if current == JUMP_FROM and next_state == JUMP_TO:
            return 5
        elif next_state == GOAL:
            return 10
        else:
            return -1

    def play(self, episodes=1000):
        rewards = []

        for ep in range(episodes):
            self.reset()
            total_reward = 0

            while True:
                current = self.State.state
                action = self.chooseAction()

                next_pos = self.State.nxtPosition(action)
                reward = self.getReward(current, next_pos)

                total_reward += reward

                # Q-learning
                max_q_next = max(self.Q[next_pos].values())

                self.Q[current][action] += self.lr * (
                    reward + self.gamma * max_q_next - self.Q[current][action]
                )

                # # V update
                # self.V[current] += self.lr * (
                #     self.V[next_pos] - self.V[current]
                # )

                self.State = State(next_pos)
                self.State.isEndFunc()

                if self.State.isEnd:
                    self.V[next_pos] = 10
                    break

            rewards.append(total_reward)

            # decay exploration
            self.exp_rate = max(0.01, self.exp_rate * 0.995)

            if (ep + 1) % 100 == 0:
                print(f"Episode {ep+1}, Reward: {total_reward}")

        return rewards

    def showValues(self):
        print("\nState Values (V-table):")
        for i in range(BOARD_ROWS):
            print('-----------------------------------------')
            row = '| '
            for j in range(BOARD_COLS):
                if (i, j) in OBSTACLES:
                    row += ' X '.ljust(6) + '| '
                else:
                    val = round(self.V[(i, j)], 2)
                    row += str(val).ljust(6) + '| '
            print(row)
        print('-----------------------------------------')

    def showQValues(self):
        print("\nState Values (max Q):")
        for i in range(BOARD_ROWS):
            print('-----------------------------------------')
            row = '| '
            for j in range(BOARD_COLS):
                if (i, j) in OBSTACLES:
                    row += ' X '.ljust(6) + '| '
                else:
                    val = round(max(self.Q[(i, j)].values()), 2)
                    row += str(val).ljust(6) + '| '
            print(row)
        print('-----------------------------------------')

    def showPolicy(self):
        print("\nOptimal Policy:")
        arrows = {'North': '↑', 'South': '↓', 'East': '→', 'West': '←'}

        for i in range(BOARD_ROWS):
            print('-----------------------------------------')
            row = '| '
            for j in range(BOARD_COLS):
                if (i, j) == GOAL:
                    row += ' G '.ljust(6) + '| '
                elif (i, j) in OBSTACLES:
                    row += ' X '.ljust(6) + '| '
                else:
                    best_action = max(self.Q[(i, j)], key=self.Q[(i, j)].get)
                    row += arrows[best_action].ljust(6) + '| '
            print(row)
        print('-----------------------------------------')


if __name__ == "__main__":
    agent = Agent()
    agent.play(2000)

    agent.showValues()
    agent.showQValues()
    agent.showPolicy()