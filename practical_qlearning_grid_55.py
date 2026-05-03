import numpy as np

# ==============================
# Grid Configuration (UPDATED)
# ==============================
BOARD_ROWS = 5
BOARD_COLS = 5

START = (1, 0)        # [2,1]
GOAL = (4, 4)
JUMP_FROM = (1, 3)
JUMP_TO = (3, 3)

OBSTACLES = [(2, 2), (3, 2), (2, 3), (2, 4)]

ACTIONS = ['North', 'South', 'East', 'West']


# ==============================
# ==============================
class State:
    def __init__(self, state=START):
        self.state = state
        self.isEnd = False

    def giveReward(self):
        if self.state == GOAL:
            return 10
        elif self.state == JUMP_TO:
            return 5
        else:
            return -1

    def isEndFunc(self):
        if self.state == GOAL:
            self.isEnd = True

    def nxtPosition(self, action):
        # Special jump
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

        nxtState = (r, c)

        # Boundary check
        if r < 0 or r >= BOARD_ROWS or c < 0 or c >= BOARD_COLS:
            return self.state

        # Obstacle check
        if nxtState in OBSTACLES:
            return self.state

        return nxtState


# ==============================
# Q-Learning Agent
# ==============================
class Agent:

    def __init__(self):
        self.actions = ACTIONS
        self.lr = 0.5
        self.gamma = 0.9
        self.exp_rate = 0.1

        # Q-table
        self.Q = {}
        for i in range(BOARD_ROWS):
            for j in range(BOARD_COLS):
                self.Q[(i, j)] = {a: 0 for a in self.actions}

        self.reset()

    def reset(self):
        self.State = State()

    def chooseAction(self):
        if np.random.uniform(0, 1) <= self.exp_rate:
            return np.random.choice(self.actions)

        # greedy
        state_actions = self.Q[self.State.state]
        return max(state_actions, key=state_actions.get)

    def takeAction(self, action):
        position = self.State.nxtPosition(action)
        return State(state=position)

    def play(self, episodes=100):

        rewards = []

        for ep in range(episodes):
            self.reset()
            total_reward = 0

            while True:
                current_state = self.State.state
                action = self.chooseAction()

                next_state_obj = self.takeAction(action)
                next_state = next_state_obj.state

                reward = next_state_obj.giveReward()
                total_reward += reward

                # Q-learning update
                max_q_next = max(self.Q[next_state].values())

                self.Q[current_state][action] += self.lr * (
                    reward + self.gamma * max_q_next - self.Q[current_state][action]
                )

                self.State = next_state_obj
                self.State.isEndFunc()

                if self.State.isEnd:
                    break

            rewards.append(total_reward)
            print(f"Episode {ep} Reward: {total_reward}")

        return rewards

    def showValues(self):
        print("\nState Values (max Q):")
        for i in range(BOARD_ROWS):
            print('-----------------------------------------')
            out = '| '
            for j in range(BOARD_COLS):
                val = max(self.Q[(i, j)].values())
                out += str(round(val, 2)).ljust(6) + ' | '
            print(out)
        print('-----------------------------------------')

    def showPolicy(self):
        print("\nOptimal Policy:")
        for i in range(BOARD_ROWS):
            print('-----------------------------------------')
            out = '| '
            for j in range(BOARD_COLS):

                if (i, j) == GOAL:
                    out += ' G '.ljust(6) + '| '
                elif (i, j) in OBSTACLES:
                    out += ' X '.ljust(6) + '| '
                else:
                    best_action = max(self.Q[(i, j)], key=self.Q[(i, j)].get)
                    arrows = {
                        'North': '↑',
                        'South': '↓',
                        'East': '→',
                        'West': '←'
                    }
                    out += arrows[best_action].ljust(6) + '| '

            print(out)
        print('-----------------------------------------')


# ==============================
# Run
# ==============================
if __name__ == "__main__":
    ag = Agent()
    rewards = ag.play(100)

    ag.showValues()
    ag.showPolicy()