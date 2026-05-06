"""
COM762: Deep Learning and Its Application - Coursework 2
Q-Learning Agent for 5x5 Grid World Environment
==========================================================
Tasks Covered:
  (a) Exploration vs Exploitation
  (b) Policy, Environment, Observation, Action formulation
  (c) Q-Table with various learning rates
  (d) Q-Learning agent with epsilon-greedy exploration
  (e) Training for 100 episodes with early-stop criterion
  (f) Visualisation of state values on the board layout
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize
from matplotlib import cm
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# SECTION (b): Environment, State, Action formulation
# ─────────────────────────────────────────────────────────────
# Grid is 5x5; rows and cols are 1-indexed throughout comments.
# Internally we use 0-indexed (row, col) tuples.
#
# Actions: 0=North, 1=South, 2=East, 3=West
# States  : (row, col), row in [0..4], col in [0..4]
# Terminal: (4, 4)  i.e. cell [5,5] in 1-indexed
# Start   : (1, 0)  i.e. cell [2,1] in 1-indexed
# Jump    : (1, 3) → (3, 3)  i.e. [2,4] → [4,4] in 1-indexed
# Obstacle: (2, 3)  i.e. cell [3,4] in 1-indexed

GRID_ROWS   = 5
GRID_COLS   = 5
N_ACTIONS   = 4          # North, South, East, West

# Key cells (0-indexed)
START      = (1, 0)      # [2,1] in 1-indexed
TERMINAL   = (4, 4)      # [5,5] in 1-indexed
JUMP_FROM  = (1, 3)      # [2,4] in 1-indexed
JUMP_TO    = (3, 3)      # [4,4] in 1-indexed
OBSTACLES  = {(2, 2), (2, 3), (2, 4), (3, 2)}
# 0-indexed: (2,2)=[3,3], (2,3)=[3,4], (2,4)=[3,5], (3,2)=[4,3] in 1-indexed

# Rewards
REWARD_TERMINAL  = +10
REWARD_JUMP      = +5
REWARD_DEFAULT   = -1

# Action index → (Δrow, Δcol)
ACTION_DELTAS = {
    0: (-1,  0),   # North
    1: (+1,  0),   # South
    2: ( 0, +1),   # East
    3: ( 0, -1),   # West
}
ACTION_NAMES = {0: "North", 1: "South", 2: "East", 3: "West"}

N_STATES = GRID_ROWS * GRID_COLS  # 25 states


def state_to_idx(state):
    """Convert (row, col) → flat index 0..24."""
    return state[0] * GRID_COLS + state[1]


def idx_to_state(idx):
    """Convert flat index → (row, col)."""
    return (idx // GRID_COLS, idx % GRID_COLS)


# ─────────────────────────────────────────────────────────────
# SECTION (b): Environment class
# ─────────────────────────────────────────────────────────────
class GridWorldEnv:
    """
    5×5 Grid World environment.

    Observation  : (row, col) tuple (0-indexed)
    Action space : {0:North, 1:South, 2:East, 3:West}
    Policy       : Defined by Q-table (argmax over actions)
    """

    def __init__(self):
        self.reset()

    def reset(self):
        """Reset agent to start position; return initial state."""
        self.state = START
        return self.state

    def step(self, action):
        """
        Apply action; return (next_state, reward, done).

        Special transitions
        ------------------
        • Moving into an obstacle or border → stay in place, -1 reward.
        • Stepping onto JUMP_FROM           → teleport to JUMP_TO, +5 reward.
        • Reaching TERMINAL                 → +10 reward, episode ends.
        • Any other valid move              → -1 reward.
        """
        row, col = self.state
        dr, dc = ACTION_DELTAS[action]
        new_row, new_col = row + dr, col + dc

        # ── Border clipping ──────────────────────────────────
        if not (0 <= new_row < GRID_ROWS and 0 <= new_col < GRID_COLS):
            # Bounce: stay, incur -1
            return self.state, REWARD_DEFAULT, False

        # ── Obstacle collision ───────────────────────────────
        if (new_row, new_col) in OBSTACLES:
            return self.state, REWARD_DEFAULT, False

        # ── Normal move ──────────────────────────────────────
        self.state = (new_row, new_col)

        # ── Jump trigger ─────────────────────────────────────
        if self.state == JUMP_FROM:
            self.state = JUMP_TO
            return self.state, REWARD_JUMP, False

        # ── Terminal check ───────────────────────────────────
        if self.state == TERMINAL:
            return self.state, REWARD_TERMINAL, True

        return self.state, REWARD_DEFAULT, False


# ─────────────────────────────────────────────────────────────
# SECTION (c): Q-Table
# ─────────────────────────────────────────────────────────────
def init_q_table():
    """
    Create a zero-initialised Q-table of shape (N_STATES, N_ACTIONS).
    Rows → states (0..24), Columns → actions (North/South/East/West).
    """
    return np.zeros((N_STATES, N_ACTIONS))


# ─────────────────────────────────────────────────────────────
# SECTION (a) & (d): Q-Learning Agent with epsilon-greedy
# ─────────────────────────────────────────────────────────────
class QLearningAgent:
    """
    Q-Learning agent with epsilon-greedy exploration.

    EXPLORATION vs EXPLOITATION (task a)
    ─────────────────────────────────────
    • Exploration  : Random action (prob ε)   → discover unknown states.
    • Exploitation : Best known action (1-ε)  → maximise expected reward.
    • ε decays over training so the agent shifts from exploring early on
      to exploiting learned knowledge in later episodes.

    Q-Update rule (off-policy Bellman target):
        Q(s, a) ← Q(s, a) + α · [r + γ · max_a' Q(s', a') − Q(s, a)]

    State-value update (task 7 iteration function):
        V(s) ← V(s) + α · [V(s') − V(s)]
    (implemented as V(s) = max_a Q(s, a))
    """

    def __init__(self, alpha=0.5, gamma=0.9,
                 epsilon=1.0, epsilon_min=0.01, epsilon_decay=0.99):
        """
        Parameters
        ----------
        alpha        : Learning rate  ∈ (0, 1]
        gamma        : Discount factor
        epsilon      : Initial exploration rate
        epsilon_min  : Floor for epsilon after decay
        epsilon_decay: Multiplicative decay per episode
        """
        self.alpha         = alpha
        self.gamma         = gamma
        self.epsilon       = epsilon
        self.epsilon_min   = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.q_table       = init_q_table()

    # ── (a) Exploration vs Exploitation ─────────────────────
    def choose_action(self, state):
        """
        Epsilon-greedy policy:
          • With prob ε   → EXPLORE  (random action)
          • With prob 1-ε → EXPLOIT  (greedy / best Q)
        """
        if np.random.rand() < self.epsilon:
            return np.random.randint(N_ACTIONS)          # Exploration
        return np.argmax(self.q_table[state_to_idx(state)])  # Exploitation

    def update(self, state, action, reward, next_state, done):
        """
        Off-policy Q-update (Bellman equation).
        If done, future return is 0 (no next state).
        """
        s  = state_to_idx(state)
        s_ = state_to_idx(next_state)

        best_next = 0 if done else np.max(self.q_table[s_])
        td_target = reward + self.gamma * best_next
        td_error  = td_target - self.q_table[s, action]
        self.q_table[s, action] += self.alpha * td_error

    def decay_epsilon(self):
        """Reduce exploration rate after each episode."""
        self.epsilon = max(self.epsilon_min,
                           self.epsilon * self.epsilon_decay)

    def get_state_values(self):
        """
        V(s) = max_a Q(s, a)  —  best action-value for each state.
        Derived from the iteration: V(St) ← V(St) + α[V(St+1) − V(St)]
        """
        return np.max(self.q_table, axis=1)


# ─────────────────────────────────────────────────────────────
# SECTION (e): Training loop
# ─────────────────────────────────────────────────────────────
def train(agent, env, n_episodes=100,
          window=30, reward_threshold=10.0, max_steps=500):
    """
    Train Q-learning agent for up to n_episodes.

    Early stopping: if mean cumulative reward over last `window`
    episodes exceeds `reward_threshold`, training stops early.

    Parameters
    ----------
    agent            : QLearningAgent instance
    env              : GridWorldEnv instance
    n_episodes       : Maximum training episodes
    window           : Rolling-window size for early-stop check
    reward_threshold : Mean reward needed to stop early
    max_steps        : Max steps per episode (unlimited = large number)

    Returns
    -------
    episode_rewards  : List of cumulative rewards per episode
    """
    episode_rewards = []

    for ep in range(n_episodes):
        state = env.reset()
        total_reward = 0
        step = 0

        while step < max_steps:
            action     = agent.choose_action(state)
            next_state, reward, done = env.step(action)

            agent.update(state, action, reward, next_state, done)

            state        = next_state
            total_reward += reward
            step         += 1

            if done:
                break

        agent.decay_epsilon()
        episode_rewards.append(total_reward)

        # ── Early-stop criterion ────────────────────────────
        if len(episode_rewards) >= window:
            mean_reward = np.mean(episode_rewards[-window:])
            if mean_reward > reward_threshold:
                print(f"  ✓ Early stop at episode {ep+1}: "
                      f"mean reward = {mean_reward:.2f} over last {window} episodes.")
                break

    return episode_rewards


# ─────────────────────────────────────────────────────────────
# SECTION (f): Visualisation
# ─────────────────────────────────────────────────────────────
def visualise_grid(agent, title="State Values & Optimal Policy"):
    """
    Display the 5×5 board with zero text overlap.

    Cell layout (each cell is 1×1 unit):
      ┌──────────────┐
      │ [r,c]        │  ← tiny coord label, top-left (y=0.92)
      │              │
      │    V = x.x   │  ← state value, vertical centre (y=0.55)
      │              │
      │      ↓       │  ← best-action arrow, lower zone (y=0.22)
      └──────────────┘

    Special cells get dedicated layouts so nothing overlaps.
    """
    state_values = agent.get_state_values().reshape(GRID_ROWS, GRID_COLS)
    q_table      = agent.q_table

    display_vals = state_values.copy().astype(float)
    for (r, c) in OBSTACLES:
        display_vals[r, c] = np.nan

    # ── Figure setup ──────────────────────────────────────────
    CELL   = 1.0          # each grid cell is 1 unit
    PAD    = 0.06         # inner padding for FancyBboxPatch
    W      = GRID_COLS * CELL
    H      = GRID_ROWS * CELL

    fig, ax = plt.subplots(figsize=(9, 9))
    fig.patch.set_facecolor('#1e1e2e')
    ax.set_facecolor('#1e1e2e')

    cmap = cm.get_cmap('RdYlGn')
    valid = display_vals[~np.isnan(display_vals)]
    norm  = Normalize(vmin=valid.min() - 1, vmax=valid.max() + 1)

    arrow_sym = {0: '↑', 1: '↓', 2: '→', 3: '←'}

    # ── Helper: draw one cell box ─────────────────────────────
    def draw_box(ax, x, y, color, edge='#ffffff', lw=1.5, alpha=0.95):
        rect = mpatches.FancyBboxPatch(
            (x + PAD, y + PAD),
            CELL - 2*PAD, CELL - 2*PAD,
            boxstyle="round,pad=0.03",
            fc=color, ec=edge, lw=lw, alpha=alpha, zorder=2)
        ax.add_patch(rect)

    # ── Helper: text with no bbox clutter ────────────────────
    def txt(ax, x, y, s, fs=11, fw='normal', col='white', va='center', ha='center'):
        ax.text(x, y, s, ha=ha, va=va, fontsize=fs,
                fontweight=fw, color=col, zorder=3,
                clip_on=True)

    # ── Draw all cells ────────────────────────────────────────
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            # x increases right, y increases up; flip rows so row-1 is top
            x = c * CELL
            y = (GRID_ROWS - 1 - r) * CELL

            cx = x + 0.5   # cell centre x
            cy = y + 0.5   # cell centre y

            # ── (A) OBSTACLE ──────────────────────────────────
            if (r, c) in OBSTACLES:
                draw_box(ax, x, y, color='#22223b', edge='#44446a', lw=2)
                txt(ax, cx, cy, '✕', fs=20, col='#55557a')
                # tiny coord
                txt(ax, x + 0.07, y + 0.93, f'[{r+1},{c+1}]',
                    fs=6, col='#55557a', va='top', ha='left')
                continue

            val = display_vals[r, c]

            # ── (B) Choose background colour ──────────────────
            if   (r, c) == TERMINAL:  cell_col = '#1565C0'   # deep blue
            elif (r, c) == JUMP_FROM: cell_col = '#E65100'   # deep orange
            elif (r, c) == JUMP_TO:   cell_col = '#BF360C'   # burnt orange
            elif (r, c) == START:     cell_col = '#880E4F'   # deep pink
            else:                     cell_col = cmap(norm(val))

            draw_box(ax, x, y, color=cell_col)

            # ── Coord label (top-left, very small) ───────────
            txt(ax, x + 0.07, y + 0.93, f'[{r+1},{c+1}]',
                fs=6, col='#ffffffaa', va='top', ha='left')

            # ── (C) TERMINAL – special layout ─────────────────
            if (r, c) == TERMINAL:
                txt(ax, cx, cy + 0.20, 'GOAL',   fs=9,  fw='bold')
                txt(ax, cx, cy,        '+10',     fs=14, fw='bold')
                txt(ax, cx, cy - 0.22, 'TERMINAL',fs=7, col='#cce5ff')
                continue

            # ── (D) JUMP_FROM – special layout ────────────────
            if (r, c) == JUMP_FROM:
                best_act = np.argmax(q_table[state_to_idx((r, c))])
                txt(ax, cx, cy + 0.25, f'V={val:.1f}', fs=9, fw='bold')
                txt(ax, cx, cy + 0.02, 'JUMP',         fs=9, fw='bold')
                txt(ax, cx, cy - 0.20, '→[4,4] +5',   fs=7.5)
                # arrow below the annotation, only if space
                # (omit duplicate arrow for JUMP_FROM to avoid clutter)
                continue

            # ── (E) JUMP_TO – special layout ──────────────────
            if (r, c) == JUMP_TO:
                best_act = np.argmax(q_table[state_to_idx((r, c))])
                txt(ax, cx, cy + 0.22, f'V={val:.1f}', fs=10, fw='bold')
                txt(ax, cx, cy - 0.03, 'LAND ↓',      fs=8,  col='#ffe0b2')
                txt(ax, cx, cy - 0.26, arrow_sym[best_act], fs=14)
                continue

            # ── (F) START – special layout ────────────────────
            if (r, c) == START:
                best_act = np.argmax(q_table[state_to_idx((r, c))])
                txt(ax, cx, cy + 0.22, f'V={val:.1f}', fs=10, fw='bold')
                txt(ax, cx, cy - 0.03, 'START',        fs=8,  col='#f8bbd0')
                txt(ax, cx, cy - 0.26, arrow_sym[best_act], fs=14)
                continue

            # ── (G) Normal cell ───────────────────────────────
            best_act = np.argmax(q_table[state_to_idx((r, c))])
            # Value sits above centre; arrow sits below centre
            txt(ax, cx, cy + 0.18, f'{val:.1f}', fs=11, fw='bold')
            txt(ax, cx, cy - 0.18, arrow_sym[best_act], fs=16)

    # ── Grid lines ────────────────────────────────────────────
    for i in range(GRID_COLS + 1):
        ax.plot([i, i], [0, H], color='#333355', lw=0.8, zorder=1)
    for j in range(GRID_ROWS + 1):
        ax.plot([0, W], [j, j], color='#333355', lw=0.8, zorder=1)

    # ── Row / col headers ─────────────────────────────────────
    for c in range(GRID_COLS):
        ax.text(c + 0.5, H + 0.12, str(c + 1),
                ha='center', va='bottom', fontsize=12,
                color='#aaaacc', fontweight='bold')
    for r in range(GRID_ROWS):
        ax.text(-0.12, (GRID_ROWS - 1 - r) + 0.5, str(r + 1),
                ha='right', va='center', fontsize=12,
                color='#aaaacc', fontweight='bold')

    # ── Legend ────────────────────────────────────────────────
    legend_items = [
        mpatches.Patch(color='#880E4F', label='Start [2,1]'),
        mpatches.Patch(color='#E65100', label='Jump From [2,4] (+5)'),
        mpatches.Patch(color='#BF360C', label='Jump To  [4,4]'),
        mpatches.Patch(color='#1565C0', label='Terminal  [5,5] (+10)'),
        mpatches.Patch(color='#22223b', label='Obstacle'),
    ]
    leg = ax.legend(handles=legend_items,
                    loc='upper left', bbox_to_anchor=(0.0, -0.04),
                    ncol=3, framealpha=0.4, labelcolor='white',
                    facecolor='#2a2a3e', edgecolor='#555577', fontsize=9)

    ax.set_xlim(-0.25, W + 0.05)
    ax.set_ylim(-0.35, H + 0.25)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(title, color='white', fontsize=14,
                 fontweight='bold', pad=12)

    plt.tight_layout()
    plt.savefig('grid_state_values.png', dpi=160, bbox_inches='tight',
                facecolor='#1e1e2e')
    plt.show()
    print("  Grid visualisation saved → grid_state_values.png")


def plot_rewards(rewards_dict):
    """Plot cumulative reward curves for multiple learning rates."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor('#1e1e2e')

    colors = plt.cm.plasma(np.linspace(0.15, 0.9, len(rewards_dict)))

    # ── Left: raw episode rewards ─────────────────────────────
    ax1 = axes[0]
    ax1.set_facecolor('#2a2a3e')
    for (label, rewards), col in zip(rewards_dict.items(), colors):
        ax1.plot(rewards, label=label, color=col, lw=1.8, alpha=0.85)
    ax1.axhline(10, color='lime', lw=1.2, ls='--', label='Threshold (+10)')
    ax1.set_xlabel("Episode", color='#aaaacc')
    ax1.set_ylabel("Cumulative Reward", color='#aaaacc')
    ax1.set_title("Episode Rewards (per α)", color='white', fontweight='bold')
    ax1.legend(facecolor='#1e1e2e', labelcolor='white',
               edgecolor='#555577', fontsize=8)
    ax1.tick_params(colors='#aaaacc')
    for spine in ax1.spines.values():
        spine.set_edgecolor('#555577')

    # ── Right: 30-episode rolling mean ────────────────────────
    ax2 = axes[1]
    ax2.set_facecolor('#2a2a3e')
    for (label, rewards), col in zip(rewards_dict.items(), colors):
        if len(rewards) >= 30:
            rolling = np.convolve(rewards, np.ones(30)/30, mode='valid')
            ax2.plot(range(29, len(rewards)), rolling,
                     label=label, color=col, lw=2.0)
    ax2.axhline(10, color='lime', lw=1.2, ls='--', label='Threshold (+10)')
    ax2.set_xlabel("Episode", color='#aaaacc')
    ax2.set_ylabel("Rolling Mean (window=30)", color='#aaaacc')
    ax2.set_title("30-Episode Rolling Mean Reward", color='white', fontweight='bold')
    ax2.legend(facecolor='#1e1e2e', labelcolor='white',
               edgecolor='#555577', fontsize=8)
    ax2.tick_params(colors='#aaaacc')
    for spine in ax2.spines.values():
        spine.set_edgecolor('#555577')

    plt.tight_layout()
    plt.savefig('training_rewards.png', dpi=150, bbox_inches='tight',
                facecolor='#1e1e2e')
    plt.show()
    print("  Reward curves saved → training_rewards.png")


def print_q_table(agent):
    """Cleaner Q-table output for reporting."""

    print("\nQ-TABLE (State × Action Values)\n")

    print(f"{'State':<8} {'N':>8} {'S':>8} {'E':>8} {'W':>8} {'Best':>6}")
    print("-"*50)

    for s in range(N_STATES):
        r, c = idx_to_state(s)
        q = agent.q_table[s]
        best = ACTION_NAMES[np.argmax(q)]

        print(f"[{r+1},{c+1}]"
              f"{q[0]:>8.2f}{q[1]:>8.2f}{q[2]:>8.2f}{q[3]:>8.2f}{best:>6}")


# ─────────────────────────────────────────────────────────────
# MAIN: Run all tasks
# ─────────────────────────────────────────────────────────────
def main():
    np.random.seed(42)
    env = GridWorldEnv()

    # ── (a) Print exploration / exploitation description ──────
    print("=" * 70)
    print("  TASK (a): Exploration vs Exploitation")
    print("=" * 70)
    print("""
  EXPLORATION
  ───────────
  During early training the agent has no knowledge of the environment.
  With probability ε (epsilon) it selects a RANDOM action regardless
  of the Q-table. This allows it to visit unknown states, discover
  rewards (e.g., the +10 terminal, the +5 jump) and build up a
  meaningful Q-table from scratch.

  EXPLOITATION
  ────────────
  Once the Q-table holds reliable estimates, the agent selects the
  GREEDY action: argmax_a Q(s, a). This maximises expected cumulative
  reward based on current knowledge.

  EPSILON-GREEDY BALANCE
  ──────────────────────
  epsilon starts at 1.0 (full exploration) and decays multiplicatively
  each episode until it reaches epsilon_min=0.01. Early episodes
  explore broadly; later episodes exploit the learned policy.

  In this 5×5 grid the agent must balance:
    • Exploring paths around the obstacle at [3,4].
    • Discovering the +5 jump shortcut at [2,4] → [4,4].
    • Exploiting the shortest route to the terminal [5,5].
""")

    # ── (b) Formulation description ───────────────────────────
    print("=" * 70)
    print("  TASK (b): MDP Formulation")
    print("=" * 70)
    print(f"""
  ENVIRONMENT  : 5×5 bounded grid (25 cells). Borders reflect the agent.
  OBSERVATION  : Current cell (row, col), 0-indexed → 25 possible states.
  ACTIONS      : 4 discrete actions per state
                   0=North (-row), 1=South (+row),
                   2=East  (+col), 3=West  (-col)
  POLICY       : π(s) = argmax_a Q(s, a)  (greedy w.r.t. Q-table)
  REWARDS      :
    • Terminal [5,5]  → +10, episode ends
    • Jump [2,4]→[4,4] → +5
    • Obstacle / border hit → -1 (stay in place)
    • All other moves  → -1
  OBSTACLES    : Cell [3,4] is impassable (agent bounces back, -1).
  Q-UPDATE     : Q(s,a) ← Q(s,a) + α[r + γ max_a' Q(s',a') - Q(s,a)]
  STATE VALUES : V(s) = max_a Q(s,a)  (also updated via
                 V(St) ← V(St) + α[V(St+1) − V(St)])
""")

    # ── (c) & (d) Train with various learning rates ───────────
    print("=" * 70)
    print("  TASK (c)+(d): Q-Table creation, multiple learning rates")
    print("=" * 70)

    alphas       = [1.0, 0.5, 0.1]
    rewards_dict = {}

    best_agent   = None
    best_alpha   = None
    best_final   = -np.inf

    for alpha in alphas:
        print(f"\n  ── Training with α = {alpha} ──────────────────────")
        agent  = QLearningAgent(alpha=alpha, gamma=0.9,
                                epsilon=1.0, epsilon_min=0.01,
                                epsilon_decay=0.99)
        rewards = train(agent, env, n_episodes=100,
                        window=30, reward_threshold=10.0,
                        max_steps=500)
        rewards_dict[f"α={alpha}"] = rewards

        final_mean = np.mean(rewards[-30:]) if len(rewards) >= 30 else np.mean(rewards)
        print(f"  Episodes run: {len(rewards):3d}  |  "
              f"Mean last-30 reward: {final_mean:6.2f}  |  "
              f"Final ε: {agent.epsilon:.4f}")

        if final_mean > best_final:
            best_final = final_mean
            best_agent = agent
            best_alpha = alpha

    print(f"\n  ★ Best learning rate: α={best_alpha}  "
          f"(mean last-30 reward = {best_final:.2f})")

    # ── Print Q-table for best agent ──────────────────────────
    print_q_table(best_agent)

    # ── (e) Reward curve plot ─────────────────────────────────
    print("\n" + "=" * 70)
    print("  TASK (e): Training curves")
    print("=" * 70)
    plot_rewards(rewards_dict)

    # ── (f) Grid visualisation ────────────────────────────────
    print("\n" + "=" * 70)
    print("  TASK (f): Grid state-value visualisation")
    print("=" * 70)
    visualise_grid(best_agent,
                   title=f"State Values & Optimal Policy  (α={best_alpha}, γ=0.9)")

    # ── Final policy walkthrough ──────────────────────────────
    print("\n  Optimal policy walkthrough from START [2,1]:")
    state = env.reset()
    visited, total = [], 0
    for _ in range(30):
        visited.append(f"[{state[0]+1},{state[1]+1}]")
        action     = np.argmax(best_agent.q_table[state_to_idx(state)])
        next_s, r, done = env.step(action)
        total      += r
        state       = next_s
        if done:
            visited.append(f"[{state[0]+1},{state[1]+1}]")
            break
    print("  Path  :", " → ".join(visited))
    print(f"  Total reward: {total}")
    print("\nDone.")

    import time

    def animate_policy(agent, env):
        state = env.reset()
        path = [state]

        plt.ion()

        for _ in range(20):
            plt.clf()

            grid = np.zeros((5, 5))
            grid[state] = 1

            plt.imshow(grid)
            plt.title(f"Agent at {state}")

            plt.draw()
            plt.pause(0.5)

            action = np.argmax(agent.q_table[state_to_idx(state)])
            state, _, done = env.step(action)
            path.append(state)

            if done:
                break

        plt.ioff()
        plt.show()

        print("Path:", path)

if __name__ == "__main__":
    main()