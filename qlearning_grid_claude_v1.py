"""
COM762: Deep Learning and Its Application – Coursework 2
Q-Learning Agent for 5×5 Grid World Environment

Grid Layout (1-indexed display):
    Col:  1    2    3    4    5
Row 1: [ ]  [ ]  [ ]  [ ]  [ ]
Row 2: [S]  [ ]  [ ]  [J→] [ ]      S=Start, J=Jump source (+5)
Row 3: [ ]  [ ]  [X]  [ ]  [ ]      X=Obstacle
Row 4: [ ]  [ ]  [X]  [↓J] [ ]      ↓J=Jump destination
Row 5: [ ]  [ ]  [ ]  [ ]  [T]      T=Terminal (+10)

Actions: North=0, South=1, East=2, West=3
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize
from matplotlib import cm

# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 1 – ENVIRONMENT CONSTANTS
# ══════════════════════════════════════════════════════════════════════════════

GRID_ROWS   = 5
GRID_COLS   = 5
N_STATES    = GRID_ROWS * GRID_COLS   # 25 states (0–24)
N_ACTIONS   = 4                        # North, South, East, West

# (row, col) — 0-indexed internally; displayed as (row+1, col+1)
START      = (1, 0)   # [2,1]
TERMINAL   = (4, 4)   # [5,5]  reward = +10
JUMP_FROM  = (1, 3)   # [2,4]  → teleports to JUMP_TO, reward = +5
JUMP_TO    = (3, 3)   # [4,4]
OBSTACLES  = {(2, 2), (3, 2)}   # [3,3], [4,3] – impassable black cells

REWARD_TERMINAL = +10
REWARD_JUMP     = +5
REWARD_STEP     = -1           # every other transition

# Action indices and display helpers
NORTH, SOUTH, EAST, WEST = 0, 1, 2, 3
ACTION_NAMES  = {NORTH: "North", SOUTH: "South", EAST: "East", WEST: "West"}
ACTION_DELTAS = {NORTH: (-1, 0), SOUTH: (1, 0), EAST: (0, 1), WEST: (0, -1)}
ARROWS        = {NORTH: "↑", SOUTH: "↓", EAST: "→", WEST: "←"}


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 2 – HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def pos_to_state(row: int, col: int) -> int:
    """Convert (row, col) → flat state index 0..24."""
    return row * GRID_COLS + col


def state_to_pos(state: int):
    """Convert flat state index → (row, col)."""
    return divmod(state, GRID_COLS)


def is_valid(row: int, col: int) -> bool:
    """Return True if (row, col) is inside the grid and not an obstacle."""
    return (0 <= row < GRID_ROWS
            and 0 <= col < GRID_COLS
            and (row, col) not in OBSTACLES)


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 3 – GRID WORLD ENVIRONMENT   [Task b]
# ══════════════════════════════════════════════════════════════════════════════

class GridWorld:
    """
    5×5 Grid World environment.

    Task (b) formulation
    ────────────────────
    • State  s  : agent position (row, col), encoded as integer 0–24.
    • Action a  : one of {North, South, East, West}.
    • Reward r  : +10 at terminal, +5 on jump, –1 otherwise.
    • Policy π  : mapping state → action (learned via Q-learning).
    • Episode   : starts at START, ends when TERMINAL is reached.
    """

    def __init__(self):
        self.n_states  = N_STATES
        self.n_actions = N_ACTIONS
        self.pos       = START

    # ── Reset to starting position ────────────────────────────────────────────
    def reset(self) -> int:
        """Reset agent to START and return initial state index."""
        self.pos = START
        return pos_to_state(*self.pos)

    # ── One environment step ──────────────────────────────────────────────────
    def step(self, action: int):
        """
        Apply action and return (next_state, reward, done).

        Special rule: if the agent is on JUMP_FROM it is immediately
        teleported to JUMP_TO regardless of the chosen action.
        """
        row, col = self.pos

        # ── Special jump (rule 4) ──────────────────────────────────────────
        if (row, col) == JUMP_FROM:
            self.pos = JUMP_TO
            done = (self.pos == TERMINAL)
            reward = REWARD_TERMINAL if done else REWARD_JUMP
            return pos_to_state(*self.pos), reward, done

        # ── Normal movement ────────────────────────────────────────────────
        dr, dc   = ACTION_DELTAS[action]
        new_row  = row + dr
        new_col  = col + dc

        if not is_valid(new_row, new_col):
            # Hits a wall or obstacle → stay in place (rule 1, 5)
            new_row, new_col = row, col

        self.pos = (new_row, new_col)
        done     = (self.pos == TERMINAL)
        reward   = REWARD_TERMINAL if done else REWARD_STEP
        return pos_to_state(*self.pos), reward, done

    # ── Build the complete transition / reward model (for reference) ──────────
    def build_model(self):
        """
        Returns T[s,a] = next_state  and  R[s,a] = reward
        for every (state, action) pair — useful for tabular inspection.
        """
        T = np.zeros((N_STATES, N_ACTIONS), dtype=int)
        R = np.zeros((N_STATES, N_ACTIONS))
        for s in range(N_STATES):
            r, c = state_to_pos(s)
            if (r, c) in OBSTACLES:
                T[s, :] = s
                R[s, :] = 0
                continue
            for a in range(N_ACTIONS):
                # simulate
                self.pos = (r, c)
                ns, rw, _ = self.step(a)
                T[s, a] = ns
                R[s, a] = rw
        return T, R


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 4 – Q-LEARNING AGENT   [Tasks c, d]
# ══════════════════════════════════════════════════════════════════════════════

class QLearningAgent:
    """
    Tabular Q-learning with ε-greedy exploration.

    Task (c) – Q-Table
    ──────────────────
    Shape: (25 states) × (4 actions)  → 100 Q-values, initialised to 0.

    Bellman update (off-policy):
        Q(s,a) ← Q(s,a) + α [ r + γ · max_a' Q(s',a') − Q(s,a) ]

    State-value update (task 7 formula):
        V(s_t) ← V(s_t) + α [ V(s_{t+1}) − V(s_t) ]

    Task (d) – ε-Greedy Exploration
    ────────────────────────────────
    With probability ε  → explore: pick a random action.
    With probability 1-ε → exploit: pick argmax_a Q(s,a).
    """

    def __init__(self,
                 learning_rate: float = 0.5,
                 discount: float      = 0.9,
                 epsilon: float       = 0.2):
        self.lr      = learning_rate    # α
        self.gamma   = discount         # γ
        self.epsilon = epsilon          # exploration probability

        # ── Q-table: Q[state, action] ─────────────────────────────────────
        self.q_table = np.zeros((N_STATES, N_ACTIONS))

        # ── State-value table V[state] (task 7 update rule) ───────────────
        self.v_table = np.zeros(N_STATES)

    # ── Action selection (ε-greedy) ───────────────────────────────────────────
    def choose_action(self, state: int, training: bool = True) -> int:
        """
        Task (a) Exploration vs Exploitation
        ─────────────────────────────────────
        Exploration (ε): agent picks a RANDOM action to discover unknown
            state-action values and avoid getting stuck in local optima.
        Exploitation (1-ε): agent picks the BEST known action argmax Q(s,·)
            to maximise expected cumulative reward.

        ε decays implicitly as the Q-table converges — high ε early,
        lower effective ε once Q-values distinguish good from bad actions.
        """
        if training and np.random.random() < self.epsilon:
            return np.random.randint(N_ACTIONS)        # explore
        return int(np.argmax(self.q_table[state]))     # exploit

    # ── Q-value update ────────────────────────────────────────────────────────
    def update_q(self, s: int, a: int, r: float, s_next: int, done: bool):
        """Off-policy TD update — the core of Q-learning."""
        best_next   = 0.0 if done else np.max(self.q_table[s_next])
        td_target   = r + self.gamma * best_next
        td_error    = td_target - self.q_table[s, a]
        self.q_table[s, a] += self.lr * td_error

    # ── State-value update (formula from assignment rule 7) ───────────────────
    def update_v(self, s: int, s_next: int):
        """V(s_t) ← V(s_t) + α [ V(s_{t+1}) − V(s_t) ]"""
        self.v_table[s] += self.lr * (self.v_table[s_next] - self.v_table[s])

    # ── Derived quantities ────────────────────────────────────────────────────
    @property
    def state_values(self) -> np.ndarray:
        """V(s) = max_a Q(s, a)  — optimal state values from Q-table."""
        return np.max(self.q_table, axis=1)

    @property
    def greedy_policy(self) -> np.ndarray:
        """π*(s) = argmax_a Q(s, a)  — greedy (optimal) policy."""
        return np.argmax(self.q_table, axis=1)


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 5 – TRAINING LOOP   [Task e]
# ══════════════════════════════════════════════════════════════════════════════

def train(
    learning_rate: float = 0.5,
    discount:      float = 0.9,
    epsilon:       float = 0.2,
    n_episodes:    int   = 100,
    max_steps:     int   = 10_000,   # "unlimited paths" — very large cap
    stop_window:   int   = 30,
    stop_threshold:float = 10.0,
    seed:          int   = 42,
    verbose:       bool  = True,
):
    """
    Task (e) – Train agent for up to n_episodes episodes.

    Early-stop rule: if the average cumulative reward over the last
    stop_window (30) consecutive episodes exceeds stop_threshold (10),
    training is halted.

    Returns (agent, episode_rewards, stopped_at_episode).
    """
    np.random.seed(seed)
    env   = GridWorld()
    agent = QLearningAgent(learning_rate, discount, epsilon)

    episode_rewards = []

    if verbose:
        print(f"\n{'─'*55}")
        print(f"  Training  |  α={learning_rate}  ε={epsilon}  γ={discount}")
        print(f"{'─'*55}")

    stopped_ep = n_episodes
    for ep in range(n_episodes):
        state      = env.reset()
        ep_reward  = 0.0
        done       = False
        step       = 0

        while not done and step < max_steps:
            action              = agent.choose_action(state, training=True)
            next_state, r, done = env.step(action)
            agent.update_q(state, action, r, next_state, done)
            agent.update_v(state, next_state)
            state     = next_state
            ep_reward += r
            step      += 1

        episode_rewards.append(ep_reward)

        # ── Early-stopping condition ──────────────────────────────────────
        if ep + 1 >= stop_window:
            avg = np.mean(episode_rewards[-stop_window:])
            if avg > stop_threshold:
                stopped_ep = ep + 1
                if verbose:
                    print(f"  ✓ Converged at episode {ep+1:>3}  "
                          f"(avg reward last {stop_window} eps = {avg:.2f})")
                break
        if verbose and (ep + 1) % 20 == 0:
            avg = np.mean(episode_rewards[-min(20, ep+1):])
            print(f"  Episode {ep+1:>3}  |  reward {ep_reward:>8.2f}  "
                  f"|  rolling avg {avg:.2f}")

    if verbose:
        print(f"  Total episodes: {len(episode_rewards)}")
        print(f"  Best reward   : {max(episode_rewards):.2f}")
        print(f"  Final avg(30) : {np.mean(episode_rewards[-30:]):.2f}")
        print(f"{'─'*55}\n")

    return agent, episode_rewards, stopped_ep


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 6 – VISUALISATION   [Task f]
# ══════════════════════════════════════════════════════════════════════════════

# ── Colour palette ────────────────────────────────────────────────────────────
CLR = {
    "bg"       : "#F0F4F8",
    "default"  : "#FFFFFF",
    "obstacle" : "#263238",
    "terminal" : "#1565C0",
    "start"    : "#C62828",
    "jump_from": "#E65100",
    "jump_to"  : "#6A1B9A",
    "edge"     : "#B0BEC5",
}


def _draw_grid(ax, values=None, policy=None, title=""):
    """
    Core grid drawing routine.
    • values  (ndarray, len 25): overlay state values as numbers + colour map.
    • policy  (ndarray, len 25): overlay greedy policy as action arrows.
    """
    vmin = values.min() if values is not None else -10
    vmax = values.max() if values is not None else  10
    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = cm.get_cmap("RdYlGn")

    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            s    = pos_to_state(r, c)
            cx   = c + 0.5           # cell centre x
            cy   = (GRID_ROWS - 1 - r) + 0.5   # cell centre y

            # ── Background colour ────────────────────────────────────────
            if   (r, c) in OBSTACLES  : fc = CLR["obstacle"]
            elif (r, c) == TERMINAL   : fc = CLR["terminal"]
            elif (r, c) == START      : fc = CLR["start"]
            elif (r, c) == JUMP_FROM  : fc = CLR["jump_from"]
            elif (r, c) == JUMP_TO    : fc = CLR["jump_to"]
            elif values is not None   : fc = cmap(norm(values[s]))
            else                      : fc = CLR["default"]

            rect = mpatches.FancyBboxPatch(
                (c + 0.04, (GRID_ROWS - 1 - r) + 0.04),
                0.92, 0.92,
                boxstyle="round,pad=0.03",
                linewidth=1.4,
                edgecolor=CLR["edge"],
                facecolor=fc,
                zorder=2,
            )
            ax.add_patch(rect)

            # ── Value label ──────────────────────────────────────────────
            if values is not None and (r, c) not in OBSTACLES:
                bright = (r, c) in {TERMINAL, START, JUMP_FROM, JUMP_TO}
                tc = "white" if bright else ("#1A1A2E" if values[s] > vmin + (vmax-vmin)*0.3 else "#333")
                ax.text(cx, cy + 0.12, f"{values[s]:.2f}",
                        ha="center", va="center",
                        fontsize=8, fontweight="bold", color=tc, zorder=5)

            # ── Policy arrow ─────────────────────────────────────────────
            if policy is not None and (r, c) not in OBSTACLES and (r, c) != TERMINAL:
                ax.text(cx, cy - 0.10, ARROWS[policy[s]],
                        ha="center", va="center",
                        fontsize=15, color="#1B2631", zorder=5)

            # ── Grid-coord label (small, top-left corner) ────────────────
            lc = "white" if (r, c) in OBSTACLES else "#90A4AE"
            ax.text(c + 0.08, (GRID_ROWS - 1 - r) + 0.88,
                    f"[{r+1},{c+1}]",
                    ha="left", va="top",
                    fontsize=5.5, color=lc, zorder=5)

    # ── Reward badges ────────────────────────────────────────────────────────
    ax.text(GRID_COLS - 0.5, 0.5, "+10",
            ha="center", va="center", fontsize=8,
            fontweight="bold", color="white", zorder=6)
    ax.text(JUMP_FROM[1] + 0.75, (GRID_ROWS - 1 - JUMP_FROM[0]) + 0.5, "+5",
            ha="left", va="center", fontsize=7, color="white", zorder=6)

    # ── Jump arrow ───────────────────────────────────────────────────────────
    ax.annotate("",
        xy=(JUMP_TO[1] + 0.5, (GRID_ROWS - 1 - JUMP_TO[0]) + 0.5),
        xytext=(JUMP_FROM[1] + 0.5, (GRID_ROWS - 1 - JUMP_FROM[0]) + 0.5),
        arrowprops=dict(arrowstyle="-|>", color="#FF8F00",
                        lw=1.5, connectionstyle="arc3,rad=0.35"),
        zorder=6,
    )

    # ── Axis cosmetics ───────────────────────────────────────────────────────
    ax.set_xlim(0, GRID_COLS)
    ax.set_ylim(0, GRID_ROWS)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=10, fontweight="bold", pad=8)

    for i in range(GRID_COLS):
        ax.text(i + 0.5, GRID_ROWS + 0.1, str(i + 1),
                ha="center", va="bottom", fontsize=8, color="#546E7A")
    for i in range(GRID_ROWS):
        ax.text(-0.12, GRID_ROWS - 1 - i + 0.5, str(i + 1),
                ha="right", va="center", fontsize=8, color="#546E7A")


# ── Figure A: Grid World Layout ───────────────────────────────────────────────
def fig_grid_layout(save=True):
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    fig.patch.set_facecolor(CLR["bg"])
    ax.set_facecolor(CLR["bg"])
    _draw_grid(ax, title="Grid World Environment")

    legend = [
        mpatches.Patch(color=CLR["start"],    label="Start [2,1]"),
        mpatches.Patch(color=CLR["terminal"], label="Terminal [5,5]  (+10)"),
        mpatches.Patch(color=CLR["jump_from"],label="Jump source [2,4]  (+5)"),
        mpatches.Patch(color=CLR["jump_to"],  label="Jump dest  [4,4]"),
        mpatches.Patch(color=CLR["obstacle"], label="Obstacle [3,3],[4,3]"),
    ]
    ax.legend(handles=legend, loc="lower center",
              bbox_to_anchor=(0.5, -0.12), ncol=2,
              fontsize=7.5, framealpha=0.9, edgecolor="#B0BEC5")
    fig.tight_layout()
    if save:
        fig.savefig("/mnt/user-data/outputs/fig_A_grid_layout.png",
                    dpi=200, bbox_inches="tight")
        print("  Saved: fig_A_grid_layout.png")
    plt.show()
    plt.close(fig)


# ── Figure B: Q-Table (printed + saved as image) ─────────────────────────────
def fig_qtable(agent: QLearningAgent, save=True):
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
    fig.patch.set_facecolor(CLR["bg"])
    vmin = agent.q_table.min()
    vmax = agent.q_table.max()
    anames = ["North ↑", "South ↓", "East →", "West ←"]

    for a, ax in enumerate(axes):
        grid = agent.q_table[:, a].reshape(GRID_ROWS, GRID_COLS)
        im   = ax.imshow(grid, cmap="RdYlGn", vmin=vmin, vmax=vmax,
                         origin="upper", aspect="equal")
        for r in range(GRID_ROWS):
            for c in range(GRID_COLS):
                s = pos_to_state(r, c)
                if (r, c) in OBSTACLES:
                    ax.add_patch(plt.Rectangle(
                        (c - 0.5, r - 0.5), 1, 1,
                        color=CLR["obstacle"], zorder=3))
                    ax.text(c, r, "✕", ha="center", va="center",
                            color="white", fontsize=11, zorder=4)
                else:
                    v  = agent.q_table[s, a]
                    tc = "white" if abs(v) > abs(vmax) * 0.55 else "#111"
                    ax.text(c, r, f"{v:.1f}", ha="center", va="center",
                            fontsize=8, color=tc, zorder=4)
        ax.set_xticks(range(GRID_COLS))
        ax.set_xticklabels(range(1, GRID_COLS + 1), fontsize=8)
        ax.set_yticks(range(GRID_ROWS))
        ax.set_yticklabels(range(1, GRID_ROWS + 1), fontsize=8)
        ax.set_title(f"Q(s, {anames[a]})", fontsize=9, fontweight="bold")
        plt.colorbar(im, ax=ax, fraction=0.045, pad=0.03)

    fig.suptitle("Q-Table: Q(state, action) after Training  (α=0.5)",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    if save:
        fig.savefig("/mnt/user-data/outputs/fig_B_q_table.png",
                    dpi=200, bbox_inches="tight")
        print("  Saved: fig_B_q_table.png")
    plt.show()
    plt.close(fig)


# ── Figure C: State Values + Greedy Policy  [Task f] ─────────────────────────
def fig_state_values_policy(agent: QLearningAgent, save=True):
    sv  = agent.state_values
    pol = agent.greedy_policy

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    fig.patch.set_facecolor(CLR["bg"])
    for ax in axes:
        ax.set_facecolor(CLR["bg"])

    _draw_grid(axes[0], values=sv,
               title="State Values  V(s) = max_a Q(s,a)")
    _draw_grid(axes[1], policy=pol,
               title="Greedy Policy  π*(s) = argmax_a Q(s,a)")

    # Colour bar for state values
    sm = cm.ScalarMappable(cmap="RdYlGn",
                           norm=Normalize(vmin=sv.min(), vmax=sv.max()))
    sm.set_array([])
    cb = fig.colorbar(sm, ax=axes[0], fraction=0.038, pad=0.02)
    cb.set_label("State Value V(s)", fontsize=8)

    # Legend for policy panel
    legend = [
        mpatches.Patch(color=CLR["start"],    label="Start"),
        mpatches.Patch(color=CLR["terminal"], label="Terminal (+10)"),
        mpatches.Patch(color=CLR["jump_from"],label="Jump src (+5)"),
        mpatches.Patch(color=CLR["jump_to"],  label="Jump dest"),
        mpatches.Patch(color=CLR["obstacle"], label="Obstacle"),
    ]
    axes[1].legend(handles=legend, loc="lower center",
                   bbox_to_anchor=(0.5, -0.12), ncol=3,
                   fontsize=7.5, framealpha=0.9)

    fig.suptitle(
        "Task (f): State Values and Optimal Policy after Q-Learning\n"
        "α=0.5  |  ε=0.2  |  γ=0.9  |  100 Episodes",
        fontsize=11, fontweight="bold", y=1.02)
    fig.tight_layout()
    if save:
        fig.savefig("/mnt/user-data/outputs/fig_C_state_values_policy.png",
                    dpi=200, bbox_inches="tight")
        print("  Saved: fig_C_state_values_policy.png")
    plt.show()
    plt.close(fig)


# ── Figure D: Learning curves – multiple learning rates  [Task c] ─────────────
def fig_learning_rates(save=True):
    lrs    = [1.0, 0.8, 0.5, 0.2, 0.05]
    colors = ["#E53935", "#FB8C00", "#43A047", "#1E88E5", "#8E24AA"]
    W      = 10   # smoothing window

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    fig.patch.set_facecolor(CLR["bg"])

    for lr, col in zip(lrs, colors):
        _, rews, ep_conv = train(learning_rate=lr, verbose=False)
        # raw
        axes[0].plot(rews, color=col, alpha=0.35, linewidth=0.8)
        # smoothed
        smoothed = np.convolve(rews, np.ones(W) / W, mode="valid")
        axes[1].plot(smoothed, color=col, linewidth=2,
                     label=f"α = {lr}  (conv. ep {ep_conv})")

    for ax in axes:
        ax.axhline(10, color="grey", linestyle="--", linewidth=1,
                   label="Stop threshold (+10)")
        ax.set_xlabel("Episode", fontsize=10)
        ax.grid(True, linestyle=":", alpha=0.5)
    axes[0].set_ylabel("Cumulative Reward", fontsize=10)
    axes[0].set_title("Raw Episode Rewards", fontsize=10, fontweight="bold")
    axes[1].set_ylabel(f"Smoothed Reward (window={W})", fontsize=10)
    axes[1].set_title("Smoothed Rewards", fontsize=10, fontweight="bold")
    axes[1].legend(fontsize=8.5, framealpha=0.9)

    fig.suptitle("Task (c): Effect of Learning Rate α on Q-Learning Convergence",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    if save:
        fig.savefig("/mnt/user-data/outputs/fig_D_learning_rates.png",
                    dpi=200, bbox_inches="tight")
        print("  Saved: fig_D_learning_rates.png")
    plt.show()
    plt.close(fig)


# ── Figure E: Exploration/Exploitation – epsilon comparison  [Task d] ─────────
def fig_epsilon_comparison(save=True):
    epsilons = [0.01, 0.1, 0.2, 0.4, 0.9]
    colors   = ["#1565C0", "#00ACC1", "#43A047", "#FFA726", "#E53935"]
    W        = 10

    fig, ax = plt.subplots(figsize=(9, 4.5))
    fig.patch.set_facecolor(CLR["bg"])

    for eps, col in zip(epsilons, colors):
        _, rews, ep_conv = train(epsilon=eps, verbose=False)
        smoothed = np.convolve(rews, np.ones(W) / W, mode="valid")
        ax.plot(smoothed, color=col, linewidth=2,
                label=f"ε = {eps}  (conv. ep {ep_conv})")

    ax.axhline(10, color="grey", linestyle="--", linewidth=1,
               label="Stop threshold (+10)")
    ax.set_xlabel("Episode", fontsize=10)
    ax.set_ylabel(f"Smoothed Reward (window={W})", fontsize=10)
    ax.set_title(
        "Task (d): Exploration vs Exploitation – Effect of ε on Q-Learning",
        fontsize=11, fontweight="bold")
    ax.legend(fontsize=9, framealpha=0.9)
    ax.grid(True, linestyle=":", alpha=0.5)
    fig.tight_layout()
    if save:
        fig.savefig("/mnt/user-data/outputs/fig_E_epsilon.png",
                    dpi=200, bbox_inches="tight")
        print("  Saved: fig_E_epsilon.png")
    plt.show()
    plt.close(fig)


# ── Figure F: Episode detail (steps + reward per episode) ─────────────────────
def fig_training_detail(rewards, save=True):
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
    fig.patch.set_facecolor(CLR["bg"])
    eps = range(1, len(rewards) + 1)

    axes[0].bar(eps, rewards, color=["#43A047" if r > 0 else "#E53935"
                                     for r in rewards], alpha=0.8, width=0.8)
    axes[0].axhline(np.mean(rewards[-30:]), color="#1565C0",
                    linestyle="--", linewidth=1.5,
                    label=f"Avg last 30: {np.mean(rewards[-30:]):.1f}")
    axes[0].set_ylabel("Cumulative Reward", fontsize=10)
    axes[0].set_title("Task (e): Per-Episode Training Results (α=0.5, ε=0.2)",
                      fontsize=10, fontweight="bold")
    axes[0].legend(fontsize=9)
    axes[0].grid(True, axis="y", linestyle=":", alpha=0.5)

    W = 5
    smoothed = np.convolve(rewards, np.ones(W) / W, mode="valid")
    axes[1].plot(range(W, len(rewards) + 1), smoothed,
                 color="#FB8C00", linewidth=2, label=f"Rolling avg (w={W})")
    axes[1].axhline(10, color="grey", linestyle="--",
                    linewidth=1, label="Stop threshold")
    axes[1].set_xlabel("Episode", fontsize=10)
    axes[1].set_ylabel("Smoothed Reward", fontsize=10)
    axes[1].legend(fontsize=9)
    axes[1].grid(True, linestyle=":", alpha=0.5)

    fig.tight_layout()
    if save:
        fig.savefig("/mnt/user-data/outputs/fig_F_training_detail.png",
                    dpi=200, bbox_inches="tight")
        print("  Saved: fig_F_training_detail.png")
    plt.show()
    plt.close(fig)


# ── Print Q-table and V-table to console ─────────────────────────────────────
def print_tables(agent: QLearningAgent):
    print("\n" + "═" * 60)
    print("  Q-TABLE  Q(state, action)")
    print("  " + "─" * 57)
    print(f"  {'State':>5}  {'[r,c]':>6}  {'N(↑)':>7}  {'S(↓)':>7}  "
          f"{'E(→)':>7}  {'W(←)':>7}  {'V(s)':>7}  {'π*(s)':>6}")
    print("  " + "─" * 57)
    for s in range(N_STATES):
        r, c = state_to_pos(s)
        tag  = (" OBS" if (r, c) in OBSTACLES
                else " TERM" if (r, c) == TERMINAL
                else " START" if (r, c) == START
                else " JUMP→" if (r, c) == JUMP_FROM
                else " ↓JUMP" if (r, c) == JUMP_TO
                else "")
        v    = agent.state_values[s]
        best = ARROWS[agent.greedy_policy[s]]
        qs   = "  ".join(f"{agent.q_table[s, a]:>7.3f}" for a in range(N_ACTIONS))
        print(f"  {s:>5}  [{r+1},{c+1}]  {qs}  {v:>7.3f}  {best:>5}{tag}")
    print("  " + "─" * 57)
    print()


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("═" * 60)
    print("  COM762 – Q-Learning Grid World Coursework 2")
    print("═" * 60)

    # ── Figure A: Environment Layout ──────────────────────────────────────────
    # print("\n[A] Rendering environment layout …")
    # fig_grid_layout()
    #
    # ── Figure D: Compare learning rates ─────────────────────────────────────
    # print("[D] Comparing learning rates …")
    # fig_learning_rates()

    # ── Train primary agent (α=0.5, ε=0.2) ───────────────────────────────────
    print("[E] Training primary agent  (α=0.5, ε=0.2, γ=0.9) …")
    agent, rewards, _ = train(
        learning_rate=0.5,
        discount=0.9,
        epsilon=0.2,
        n_episodes=100,
        verbose=True,
    )

    # ── Print Q-table to console ──────────────────────────────────────────────
    print_tables(agent)

    # ── Figure B: Q-table heatmaps ────────────────────────────────────────────
    print("[B] Plotting Q-table …")
    fig_qtable(agent)

    # ── Figure C: State values + greedy policy  [Task f] ─────────────────────
    print("[C] Plotting state values and optimal policy …")
    fig_state_values_policy(agent)

    # ── Figure E: Epsilon comparison ─────────────────────────────────────────
    print("[E-ε] Comparing epsilon values …")
    fig_epsilon_comparison()

    # ── Figure F: Training detail ─────────────────────────────────────────────
    print("[F] Plotting training detail …")
    fig_training_detail(rewards)

    print("\n✓ All figures saved to /mnt/user-data/outputs/")
    print("═" * 60)