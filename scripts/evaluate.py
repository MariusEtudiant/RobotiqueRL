"""
Evaluate the Q-learning agent against the exact optimum of the same MDP.

The maze is a deterministic MDP with known transitions, so value iteration gives the optimal
policy. The script trains Q-learning on several seeds (same hyperparameters as main.py), then
measures, for every start cell, whether the greedy policy reaches the base and how many extra
steps it takes compared with the optimal policy.

    python evaluate.py   ->   results.md, outputs_images/evaluation.png
"""

import os
import random

import numpy as np

import main as agent  # reuses the environment, hyperparameters and training loop of main.py

import matplotlib.pyplot as plt  # noqa: E402  (main.py selects TkAgg; switch to a file backend)

plt.switch_backend("Agg")

SEEDS = [0, 1, 2, 3, 4]
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs_images")
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results.md")


def value_iteration(tol=1e-9):
    """Exact optimal values and policy: V(s) = max_a [ r(s, a) + gamma * V(s') ], the base is terminal."""
    v = {s: 0.0 for s in agent.valid_states}
    while True:
        delta = 0.0
        for s in agent.valid_states:
            if s == agent.BASE_POS:
                continue
            best = max(r + (0 if nxt == agent.BASE_POS else agent.GAMMA * v[nxt])
                       for nxt, r in (agent.step_env(s, a) for a in agent.ACTIONS))
            delta = max(delta, abs(best - v[s]))
            v[s] = best
        if delta < tol:
            break
    policy = {}
    for s in agent.valid_states:
        if s != agent.BASE_POS:
            scores = [r + (0 if nxt == agent.BASE_POS else agent.GAMMA * v[nxt])
                      for nxt, r in (agent.step_env(s, a) for a in agent.ACTIONS)]
            policy[s] = agent.ACTIONS[int(np.argmax(scores))]
    return v, policy


def steps_to_base(policy, start):
    path = agent.simulate(policy, start)
    return len(path) - 1 if path[-1] == agent.BASE_POS else None


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    _, optimal = value_iteration()
    starts = [s for s in agent.valid_states if s != agent.BASE_POS]
    optimal_steps = {s: steps_to_base(optimal, s) for s in starts}

    runs = []
    for seed in SEEDS:
        random.seed(seed)
        np.random.seed(seed)
        q, stats = agent.train_q_learning()
        policy = agent.extract_policy(q)
        learned = {s: steps_to_base(policy, s) for s in starts}
        reached = [s for s in starts if learned[s] is not None]
        optimal_from = [s for s in reached if learned[s] == optimal_steps[s]]
        extra = [learned[s] - optimal_steps[s] for s in reached]
        runs.append({
            "seed": seed,
            "reach": len(reached) / len(starts),
            "optimal": len(optimal_from) / len(starts),
            "extra": float(np.mean(extra)) if extra else float("nan"),
            "train_success_last200": stats["goals"][-200:].mean(),
            "goals": stats["goals"],
        })

    # Learning curve (mean over seeds) and per-seed table.
    window = 50
    curves = np.array([np.convolve(r["goals"], np.ones(window) / window, mode="valid") for r in runs])
    x = np.arange(window, agent.N_EPISODES + 1)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.fill_between(x, curves.min(axis=0), curves.max(axis=0), color="#9ec5f4", alpha=0.6, lw=0,
                    label="Range over 5 seeds")
    ax.plot(x, curves.mean(axis=0), color="#2a78d6", lw=2, label="Mean")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Episodes reaching the base")
    ax.set_title(f"Q-learning: success rate, moving average over {window} episodes", loc="left")
    ax.grid(color="#e6e5e1")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "evaluation.png"), dpi=160)

    lines = ["| Seed | Start cells reaching the base | Start cells on an optimal path | Extra steps vs optimal (mean) | Training success, last 200 episodes |",
             "|---:|---:|---:|---:|---:|"]
    for r in runs:
        lines.append(f"| {r['seed']} | {r['reach']:.1%} | {r['optimal']:.1%} | {r['extra']:.2f} | {r['train_success_last200']:.1%} |")
    mean = lambda k: np.mean([r[k] for r in runs])  # noqa: E731
    lines.append(f"| **Mean** | **{mean('reach'):.1%}** | **{mean('optimal'):.1%}** | **{mean('extra'):.2f}** | "
                 f"**{mean('train_success_last200'):.1%}** |")
    header = (f"Maze {agent.GRID_WIDTH} x {agent.GRID_HEIGHT}, {len(starts)} start cells, "
              f"{agent.N_EPISODES} episodes per seed. Optimal policy from value iteration "
              f"(gamma = {agent.GAMMA}). Mean optimal path: {np.mean(list(optimal_steps.values())):.1f} steps.\n\n")
    with open(RESULTS, "w", encoding="utf-8") as f:
        f.write(header + "\n".join(lines) + "\n")
    print(header + "\n".join(lines))


if __name__ == "__main__":
    main()
