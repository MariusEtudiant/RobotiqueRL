# Q-learning in a maze, checked against the exact optimum

A robot learns to reach its base in a 20 × 22 maze with tabular Q-learning (ε-greedy
exploration, random start cells). The maze is a deterministic Markov decision process with
known transitions, so its optimal policy can also be computed exactly by value iteration. The
evaluation compares the two, start cell by start cell.

## Results

Five seeds, 2,000 training episodes each, 303 start cells (details in [`results.md`](results.md)):

| | Mean over 5 seeds |
|---|---:|
| Start cells from which the learned policy reaches the base | 99.3% |
| Start cells where it follows an optimal path | 75.4% |
| Extra steps compared with the optimum (mean optimal path: 19.8 steps) | 0.50 |
| Training episodes reaching the base, last 200 | 100% |

![Learning curve](outputs_images/evaluation.png)

**What the comparison shows.** Training success reaches 100% on every seed, yet two seeds out
of five follow an optimal path from only 46 to 48% of the cells, against 93 to 95% for the other
three. Whole regions of the maze lock into a detour early in training and ε-greedy exploration,
which decays to 1%, never revisits them. A success rate alone would hide this; checking every
state against the value-iteration optimum does not.

## MDP

- **States:** free cells of the maze (304). **Actions:** up, down, left, right.
- **Rewards:** −1 per move, −5 for hitting a wall (the robot stays in place), +100 on reaching
  the base at (1, 1), which ends the episode.
- **Q-learning:** α = 0.2, γ = 0.95, ε decays from 0.3 to 0.01, at most 100 steps per episode.

## Run

```bash
pip install numpy matplotlib
cd scripts
python main.py        # train, then animate a path and plot the success rate
python evaluate.py    # Q-learning vs value iteration on 5 seeds -> results.md, outputs_images/
```

- `scripts/main.py`: environment, Q-learning, policy extraction, simulation
- `scripts/evaluate.py`: value iteration and the comparison
- `scripts/maze_layout.py`: the maze; edit it to try other layouts
- `scripts/compare_policy.py`, `visualisationQtable.py`, `inspectQtable.py`: policy and Q-table plots
- [`MARIUS_CASAMIAN_rapportRobotique_cm22205773.pdf`](MARIUS_CASAMIAN_rapportRobotique_cm22205773.pdf): course report (French)
