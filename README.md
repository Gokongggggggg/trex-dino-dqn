# 🦖 T-Rex Dino Runner - Rule-Based vs Q-Table vs DQN

Autonomous T-Rex Dino runner agent using a **feature-based Deep Q-Network (DQN)** on a
custom 2D environment with an **11-feature state vector** (no pixels, no CNN), compared
against a **Rule-Based** heuristic and a **tabular Q-learning (Q-Table)** baseline, plus a
**Streamlit** web app to watch every agent play live, inspect Q-values and read the
benchmark results.

The environment is **Hard-only**: dense gaps with close "cactus then high-bird" combos and
**max speed (15) from step 0**. This is a stress-test configuration where the scripted
Rule-Based heuristic loses on every single episode and only an RL agent that uses the
second obstacle's features (`obs2_dist` / `obs2_y`) survives. There is no Normal mode.

The benchmark compares three agents, played until crash (no step cap, 22 identical seeds):
**Rule-Based**, **Q-Table** (tabular Q-learning on a discretized state) and **DQN**
(final checkpoint, ep 2842). Result: DQN 36,245 mean, Q-Table 2,242, Rule-Based 219.

---

## 1. Struktur folder (folder structure)

```text
dino/
├── env.py                  # The environment: physics, 11-feature state, collision, Hard-only
│                           #   dense-combo spawning, reward, PIL frame renderer
├── agent.py                # ReplayBuffer, MLP Q-network (11-128-128-3), DQNAgent (DQN and
│                           #   Double DQN), QTableAgent + encode_qtable_state (tabular
│                           #   Q-learning on a discretized state), RuleBasedAgent baseline
├── train.py                # DQN training loop (train_agent), greedy validation, evaluate_agent
│                           #   / benchmark_agents, CSV/JSON logging, CLI
├── train_qtable.py         # Tabular Q-learning training baseline (same env, seeds, budget):
│                           #   350k env steps -> checkpoints/qtable_final.json + logs/qtable_log.csv
├── app.py                  # Streamlit web app: Live Demo tab (full-width uncapped game,
│                           #   auto-play, telemetry, Q-value bars) + Benchmark tab (static
│                           #   Rule-Based vs Q-Table vs DQN table)
├── requirements.txt        # torch, numpy, pandas, matplotlib, streamlit, pillow
├── plan.md                 # Product Requirements Document (PRD) from the course
├── README.md               # This file
├── checkpoints/            # Final trained weights (v5 run, seed 42)
│   ├── dqn_final.pth       #   DQN final (ep 2842) -> the DQN entry in the benchmark
│   ├── dqn_best.pth        #   DQN Best (ep 1500, validation pick) - on disk, NOT in the benchmark
│   ├── dqn_ep50.pth, dqn_ep300.pth, dqn_ep500.pth, dqn_ep1000.pth   # periodic snapshots
│   ├── qtable_final.json   #   Q-Table (tabular Q-learning, 1,577 visited states)
│   ├── doubledqn_best.pth  #   Double DQN Best (ep 275) - kept for reference
│   ├── doubledqn_final.pth #   Double DQN Final (ep 2996) - kept for reference
│   └── doubledqn_ep50.pth, doubledqn_ep300.pth, doubledqn_ep500.pth, doubledqn_ep1000.pth
├── logs/                   # Results of the final (v5) run
│   ├── benchmark_uncapped.csv  # Rule-Based, Q-Table, DQN played until crash (22 seeds);
│   │                           #   this is what the app Benchmark tab shows
│   ├── benchmark.csv           # capped reference benchmark (100 ep, max 3000 steps)
│   ├── qtable_log.csv          # per-episode Q-Table training log
│   ├── dqn_log.csv             # per-episode DQN training log (reward, score, steps, epsilon,
│   │                           #   avg_loss, val_score, env_steps, elapsed_s ...)
│   ├── doubledqn_log.csv       # same columns for Double DQN
│   └── training_config.json    # hyperparameters, run metadata, benchmarks, conclusions
├── runs/                   # Experiment history (logs + configs only, old checkpoints removed)
│   ├── v1_prd/             #   first run with the exact PRD hyperparameters (collapsed)
│   ├── v2/                 #   tuned hyperparameters without reward scaling (collapsed)
│   ├── v3/                 #   reward scaling fix, Normal env (reached the old cap)
│   ├── v4/                 #   old Hard env, before the combo-spawn bug fix
│   └── v5/                 #   FINAL run: Hard-only env, max speed from step 0
│       ├── dqn/, double/   #     per-algorithm logs + training_config.json
│       ├── dqn_train.log, double_train.log       # training stdout
│       ├── uncapped_eval.log                     # uncapped test, 12 seeds, 4 checkpoints
│       ├── uncapped_dqn_best_vs_final.log        # uncapped test, fresh 10 seeds
│       ├── uncapped_alive_seeds.log              # the 2 seeds alive at 50k steps, rerun to death
│       ├── uncapped_parsed.json                  # parsed per-seed scores
│       └── benchmark_5rows.log                   # log of an older capped 5-row benchmark
└── streamlit_server.log    # runtime log of the Streamlit server (created when app.py runs)
```

---

## 2. Alur kerja end-to-end (what was done, start to finish)

### Step 1 - Read the PRD and scope the project
Parse the PRD into hard requirements: feature-based state (no pixels/CNN), 3 actions,
reward table, DQN, baselines, Streamlit app with live viewer + telemetry/Q-values +
benchmark, and success criteria. Baseline files (`env.py`, `agent.py`, `train.py`,
`app.py`) implemented the PRD first (run `runs/v1_prd`); the recipe was then tuned only
where the evidence demanded it (section 6 lists every deviation and its reason).

### Step 2 - Build the environment (`env.py`)
* Frame-based deterministic 2D physics: gravity 1.0, jump velocity 15 (apex ~112 px, air
  time ~31 frames), 3 actions (RUN / JUMP / DUCK; DUCK in air = fast-fall).
* **11 normalized state features**: dino y, dino velocity, ducking flag, speed, and for the
  first two upcoming obstacles: distance, width, height, bottom y.
* Cactus groups (1-3 small or 1-2 big) and pterodactyls at 3 height bands (low = must jump,
  mid = must duck, high = run under).
* Reward: +0.1 per alive step, +10 per obstacle passed, -100 on collision, -0.05 for
  jumping/ducking with nothing nearby. Score = `int(distance / 10)`.
* Gymnasium-style API (`reset(seed)` / `step(action)`), PIL renderer for the app.
* Every random choice (obstacle kind, size, bird height, gap, combo roll) is drawn from
  `np.random.default_rng(seed)`: same seed = identical track for every agent.

### Step 3 - Design the Hard-only stress-test environment
* Normal mode was solvable by the Rule-Based heuristic on 100% of episodes, so RL could
  only tie it, never beat it. Kept only a Hard env:
  * gaps tightened to 28-50 frames between obstacles,
  * "combo" pattern (probability 0.5 when the preceding gap is >= 38 frames): a single
    small cactus followed closely by a HIGH bird placed 16 frames after the cactus
    crossing. A normal 8-frame jump lead crashes into the bird; the safe play is a ~16
    frame early jump, which clears the cactus at the apex and lands under the bird. The
    combo is only detectable with the second-obstacle features (`obs2_dist`, `obs2_y`).
  * speed fixed at `MAX_SPEED = 15` from step 0 (no slow warm-up).
* Verified solvability before training: a scripted `obs2`-aware heuristic reaches the
  3000-step cap (score 4500) on 30/30 seeds, while `RuleBasedAgent` (8-frame lead, only
  looks at obstacle 1) dies on 30/30. In the uncapped benchmark Rule-Based dies on all
  22/22 seeds to pterodactyl combos (mean 218.8).
* Fixed a spawn bug found during this stress test: the combo run-up check used a stale
  (not scrolled) obstacle position, so combos could only ever appear as the FIRST obstacle
  (~50% of episodes) and Rule-Based quietly survived the rest. It now gates on the actual
  rolled gap in frames.

### Step 4 - Agents (`agent.py`)
* `RuleBasedAgent` (baseline): fixed rules on the state vector: JUMP 8 frames before a
  cactus / low bird, DUCK 20 frames before a mid bird, RUN under high birds; ignores obs2.
* `QTableAgent` + `encode_qtable_state` (baseline): tabular Q-learning with no neural
  network. The 11-feature state is discretized into an integer key: dino vertical state
  (ground, or 4 height bands x up/down = 9 codes), obstacle 1 (kind x 7 distance buckets x
  2 width buckets = 70), obstacle 2 (kind x 5 distance buckets = 25) -> at most 15,750
  keys. Q(s, a) is a dictionary of 3-vectors; online 1-step Q-learning update with
  epsilon-greedy exploration (alpha 0.1, gamma 0.99, epsilon 1.0 -> 0.05 over 180k steps,
  reward scale 0.01, 350k env steps).
* `DQNAgent`: MLP 11-128-128-3 (ReLU), Adam, Smooth L1 loss, epsilon-greedy, replay buffer
  and a target network. `double=False` is standard DQN (max over next-state actions from
  the target net); `double=True` is Double DQN (action chosen by the policy net, value
  taken from the target net).
* Checkpoint save/load with metadata (`episode`, `val_mean_score`, `algo`).

### Step 5 - Train, debug instability, and pick the final recipe (v1 -> v5)
DQN training loop (`train.py`): deterministic episode seeds (`seed*100000 + ep`), greedy
validation on 5 fixed seeds every 25 episodes (max 2000 steps) to select the `Best`
checkpoint (ties keep the latest), periodic snapshots (Ep 50/300/500/1000), Final
checkpoint, per-episode CSV log and `training_config.json`.

Five iterations were needed for DQN (history in `runs/`, details in section 8):

| Run | Change | Result |
| --- | --- | --- |
| v1 (`v1_prd`) | exact PRD hyperparameters, Normal env | learned to ~300-400 then collapsed to ~30-50 when epsilon -> 0.01 |
| v2 | gamma 0.99, lr 3e-4, buffer 200k, Polyak tau=0.005, linear epsilon -> 0.05, no reward scaling | DQN peaked then collapsed, Double DQN diverged (loss 35 -> 190) |
| v3 | **reward scale 0.01** (learning signal only), 250k steps | reached the old Normal cap (DQN 3689) |
| v4 | v3 recipe in the old Hard env, 350k steps | RL beat Rule-Based in Hard mode, but Rule-Based survived 38% of episodes because of the combo-spawn bug |
| **v5 (final)** | Hard-only env, fixed speed 15 from step 0, combo bug fixed, 350k steps | Rule-Based loses 100/100; DQN Final 4228.7 capped, uncapped mean 36,245 |

Final DQN settings: lr 3e-4, gamma 0.99, batch 64, buffer 200k, tau 0.005, update every 2
env steps, epsilon linear 1.0 -> 0.05 over 180k env steps, reward scale 0.01, 350k env
steps. DQN training on CPU: 1092 s (2842 episodes). Double DQN (same loop) 1129 s (2996
episodes). Q-Table (`python train_qtable.py`, same env/seeds/budget): 350,200 env steps,
4884 episodes, 27.5 s, 1,577 distinct states visited, training score (last 25 ep) 436.3.

### Step 6 - Evaluate (benchmark methodology)
Uncapped benchmark (`logs/benchmark_uncapped.csv`, shown in the app): every agent plays
until crash (no step cap, epsilon = 0) on 22 identical seeds (12345-12356 and
23456-23465), Hard-only env at max speed 15:

| Agent | Mean | Min | Max |
| --- | ---: | ---: | ---: |
| Rule-Based | 218.8 | 54 | 1,228 |
| Q-Table | 2,242.5 | 204 | 6,723 |
| DQN (final, ep 2842) | **36,245.1** | 981 | **85,429** |

Full stats (median, std, avg steps, death types) are in the CSV. Q-Table is clearly not
enough: it beats Rule-Based ~10x, but DQN beats Q-Table ~16x in mean and ~13x in max.
Where Q-Table breaks (the same 22 seeds): 11/22 deaths are pterodactyls (combo) and 11/22
are cacti; median 1,665, best run 6,723 (121 obstacles), average 40.5 obstacles passed.
It never learns a reliable ~16-frame early jump: the 8-16 and 16-24 frame buckets merge
the safe/unsafe leads into the same cell, and only 1,577 of the 15,750 possible cells
were ever visited, so most combo states simply have no learned value. DQN, with function
approximation, generalizes across the continuous features: 0 pterodactyl deaths in 22
runs, all 22 deaths are rare cactus timing slips, max 85,429.

### Step 7 - Build the Streamlit app (`app.py`)
* **Live Demo tab**: full-width game frame with **no step cap** (`max_steps=None`, plays
  until it actually crashes); `Start` / `Pause` / `Reset`; **live auto-play ON by default**
  (starts immediately on page load, and after every crash waits 0.8 s then starts a new
  random track automatically); agent selector (Rule-Based / DQN / Double DQN / Q-Table)
  and checkpoint selector (DQN = Final only; Double DQN = Best/Final; Q-Table = Final);
  telemetry panel with score, action, speed, obstacles passed, survival steps, episode,
  track seed, plus live Q-value bars for Run/Jump/Duck (Q-Table shows its table values,
  Rule-Based shows "No Q-values").
* **Benchmark tab**: static table + mean-score bar chart, no input widgets and no Run
  button: **Rule-Based, Q-Table, DQN**, uncapped, 22 seeds, loaded from
  `logs/benchmark_uncapped.csv`. Table columns: Checkpoint, Mean Score, Min Score, Max Score.
* Fixed simulation speed **FPS = 60 simulation steps/second** (no slider): the loop advances
  the env on a wall-clock schedule; rendering is decoupled and capped at ~24 fps;
  telemetry/status refresh ~4x per second. Frames are inline PNG data URIs drawn with
  `st.html` (the earlier `st.image` path created a new media file per frame and got slower
  over time). Inference + env step is only ~0.44 ms/step, so the browser/DOM update is the
  real limit, not the model.
* The blocking live loop is deliberately placed LAST in the script (after both tabs), so
  the Benchmark tab is rendered before auto-play starts looping. Before this fix the script
  never reached the Benchmark code while auto-play was running, which made the tab empty.
* Removed on request: Training Analytics tab, difficulty switch (Hard-only), seed input,
  Random agent, in-app benchmark runner, title caption, "Model & state space" expander,
  FPS slider, DQN Best from the comparison.

### Step 8 - Verify, clean up, publish
* `streamlit.testing.v1.AppTest`: no exceptions on load, tabs, live episode (Rule-Based dies
  at step ~120-220 to a combo, DQN plays to the end, Q-Table loads and acts), Q bars,
  benchmark table (3 rows), seed changes on Reset, auto-play off-path.
* Real browser (local Chromium via CDP): tabs, full-width image, benchmark tab populated
  while the game is running, auto-play on load, Pause interrupts the loop.
* Cleaned unused files (old logs, failed experiment grid dirs, old run checkpoints);
  kept `runs/` logs + configs as experiment history.
* Pushed to GitHub: `Gokongggggggg/trex-dino-dqn` (public). Streamlit deployment:
  `https://chromedino.streamlit.app/`.

---

## 3. Quick start (Windows PowerShell)

```powershell
cd C:\Users\User\Documents\dino
.\.venv\Scripts\Activate.ps1        # Python 3.13 venv (torch 2.7, streamlit 1.52 already installed)

# 1) Train DQN (defaults = final recipe, 350k env steps)
python train.py --algo dqn               # ~18 min on CPU; logs/checkpoints written
python train_qtable.py                   # Q-Table baseline, ~30 s, same env/seeds/budget

# 2) Launch the web app
streamlit run app.py                     # http://localhost:8501
```

If PowerShell blocks activation: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned`.
First Streamlit page load takes ~10-15 s (torch import).

Useful CLI flags of `train.py` (defaults = final recipe):

| flag | default | meaning |
| --- | --- | --- |
| `--algo` | `both` | `dqn`, `double`, `both` |
| `--total-steps` | `350000` | stop after N environment steps (0 = use `--episodes`) |
| `--episodes` | `100000` | episode cap (training normally stops earlier via `--total-steps`) |
| `--lr` | `3e-4` | Adam learning rate |
| `--gamma` | `0.99` | discount factor |
| `--buffer-capacity` | `200000` | replay buffer size |
| `--batch-size` | `64` | minibatch size |
| `--tau` | `0.005` | Polyak soft target update per gradient step (`0` = hard sync every `--target-update-every 500`) |
| `--update-every` | `2` | one gradient step every N environment steps |
| `--eps-schedule` | `step` | `step` = linear 1.0 -> 0.05 over `--eps-decay-steps 180000`; `episode` = PRD x0.995 per episode |
| `--reward-scale` | `0.01` | constant scaling of the reward for the learning signal only |
| `--val-every` / `--val-episodes` | `25` / `5` | greedy validation on fixed seeds `9_000_000+seed*1000+i`; saves `*_best.pth` (ties keep the latest checkpoint) |
| `--eval-only` | - | benchmark saved checkpoints without training |
| `--eval-episodes` / `--eval-checkpoint` | `30` / `best` | benchmark size and which checkpoint (`best`/`final`) |

`train_qtable.py` flags: `--total-steps 350000`, `--alpha 0.1`, `--gamma 0.99`,
`--eps-decay-steps 180000`, `--eps-end 0.05`, `--reward-scale 0.01`, `--seed 42`,
`--max-steps 2000`, `--save-dir checkpoints`, `--log-dir logs`.

(`--hard`/`--no-hard` and `--eval-start-speed` no longer exist: the env is always the
Hard dense-combo env at max speed from step 0.)

---

## 4. MDP definition (implemented in `env.py`)

| Element | Implementation |
| --- | --- |
| **State (11)** | `dino_y`, `dino_vel_y`, `dino_is_ducking`, `game_speed`, `obs1_dist`, `obs1_width`, `obs1_height`, `obs1_y`, `obs2_dist`, `obs2_width`, `obs2_y` - all normalized |
| **Actions (3)** | `0` RUN/IDLE · `1` JUMP (on ground only) · `2` DUCK (on ground: duck, height 25; in air: fast-fall) |
| **Speed** | fixed at `MAX_SPEED = 15.0` px/frame from step 0 (no acceleration; the normalized speed feature is always 1.0) |
| **Obstacles** | Cactus groups (1-3 small: 20 px wide, 34-46 px tall; 1-2 big: 28 px wide, 52-62 px tall) and pterodactyls at 3 heights: low (bottom 8 -> must JUMP), mid (30 -> must DUCK), high (80 -> free, never jump while over it) |
| **Physics** | `GRAVITY=1.0`, `JUMP_VEL=15` (apex ~112 px at jump frame ~15, air time ~31 frames) |
| **Spawning** | Gap between obstacles = `Uniform(28, 50)` frames x speed |
| **Reward** | `+0.1` per surviving step · `+10.0` per obstacle passed · `-100.0` on collision · `-0.05` for JUMP/DUCK with no obstacle within 25 frames |
| **Episode end** | `terminated` = collision (cactus / pterodactyl), `truncated` = step cap (`--max-steps`, default 2000 training / 3000 evaluation). The live app demo uses `max_steps=None`: **no cap at all**, the dino plays honestly until it crashes |
| **Score** | Chrome-style `int(distance / 10)` - at 3000 steps and speed 15 the cap is **4500** |

`DinoEnv` follows the Gymnasium API: `obs, info = env.reset(seed=...)`,
`obs, reward, terminated, truncated, info = env.step(action)`.

### The Hard-only environment ("dense combos")

* **Tight gaps**: 28-50 frames of travel between obstacles.
* **Combo pattern**: with probability 0.5, provided the gap since the previous obstacle is
  at least 38 frames, a **single small cactus is followed closely by a HIGH pterodactyl**.
  The bird is placed so that its crossing starts `16 frames` (x speed) after the cactus
  crossing. A normal 8-frame jump lead clears the cactus but reaches the bird while the
  dino is still ~90 px up (bird spans 80-110 px) -> collision. The safe play is to
  **jump earlier (~16-frame lead)**: clear the cactus near the apex and be descending below
  35 px when the bird arrives, landing underneath it. This needs `obs2_dist` / `obs2_y` -
  the second-obstacle features the PRD state vector already provides.
* The **first obstacle is also combo-eligible** (it starts 330 px = 22 frames ahead).
* **Why Rule-Based loses every time**: `RuleBasedAgent` always jumps at an 8-frame lead
  and only looks at obstacle 1, so every combo kills it. In the uncapped benchmark it dies
  to a pterodactyl on **22/22 episodes** (mean score 218.8). A reference scripted heuristic
  that also reads `obs2` (close high bird behind a cactus -> 16-frame lead) reaches the
  4500-step cap on **30/30 seeds**, proving the combos are solvable - the RL agent learns
  the same early-jump rule from reward only.

---

## 5. Agents (`agent.py`)

| Agent | Type | Notes |
| --- | --- | --- |
| `RuleBasedAgent` | baseline | static heuristic on the state vector: JUMP 8 frames before a cactus / low bird, DUCK 20 frames before a mid bird, RUN under high birds; ignores obstacle 2 |
| `QTableAgent` | baseline (tabular RL) | discretized state (max 15,750 keys), dictionary Q-table, online 1-step Q-learning, alpha 0.1, gamma 0.99, epsilon 1.0 -> 0.05 |
| `DQNAgent(double=False)` | learning | MLP `11 -> 128 -> 128 -> 3`, ReLU, Adam, Smooth L1 loss, replay buffer, target net (Polyak or hard sync), epsilon-greedy |
| `DQNAgent(double=True)` | learning (extra) | **Double DQN**: next action chosen by the policy net, evaluated by the target net; trained in the same run, kept for reference |

---

## 6. Training recipe - final defaults vs original PRD

The PRD's exact hyperparameters were implemented first (`runs/v1_prd`). With them DQN
(and Double DQN) were unstable: they reached ~300-400 training score and then **collapsed
back to ~30-50** when epsilon approached 0.01 (the 50k replay buffer filled with short
failure episodes -> "death-trap" fixed point; see `runs/`). The numbers were therefore
tuned (PRD is not rigid):

| Knob | PRD | Final | Why |
| --- | --- | --- | --- |
| reward signal | `-100 / +10 / +0.1 / -0.05` | same, **x0.01** for learning (`reward_scale=0.01`) | Same optimal policy. With raw rewards Q ~ +/-100 and Smooth L1 (beta=1) is saturated everywhere (constant gradient +/-1), so the Q-function never converges precisely; scaled Q ~ +/-1 sits in the quadratic region. **Biggest fix.** |
| lr (Adam) | `1e-3` | `3e-4` | less oscillation |
| gamma | (open) | `0.99` | long-horizon survival reward |
| replay buffer | `50,000` | `200,000` | keeps good trajectories when failure episodes arrive |
| target net | hard sync every 500 steps | **Polyak soft update `tau=0.005`** per gradient step (`--tau 0` for hard sync) | smoother targets |
| gradient step | every step | every **2** env steps (`--update-every 2`) | ~2x more env steps per wall-clock |
| epsilon schedule | x0.995 per episode -> 0.01 | **linear 1.0 -> 0.05 over 180k env steps**, floor **0.05** | old schedule hit 0.01 after ~150k steps (per episode!) -> exploration vanished before learning finished; floor 0.05 prevents the death-trap |
| training length | 1000-1500 episodes (~160k steps) | **350k env steps** (`--total-steps`) | enough data |
| environment | Normal (PRD) | **Hard-only**: dense combos, max speed 15 from step 0 | Rule-Based must lose; the combo needs obs2 features; no slow warm-up |
| checkpoints | Ep 50/300/Final | Ep 50/300/500/1000 + `Best` + Final (the comparison uses Final, ep 2842) | model selection - late training still oscillates |
| unchanged | batch 64, network 11-128-128-3, Smooth L1, state/action spaces, obs physics, env reward table | same | - |

---

## 7. Streamlit app (`app.py`)

| PRD item | Where |
| --- | --- |
| FR-01 Agent & checkpoint selector | sidebar: agent dropdown (Rule-Based / DQN / Double DQN / Q-Table) + checkpoint dropdown (DQN: `Final` only; Double DQN: `Best`, `Final`; Q-Table: `Final`). Changing the agent/checkpoint restarts a fresh episode (auto-play keeps going). |
| FR-02 Live gameplay viewer | **Live Demo** tab: full-width 800x190 rendered frames (scaled as large as the page allows) + `Start` / `Pause` / `Reset` (works mid-episode). **No step cap**: the env runs with `max_steps=None`, so the dino plays until it actually crashes (truncation never happens in the live demo). **Live auto-play is ON by default** (sidebar checkbox "Live auto-play (continuous)"): the game starts playing immediately when the page loads and automatically continues with a new random track after every crash (0.8 s pause on the crash frame). Pause stops it, Start continues, Reset forces a new episode. Every new episode gets a new random track seed automatically (no seed input); the seed is shown as "Track seed" in the telemetry. |
| FR-03 Live telemetry & Q-value inspector | panel below the game: score, action, speed, obstacles passed, survival steps, episode, track seed + live Q-value bars for Run / Jump / Duck (argmax highlighted; Q-Table shows its table values, Rule-Based shows "No Q-values") |
| FR-04 Benchmark tab | **Benchmark** tab: static table with no input widgets: **Rule-Based, Q-Table, DQN only**, played until crash (no step cap, max score is the real death score), 22 identical seeds. Columns: Checkpoint, Mean Score, Min Score, Max Score + mean-score bar chart. Loaded from `logs/benchmark_uncapped.csv`. (The earlier 100-episode capped table remains in `logs/benchmark.csv` for reference.) |
| FR-05 Training analytics tab | removed from the UI on request; training logs/CSVs are still written by `train.py` (`logs/dqn_log.csv`, `logs/doubledqn_log.csv`, `logs/qtable_log.csv`) and can be plotted from a notebook/CLI |
| FR-06 Simulation speed | fixed **FPS = 60 simulation steps/second** (no slider any more). The loop advances the env on a wall-clock schedule; rendering is decoupled and capped at ~24 fps (pushing one frame to the browser costs far more than one env step, so frames are skipped, not slowed down). Status line shows `simulation N steps/s · rendered M frames/s`. Performance notes: frames are inline PNG data URIs drawn with `st.html` (no `st.image` media files piling up), the game view is full width, and telemetry/status refresh at ~4 Hz. |

Reproducibility notes:

* Benchmark seeds are `base_seed + i` (12345+i in the logs), identical for every agent;
  validation seeds are `9_000_000 + seed*1000 + i`; training episode `ep` uses
  `seed*100000 + ep` (shared by DQN and Double DQN).
* Switching agent/checkpoint, pressing Reset mid-episode or reaching game over rebuilds
  cleanly; `Pause` interrupts the running loop immediately.
* Inference latency on CPU (single-threaded torch): 0.168 ms/step (DQN), 0.148 ms/step
  (Double DQN) - target was < 5 ms.

---

## 8. Results (final run v5 - Hard-only env, max speed from step 0, 350k env steps, seed 42)

### Uncapped benchmark: Rule-Based vs Q-Table vs DQN (no step cap, 22 seeds) - shown in the app

Played until crash (no 3000-step / 4500 cap), epsilon = 0, identical seeds (12345-12356
and 23456-23465), Hard-only env at max speed 15. Loaded from `logs/benchmark_uncapped.csv`;
raw DQN logs in `runs/v5/uncapped_eval.log` (first 12 seeds),
`runs/v5/uncapped_dqn_best_vs_final.log` (fresh 10) and `runs/v5/uncapped_alive_seeds.log`
(the two DQN episodes still alive after 50k steps were re-run with no cap and died at
80,955 and 85,429, both cactus timing slips). Q-Table and Rule-Based were evaluated on the
exact same 22 seeds with `max_steps=None`.

| Checkpoint | Seeds | Mean | Median | Min | Max | Std | Avg Steps | Cactus deaths | Bird deaths |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rule-Based | 22 | 218.8 | 54 | 54 | 1,228 | 274.3 | 146.0 | 0 | 22 |
| Q-Table | 22 | 2,242.5 | 1,665 | 204 | 6,723 | 1,880.0 | 1,495.2 | 11 | 11 |
| DQN (final, ep 2842) | 22 | **36,245.1** | **31,939.5** | 981 | **85,429** | 25,495.2 | **24,163.5** | 22 | 0 |

* **Rule-Based**: dies on 22/22 seeds to the pterodactyl combo (mean 218.8).
* **Q-Table**: beats Rule-Based ~10x, but is nowhere near DQN. It fails on half the seeds
  at the combo (11 bird deaths) and on the other half at cactus timing (11 cactus deaths);
  best run 6,723 (121 obstacles), average 40.5 obstacles passed. Its training score (last
  25 episodes) was only 436.3 and it visited 1,577 of the 15,750 possible discretized
  states. Reason: the state buckets are too coarse for the 8-frame vs 16-frame decision
  (the 8-16 and 16-24 buckets merge safe and unsafe leads) and most cells are never
  visited, so they have no learned value. This is the "hancur" part: Q-Table only learns
  the simple single-obstacle reflexes, not the combo early-jump.
* **DQN**: 0 pterodactyl deaths in 22 runs (it learned the early-jump combo), all 22 deaths
  are rare cactus timing slips; mean 36,245, max 85,429. Compared to Q-Table: ~16x mean,
  ~13x max; compared to Rule-Based: ~166x mean.

### Why Q-Table is not as strong as DQN (kenapa Q-Table kalah jauh)

The state space is continuous (11 float features), so there are effectively infinitely many
distinct states. Q-Table has to cut it into cells; DQN does not. Five concrete reasons:

1. **Discretization destroys timing precision.** The combo needs the difference between an
   8-frame jump lead (crash) and a ~16-frame lead (safe). Q-Table buckets are
   <=4 / <=8 / <=12 / <=16 / <=24 / >40 frames, so lead 8-12 and 16-24 are not separated
   cleanly (12-16 straddles the boundary), and dino height is only 4 coarse bands x
   up/down. Safe and unsafe situations land in the same cell, their Q values mix, and the
   argmax action is often wrong. DQN sees the distance as a continuous number and can
   separate 8 vs 16 frames.
2. **Sparse coverage, no generalization.** Only 1,577 of the 15,750 possible cells were
   ever visited (10%); unvisited cells have Q = 0 (blind actions). Every cell learns in
   isolation: a neighbor cell gets nothing for free. DQN has just 18,435 weights
   (11*128+128 = 1,536, 128*128+128 = 16,512, 128*3+3 = 387) shared across all states, so
   an unseen state still gets a sensible Q estimate from nearby training data. Note the
   table would have 15,750 x 3 = 47,250 entries if fully filled (4,731 actually visited),
   i.e. more parameters than DQN, but no sharing.
3. **No replay buffer.** Q-Table updates once per transition and throws the transition
   away; a rare successful combo pass is used once. DQN stores 200k transitions and
   re-learns from the rare ones thousands of times, and its target network (Polyak
   tau=0.005) keeps those updates stable.
4. **Sparse reward + long horizon.** +10 per obstacle and +0.1 per step have to propagate
   backwards cell by cell along every path, needing repeated visits along the whole chain.
   DQN's gradients propagate value across the whole state space at once (gamma=0.99).
5. **Curse of dimensionality.** Making buckets finer to fix the timing would explode the
   table (every extra bucket per dimension multiplies the count: hundreds of thousands to
   millions of cells), which can never be visited with a 350k-step budget. DQN is immune
   because it stores weights, not a table.

Verdict: Q-Table still learns the easy single-obstacle reflexes (hence ~10x Rule-Based:
2,242.5 vs 218.8), but collapses on the part that needs obs1+obs2 combined with precise
timing (the combo): 11/22 pterodactyl deaths, 11/22 cactus deaths, best run 6,723. The
problem is not Q-learning itself, it is that a tabular representation is a bad fit for a
continuous, timing-sensitive state. (Tile coding / finer features could improve it, at the
cost of a much bigger table; DQN avoids the trade-off.)

### Capped reference benchmark (3000-step cap, `logs/benchmark.csv`)

epsilon = 0, speed 15 from step 0, max 3000 steps, identical seeds 12345+i, 100 episodes.

| Agent | Mean | Max | Min | Std | Avg Steps | Avg Obst | Cactus hit | Bird hit | Trunc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rule-Based | 168.8 | 1228 | 54 | 188.6 | 112.6 | 2.8 | 0 | **100** | 0 |
| DQN (final, ep 2842) | **4228.7** | 4500 | 106 | 931.2 | 2819.1 | 77.3 | 10 | 0 | 90 |

`Avg Obst` = average obstacles passed per episode. Score = `int(distance / 10)`; 4500 is
the cap at 3000 steps (`truncated`, not a crash). Rule-Based never survives (100/100
pterodactyl collisions). DQN is at the cap on 90/100 episodes, 0 pterodactyl deaths.

### PRD success criteria - final assessment

1. **DQN > 10x Random mean score - MET** (Random baseline, since removed from the
   deliverable: mean 47.6; DQN 4228.7 capped = 88.8x, 36,245 uncapped).
2. **DQN higher or more stable than Rule-Based, especially at high speed - MET**
   (uncapped DQN 36,245 vs Rule-Based 218.8 mean; 100% of Rule-Based episodes die to the
   combo; speed is fixed at the max 15 from step 0).
3. **Streamlit app stable end-to-end - MET** (verified with `AppTest` and a real browser:
   live loop, auto-play, pause/resume/reset, agent/checkpoint switching, Q-value bars,
   benchmark tab).

### Training-instability experiment history (kept in `runs/`)

| Run | What | Outcome (greedy validation mean unless noted) |
| --- | --- | --- |
| `v1_prd` | exact PRD hyperparams, gamma 0.95, 1000 ep ~ 160k steps, Normal env | best val 1061 (DQN ep 550) / 1482 (Double ep 700), then collapse; Normal benchmark 682.7 / 757.2 |
| experiment grid (deleted after cleanup; results were: gamma 0.99 vs 0.95, seeds 42/7) | gamma 0.99 vs 0.95, seeds | gamma 0.99 collapsed every time; gamma 0.95 delayed it |
| `v2` | gamma 0.99, lr 3e-4, buffer 200k, tau 0.005, epsilon linear->0.05 over 250k steps, no reward scaling | DQN peaked 1087 then collapsed; Double diverged (loss 35->190) |
| `v3` | + **reward scale 0.01**, 250k steps, Normal env | DQN Best 3689 (val cap), Double 3446.8 Normal benchmark |
| `v4` | v3 recipe in the old Hard env, 350k steps | Double DQN 3265.2 > DQN 2207.8 > Rule-Based 1428.1 (Normal: Rule-Based capped 3689) |
| `v5` (final) | Hard-**only** env: fixed speed 15 from step 0 + combo run-up bug fixed (combos throughout, not only first obstacle), 350k steps | Rule-Based 100/100 combo deaths; DQN (final ep 2842) uncapped mean 36,245 vs Rule-Based 218.8 and Q-Table 2,242.5 |

Key lessons: the reward-function scale relative to the Smooth L1 loss was the difference
between "learns then collapses" and "reaches the cap"; a slower epsilon schedule and a
larger replay buffer kept it stable; and the run-up gate for combos must use the real
rolled gap, not a stale obstacle position (otherwise combos only spawn as the first
obstacle and Rule-Based quietly survives half the episodes). Q-Table shows the cost of
discretizing the state: coarse buckets cannot separate the 8-frame vs 16-frame jump leads
and the table stays sparse (1,577 of 15,750 cells), while the DQN's function approximation
generalizes across the continuous features and masters the combo.
