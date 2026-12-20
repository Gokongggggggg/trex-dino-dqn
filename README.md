# 🦖 T-Rex Dino Runner - DQN vs Double DQN (COMP6826001 Deep Learning)

Final project implementation of the PRD in `plan.md`:

> **Autonomous T-Rex Dino Runner Agent Using Feature-Based Deep Q-Network (DQN) and Double DQN**

A custom, dependency-light 2D T-Rex Dino runner environment with an **11-feature state
vector** (no pixels / no CNN), trained with **DQN** and **Double DQN** in PyTorch, plus a
**Streamlit** web app to watch the agents play live, inspect Q-values and read the
benchmark results.

The environment is **Hard-only**: dense gaps with close "cactus then high-bird" combos and
**max speed (15) from step 0**. This is the stress-test configuration where the scripted
Rule-Based heuristic loses on every single episode and only RL agents that use the second
obstacle's features (`obs2_dist` / `obs2_y`) survive. There is no Normal mode.

---

## 1. Struktur folder (folder structure)

```text
dino/
├── env.py                  # The environment: physics, 11-feature state, collision, Hard-only
│                           #   dense-combo spawning, reward, PIL frame renderer
├── agent.py                # ReplayBuffer, MLP Q-network (11-128-128-3), DQNAgent (DQN and
│                           #   Double DQN), RuleBasedAgent baseline, checkpoint load/save
├── train.py                # Training loop (train_agent), greedy validation + Best checkpoint,
│                           #   evaluate_agent / benchmark_agents, CSV/JSON logging, CLI
├── app.py                  # Streamlit web app: Live Demo tab (full-width game, telemetry,
│                           #   Q-value bars) + Benchmark tab (static DQN Best vs Final table)
├── requirements.txt        # torch, numpy, pandas, matplotlib, streamlit, pillow
├── plan.md                 # Product Requirements Document (PRD) from the course
├── README.md               # This file
├── checkpoints/            # Final trained weights (v5 run, seed 42)
│   ├── dqn_best.pth        #   DQN, best greedy validation score (ep 1500)
│   ├── dqn_final.pth       #   DQN, last training episode (ep 2842) -> strongest snapshot
│   ├── dqn_ep50.pth, dqn_ep300.pth, dqn_ep500.pth, dqn_ep1000.pth   # periodic snapshots
│   ├── doubledqn_best.pth  #   Double DQN, best validation score (ep 275)
│   ├── doubledqn_final.pth #   Double DQN, last training episode (ep 2996)
│   └── doubledqn_ep50.pth, doubledqn_ep300.pth, doubledqn_ep500.pth, doubledqn_ep1000.pth
├── logs/                   # Results of the final (v5) run
│   ├── dqn_log.csv         #   per-episode training log: reward, score, steps, epsilon,
│   │                       #   avg_loss, val_score, env_steps, elapsed_s ...
│   ├── doubledqn_log.csv   #   same columns for Double DQN
│   ├── benchmark_uncapped.csv  # DQN Best vs DQN Final, played until crash (22 seeds);
│   │                       #   this is what the app Benchmark tab shows
│   ├── benchmark.csv       #   capped reference benchmark (100 ep, max 3000 steps, 5 agents)
│   └── training_config.json#   all hyperparameters, run metadata, benchmarks, conclusions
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
│       └── benchmark_5rows.log                   # log of the capped 5-row benchmark
└── streamlit_server.log    # runtime log of the Streamlit server (created when app.py runs)
```

---

## 2. Alur kerja end-to-end (what was done, start to finish)

### Step 1 - Read the PRD and scope the project (later deviations documented)
Parse the PRD into hard requirements: feature-based state (no pixels/CNN), 3 actions,
reward table, DQN + Double DQN, 4 agents compared (Random, Rule-Based, DQN, Double DQN),
Streamlit app with live viewer + telemetry/Q-values + benchmark + training analytics, and
success criteria. Baseline files (`env.py`, `agent.py`, `train.py`, `app.py`) implemented
the PRD exactly first (run `runs/v1_prd`), then the recipe was tuned only where the
evidence demanded it (section 5 lists every deviation and its reason).

### Step 2 - Build the environment (`env.py`)
* Frame-based deterministic 2D physics: gravity 1.0, jump velocity 15 (apex ~112 px, air
  time ~31 frames), 3 actions (RUN / JUMP / DUCK, DUCK in air = fast-fall).
* **11 normalized state features**: dino y, dino velocity, ducking flag, speed, and for the
  first two upcoming obstacles: distance, width, height, bottom y.
* Cactus groups (1-3 small or 1-2 big) and pterodactyls at 3 height bands (low = must jump,
  mid = must duck, high = run under).
* Reward: +0.1 per alive step, +10 per obstacle passed, -100 on collision, -0.05 for
  jumping/ducking with nothing nearby. Score = `int(distance / 10)`.
* Gymnasium-style API (`reset(seed)` / `step(action)`), PIL renderer for the app.
* Every random choice (obstacle kind, size, bird height, gap, combo roll) is drawn from
  `np.random.default_rng(seed)` -> same seed = identical track for every agent.

### Step 3 - Design the Hard-only stress-test environment
* Normal mode was solvable by the Rule-Based heuristic on 100% of episodes (skipped to the
  step cap), so RL could only tie it, never beat it. Solution: keep only a Hard env:
  * gaps tightened to 28-50 frames between obstacles,
  * "combo" pattern (probability 0.5 when the preceding gap is >= 38 frames): a single
    small cactus followed closely by a HIGH bird placed 16 frames after the cactus
    crossing. A normal 8-frame jump lead crashes into the bird; the safe play is a ~16
    frame early jump, which clears the cactus at the apex and lands under the bird. The
    combo is only detectable with the second-obstacle features (`obs2_dist`, `obs2_y`).
  * speed fixed at `MAX_SPEED = 15` from step 0 (no slow warm-up).
* Verified solvability before training: a scripted `obs2`-aware heuristic reaches the
  3000-step cap (score 4500) on 30/30 seeds, while `RuleBasedAgent` (8-frame lead, only
  looks at obstacle 1) dies on 30/30. In the final 100-episode benchmark Rule-Based dies
  100/100 times to pterodactyl combos (mean 168.8).
* Fixed a spawn bug found during this stress test: the combo run-up check used a stale
  (not scrolled) obstacle position, so combos could only ever appear as the FIRST obstacle
  (~50% of episodes) and Rule-Based quietly survived the rest. It now gates on the actual
  rolled gap in frames.

### Step 4 - Agents (`agent.py`)
* `RuleBasedAgent` (baseline): fixed rules on the state vector: JUMP 8 frames before a
  cactus / low bird, DUCK 20 frames before a mid bird, RUN under high birds; ignores obs2.
* `DQNAgent`: MLP 11-128-128-3 (ReLU), Adam, Smooth L1 loss, epsilon-greedy, replay buffer
  and a target network. `double=False` is standard DQN (max over next-state actions from
  the target net); `double=True` is Double DQN (action chosen by the policy net, value
  taken from the target net).
* Checkpoint save/load with metadata (`episode`, `val_mean_score`, `algo`).

### Step 5 - Train, debug instability, and pick the final recipe (v1 -> v5)
Training loop (`train.py`): deterministic episode seeds (`seed*100000 + ep`, shared by DQN
and Double DQN), greedy validation on 5 fixed seeds every 25 episodes (max 2000 steps) to
select the `Best` checkpoint (ties keep the latest), periodic snapshots (Ep 50/300/500/1000),
Final checkpoint, per-episode CSV log and `training_config.json`.

Five iterations were needed (history in `runs/`, details in section 6):

| Run | Change | Result |
| --- | --- | --- |
| v1 (`v1_prd`) | exact PRD hyperparameters, Normal env | learned to ~300-400 then collapsed to ~30-50 when epsilon -> 0.01 |
| v2 | gamma 0.99, lr 3e-4, buffer 200k, Polyak tau=0.005, linear epsilon -> 0.05, no reward scaling | DQN peaked then collapsed, Double DQN diverged (loss 35 -> 190) |
| v3 | **reward scale 0.01** (learning signal only), 250k steps | reached the old Normal cap (DQN 3689) |
| v4 | v3 recipe in the old Hard env, 350k steps | RL beat Rule-Based in Hard mode, but Rule-Based survived 38% of episodes because of the combo-spawn bug |
| **v5 (final)** | Hard-only env, fixed speed 15 from step 0, combo bug fixed, 350k steps | Rule-Based loses 100/100; DQN / Double DQN reach 3928.6 / 4006.5 capped and up to 85,429 uncapped |

Final settings: lr 3e-4, gamma 0.99, batch 64, buffer 200k, tau 0.005, update every 2 env
steps, epsilon linear 1.0 -> 0.05 over 180k env steps, reward scale 0.01, 350k env steps.
Training time on CPU: DQN 1092 s (2842 episodes), Double DQN 1129 s (2996 episodes),
running the two processes in parallel.

### Step 6 - Evaluate (benchmark methodology)
1. **Capped benchmark** (`logs/benchmark.csv`): 100 episodes/agent, max 3000 steps, epsilon
   0, identical seeds 12345+i. Rule-Based 168.8, DQN Best 3928.6, DQN Final 4228.7,
   Double DQN Best 4006.5, Double DQN Final 1523.0. The cap (4500) hides differences between
   good policies, so it is kept only as a reference.
2. **Uncapped benchmark** (`logs/benchmark_uncapped.csv`, shown in the app): episodes run
   until crash (no step cap) on 22 seeds (12345-12356 and 23456-23465, fresh holdout), for
   the focused comparison **DQN Best vs DQN Final**:

   | Checkpoint | Seeds | Mean | Median | Min | Max | Std | Avg Steps | Cactus deaths | Bird deaths |
   | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
   | DQN Best (ep 1500) | 22 | 13,320.6 | 10,310 | 717 | 41,887 | 12,066.2 | 8,880.6 | 0 | 22 |
   | DQN Final (ep 2842) | 22 | **36,245.1** | **31,939.5** | 981 | **85,429** | 25,495.2 | **24,163.5** | 22 | 0 |

   Paired over the same seeds: Best - Final = -22,925 (SE 6,743, t = -3.40, W/L 7/15).
   DQN Best dies to the combo 22/22 times; DQN Final passes every combo (0 bird deaths)
   and only slips on cactus timing. Two episodes alive at the 50k-step safety net were
   re-run with no cap and died at 80,955 and 85,429.
3. **DQN vs Double DQN** was tested too (12 uncapped seeds): Best checkpoints are a tie
   (DQN 12,932 vs Double 9,256 mean, paired t=+0.75, W/L 6/6). Checkpoint maturity matters
   more than the algorithm variant here, so the project focus moved to DQN Best vs Final.

### Step 7 - Build the Streamlit app (`app.py`)
* **Live Demo tab**: full-width game frame, `Start` / `Pause` / `Reset`; every Start/Reset
  picks a new random track seed automatically (shown as "Track seed"); agent + checkpoint
  selector (Rule-Based, DQN, Double DQN; checkpoint `Best` or `Final` only); FPS slider
  15-60 = simulation steps/second; telemetry panel with score, action, speed, obstacles
  passed, steps, episode, seed, plus live Q-value bars for Run/Jump/Duck.
* **Benchmark tab**: static table + chart, **no input widgets and no Run button**: DQN
  Best vs DQN Final, uncapped, 22 seeds, loaded from `logs/benchmark_uncapped.csv`.
* Performance work: frames are sent as inline PNG data URIs rendered with `st.html` (the
  earlier `st.image` path created a new media file per frame and got slower over time);
  the simulation is driven by a wall-clock schedule while rendering is capped at ~24 fps
  and telemetry/status refresh ~4x per second; inference + env step is only ~0.44 ms/step,
  so the browser/DOM update is the real limit, not the model.
* Removed from the UI on request: Training Analytics tab, difficulty switch (Hard-only),
  seed input, Random agent, in-app benchmark runner.

### Step 8 - Verify and clean up
* `streamlit.testing.v1.AppTest`: no exceptions on load, tabs, live episode (Rule-Based dies
  at step ~120-220 to a combo, DQN Best plays to the 3000-step cap), Q bars, benchmark
  table, seed changes on Reset.
* Real browser (local Chromium via CDP): tabs, full-width image (1406x334 at 1700px
  viewport), live status line (`simulation 30 steps/s`, `rendered ~15 fps`), benchmark
  caption shows data loaded from CSV.
* Cleaned unused files (old logs, failed experiment grid dirs, old run checkpoints);
  kept `runs/` logs + configs as experiment history.

---

## 3. Quick start (Windows PowerShell)

```powershell
cd C:\Users\User\Documents\dino
.\.venv\Scripts\Activate.ps1        # Python 3.13 venv (torch 2.7, streamlit 1.52 already installed)

# 1) Train DQN + Double DQN (defaults = final recipe, 350k env steps each)
python train.py --algo both              # ~18 min per algorithm on CPU; logs/checkpoints written
python train.py --algo double            # or one algorithm at a time (run two terminals to go in parallel)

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
  and only looks at obstacle 1, so every combo kills it. In the final 100-episode benchmark
  it dies to a pterodactyl on **100/100 episodes** (mean score 168.8, 0 truncated). A
  reference scripted heuristic that also reads `obs2` (close high bird behind a cactus ->
  16-frame lead) reaches the 4500-step cap on **30/30 seeds**, proving the combos are
  solvable - the RL agents learn the same early-jump rule from reward only.

---

## 5. Agents (`agent.py`)

| Agent | Type | Notes |
| --- | --- | --- |
| `RuleBasedAgent` | baseline | static heuristic on the state vector: JUMP 8 frames before a cactus / low bird, DUCK 20 frames before a mid bird, RUN under high birds; ignores obstacle 2 |
| `DQNAgent(double=False)` | learning | MLP `11 -> 128 -> 128 -> 3`, ReLU, Adam, Smooth L1 loss, replay buffer, target net (Polyak or hard sync), epsilon-greedy |
| `DQNAgent(double=True)` | learning | **Double DQN**: next action chosen by the policy net, evaluated by the target net |

---

## 6. Training recipe - final defaults vs original PRD

The PRD's exact hyperparameters were implemented first (`runs/v1_prd`). With them both
agents were unstable: they reached ~300-400 training score and then **collapsed back to
~30-50** when epsilon approached 0.01 (the 50k replay buffer filled with short failure
episodes -> "death-trap" fixed point; see `runs/`). The numbers were therefore tuned (PRD
is not rigid):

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
| checkpoints | Ep 50/300/Final | Ep 50/300/500/1000 + **`Best`** (greedy validation every 25 episodes, 5 fixed seeds; ties keep the latest in the current code) + Final | model selection - late training still oscillates |
| unchanged | batch 64, network 11-128-128-3, Smooth L1, state/action spaces, obs physics, env reward table | same | - |

---

## 7. Streamlit app (`app.py`)

| PRD item | Where |
| --- | --- |
| FR-01 Agent & checkpoint selector | sidebar: agent dropdown + checkpoint dropdown (`Best`, `Final` only) - `Best` is the default. Changing the agent/checkpoint restarts a fresh episode (auto-play keeps going). |
| FR-02 Live gameplay viewer | **Live Demo** tab: full-width 800x190 rendered frames (scaled as large as the page allows) + `Start` / `Pause` / `Reset` (works mid-episode). **No step cap**: the env runs with `max_steps=None`, so the dino plays until it actually crashes (truncation never happens in the live demo). **Live auto-play is ON by default** (sidebar checkbox "Live auto-play (continuous)"): the game starts playing immediately when the page loads and automatically continues with a new random track after every crash (0.8 s pause on the crash frame). Pause stops it, Start continues, Reset forces a new episode. Every new episode gets a new random track seed automatically (no seed input); the seed is shown as "Track seed" in the telemetry. |
| FR-03 Live telemetry & Q-value inspector | panel below the game: score, action, speed, obstacles passed, survival steps, episode, track seed + live Q-value bars for Run / Jump / Duck (argmax highlighted) |
| FR-04 Benchmark tab | **Benchmark** tab: static table with no input widgets: **DQN Best vs DQN Final only**, played until crash (no step cap, max score is the real death score), 22 identical seeds. Columns: Seeds, Mean, Median, Min, Max, Std, Avg Steps, Cactus/Bird Deaths + mean-score bar chart. Loaded from `logs/benchmark_uncapped.csv`. (The earlier 100-episode capped table remains in `logs/benchmark.csv` for reference.) |
| FR-05 Training analytics tab | removed from the UI on request; training logs/CSVs are still written by `train.py` (`logs/dqn_log.csv`, `logs/doubledqn_log.csv`) and can be plotted from a notebook/CLI |
| FR-06 Simulation speed | fixed **FPS = 60 simulation steps/second** (no slider any more). The loop advances the env on a wall-clock schedule; rendering is decoupled and capped at ~24 fps (pushing one frame to the browser costs far more than one env step, so frames are skipped, not slowed down). Status line shows `simulation N steps/s · rendered M frames/s`. Performance notes: frames are inline PNG data URIs drawn with `st.html` (no `st.image` media files piling up), the game view is full width, and telemetry/status refresh at ~4 Hz. |

Reproducibility notes:

* Benchmark seeds are `base_seed + i` (12345+i in the logs), identical for every agent;
  validation seeds are `9_000_000 + seed*1000 + i`; training episode `ep` uses
  `seed*100000 + ep` (DQN and Double DQN see identical obstacle sequences).
* Switching agent/checkpoint, pressing Reset mid-episode or reaching game over rebuilds
  cleanly; `Pause` interrupts the running loop immediately.
* Inference latency on CPU (single-threaded torch): 0.168 ms/step (DQN), 0.148 ms/step
  (Double DQN) - target was < 5 ms.

---

## 8. Results (final run v5 - Hard-only env, max speed from step 0, 350k env steps, seed 42)

Final training: DQN 2842 episodes / 351,085 env steps in 1092 s; Double DQN 2996 episodes
/ 350,236 env steps in 1129 s on CPU (~320 env steps/s each, 2 processes in parallel).
`Best` checkpoints: **DQN ep 1500** (validation 3000.0 = the 2000-step val cap) and
**Double DQN ep 275** (validation 3000.0 = cap; validation saturates, strong checkpoints
tie at the cap). Note: the DQN **final** snapshot (ep 2842) is actually the strongest DQN
checkpoint (see below); the Double DQN final snapshot is much weaker (1523 on the capped
benchmark) - late training oscillates even after reward scaling, which is exactly why
`Best` exists.

### DQN Best vs DQN Final - why they differ

* `Best` = the checkpoint that scored highest on the greedy validation check (every 25
  episodes, 5 fixed seeds, max 2000 steps). For DQN the first time validation hit its
  cap (3000) was episode 1500, after only **47,417 env steps** (13% of training); the
  strict `>` rule kept it locked even though validation then dropped back (1766 at ep 1525)
  and hit the cap again 30 more times later.
* `Final` = the weights at the last episode (ep 2842, 351,085 env steps), not selected at
  all - it simply has 7x more experience. That is why it is stronger.
* Since v5 the selection rule is `>=`, so on future runs a validation tie keeps the latest
  (more trained) checkpoint instead of the first one to saturate the cap.

### Uncapped benchmark: DQN Best vs DQN Final (no step cap, 22 seeds) - shown in the app

Played until crash (no 3000-step / 4500 cap), epsilon = 0, identical seeds (12345-12356
and 23456-23465), Hard-only env at max speed 15. Loaded from `logs/benchmark_uncapped.csv`;
raw logs in `runs/v5/uncapped_eval.log` (first 12 seeds),
`runs/v5/uncapped_dqn_best_vs_final.log` (fresh 10) and `runs/v5/uncapped_alive_seeds.log`
(the two episodes still alive after 50k steps were re-run with no cap and died at score
80,955 and 85,429, both cactus timing slips).

| Checkpoint | Seeds | Mean | Median | Min | Max | Std | Avg Steps | Cactus deaths | Bird deaths |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DQN Best (ep 1500) | 22 | 13,320.6 | 10,310 | 717 | 41,887 | 12,066.2 | 8,880.6 | 0 | 22 |
| DQN Final (ep 2842) | 22 | **36,245.1** | **31,939.5** | 981 | **85,429** | 25,495.2 | **24,163.5** | 22 | 0 |

Paired over the same 22 seeds: Best - Final = -22,925 (SE 6,743, **t = -3.40**, W/L 7/15)
-> **DQN Final is significantly stronger than DQN Best**. The failure modes flipped
completely: DQN Best still dies to the cactus+high-bird combo 22/22 times; DQN Final
passes every combo (0 bird deaths) and only ever misses a cactus timing window. Per-batch
means: first 12 seeds Best 12,932 / Final 42,624; fresh 10 seeds Best 13,787 / Final
28,590.

### Capped reference benchmark (3000-step cap, `logs/benchmark.csv`)

epsilon = 0, speed 15 from step 0, max 3000 steps, identical seeds 12345+i, 100 episodes.

| Agent | Mean | Max | Min | Std | Avg Steps | Avg Obst | Cactus hit | Bird hit | Trunc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rule-Based | 168.8 | 1228 | 54 | 188.6 | 112.6 | 2.8 | 0 | **100** | 0 |
| DQN (Best, ep 1500) | 3928.6 | 4500 | 277 | 1162.0 | 2619.1 | 71.8 | 0 | 27 | 73 |
| DQN (Final, ep 2842) | **4228.7** | 4500 | 106 | 931.2 | 2819.1 | 77.3 | 10 | 0 | 90 |
| Double DQN (Best, ep 275) | **4006.5** | 4500 | 39 | 1089.7 | 2671.1 | 73.3 | 3 | 18 | 79 |
| Double DQN (Final, ep 2996) | 1523.0 | 4500 | 96 | 1304.1 | 1015.5 | 27.7 | 79 | 12 | 9 |

`Avg Obst` = average obstacles passed per episode. Score = `int(distance / 10)`; 4500 is
the cap at 3000 steps (`truncated`, not a crash).

* **Rule-Based never survives**: 100/100 episodes end in a pterodactyl collision (the
  cactus+high-bird combo), mean score 168.8, zero truncated.
* **DQN Final is the strongest snapshot**: 4228.7 mean, 90/100 episodes at the 4500 cap,
  **0 pterodactyl deaths**. DQN Best 3928.6 (73/100 cap, 27 bird deaths), Double DQN Best
  4006.5 (79/100 cap, 18 bird deaths) and Double DQN Final 1523.0 (weak: 79 cactus
  collisions). Both algorithms stay ~23-25x above Rule-Based, and checkpoint maturity
  matters more than the DQN vs Double variant. (The Random agent was dropped from the
  deliverable per project focus; its measured mean was 47.6, i.e. the RL agents were >80x
  above it.)

### Other uncapped snapshots (12 seeds, reference)

Earlier uncapped test also covered the Double DQN checkpoints on the first 12 seeds:

| Checkpoint | Mean | Median | Min | Max | Deaths |
| --- | ---: | ---: | ---: | ---: | --- |
| DQN Best (ep 1500) | 12,932 | 7,193 | 717 | 41,887 | 12 bird |
| DQN Final (ep 2842) | 42,624 | 40,216 | 6,672 | 80,955 | 12 cactus |
| Double DQN Best (ep 275) | 9,256 | 7,414 | 2,298 | 26,358 | 3 cactus, 9 bird |
| Double DQN Final (ep 2996) | 1,912 | 838 | 114 | 9,057 | 10 cactus, 2 bird |

DQN Best vs Double DQN Best stayed a tie (+3,675, SE 4,919, t=+0.75, W/L 6/6); the
significant gaps were checkpoint quality (DQN Final > DQN Best > Double Final).

### PRD success criteria - final assessment

1. **DQN & Double DQN > 10x Random mean score - MET** (Random baseline, since removed
   from the deliverable: mean 47.6; DQN 3928.6 = 82.5x, Double DQN 4006.5 = 84.2x).
2. **Double DQN higher or more stable than Rule-Based, especially at high speed - MET**
   (4006.5 vs 168.8 mean; 100% of Rule-Based episodes die to the combo; speed is fixed at
   the max 15 from step 0).
3. **Streamlit app stable end-to-end - MET** (verified with `AppTest` and a real browser:
   live loop at the requested simulation speed, pause/resume/reset, agent/checkpoint
   switching, Q-value bars, benchmark tab).

### Training-instability experiment history (kept in `runs/`)

| Run | What | Outcome (greedy validation mean unless noted) |
| --- | --- | --- |
| `v1_prd` | exact PRD hyperparams, gamma 0.95, 1000 ep ~ 160k steps, Normal env | best val 1061 (DQN ep 550) / 1482 (Double ep 700), then collapse; Normal benchmark 682.7 / 757.2 |
| experiment grid (deleted after cleanup; results were: gamma 0.99 vs 0.95, seeds 42/7) | gamma 0.99 vs 0.95, seeds | gamma 0.99 collapsed every time; gamma 0.95 delayed it |
| `v2` | gamma 0.99, lr 3e-4, buffer 200k, tau 0.005, epsilon linear->0.05 over 250k steps, no reward scaling | DQN peaked 1087 then collapsed; Double diverged (loss 35->190) |
| `v3` | + **reward scale 0.01**, 250k steps, Normal env | DQN Best 3689 (val cap), Double 3446.8 Normal benchmark |
| `v4` | v3 recipe in the old Hard env, 350k steps | Double DQN 3265.2 > DQN 2207.8 > Rule-Based 1428.1 (Normal: Rule-Based capped 3689) |
| `v5` (final) | Hard-**only** env: fixed speed 15 from step 0 + combo run-up bug fixed (combos throughout, not only first obstacle), 350k steps | Rule-Based now 168.8 with 100/100 combo deaths; DQN Best 3928.6, DQN Final 4228.7 capped; uncapped DQN Final mean 36,245 vs Best 13,321 |

Key lessons: the reward-function scale relative to the Smooth L1 loss was the difference
between "learns then collapses" and "reaches the cap"; a slower epsilon schedule and a
larger replay buffer kept it stable; `Best` model selection (ties -> latest) guards against
the remaining oscillation; and the run-up gate for combos must use the real rolled gap,
not a stale obstacle position (otherwise combos only spawn as the first obstacle and
Rule-Based quietly survives half the episodes).
