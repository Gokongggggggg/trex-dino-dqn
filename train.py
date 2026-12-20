"""
train.py - Training loop for DQN / Double DQN on the custom T-Rex Dino env.

What it does (PRD section 4.E + Deliverables):
  * Trains Standard DQN and/or Double DQN for N episodes (headless, no rendering).
  * Every episode uses a deterministic env seed (seed * 100000 + episode), so DQN
    and Double DQN are trained on the exact same sequence of obstacle layouts.
  * Saves checkpoints while learning  (e.g. ep 50, ep 300, ep 500, ep 1000, final)
    into checkpoints/  -> used by the "Checkpoint" dropdown in app.py.
  * Logs per-episode metrics to logs/dqn_log.csv / logs/doubledqn_log.csv
    and hyperparameters to logs/training_config.json.
  * After training, runs a deterministic benchmark (epsilon = 0, same seeds for
    every agent) against the Rule-Based baseline -> logs/benchmark.csv.

Usage:
    python train.py --algo both --episodes 1000
    python train.py --algo double --episodes 1500 --seed 42
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import time
from datetime import datetime

# Tiny MLPs on CPU are fastest single-threaded: set thread env vars BEFORE
# importing torch (runtime torch.set_num_threads alone was ~3x slower here).
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch

import env as dino_env
from env import DinoEnv
from agent import DQNAgent, RuleBasedAgent, load_agent

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ALGO_TAGS = {"dqn": "dqn", "double": "doubledqn"}

LOG_COLUMNS = [
    "episode", "reward", "score", "steps", "obstacles_passed", "max_speed",
    "epsilon", "avg_loss", "val_score", "terminated", "truncated", "env_steps", "elapsed_s",
]
BENCH_COLUMNS = [
    "agent", "checkpoint", "algo", "episodes", "start_speed", "max_steps",
    "base_seed", "mean_score", "max_score", "min_score", "std_score",
    "mean_survival_steps", "std_survival_steps", "mean_obstacles_passed",
    "mean_reward", "cactus_collisions", "pterodactyl_collisions",
    "truncated_episodes",
]


def _write_csv(path, rows, columns):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    for attempt in range(5):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            # Windows: a reader (e.g. the Streamlit app) may briefly hold the file open.
            time.sleep(0.2)
    os.replace(tmp, path)


def checkpoint_filename(algo, episode=None, final=False):
    tag = ALGO_TAGS[algo]
    suffix = "final" if final else f"ep{int(episode)}"
    return f"{tag}_{suffix}.pth"


def measure_latency_ms(agent, n=200):
    """Average wall time of one greedy action selection / forward pass (ms)."""
    state = np.zeros(dino_env.STATE_DIM, dtype=np.float32)
    for _ in range(10):
        agent.select_action(state, explore=False)
    t0 = time.perf_counter()
    for _ in range(n):
        agent.select_action(state, explore=False)
    return (time.perf_counter() - t0) * 1000.0 / n


def train_agent(
    algo,
    episodes,
    seed=42,
    max_steps=dino_env.MAX_STEPS,
    save_dir=None,
    log_dir=None,
    checkpoint_episodes=(50, 300, 500, 1000),
    device="cpu",
    log_every=10,
    verbose=True,
    gamma=0.95,
    val_every=50,
    val_episodes=5,
    lr=1e-3,
    buffer_capacity=50_000,
    batch_size=64,
    target_update_every=500,
    tau=0.0,
    update_every=1,
    total_steps=None,
    eps_schedule="episode",
    eps_decay_steps=300_000,
    eps_end=0.01,
    reward_scale=1.0,
):
    """Train one DQN variant. Returns (rows, meta).

    Every `val_every` episodes the greedy policy is evaluated on a fixed set of
    `val_episodes` validation seeds (independent of the benchmark seeds). The
    checkpoint with the best validation mean score is saved as `<algo>_best.pth`
    (model selection) - the training loop itself keeps going for all episodes.

    Extension knobs beyond the PRD defaults (DEFAULT_* / argparse):
      * eps_schedule="step": epsilon decays linearly over `eps_decay_steps`
        environment steps (instead of 0.995 per episode) and stays at eps_end.
      * total_steps: stop after this many environment steps (at an episode boundary).
      * update_every: one gradient step every N environment steps.
      * tau > 0: Polyak soft target update (overrides the periodic hard sync).
      * lr / buffer_capacity / batch_size: passed to DQNAgent.
    """
    save_dir = save_dir or os.path.join(BASE_DIR, "checkpoints")
    log_dir = log_dir or os.path.join(BASE_DIR, "logs")
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    tag = ALGO_TAGS[algo]
    assert algo in ALGO_TAGS, f"unknown algo {algo!r}"
    double = algo == "double"
    eps_start = 1.0
    agent = DQNAgent(
        double=double, seed=seed, device=device, gamma=gamma, lr=lr,
        buffer_capacity=buffer_capacity, batch_size=batch_size,
        target_update_every=target_update_every, epsilon_start=eps_start,
        epsilon_end=eps_end, tau=tau,
    )
    env = DinoEnv(max_steps=max_steps, seed=seed)
    ckpt_set = set(int(e) for e in (checkpoint_episodes or []) if 0 < int(e) < episodes)
    final_extra = "Double DQN" if double else "DQN"
    val_base_seed = 9_000_000 + int(seed) * 1000   # independent of training/benchmark seeds
    best_val = -1.0
    best_ep = None
    best_path = None
    env_steps = 0

    rows = []
    log_path = os.path.join(log_dir, f"{tag}_log.csv")
    t0 = time.time()

    for ep in range(1, int(episodes) + 1):
        if total_steps and env_steps >= int(total_steps):
            break
        ep_seed = int(seed) * 100_000 + ep
        state, _ = env.reset(seed=ep_seed)
        ep_reward = 0.0
        losses = []
        info = {}

        while True:
            action = agent.select_action(state, explore=True)
            next_state, reward, terminated, truncated, info = env.step(action)
            env_steps += 1
            # Only real collisions are terminal for bootstrapping; time-limit
            # truncation keeps bootstrapping (done = 0). reward_scale only
            # rescales the learning signal (same optimal policy; keeps Q values
            # inside the quadratic region of the Smooth L1 loss).
            agent.store(state, action, reward * reward_scale, next_state, terminated)
            if update_every <= 1 or env_steps % int(update_every) == 0:
                loss = agent.update()
                if loss is not None:
                    losses.append(loss)
            if eps_schedule == "step":
                frac = min(1.0, env_steps / max(1.0, float(eps_decay_steps)))
                agent.epsilon = max(eps_end, eps_start - (eps_start - eps_end) * frac)
            state = next_state
            ep_reward += reward
            if terminated or truncated:
                break

        if eps_schedule == "episode":
            agent.decay_epsilon()
        elapsed = time.time() - t0
        row = {
            "episode": ep,
            "reward": round(float(ep_reward), 3),
            "score": int(info["score"]),
            "steps": int(info["steps"]),
            "obstacles_passed": int(info["obstacles_passed"]),
            "max_speed": round(float(info["speed"]), 3),
            "epsilon": round(float(agent.epsilon), 4),
            "avg_loss": round(float(np.mean(losses)), 4) if losses else 0.0,
            "val_score": "",
            "terminated": int(bool(info.get("terminated", False))),
            "truncated": int(bool(info.get("truncated", False))),
            "env_steps": int(env_steps),
            "elapsed_s": round(elapsed, 1),
        }
        rows.append(row)

        # Greedy validation + best-checkpoint model selection.
        if val_every and ep % int(val_every) == 0:
            val_res = evaluate_agent(
                agent, episodes=val_episodes, base_seed=val_base_seed, max_steps=max_steps,
            )
            val_score = float(val_res["mean_score"])
            row["val_score"] = round(val_score, 1)
            # >= (not >): strong policies all saturate the validation step cap, so a tie
            # keeps the LATEST (most-trained) checkpoint instead of the first one to cap.
            if val_score >= best_val:
                best_val, best_ep = val_score, ep
                best_path = os.path.join(save_dir, f"{tag}_best.pth")
                agent.save(best_path, extra={
                    "episode": ep, "val_mean_score": val_score, "algo": agent.algo,
                })
                if verbose:
                    print(f"  new best (greedy val mean score {val_score:.1f} on "
                          f"{val_episodes} fixed seeds) -> {os.path.relpath(best_path, BASE_DIR)}")

        if ep in ckpt_set:
            path = os.path.join(save_dir, checkpoint_filename(algo, episode=ep))
            agent.save(path, extra={"episode": ep, "algo": agent.algo})
            if verbose:
                print(f"  saved checkpoint -> {os.path.relpath(path, BASE_DIR)}")

        if ep % log_every == 0 or ep == 1:
            _write_csv(log_path, rows, LOG_COLUMNS)
            if verbose:
                window = rows[-25:]
                mean_score = float(np.mean([r["score"] for r in window]))
                mean_steps = float(np.mean([r["steps"] for r in window]))
                mean_loss = float(np.mean([r["avg_loss"] for r in window]))
                rate = ep / max(elapsed, 1e-9)
                eta = (int(episodes) - ep) / max(rate, 1e-9)
                print(
                    f"[{final_extra:>10}] ep {ep:4d}/{episodes} | env_steps {env_steps:7d} "
                    f"| score(last25) {mean_score:7.1f} | steps(last25) {mean_steps:6.1f} "
                    f"| eps {agent.epsilon:.3f} | loss {mean_loss:8.3f} "
                    f"| {rate:5.1f} ep/s | eta {eta:5.0f}s"
                )

    # Final checkpoint (always saved, also when episodes is in checkpoint_episodes).
    last_ep = int(rows[-1]["episode"]) if rows else 0
    final_path = os.path.join(save_dir, checkpoint_filename(algo, final=True))
    agent.save(final_path, extra={"episode": last_ep, "algo": agent.algo})
    _write_csv(log_path, rows, LOG_COLUMNS)

    elapsed = time.time() - t0
    meta = {
        **agent.get_config(),
        "episodes": int(len(rows)),
        "episodes_limit": int(episodes),
        "total_steps_limit": int(total_steps) if total_steps else None,
        "total_env_steps": int(env_steps),
        "eps_schedule": eps_schedule,
        "eps_decay_steps": int(eps_decay_steps),
        "eps_end": float(eps_end),
        "update_every": int(update_every),
        "reward_scale": float(reward_scale),
        "seed": int(seed),
        "max_steps": int(max_steps),
        "checkpoint_episodes": sorted(ckpt_set),
        "final_checkpoint": os.path.relpath(final_path, BASE_DIR),
        "best_checkpoint": os.path.relpath(best_path, BASE_DIR) if best_path else None,
        "best_episode": best_ep,
        "best_val_mean_score": round(best_val, 2) if best_ep else None,
        "val_every": int(val_every),
        "val_episodes": int(val_episodes),
        "val_base_seed": val_base_seed,
        "log_csv": os.path.relpath(log_path, BASE_DIR),
        "elapsed_s": round(elapsed, 2),
        "episodes_per_s": round(int(episodes) / max(elapsed, 1e-9), 2),
        "inference_ms_per_step": round(measure_latency_ms(agent), 3),
    }
    if verbose:
        print(f"[{final_extra:>10}] done: {episodes} episodes in {elapsed:.1f}s "
              f"({meta['episodes_per_s']} ep/s), inference {meta['inference_ms_per_step']} ms/step")
    return rows, meta


def evaluate_agent(agent, episodes=50, base_seed=12345, max_steps=dino_env.MAX_STEPS,
                   explore=False):
    """Deterministic batch evaluation (epsilon = 0) in the Hard-mode env (max speed
    from step 0). Same seeds => same obstacle sequences for every agent.
    Returns a summary dict."""
    env = DinoEnv(max_steps=max_steps)
    scores, steps, obstacles, rewards = [], [], [], []
    cactus_hits = bird_hits = truncated = 0

    for i in range(int(episodes)):
        state, _ = env.reset(seed=int(base_seed) + i)
        total_reward = 0.0
        while True:
            action = int(agent.select_action(state, explore=explore))
            state, reward, terminated, trunc, info = env.step(action)
            total_reward += reward
            if terminated or trunc:
                break
        scores.append(info["score"])
        steps.append(info["steps"])
        obstacles.append(info["obstacles_passed"])
        rewards.append(total_reward)
        if info["collision_type"] == "cactus":
            cactus_hits += 1
        elif info["collision_type"] == "pterodactyl":
            bird_hits += 1
        else:
            truncated += 1

    return {
        "episodes": int(episodes),
        "start_speed": float(dino_env.MAX_SPEED),
        "max_steps": int(max_steps),
        "base_seed": int(base_seed),
        "mean_score": float(np.mean(scores)),
        "max_score": int(np.max(scores)),
        "min_score": int(np.min(scores)),
        "std_score": float(np.std(scores)),
        "mean_survival_steps": float(np.mean(steps)),
        "std_survival_steps": float(np.std(steps)),
        "mean_obstacles_passed": float(np.mean(obstacles)),
        "mean_reward": float(np.mean(rewards)),
        "cactus_collisions": int(cactus_hits),
        "pterodactyl_collisions": int(bird_hits),
        "truncated_episodes": int(truncated),
    }


def benchmark_agents(named_agents, episodes=50, base_seed=12345, max_steps=dino_env.MAX_STEPS):
    """Run evaluate_agent for every (name, checkpoint_label, agent) and return rows."""
    rows = []
    for name, ckpt_label, agent in named_agents:
        res = evaluate_agent(agent, episodes=episodes, base_seed=base_seed,
                             max_steps=max_steps)
        row = {"agent": name, "checkpoint": ckpt_label, **res}
        rows.append(row)
    return rows


def format_benchmark_table(rows):
    header = (f"{'Agent':<22}{'MeanScore':>10}{'Max':>7}{'Min':>7}{'Std':>8}"
              f"{'AvgSteps':>10}{'Cactus':>8}{'Bird':>6}{'Trunc':>7}")
    lines = [header, "-" * len(header)]
    for r in rows:
        name = r["agent"] if r["checkpoint"] in ("", "-") else f"{r['agent']} ({r['checkpoint']})"
        lines.append(
            f"{name:<22}{r['mean_score']:>10.1f}{r['max_score']:>7d}{r['min_score']:>7d}"
            f"{r['std_score']:>8.1f}{r['mean_survival_steps']:>10.1f}"
            f"{r['cactus_collisions']:>8d}{r['pterodactyl_collisions']:>6d}"
            f"{r['truncated_episodes']:>7d}"
        )
    return "\n".join(lines)


def _save_config(log_dir, config):
    """Write training_config.json atomically, merging `runs` written by parallel processes."""
    os.makedirs(log_dir, exist_ok=True)
    path = os.path.join(log_dir, "training_config.json")
    merged = None
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                merged = json.load(f)
        except Exception:
            merged = None
    if isinstance(merged, dict) and isinstance(merged.get("runs"), dict):
        runs = dict(merged["runs"])
        runs.update(config.get("runs", {}))
        config = {**merged, **config, "runs": runs}
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    os.replace(tmp, path)


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Train DQN / Double DQN on the custom T-Rex Dino environment (plan.md)."
    )
    p.add_argument("--algo", choices=["dqn", "double", "both"], default="both")
    p.add_argument("--episodes", type=int, default=100000,
                   help="episode cap (hard-mode training usually stops earlier via --total-steps)")
    p.add_argument("--total-steps", type=int, default=350_000,
                   help="stop training after this many environment steps (checked at episode boundaries); "
                        "use 0 to disable")
    p.add_argument("--lr", type=float, default=3e-4, help="Adam learning rate")
    p.add_argument("--buffer-capacity", type=int, default=200_000, help="replay buffer size")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--target-update-every", type=int, default=500,
                   help="hard target-net sync interval in gradient steps (ignored when --tau > 0)")
    p.add_argument("--tau", type=float, default=0.005,
                   help="Polyak soft target update factor per gradient step (0 = use hard sync)")
    p.add_argument("--update-every", type=int, default=2,
                   help="one gradient step every N environment steps")
    p.add_argument("--eps-schedule", choices=["episode", "step"], default="step",
                   help="'episode' = PRD per-episode decay (x0.995); 'step' = linear over --eps-decay-steps env steps")
    p.add_argument("--eps-decay-steps", type=int, default=180_000,
                   help="linear epsilon decay horizon in environment steps (eps-schedule=step)")
    p.add_argument("--eps-end", type=float, default=0.05, help="final epsilon (exploration floor)")
    p.add_argument("--reward-scale", type=float, default=0.01,
                   help="multiply rewards by this for the learning signal only (same optimal policy)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gamma", type=float, default=0.99,
                   help="discount factor (PRD leaves it open)")
    p.add_argument("--val-every", type=int, default=25,
                   help="greedy validation every N episodes (0 = off); best checkpoint saved as *_best.pth")
    p.add_argument("--val-episodes", type=int, default=5,
                   help="validation episodes per check (fixed seeds 9_000_000 + seed*1000 + i)")
    p.add_argument("--max-steps", type=int, default=2000,
                   help="max steps per training episode (truncation, not death)")
    p.add_argument("--device", default="cpu", help="cpu | cuda | auto")
    p.add_argument("--save-dir", default=os.path.join(BASE_DIR, "checkpoints"))
    p.add_argument("--log-dir", default=os.path.join(BASE_DIR, "logs"))
    p.add_argument("--checkpoint-episodes", type=int, nargs="*", default=[50, 300, 500, 1000])
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--eval-only", action="store_true",
                   help="skip training; benchmark existing saved checkpoints instead")
    p.add_argument("--eval-checkpoint", choices=["best", "final"], default="best",
                   help="which checkpoint to benchmark for DQN / Double DQN (default: best; falls back to final)")
    p.add_argument("--no-eval", action="store_true", help="skip the post-training benchmark")
    p.add_argument("--eval-episodes", type=int, default=30)
    p.add_argument("--eval-max-steps", type=int, default=dino_env.MAX_STEPS)
    p.add_argument("--eval-seed", type=int, default=12345)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(1)
    algos = ["dqn", "double"] if args.algo == "both" else [args.algo]
    t_start = time.time()
    runs = {}

    if args.eval_only:
        algos = [
            a for a in algos
            if os.path.exists(os.path.join(args.save_dir, checkpoint_filename(a, final=True)))
        ]
        if not algos:
            print(f"No final checkpoints found in {args.save_dir} — train first.")
            return 1
    else:
        for algo in algos:
            label = "Double DQN" if algo == "double" else "DQN"
            print(f"\n=== Training {label}: {args.episodes} episodes | seed {args.seed} | "
                  f"max_steps {args.max_steps} | device {device} ===")
            rows, meta = train_agent(
                algo=algo,
                episodes=args.episodes,
                seed=args.seed,
                max_steps=args.max_steps,
                save_dir=args.save_dir,
                log_dir=args.log_dir,
                checkpoint_episodes=args.checkpoint_episodes,
                device=device,
                log_every=args.log_every,
                gamma=args.gamma,
                val_every=args.val_every,
                val_episodes=args.val_episodes,
                lr=args.lr,
                buffer_capacity=args.buffer_capacity,
                batch_size=args.batch_size,
                target_update_every=args.target_update_every,
                tau=args.tau,
                update_every=args.update_every,
                total_steps=args.total_steps,
                eps_schedule=args.eps_schedule,
                eps_decay_steps=args.eps_decay_steps,
                eps_end=args.eps_end,
                reward_scale=args.reward_scale,
            )
            runs[algo] = meta

        config = {
            "project": "Autonomous T-Rex Dino Runner Agent (DQN vs Double DQN)",
            "course": "COMP6826001 Deep Learning - Final Project",
            "saved_at": datetime.now().isoformat(timespec="seconds"),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": device,
            "episodes": int(args.episodes),
            "seed": int(args.seed),
            "gamma": float(args.gamma),
            "max_steps_per_episode": int(args.max_steps),
            "lr": float(args.lr),
            "buffer_capacity": int(args.buffer_capacity),
            "batch_size": int(args.batch_size),
            "target_update_every": int(args.target_update_every),
            "tau": float(args.tau),
            "update_every": int(args.update_every),
            "total_steps_limit": args.total_steps,
            "eps_schedule": args.eps_schedule,
            "eps_decay_steps": int(args.eps_decay_steps),
            "eps_end": float(args.eps_end),
            "reward_scale": float(args.reward_scale),
            "environment": "hard_dense_combos_max_speed_from_step_0",
            "eval_episodes": int(args.eval_episodes),
            "eval_max_steps": int(args.eval_max_steps),
            "eval_seed": int(args.eval_seed),
            "episode_seed_rule": "env_seed = seed * 100000 + episode (shared by DQN and Double DQN)",
            "runs": runs,
        }
        _save_config(args.log_dir, config)

    if not args.no_eval:
        print("\n=== Benchmark (deterministic, epsilon = 0, same seeds for all agents) ===")
        named = [
            ("Rule-Based", "", RuleBasedAgent()),
        ]
        for algo in algos:
            label = "Double DQN" if algo == "double" else "DQN"
            tag = ALGO_TAGS[algo]
            best_p = os.path.join(args.save_dir, f"{tag}_best.pth")
            final_p = os.path.join(args.save_dir, checkpoint_filename(algo, final=True))
            if args.eval_checkpoint == "best" and os.path.exists(best_p):
                path, ckpt_label = best_p, "Best"
            elif os.path.exists(final_p):
                path, ckpt_label = final_p, "Final"
            else:
                continue
            agent, _ = load_agent(path, device=device)
            named.append((label, ckpt_label, agent))
        rows = benchmark_agents(
            named, episodes=args.eval_episodes, base_seed=args.eval_seed,
            max_steps=args.eval_max_steps,
        )
        bench_path = os.path.join(args.log_dir, "benchmark.csv")
        _write_csv(bench_path, rows, BENCH_COLUMNS)
        print(format_benchmark_table(rows))
        print(f"saved -> {os.path.relpath(bench_path, BASE_DIR)}")

    print(f"\nTotal time: {time.time() - t_start:.1f}s")
    print("Next step: streamlit run app.py")


if __name__ == "__main__":
    main()
