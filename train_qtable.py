"""
train_qtable.py - Tabular Q-learning baseline on the same Hard-only T-Rex env.

No neural network: the 11-feature state vector is discretized (agent.encode_qtable_state)
into integer keys and Q(s, a) is stored in a dictionary. Same training budget / seeds as
the DQN run (350k env steps, epsilon linear 1.0 -> 0.05 over 180k steps, reward scale 0.01).

Outputs:
    checkpoints/qtable_final.json   (Q-table + config + metadata)
    logs/qtable_log.csv             (per-episode training log)

Usage:
    python train_qtable.py
"""

from __future__ import annotations

import argparse
import csv
import os
import time

import numpy as np

import env as dino_env
from env import DinoEnv
from agent import QTableAgent

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_COLUMNS = ["episode", "reward", "score", "steps", "obstacles_passed", "epsilon",
               "env_steps", "elapsed_s"]


def _write_csv(path, rows, columns):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train a tabular Q-learning agent (Q-table baseline).")
    p.add_argument("--episodes", type=int, default=100000)
    p.add_argument("--total-steps", type=int, default=350000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-steps", type=int, default=2000)
    p.add_argument("--alpha", type=float, default=0.1, help="learning rate")
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--eps-decay-steps", type=int, default=180000)
    p.add_argument("--eps-end", type=float, default=0.05)
    p.add_argument("--reward-scale", type=float, default=0.01)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--save-dir", default=os.path.join(BASE_DIR, "checkpoints"))
    p.add_argument("--log-dir", default=os.path.join(BASE_DIR, "logs"))
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    env = DinoEnv(max_steps=args.max_steps)
    agent = QTableAgent(alpha=args.alpha, gamma=args.gamma, epsilon=1.0,
                        epsilon_end=args.eps_end, seed=args.seed)

    rows = []
    env_steps = 0
    t0 = time.time()
    print(f"=== Training Q-Table: up to {args.total_steps} env steps | seed {args.seed} | "
          f"alpha {args.alpha} | gamma {args.gamma} ===")
    for ep in range(1, args.episodes + 1):
        if args.total_steps and env_steps >= args.total_steps:
            break
        state, _ = env.reset(seed=args.seed * 100_000 + ep)
        ep_reward = 0.0
        while True:
            progress = min(1.0, env_steps / max(1, args.eps_decay_steps))
            agent.epsilon = 1.0 - (1.0 - args.eps_end) * progress
            action = agent.select_action(state, explore=True)
            next_state, reward, terminated, truncated, info = env.step(action)
            agent.update(state, action, reward * args.reward_scale, next_state, terminated)
            ep_reward += reward
            env_steps += 1
            state = next_state
            if terminated or truncated:
                break
        rows.append({
            "episode": ep, "reward": round(ep_reward, 3), "score": int(info["score"]),
            "steps": int(info["steps"]), "obstacles_passed": int(info["obstacles_passed"]),
            "epsilon": round(agent.epsilon, 4), "env_steps": env_steps,
            "elapsed_s": round(time.time() - t0, 1),
        })
        if ep % args.log_every == 0 or ep == 1:
            window = rows[-25:]
            print(f"[Q-Table] ep {ep:4d} | env_steps {env_steps:7d} | "
                  f"score(last25) {np.mean([r['score'] for r in window]):7.1f} | "
                  f"eps {agent.epsilon:.3f} | states {len(agent.q):6d} | "
                  f"{time.time() - t0:.0f}s", flush=True)

    elapsed = time.time() - t0
    last = int(rows[-1]["episode"]) if rows else 0
    final_path = os.path.join(args.save_dir, "qtable_final.json")
    agent.save(final_path, extra={
        "episode": last, "env_steps": env_steps, "seed": int(args.seed),
        "elapsed_s": round(elapsed, 1), "states": len(agent.q),
        "reward_scale": float(args.reward_scale), "total_steps_limit": int(args.total_steps),
        "eps_decay_steps": int(args.eps_decay_steps), "eps_end": float(args.eps_end),
        "max_steps": int(args.max_steps),
    })
    log_path = os.path.join(args.log_dir, "qtable_log.csv")
    _write_csv(log_path, rows, LOG_COLUMNS)
    print(f"[Q-Table] done: {len(rows)} episodes, {env_steps} env steps, {len(agent.q)} states, "
          f"{elapsed:.1f}s -> {os.path.relpath(final_path, BASE_DIR)}")


if __name__ == "__main__":
    main()
