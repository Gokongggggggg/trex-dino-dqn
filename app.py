"""
app.py - Streamlit web app for the Autonomous T-Rex Dino Runner RL project.

Implements PRD section 5 (FR-01 .. FR-06):
  FR-01  Agent & checkpoint selector (sidebar)
  FR-02  Live gameplay viewer with Start / Pause / Reset
  FR-03  Live telemetry & Q-value bar chart (Run / Jump / Duck)
  FR-04  Batch benchmark tab (deterministic evaluation, same seeds per agent)
  FR-05  Training analytics tab (reward, moving-average score, loss, epsilon)
  FR-06  Simulation speed control (FPS slider 15-60)

Run (PowerShell):
    .\\.venv\\Scripts\\Activate.ps1
    streamlit run app.py
"""
from __future__ import annotations

import base64
import io
import os
import random
import time

# Keep tiny-net CPU inference snappy: single-threaded torch (must be set
# before torch is imported, which happens further down via `train`).
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import streamlit as st

import env as dino_env
from env import DinoEnv
from agent import RuleBasedAgent, load_agent

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR = os.path.join(BASE_DIR, "checkpoints")
LOG_DIR = os.path.join(BASE_DIR, "logs")

AGENT_LABELS = ["Rule-Based", "DQN", "Double DQN"]
AGENT_CKPT_PREFIX = {"DQN": "dqn", "Double DQN": "doubledqn"}
ACTION_NAMES = {0: "RUN", 1: "JUMP", 2: "DUCK"}

st.set_page_config(page_title="T-Rex Dino RL - DQN Best vs Final", page_icon="🦖", layout="wide")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def list_checkpoints(prefix):
    """Return [(label, path), ...] limited to the two checkpoints we use:
    Best (best greedy validation score during training) and Final (last episode)."""
    items = []
    for tag, label in (("best", "Best"), ("final", "Final")):
        path = os.path.join(CKPT_DIR, f"{prefix}_{tag}.pth")
        if os.path.exists(path):
            items.append((label, path))
    return items


@st.cache_resource(show_spinner=False)
def load_agent_cached(path, _mtime):
    """Load a DQN checkpoint once per file version (cached in the Streamlit server)."""
    agent, _ckpt = load_agent(path, device="cpu")
    return agent


def init_state():
    ss = st.session_state
    if "env" not in ss:
        ss.env = DinoEnv(max_steps=dino_env.MAX_STEPS)
        ss.agent = None
        ss.agent_name = None
        ss.active_sig = None
        ss.running = False
        ss.state = None
        ss.info = {}
        ss.q = None
        ss.last_action = None
        ss.last_reward = 0.0
        ss.terminated = False
        ss.truncated = False
        ss.done = False
        ss.cur_seed = None
        ss.episode_no = 0
        ss.episodes_played = 0


def start_new_episode(seed=None):
    """Reset the env. With seed=None every new episode gets a fresh random seed
    (so each Start / Reset gives a different obstacle course)."""
    ss = st.session_state
    if seed is None:
        seed = random.randrange(1_000_000)
    ss.cur_seed = int(seed)
    state, info = ss.env.reset(seed=ss.cur_seed)
    ss.state = state
    ss.info = info
    ss.terminated = False
    ss.truncated = False
    ss.done = False
    ss.q = ss.agent.q_values(state) if ss.agent is not None else None
    ss.last_action = None
    ss.last_reward = 0.0
    ss.episode_no = int(ss.get("episode_no", 0)) + 1


# --- widget callbacks (run before the script body on every interaction) ----
def cb_start():
    ss = st.session_state
    if ss.get("agent") is None:
        return
    if ss.get("done", True) or ss.get("state") is None:
        start_new_episode()
    ss.running = True


def cb_pause():
    st.session_state.running = False


def cb_auto_toggle():
    ss = st.session_state
    if ss.get("auto_play"):
        if ss.get("agent") is not None:
            if ss.get("done", True) or ss.get("state") is None:
                start_new_episode()
            ss.running = True
    else:
        ss.running = False


def cb_reset():
    ss = st.session_state
    ss.running = False
    if ss.get("agent") is not None:
        start_new_episode()


def telemetry_html(info, action, q, agent_name, terminated, truncated):  # noqa: C901
    score = int(info.get("score", 0))
    speed = float(info.get("speed", 0.0))
    steps = int(info.get("steps", 0))
    passed = int(info.get("obstacles_passed", 0))
    if terminated:
        badge = '<span class="badge badge-over">GAME OVER</span>'
    elif truncated:
        badge = '<span class="badge badge-over">TRUNCATED</span>'
    else:
        badge = '<span class="badge badge-alive">ALIVE</span>'

    def item(k, v):
        return f'<div class="tele-item"><span class="k">{k}</span><span class="v">{v}</span></div>'

    items = "".join([
        item("Score", f"{score:05d}"),
        item("Action", ACTION_NAMES.get(int(action), "-") if action is not None else "-"),
        item("Speed", f"{speed:4.1f}"),
        item("Obstacles passed", passed),
        item("Survival steps", steps),
        item("Episode", f"#{st.session_state.get('episode_no', 0)}"),
        item("Track seed", st.session_state.get("cur_seed", "-")),
    ])

    if q is not None:
        q = np.asarray(q, dtype=float)
        lo = float(q.min())
        hi = float(q.max())
        span = max(hi - lo, 1e-6)
        best = int(np.argmax(q))
        rows = []
        for i, name in enumerate(["Run", "Jump", "Duck"]):
            pct = 8.0 + 92.0 * (q[i] - lo) / span    # best action fills its bar
            cls = "qrow best" if i == best else "qrow"
            rows.append(
                f'<div class="{cls}"><span class="qlabel">{name}</span>'
                f'<div class="qbar"><div class="qfill q{i}" style="width:{pct:.1f}%"></div></div>'
                f'<span class="qval">{q[i]:+.1f}</span></div>'
            )
        q_html = "".join(rows)
    else:
        q_html = (f'<div class="qna">No Q-values: <b>{agent_name}</b> is not a value-based '
                  f'agent (it ignores the state or uses hand-written rules).</div>')

    return (
        f'<div class="tele-card"><div class="tele-head">'
        f'<span class="tele-title">{agent_name}</span>{badge}</div>'
        f'<div class="tele-grid">{items}</div>'
        f'<div class="q-title">Q-values of the last decision state</div>{q_html}</div>'
    )


# ---------------------------------------------------------------------------
# Page setup, CSS
# ---------------------------------------------------------------------------
init_state()
ss = st.session_state

st.markdown("""
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 1.6rem; padding-left: 1.2rem; padding-right: 1.2rem;
                  max-width: 100% !important;}
.game-frame {width: 100%; height: auto; display: block; aspect-ratio: 800 / 190;
             image-rendering: pixelated; border-radius: 8px; background: #f7f7f7;}
.tele-card {border: 1px solid rgba(128,128,128,.28); border-radius: 14px; padding: 14px 16px;
            background: rgba(128,128,128,.06);}
.tele-head {display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;}
.tele-title {font-size:1.05rem; font-weight:700;}
.tele-grid {display:grid; grid-template-columns: repeat(auto-fit, minmax(110px, 1fr)); gap: 10px 16px; margin-bottom: 14px;}
.tele-item .k {display:block; font-size:.68rem; letter-spacing:.08em; text-transform:uppercase; opacity:.6;}
.tele-item .v {font-size:1.25rem; font-weight:700; font-variant-numeric: tabular-nums;}
.q-title {font-size:.68rem; letter-spacing:.08em; text-transform:uppercase; opacity:.6; margin-bottom:6px;}
.qrow {display:flex; align-items:center; gap:8px; margin:7px 0; font-size:.86rem;}
.qrow .qlabel {width:42px; opacity:.75;}
.qrow.best .qlabel {font-weight:700; opacity:1;}
.qbar {flex:1; height:10px; border-radius:6px; background:rgba(128,128,128,.2); overflow:hidden;}
.qfill {height:100%; border-radius:6px;}
.q0 {background:#8a8f98;} .q1 {background:#e0913a;} .q2 {background:#3d8bd9;}
.qval {width:68px; text-align:right; font-variant-numeric: tabular-nums; opacity:.85;}
.qna {font-size:.84rem; opacity:.7; line-height:1.4;}
.badge {display:inline-block; padding:2px 10px; border-radius:999px; font-size:.68rem;
        font-weight:700; letter-spacing:.06em;}
.badge-alive {background:rgba(46,157,85,.16); color:#2e9d55;}
.badge-over {background:rgba(192,69,63,.16); color:#c0453f;}
</style>
""", unsafe_allow_html=True)

st.title("🦖 T-Rex Dino Runner - DQN Best vs Final")
st.caption("COMP6826001 Deep Learning · Final Project - custom 2D Dino environment with an 11-feature "
           "state vector. Trained with DQN and Double DQN (PyTorch); the benchmark focuses on "
           "DQN Best vs DQN Final.")

# ---------------------------------------------------------------------------
# Sidebar: FR-01 agent & checkpoint selector, FR-02 controls, FR-06 FPS
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🎮 Control panel")
    agent_name = st.selectbox("Agent (FR-01)", AGENT_LABELS, index=min(1, len(AGENT_LABELS) - 1),
                              key="sel_agent")

    ckpt_label = None
    ckpt_path = None
    if agent_name in AGENT_CKPT_PREFIX:
        prefix = AGENT_CKPT_PREFIX[agent_name]
        items = list_checkpoints(prefix)
        if items:
            labels = [lab for lab, _ in items]
            key = f"ckpt::{prefix}"
            if ss.get(key) not in labels:
                ss[key] = "Best" if "Best" in labels else labels[-1]
            sel = st.selectbox("Checkpoint (FR-01)", labels, key=key)
            ckpt_label = sel
            ckpt_path = dict(items)[sel]
        else:
            st.error(f"No `{prefix}_*.pth` checkpoint found in `checkpoints/`. "
                     f"Train first: `python train.py --algo {'double' if agent_name == 'Double DQN' else 'dqn'}`")

    st.divider()
    fps = st.slider("FPS - simulation speed (FR-06)", min_value=15, max_value=60, value=30, step=1,
                    key="sel_fps")

    b1, b2 = st.columns(2)
    b1.button("▶ Start", on_click=cb_start, width="stretch", key="btn_start")
    b2.button("⏸ Pause", on_click=cb_pause, width="stretch", key="btn_pause")
    st.button("⟲ Reset", on_click=cb_reset, width="stretch", key="btn_reset")
    st.checkbox("Live auto-play (continuous)", value=True, key="auto_play",
                on_change=cb_auto_toggle,
                help="Plays episode after episode automatically with a new random track each time. "
                     "Press Pause to stop, Start to continue.")
    st.caption("Every Start / Reset generates a new random track seed automatically.")

    with st.expander("Model & state space"):
        st.markdown(
            "**Environment** Hard-only: dense gaps + close cactus-then-high-bird combos, "
            "max speed 15 from step 0  \n"
            "**Network** `Linear(11,128) → ReLU → Linear(128,128) → ReLU → Linear(128,3)`  \n"
            "**Actions** 0 = Run/Idle · 1 = Jump · 2 = Duck (fast-fall in air)  \n"
            "**Reward** +0.1 alive/step · +10 obstacle passed · −100 collision · −0.05 spam  \n"
            "**Checkpoints** `Best` = highest greedy validation score during training · "
            "`Final` = weights at the last training episode (ep 2842, strongest here)  \n"
            "**State vector (11)**: `" + "`, `".join(dino_env.STATE_FEATURES) + "`"
        )

# ---------------------------------------------------------------------------
# Keep the active agent in sync with the selector (rebuilds on any change)
# ---------------------------------------------------------------------------
desired_sig = (
    agent_name,
    ckpt_path,
    os.path.getmtime(ckpt_path) if ckpt_path else None,
)
if desired_sig != ss.active_sig:
    ss.active_sig = desired_sig
    ss.agent_name = agent_name
    ss.running = False
    ss.env = DinoEnv(max_steps=dino_env.MAX_STEPS)
    if agent_name == "Rule-Based":
        ss.agent = RuleBasedAgent()
    elif ckpt_path:
        ss.agent = load_agent_cached(ckpt_path, os.path.getmtime(ckpt_path))
    else:
        ss.agent = None
    if ss.agent is not None:
        start_new_episode()
        ss.running = bool(ss.get("auto_play", True))
    else:
        ss.state = None
        ss.info = {}
        ss.q = None
        ss.last_action = None
        ss.terminated = False
        ss.truncated = False
        ss.done = True

tab_live, tab_bench = st.tabs(["🎮 Live Demo", "📊 Benchmark"])

# ---------------------------------------------------------------------------
# Tab 1: FR-02 live viewer + FR-03 telemetry & Q-values
# ---------------------------------------------------------------------------
with tab_live:
    # Full-width game view (as large as the page allows); telemetry + Q-values below.
    frame_ph = st.empty()
    status_ph = st.empty()
    tele_ph = st.empty()
    st.caption("Environment: **Hard only: dense combos, max speed (15) from step 0** · "
               "Q-values (when available) are shown for the state where the last action was chosen. "
               "DQN agents act greedily (epsilon = 0) while playing.")

    def frame_img_html():
        """Encode the current frame as a PNG data URI (fast, compress_level=1) and return
        an <img> tag. Inline data URIs avoid st.image's per-frame media file handling,
        which was the main cause of the live-view lag."""
        buf = io.BytesIO()
        ss.env.render_frame().save(buf, format="PNG", compress_level=1)
        uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        return f'<img class="game-frame" src="{uri}" alt="game frame">'

    def paint(update_telemetry=True):
        # st.html skips the markdown re-render + sanitizer, so the data-URI frame updates faster.
        frame_ph.html(frame_img_html())
        if update_telemetry:
            tele_ph.markdown(
                telemetry_html(ss.info, ss.last_action, ss.q, ss.agent_name or "-",
                               ss.terminated, ss.truncated),
                unsafe_allow_html=True,
            )
        if not update_telemetry:
            return
        if ss.terminated:
            ct = ss.info.get("collision_type") or "obstacle"
            status_ph.error(f"💥 Game over - collided with a {ct}. Score {ss.info.get('score', 0)}. "
                            f"Press **Reset** for a new episode.")
        elif ss.truncated:
            status_ph.info(f"⏱ Episode reached the {ss.env.max_steps}-step cap (truncated, not a crash). "
                           f"Press **Reset** for a new episode.")
        elif ss.running:
            sim = float(ss.get("sim_rate") or 0.0)
            ren = float(ss.get("paint_rate") or 0.0)
            if sim > 0:
                status_ph.caption(f"▶ Running - simulation {sim:.0f} steps/s (FPS setting) · "
                                  f"rendered {ren:.0f} frames/s")
            else:
                status_ph.caption("▶ Running…")
        elif ss.agent is None:
            status_ph.warning("Select an agent with an available checkpoint to start.")
        else:
            status_ph.caption("⏸ Paused - press **Start** to continue.")

    paint()

    if ss.running and ss.agent is not None:
        # The FPS slider sets the simulation speed in env steps per second. The
        # simulation advances on a wall-clock schedule; rendering is decoupled from it
        # and capped at ~24 fps (pushing a frame to the browser costs far more than one
        # env step, so at high FPS settings frames are skipped, not slowed down).
        # Telemetry + status refresh ~4 times per second.
        step_period = 1.0 / float(ss.sel_fps)
        paint_period = 1.0 / 24.0
        tele_period = 0.25
        next_step = time.perf_counter() + step_period
        last_paint = 0.0
        last_tele = 0.0
        ss.sim_rate = 0.0
        ss.paint_rate = 0.0
        rate_t = time.perf_counter()
        rate_sim = 0
        rate_paint = 0

        while ss.running and not ss.done:
            did_steps = 0
            while (time.perf_counter() >= next_step and did_steps < 12 and not ss.done):
                # Q-values of the decision state (before acting).
                q_now = ss.agent.q_values(ss.state)
                action = int(ss.agent.select_action(ss.state, explore=False))
                next_state, reward, terminated, truncated, info = ss.env.step(action)

                ss.q = q_now
                ss.last_action = action
                ss.last_reward = float(reward)
                ss.state = next_state
                ss.info = info
                ss.terminated = bool(terminated)
                ss.truncated = bool(truncated)
                ss.done = bool(terminated or truncated)
                next_step += step_period
                did_steps += 1
                rate_sim += 1

            now = time.perf_counter()
            if ss.done or (did_steps and now - last_paint >= paint_period):
                rate_paint += 1
                do_tele = ss.done or (now - last_tele >= tele_period)
                paint(update_telemetry=do_tele)
                last_paint = now
                if do_tele:
                    last_tele = now

            if now - rate_t >= 1.0:
                ss.sim_rate = rate_sim / (now - rate_t)
                ss.paint_rate = rate_paint / (now - rate_t)
                rate_t, rate_sim, rate_paint = now, 0, 0

            if ss.done:
                ss.episodes_played = int(ss.episodes_played) + 1
                ss.sim_rate = 0.0
                if ss.get("auto_play", True):
                    # live mode: keep the crash frame visible for a moment, then start a
                    # fresh episode on a new random track automatically
                    time.sleep(0.8)
                    if not ss.running:
                        break
                    start_new_episode()
                    ss.running = True
                    now = time.perf_counter()
                    next_step = now + step_period
                    last_paint = 0.0
                    last_tele = 0.0
                    rate_t, rate_sim, rate_paint = now, 0, 0
                    continue
                ss.running = False
                break

            # Sleep until the next scheduled step (short sleeps keep Pause responsive).
            remaining = next_step - time.perf_counter()
            if remaining > 0.001:
                time.sleep(min(remaining, 0.01))

            # If a slow frame made us fall far behind, resync the simulation clock.
            if time.perf_counter() - next_step > 0.25:
                next_step = time.perf_counter() + step_period

# ---------------------------------------------------------------------------
# Tab 2: benchmark (DQN Best vs DQN Final, uncapped, precomputed results)
# ---------------------------------------------------------------------------
with tab_bench:
    st.markdown("#### Benchmark: DQN Best vs DQN Final")
    uncapped_path = os.path.join(LOG_DIR, "benchmark_uncapped.csv")
    if os.path.exists(uncapped_path):
        b = pd.read_csv(uncapped_path)
        st.caption("Hard-only env, max speed 15 from step 0, epsilon = 0, played until crash "
                   "(no step cap), 22 identical seeds (12345-12356 and 23456-23465). "
                   "Loaded from logs/benchmark_uncapped.csv.")
        view = b.rename(columns={
            "checkpoint": "Checkpoint", "episodes": "Seeds",
            "mean_score": "Mean Score", "median_score": "Median", "min_score": "Min Score",
            "max_score": "Max Score", "std_score": "Std Score",
            "mean_survival_steps": "Avg Steps", "cactus_deaths": "Cactus Deaths",
            "bird_deaths": "Bird Deaths",
        })
        cols = ["Checkpoint", "Seeds", "Mean Score", "Median", "Min Score", "Max Score",
                "Std Score", "Avg Steps", "Cactus Deaths", "Bird Deaths"]
        st.dataframe(view[cols].round(1), hide_index=True, width="stretch")
        st.bar_chart(pd.Series(b["mean_score"].values, index=b["checkpoint"].values), height=240)
        st.caption("DQN Best = ep 1500 checkpoint, DQN Final = ep 2842 checkpoint. "
                   "Max Score is the real end-of-episode score (no 3000-step / 4500 cap).")
    else:
        st.info("logs/benchmark_uncapped.csv not found. Run the uncapped evaluation first.")
