"""
env.py - Custom 2D T-Rex Dino Runner environment (feature-vector state).

Implements the simulation described in plan.md (PRD section 4):
  * Deterministic frame-based 2D physics (no pixel input, no CNN).
  * 11-dimensional normalized state vector (STATE_FEATURES).
  * 3 discrete actions: 0 = RUN/IDLE, 1 = JUMP, 2 = DUCK (fast-fall in air).
  * Reward: +0.1 per surviving step, +10.0 per obstacle passed,
            -100.0 on collision, -0.05 for JUMP/DUCK with no obstacle nearby.
  * PIL-based 2D renderer used by the Streamlit live viewer (app.py).

Gymnasium-style API (the class itself does not depend on gymnasium):
    obs, info = env.reset(seed=42)
    obs, reward, terminated, truncated, info = env.step(action)
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# World / physics constants (all distances in pixels, time in frames)
# ---------------------------------------------------------------------------
WORLD_W = 800
WORLD_H = 190
GROUND_Y = 160                 # screen y (from top) of the ground line

DINO_X = 60                    # left edge of the dino hitbox (world x)
DINO_W = 40                    # standing hitbox width
DINO_H = 45                    # standing hitbox height
DUCK_W = 55                    # ducking hitbox width
DUCK_H = 25                    # ducking hitbox height

GRAVITY = 1.0                  # px / frame^2
JUMP_VEL = 15.0                # px / frame (upward)
FAST_FALL_EXTRA = 1.5          # extra gravity while DUCK is held in the air
MAX_JUMP_HEIGHT = JUMP_VEL ** 2 / (2.0 * GRAVITY)   # 112.5 px

MAX_SPEED = 15.0               # horizontal speed: max speed from the very first step
SPEED_ACCEL = 0.0              # the run starts at MAX_SPEED (no warm-up)

MIN_GAP_FRAMES = 28.0          # minimum gap between obstacles, in frames of travel
MAX_GAP_FRAMES = 50.0          # maximum gap between obstacles, in frames of travel
FIRST_OBS_DIST = 330.0         # first obstacle starts this far ahead of the dino

# Hard mode (the only mode): dense gaps + a solvable but tricky combo pattern.
#   Combo = single small cactus followed closely by a HIGH pterodactyl.
#   A normal 8-frame jump lead clears the cactus but arrives at the bird while the
#   dino is still ~90 px up (bird spans 80..110 px) -> collision. The safe play is
#   to jump EARLIER (about 16 frames lead): the dino clears the cactus at the apex
#   and is back below 35 px by the time it reaches the bird, landing underneath it.
#   RuleBasedAgent (fixed 8-frame lead, only looks at obstacle 1) fails every combo,
#   while an agent that uses obs2_dist / obs2_y (features 9-11) can learn to avoid it.
COMBO_PROB = 0.50
COMBO_MIN_ROOM_FRAMES = 38.0   # a combo only spawns when the gap since the previous
                               # obstacle is at least this many frames (so the dino can
                               # finish its jump and still get a ~16-frame early lead)
COMBO_BIRD_DELAY_FRAMES = 16.0 # frames between the cactus crossing and the bird crossing

# Obstacle specs
BIRD_W = 42.0
BIRD_H = 30.0
BIRD_LOW = 8.0                 # bottom height above ground: must JUMP (duck collides)
BIRD_MID = 30.0                # bottom height above ground: must DUCK (standing collides)
BIRD_HIGH = 80.0               # bottom height above ground: free (RUN, never jump)
MAX_OBS_W = 70.0               # widest obstacle (3 small cacti = 3*20 + 2*4 = 68)
MAX_OBS_H = 70.0               # tallest obstacle (big cactus <= 62)
Y_NORM = 80.0                  # normalization for obs y (highest bird bottom)

# Reward values (PRD section 4.D)
REWARD_ALIVE = 0.1
REWARD_OBSTACLE = 10.0
REWARD_CRASH = -100.0
REWARD_SPAM = -0.05
NEAR_FRAMES = 25.0             # "obstacle nearby" horizon for the spam penalty

# Episode limits / observation shape
MAX_STEPS = 3000
STATE_DIM = 11
ACTION_RUN, ACTION_JUMP, ACTION_DUCK = 0, 1, 2
N_ACTIONS = 3

STATE_FEATURES = [
    "dino_y",            # 1. vertical position of the dino (feet height)
    "dino_vel_y",        # 2. vertical velocity
    "dino_is_ducking",   # 3. binary ducking flag
    "game_speed",        # 4. current horizontal speed
    "obs1_dist",         # 5. horizontal gap to nearest obstacle 1
    "obs1_width",        # 6. width of obstacle 1
    "obs1_height",       # 7. height of obstacle 1
    "obs1_y",            # 8. bottom height of obstacle 1 (0 = cactus, >0 = bird)
    "obs2_dist",         # 9. horizontal gap to obstacle 2
    "obs2_width",        # 10. width of obstacle 2
    "obs2_y",            # 11. bottom height of obstacle 2
]

# Colours
BG_COLOR = (247, 247, 242)
GROUND_COLOR = (138, 138, 132)
DINO_COLOR = (83, 83, 83)
CACTUS_COLOR = (61, 122, 78)
CACTUS_DARK = (43, 92, 58)
BIRD_COLOR = (74, 79, 87)
HUD_COLOR = (83, 83, 83)
OVER_COLOR = (176, 65, 62)

# ---------------------------------------------------------------------------
# Pixel-art sprites (grids of 2x2 px cells): 'X' = body, '.' = transparent
# ---------------------------------------------------------------------------
DINO_CELL = 2
DINO_BODY_ROWS = [
    "..............XXXXXX",   # 0  head top
    ".............XXXXXXX",   # 1
    ".............XXXXXXX",   # 2
    ".............XX.XXXX",   # 3  eye (background pixel)
    ".............XXXXXXX",   # 4
    ".............XXXXXXX",   # 5
    ".............XXXX...",   # 6  open mouth
    ".............XXXXX..",   # 7  lower jaw
    "...........XXXXXX...",   # 8  neck
    ".........XXXXXXX....",   # 9
    "........XXXXXXXX....",   # 10 back
    "......XXXXXXXXXX....",   # 11
    "....XXXXXXXXXXXXXX..",   # 12 chest + tiny arm
    "..XXXXXXXXXXXXXX....",   # 13
    ".XXXXXXXXXXXXXXXX...",   # 14 tail
    "XXXXXXXXXXXXXXXXX...",   # 15 tail tip
    ".XXXXXXXXXXXXXX.....",   # 16
    "..XXXXXXXXXXXX......",   # 17
    "...XXXXXXXXXX.......",   # 18 hips
]
DINO_LEGS_RUN_A = [
    "....XXX..XXXXX......",    # 19 left thigh + right thigh
    "..........XXX.......",    # 20 right shin (planted)
    ".........XXXX.......",    # 21 right foot
]
DINO_LEGS_RUN_B = [
    "....XXX..XXXXX......",    # 19
    "....XXX.............",    # 20 left shin (planted)
    "...XXXX.............",    # 21 left foot
]
DINO_LEGS_AIR = [
    "....XXX..XXXXX......",    # 19
    "....XX....XXX.......",    # 20 tucked
    "...XXX....XXX.......",    # 21
]

# Ducking dino: 26 x 12 cells -> 52 x 24 px
DUCK_CELL = 2
DUCK_BODY_ROWS = [
    "...................XXXXXXX",   # 0  head
    "..................XXXXXXXX",   # 1
    "..................XXX.XXXX",   # 2  eye
    "..................XXXXXXXX",   # 3
    ".................XXXXX....",   # 4  open mouth
    "........XXXXXXXXXXXXXXX...",   # 5  back + lower jaw
    "....XXXXXXXXXXXXXXXXXX....",   # 6
    "..XXXXXXXXXXXXXXXXXXXX....",   # 7
    "XXXXXXXXXXXXXXXXXXXXX.....",   # 8  tail
    "..XXXXXXXXXXXXXXXXXX......",   # 9  belly
]
DUCK_LEGS_STILL = [
    ".....XXXX....XXXX.........",   # 10
    ".....XXXX....XXXX.........",   # 11
]
DUCK_LEGS_RUN_A = [
    ".....XXXX....XXXX.........",
    ".....XXXX.................",
]
DUCK_LEGS_RUN_B = [
    ".....XXXX....XXXX.........",
    "............XXXX..........",
]


def _draw_sprite(d, x0, top_y, rows, cell, fill):
    """Draw a sprite given as rows of 'X' cells (runs of cells become one rect)."""
    for r, row in enumerate(rows):
        n = len(row)
        c = 0
        while c < n:
            if row[c] == "X":
                c2 = c + 1
                while c2 < n and row[c2] == "X":
                    c2 += 1
                d.rectangle(
                    [x0 + c * cell, top_y + r * cell,
                     x0 + c2 * cell - 1, top_y + (r + 1) * cell - 1],
                    fill=fill,
                )
                c = c2
            else:
                c += 1


def _overlap(ax, ay, aw, ah, bx, by, bw, bh):
    """Axis-aligned bounding-box overlap test (y measured upward from ground)."""
    return (ax < bx + bw) and (ax + aw > bx) and (ay < by + bh) and (ay + ah > by)


_FONT_CACHE = {}


def _get_font(size):
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]
    font = None
    for path in (
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/consolab.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "DejaVuSans-Bold.ttf",
    ):
        try:
            font = ImageFont.truetype(path, size)
            break
        except Exception:
            font = None
    if font is None:
        try:
            font = ImageFont.load_default(size=size)
        except Exception:
            font = ImageFont.load_default()
    _FONT_CACHE[size] = font
    return font


class DinoEnv:
    """T-Rex Dino Runner simulation with an 11-feature state vector."""

    STATE_DIM = STATE_DIM
    STATE_FEATURES = STATE_FEATURES
    N_ACTIONS = N_ACTIONS
    ACTION_RUN = ACTION_RUN
    ACTION_JUMP = ACTION_JUMP
    ACTION_DUCK = ACTION_DUCK

    def __init__(self, max_steps=MAX_STEPS, seed=None, render_mode=None):
        self.max_steps = None if max_steps is None else int(max_steps)
        self.render_mode = render_mode
        self.rng = np.random.default_rng(seed)
        self.reset(seed=seed)

    # ------------------------------------------------------------------ reset
    def reset(self, seed=None):
        """Start a new episode. Returns (obs, info)."""
        if seed is not None:
            self.rng = np.random.default_rng(int(seed))

        self.speed = MAX_SPEED
        self.dino_y = 0.0
        self.vel_y = 0.0
        self.on_ground = True
        self.ducking = False
        self.steps = 0
        self.frames = 0
        self.distance = 0.0
        self.obstacles_passed = 0
        self.obstacles = []
        self.collision_type = None
        self.game_over = False

        # First obstacle is placed a fixed distance ahead. Every time an obstacle
        # is spawned, self._next_spawn_x is set to (its right edge + gap), so
        # following obstacles keep a gap that scales with the current speed.
        self._next_spawn_x = None
        self._last_spawn_right = None
        self._pending_gap_frames = None
        self._spawn_obstacle(x=DINO_X + FIRST_OBS_DIST)
        last = self.obstacles[-1]
        self._last_spawn_right = last["x"] + last["w"]
        self._next_spawn_x = self._last_spawn_right + self._roll_gap()

        info = self._get_info()
        info["terminated"] = False
        info["truncated"] = False
        return self._get_obs(), info

    # ------------------------------------------------------------------- step
    def step(self, action):
        """Advance the simulation by one frame."""
        if self.game_over:
            info = self._get_info()
            info["terminated"] = True
            info["truncated"] = False
            return self._get_obs(), 0.0, True, False, info

        action = int(action)
        if action not in (ACTION_RUN, ACTION_JUMP, ACTION_DUCK):
            raise ValueError(f"Invalid action {action!r}; expected 0 (RUN), 1 (JUMP) or 2 (DUCK)")

        self.steps += 1
        self.frames += 1

        # --- reward shaping ------------------------------------------------
        reward = REWARD_ALIVE
        nearest = self._nearest_obstacle()
        near_obstacle = (
            nearest is not None
            and (nearest["x"] - (DINO_X + DINO_W)) <= NEAR_FRAMES * self.speed
        )
        if action in (ACTION_JUMP, ACTION_DUCK) and not near_obstacle:
            reward += REWARD_SPAM

        # --- vertical physics ---------------------------------------------
        if action == ACTION_JUMP and self.on_ground:
            self.vel_y = JUMP_VEL
            self.on_ground = False

        if not self.on_ground:
            g = GRAVITY + (FAST_FALL_EXTRA if action == ACTION_DUCK else 0.0)
            self.dino_y += self.vel_y
            self.vel_y -= g
            if self.dino_y <= 0.0:
                self.dino_y = 0.0
                self.vel_y = 0.0
                self.on_ground = True

        # Dino ducks only while on the ground; DUCK in mid-air = fast-fall.
        self.ducking = bool(self.on_ground and action == ACTION_DUCK)

        # --- horizontal scrolling -----------------------------------------
        self.distance += self.speed
        # speed is constant: the run starts at MAX_SPEED from step 0
        for obs in self.obstacles:
            obs["x"] -= self.speed

        # Obstacles that fully passed the dino count as cleared.
        remaining = []
        for obs in self.obstacles:
            if obs["x"] + obs["w"] < DINO_X:
                self.obstacles_passed += 1
                reward += REWARD_OBSTACLE
            else:
                remaining.append(obs)
        self.obstacles = remaining

        # Spawn the next obstacle once the cursor reaches the right edge.
        if self._next_spawn_x is not None:
            self._next_spawn_x -= self.speed
            if self._next_spawn_x <= WORLD_W + 10.0:
                self._spawn_obstacle(x=self._next_spawn_x)
                last = self.obstacles[-1]
                self._last_spawn_right = last["x"] + last["w"]
                self._next_spawn_x = self._last_spawn_right + self._roll_gap()

        # --- collision -----------------------------------------------------
        dw, dh = (DUCK_W, DUCK_H) if self.ducking else (DINO_W, DINO_H)
        terminated = False
        for obs in self.obstacles:
            if _overlap(DINO_X, self.dino_y, dw, dh, obs["x"], obs["y"], obs["w"], obs["h"]):
                terminated = True
                self.game_over = True
                self.collision_type = obs["kind"]
                reward += REWARD_CRASH
                break

        truncated = (not terminated) and (self.max_steps is not None) and (self.steps >= self.max_steps)

        info = self._get_info()
        info["terminated"] = terminated
        info["truncated"] = truncated
        return self._get_obs(), float(reward), terminated, truncated, info

    # ------------------------------------------------------------- properties
    @property
    def score(self):
        """Chrome-dino-like score: +1 point per 10 pixels travelled."""
        return int(self.distance // 10)

    def _get_info(self):
        return {
            "score": self.score,
            "distance": float(self.distance),
            "speed": float(self.speed),
            "steps": int(self.steps),
            "obstacles_passed": int(self.obstacles_passed),
            "collision_type": self.collision_type,
            "game_over": bool(self.game_over),
        }

    # ------------------------------------------------------------- observation
    def _nearest_obstacle(self):
        for obs in self.obstacles:
            if obs["x"] + obs["w"] > DINO_X:
                return obs
        return None

    def _upcoming(self):
        return [obs for obs in self.obstacles if obs["x"] + obs["w"] > DINO_X]

    def _get_obs(self):
        upcoming = self._upcoming()
        front = DINO_X + DINO_W
        obs = np.zeros(STATE_DIM, dtype=np.float32)
        obs[0] = np.clip(self.dino_y / MAX_JUMP_HEIGHT, 0.0, 1.5)
        obs[1] = np.clip(self.vel_y / JUMP_VEL, -1.5, 1.5)
        obs[2] = 1.0 if self.ducking else 0.0
        obs[3] = np.clip(self.speed / MAX_SPEED, 0.0, 1.0)
        for k in range(2):
            if k < len(upcoming):
                o = upcoming[k]
                dist_n = min(1.0, max(0.0, o["x"] - front) / WORLD_W)
                w_n = o["w"] / MAX_OBS_W
                y_n = o["y"] / Y_NORM
            else:
                dist_n, w_n, y_n = 1.0, 0.0, 0.0
            if k == 0:
                obs[4] = dist_n
                obs[5] = w_n
                obs[6] = o["h"] / MAX_OBS_H if k < len(upcoming) else 0.0
                obs[7] = y_n
            else:
                obs[8] = dist_n
                obs[9] = w_n
                obs[10] = y_n
        return obs

    # ---------------------------------------------------------------- spawning
    def _roll_gap(self):
        """Roll the gap (in frames) before the NEXT obstacle. The same number is kept
        in `_pending_gap_frames` so `_spawn_obstacle` knows the real run-up in frames
        when it decides whether a combo is solvable there."""
        frames = float(self.rng.uniform(MIN_GAP_FRAMES, MAX_GAP_FRAMES))
        self._pending_gap_frames = frames
        return frames * self.speed

    def _spawn_obstacle(self, x):
        rng = self.rng
        # Gap (in frames) between the previous obstacle and this spawn position.
        room = self._pending_gap_frames if self._pending_gap_frames is not None else 1e9
        if room >= COMBO_MIN_ROOM_FRAMES and rng.random() < COMBO_PROB:
            # Hard-mode combo: small cactus, then a HIGH bird shortly after.
            unit_w, gap = 20.0, 4.0
            unit_h = float(rng.uniform(34.0, 46.0))
            cactus = {
                "kind": "cactus", "x": float(x), "y": 0.0, "w": float(unit_w),
                "h": unit_h, "n": 1, "unit_w": unit_w, "unit_h": unit_h, "gap": gap, "big": False,
            }
            self.obstacles.append(cactus)
            # Place the bird so that its crossing starts COMBO_BIRD_DELAY_FRAMES
            # frames after the cactus crossing for an intended ~15.5-frame jump
            # lead (bird arrival time = lead + (w_cactus + offset) / speed).
            offset = max(4.0, COMBO_BIRD_DELAY_FRAMES * self.speed - cactus["w"])
            self.obstacles.append({
                "kind": "pterodactyl", "x": cactus["x"] + cactus["w"] + offset,
                "y": BIRD_HIGH, "w": BIRD_W, "h": BIRD_H, "n": 1,
                "unit_w": BIRD_W, "unit_h": BIRD_H, "gap": 0.0, "big": False,
            })
            return
        if rng.random() < 0.28:
            # Pterodactyl at one of three height bands.
            bottom = float(rng.choice([BIRD_LOW, BIRD_MID, BIRD_HIGH]))
            obs = {
                "kind": "pterodactyl",
                "x": float(x),
                "y": bottom,
                "w": BIRD_W,
                "h": BIRD_H,
                "n": 1,
                "unit_w": BIRD_W,
                "unit_h": BIRD_H,
                "gap": 0.0,
                "big": False,
            }
        else:
            big = bool(rng.random() < 0.45)
            if big:
                n = int(rng.integers(1, 3))          # 1-2 big cacti
                unit_w, unit_h_range, gap = 28.0, (52.0, 62.0), 5.0
            else:
                n = int(rng.integers(1, 4))          # 1-3 small cacti
                unit_w, unit_h_range, gap = 20.0, (34.0, 46.0), 4.0
            unit_h = float(rng.uniform(*unit_h_range))
            w = n * unit_w + (n - 1) * gap
            obs = {
                "kind": "cactus",
                "x": float(x),
                "y": 0.0,
                "w": float(w),
                "h": unit_h,
                "n": n,
                "unit_w": unit_w,
                "unit_h": unit_h,
                "gap": gap,
                "big": big,
            }
        self.obstacles.append(obs)

    # ---------------------------------------------------------------- rendering
    def render_frame(self):
        """Draw the current state and return a PIL RGB image (WORLD_W x WORLD_H)."""
        img = Image.new("RGB", (WORLD_W, WORLD_H), BG_COLOR)
        d = ImageDraw.Draw(img)

        # Ground line + scrolling pebbles.
        d.line([(0, GROUND_Y), (WORLD_W, GROUND_Y)], fill=GROUND_COLOR, width=2)
        offset = int(self.distance) % 64
        for k in range(-1, WORLD_W // 64 + 2):
            gx = k * 64 - offset + 18
            if 8 <= gx <= WORLD_W - 14:
                d.line([(gx, GROUND_Y + 7), (gx + 9, GROUND_Y + 7)], fill=GROUND_COLOR, width=2)

        for obs in self.obstacles:
            if obs["kind"] == "cactus":
                self._draw_cactus(d, obs)
            else:
                self._draw_bird(d, obs)

        self._draw_dino(d)

        # HUD
        small = _get_font(13)
        big = _get_font(22)
        d.text((14, 10), f"SPEED {self.speed:4.1f}", fill=HUD_COLOR, font=small)
        d.text((WORLD_W - 14, 8), f"{self.score:05d}", fill=HUD_COLOR, font=big, anchor="ra")

        if self.game_over:
            d.text((WORLD_W // 2, WORLD_H // 2 - 12), "GAME OVER", fill=OVER_COLOR,
                   font=_get_font(30), anchor="mm")
            d.text((WORLD_W // 2, WORLD_H // 2 + 22), "press Reset to play again",
                   fill=HUD_COLOR, font=small, anchor="mm")
        return img

    def render(self, mode="pil"):
        img = self.render_frame()
        if mode == "rgb_array":
            return np.asarray(img)
        if mode in ("pil", "human"):
            return img
        raise ValueError(f"Unsupported render mode: {mode!r}")

    def _draw_dino(self, d):
        x = DINO_X
        feet_y = GROUND_Y - int(round(self.dino_y))
        if self.ducking:
            rows = list(DUCK_BODY_ROWS)
            if self.game_over:
                legs = DUCK_LEGS_STILL
            elif (self.frames // 3) % 2 == 0:
                legs = DUCK_LEGS_RUN_A
            else:
                legs = DUCK_LEGS_RUN_B
            rows += legs
            _draw_sprite(d, x, feet_y - len(rows) * DUCK_CELL, rows, DUCK_CELL, DINO_COLOR)
            return
        rows = list(DINO_BODY_ROWS)
        if not self.on_ground:
            legs = DINO_LEGS_AIR
        elif self.game_over or (self.frames // 3) % 2 == 0:
            legs = DINO_LEGS_RUN_A
        else:
            legs = DINO_LEGS_RUN_B
        rows += legs
        _draw_sprite(d, x, feet_y - len(rows) * DINO_CELL, rows, DINO_CELL, DINO_COLOR)

    def _draw_cactus(self, d, obs):
        n = obs["n"]
        unit_w, unit_h, gap = obs["unit_w"], obs["unit_h"], obs["gap"]
        x0 = obs["x"]
        base = GROUND_Y
        for i in range(n):
            left = x0 + i * (unit_w + gap)
            # Slight deterministic height variation so a group is not a clone.
            h = unit_h * (1.0 - 0.07 * ((i * 5 + 1) % 3))
            tw = max(6.0, unit_w * 0.36)
            tx0 = left + (unit_w - tw) / 2.0
            tx1 = tx0 + tw
            aw = max(5.0, unit_w * 0.32)       # arm thickness

            def hrect(hx0, hx1, h0, h1, fill=CACTUS_COLOR):
                d.rectangle([int(round(hx0)), base - int(round(h1)),
                             int(round(hx1)), base - int(round(h0))], fill=fill)

            # left arm: L-shape (out, then up)
            l_lo = h * (0.34 + 0.06 * (i % 2))
            hrect(tx0 - aw, tx0, l_lo, l_lo + 0.10 * h)                    # elbow
            hrect(tx0 - aw, tx0 - aw * 0.25, l_lo, l_lo + 0.36 * h)        # forearm up
            # right arm: higher L-shape
            r_lo = h * (0.52 + 0.07 * ((i + 1) % 2))
            hrect(tx1, tx1 + aw, r_lo, r_lo + 0.10 * h)
            hrect(tx1 + aw * 0.25, tx1 + aw, r_lo, r_lo + 0.32 * h)
            # trunk + crown
            hrect(tx0, tx1, 0.0, h)
            hrect(tx0 + 1, tx1 - 1, h, h + 3)                              # rounded top
            # shading strip on the right side of the trunk
            hrect(tx1 - max(2.0, tw * 0.28), tx1, 0.0, h, CACTUS_DARK)

    def _draw_bird(self, d, obs):
        x = obs["x"]
        y = obs["y"]            # bottom height of the bird hitbox above ground
        w, h = obs["w"], obs["h"]
        base = GROUND_Y

        def P(u, v):            # u px measured from the RIGHT edge (bird faces LEFT,
                                # toward the oncoming dino), v px above hitbox bottom
            return (x + (w - u), base - (y + v))

        # tail
        d.polygon([P(6, 14), P(0, 20), P(1, 12), P(8, 11)], fill=BIRD_COLOR)
        # body
        d.ellipse([x + 5, base - (y + 21), x + 25, base - (y + 11)], fill=BIRD_COLOR)
        # neck + head
        d.polygon([P(19, 19), P(25, 22), P(31, 26), P(29, 15)], fill=BIRD_COLOR)
        d.ellipse([x + 25, base - (y + 27), x + 35, base - (y + 17)], fill=BIRD_COLOR)
        # long beak
        d.polygon([P(33, 24), P(42, 21), P(42, 19), P(32, 18)], fill=BIRD_COLOR)
        # backward crest
        d.polygon([P(29, 25), P(19, 29), P(25, 21)], fill=BIRD_COLOR)
        # eye
        d.rectangle([x + 30, base - (y + 24), x + 32, base - (y + 22)], fill=BG_COLOR)
        # wing (flaps every 4 frames)
        up = (self.frames // 4) % 2 == 0
        if up:
            wing = [P(23, 19), P(14, 30), P(4, 28), P(11, 16)]
        else:
            wing = [P(23, 15), P(15, 4), P(5, 3), P(11, 12)]
        d.polygon(wing, fill=BIRD_COLOR)
