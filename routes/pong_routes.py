import os
import time
import uuid
from collections import OrderedDict
from threading import Lock

import numpy as np
from flask import Blueprint, jsonify, request, render_template

from engines.pong_physics import Physics

pong_bp = Blueprint("pong", __name__)

MODEL_PATH = "pong_model"
MAX_GAMES = 50          # oldest games are dropped past this
MAX_STEPS_PER_CALL = 6  # client catch-up cap per request
MODES = ("ai", "human", "two")

model = None
_model_tried = False
_model_lock = Lock()


def get_model():
    """Load the PPO model on first use, not at import, so a model problem can
    never stop the whole site from booting.

    The zip was saved on Python 3.14 and contains cloudpickled objects
    (schedules, spaces, rollout state). Unpickling those on the Pi's older
    Python segfaults, so they are all supplied here instead and only the
    network weights are read from the file. Prediction is unaffected."""
    global model, _model_tried
    if _model_tried:
        return model
    with _model_lock:
        if _model_tried:
            return model
        _model_tried = True
        if not os.path.exists(f"{MODEL_PATH}.zip"):
            print("Pong model not found")
            return None
        try:
            from gymnasium import spaces
            from stable_baselines3 import PPO
            from stable_baselines3.common.policies import ActorCriticPolicy
            safe_objects = {
                "policy_class": ActorCriticPolicy,
                "observation_space": spaces.Box(-np.inf, np.inf, (8,), np.float32),
                "action_space": spaces.Discrete(5),
                "learning_rate": 0.0,
                "lr_schedule": lambda _: 0.0,
                "clip_range": lambda _: 0.0,
                "_last_obs": None,
                "_last_episode_starts": None,
                "ep_info_buffer": None,
                "ep_success_buffer": None,
                "rollout_buffer_class": None,
            }
            model = PPO.load(MODEL_PATH, device="cpu", custom_objects=safe_objects)
        except Exception as e:
            print(f"Error loading pong PPO model: {e}")
        return model

games = OrderedDict()
games_lock = Lock()


def new_physics():
    # Same starting state as the training env (PongEnv)
    return Physics(np.array([5.0, 5.0]), np.array([1.0, 0.5]),
                   np.array([0.5, 4.0]), np.array([9.0, 4.0]))


def new_game():
    return {"physics": new_physics(), "score": [0, 0], "rally": 0, "lock": Lock(), "seen": time.time()}


def get_obs(p):
    # Must match PongEnv.get_observation (raw, un-normalised)
    return np.array([p.pos[0], p.pos[1], p.vel[0], p.vel[1],
                     p.left_paddle[0], p.left_paddle[1],
                     p.right_paddle[0], p.right_paddle[1]], dtype=np.float32)


def ai_action(p, right_only=False):
    """Sample an action from the PPO policy. With right_only the agent may only
    move the right paddle (the human owns the left), so actions 1/2 are masked
    out and the remaining probabilities renormalised."""
    model = get_model()
    if model is None:
        return 0
    obs = get_obs(p)
    if not right_only:
        action, _ = model.predict(obs, deterministic=False)
        return int(action)
    import torch
    with torch.no_grad():
        obs_t, _ = model.policy.obs_to_tensor(obs)
        probs = model.policy.get_distribution(obs_t).distribution.probs[0].numpy().astype(float)
    probs[1] = probs[2] = 0.0
    total = probs.sum()
    if total <= 0:
        return 0
    return int(np.random.choice(len(probs), p=probs / total))


def step_game(game, mode, left_in, right_in):
    p = game["physics"]
    vx_before = p.vel[0]

    # The engine resets the ball at the start of the step after it leaves the court
    scored = True
    if p.pos[0] <= 0:
        game["score"][1] += 1
    elif p.pos[0] >= 10:
        game["score"][0] += 1
    else:
        scored = False
    if scored:
        game["rally"] = 0

    if mode == "ai":
        p.step(action=ai_action(p))
    elif mode == "human":
        p.move_paddle("left", left_in, p.dt)
        p.step(action=ai_action(p, right_only=True))
    else:
        p.move_paddle("left", left_in, p.dt)
        p.move_paddle("right", right_in, p.dt)
        p.step()

    # Only paddle bounces flip the x velocity (walls flip y)
    if not scored and np.sign(p.vel[0]) != np.sign(vx_before):
        game["rally"] += 1


def state(game_id, game, mode):
    p = game["physics"]
    return {
        "game_id": game_id,
        "mode": mode,
        "ball": [float(p.pos[0]), float(p.pos[1])],
        "speed": float(np.linalg.norm(p.vel)),
        "left": [float(p.left_paddle[0]), float(p.left_paddle[1])],
        "right": [float(p.right_paddle[0]), float(p.right_paddle[1])],
        "paddle_height": float(p.paddle_height),
        "score": game["score"],
        "rally": game["rally"],
        "model_loaded": model is not None,
    }


def get_game(game_id):
    with games_lock:
        if game_id in games:
            games.move_to_end(game_id)
            return game_id, games[game_id]
        game_id = uuid.uuid4().hex
        games[game_id] = new_game()
        while len(games) > MAX_GAMES:
            games.popitem(last=False)
        return game_id, games[game_id]


def _dir(v):
    try:
        return float(np.clip(float(v), -1, 1))
    except (TypeError, ValueError):
        return 0.0


@pong_bp.route("/pong")
def pong_page():
    return render_template("pong.html")


@pong_bp.route("/api/pong/step", methods=["POST"])
def pong_step():
    body = request.get_json(silent=True) or {}
    mode = body.get("mode") if body.get("mode") in MODES else "ai"
    if mode != "two" and get_model() is None:
        return jsonify({"error": "Pong model not found on the server"}), 503
    try:
        steps = int(body.get("steps", 1))
    except (TypeError, ValueError):
        steps = 1
    steps = max(0, min(steps, MAX_STEPS_PER_CALL))
    left_in, right_in = _dir(body.get("left")), _dir(body.get("right"))

    game_id, game = get_game(str(body.get("game_id") or ""))
    with game["lock"]:
        if body.get("reset"):
            game["physics"] = new_physics()
            game["score"] = [0, 0]
            game["rally"] = 0
        try:
            for _ in range(steps):
                step_game(game, mode, left_in, right_in)
        except Exception as e:
            return jsonify({"error": str(e)}), 500
        return jsonify(state(game_id, game, mode))
