"""
carla_env/rewards.py — Fonctions de récompense

Deux fonctions retenues pour le PFE :
  • reward_fn5        : récompense dense multi-critères (référence du projet)
  • reward_fn_chatscene : récompense inspirée de ChatScene (vitesse longitudinale)
"""

import numpy as np
from config import CONFIG

reward_functions = {}


# ──────────────────────────────────────────────
# Wrapper commun (early-stop, terminal logging)
# ──────────────────────────────────────────────
def create_reward_fn(fn):
    def wrapped(env):
        params = CONFIG.reward_params
        terminal_reason = "Running..."

        if params.early_stop:
            speed = env.vehicle.get_speed()

            # Véhicule bloqué trop longtemps
            if speed < 1.0:
                env.low_speed_timer += 1
            else:
                env.low_speed_timer = 0.0
            if env.low_speed_timer >= 90 * env.fps:
                env.terminal_state = True
                terminal_reason = "Vehicle stopped"

            # Trop loin du centre
            if env.distance_from_center > params.max_distance and not env.eval:
                env.terminal_state = True
                terminal_reason = "Off-track"

            # Trop rapide
            if params.max_speed > 0 and speed > params.max_speed and not env.eval:
                env.terminal_state = True
                terminal_reason = "Too fast"

        if not env.terminal_state:
            reward = fn(env)
        else:
            env.low_speed_timer = 0.0
            reward = params.penalty_reward
            print(f"{env.episode_idx}| Terminal: {terminal_reason}")

        if env.success_state:
            print(f"{env.episode_idx}| Success")

        env.extra_info.extend([terminal_reason, ""])
        return reward

    return wrapped


# ──────────────────────────────────────────────
# 1. reward_fn5  (récompense principale)
# ──────────────────────────────────────────────
def _reward_fn5(env):
    """
    Récompense dense combinant vitesse, centrage, angle et stabilité.

    r = 0.4 * r_speed  +  0.3 * r_center  +  0.2 * r_angle  +  0.1 * r_std
    """
    p = CONFIG.reward_params
    speed = env.vehicle.get_speed()

    # Composante vitesse
    if speed < p.min_speed:
        r_speed = speed / p.min_speed                                 # [0, 1]
    elif speed > p.target_speed:
        r_speed = 1.0 - (speed - p.target_speed) / (p.max_speed - p.target_speed)
    else:
        r_speed = 1.0

    # Composante centrage
    r_center = max(1.0 - env.distance_from_center / p.max_distance, 0.0)

    # Composante angle
    angle = env.vehicle.get_angle(env.current_waypoint)
    r_angle = max(1.0 - abs(angle / np.deg2rad(p.max_angle_center_lane)), 0.0)

    # Composante stabilité (std de l'écart au centre sur 30 pas)
    std = np.std(env.distance_from_center_history)
    r_std = max(1.0 - abs(std / p.max_std_center_lane), 0.0)

    return 0.4 * r_speed + 0.3 * r_center + 0.2 * r_angle + 0.1 * r_std


reward_functions["reward_fn5"] = create_reward_fn(_reward_fn5)


# ──────────────────────────────────────────────
# 2. reward_fn_chatscene
# ──────────────────────────────────────────────
def _reward_fn_chatscene(env):
    """
    Récompense inspirée de ChatScene.
    Favorise la vitesse longitudinale, pénalise le braquage, la sortie de voie
    et les dépassements de vitesse.
    """
    out_lane_thres = 4.0   # m
    desired_speed  = 5.5   # m/s

    def lane_distance(waypoints, x, y):
        eps = 1e-5
        dis_min, nearest = 9999.0, waypoints[0]
        for wp in waypoints:
            loc = wp.transform.location
            d = np.hypot(x - loc.x, y - loc.y)
            if d < dis_min:
                dis_min, nearest = d, wp
        vec = np.array([x - nearest.transform.location.x,
                        y - nearest.transform.location.y])
        lv = np.linalg.norm(vec) + eps
        yaw_rad = nearest.transform.rotation.yaw / 180.0 * np.pi
        w = np.array([np.cos(yaw_rad), np.sin(yaw_rad)])
        return -lv * np.cross(w, vec / lv), w

    collision = env.collision_state
    waypoints = [wp for wp, _ in
                 env.route_waypoints[env.current_waypoint_index % len(env.route_waypoints):]]

    r_collision = -1 if collision else 0
    r_steer     = -(env.vehicle.get_control().steer ** 2)

    trans = env.vehicle.get_transform()
    dis, w = lane_distance(waypoints, trans.location.x, trans.location.y)
    r_out = -1 if abs(dis) > out_lane_thres else 0

    v = env.vehicle.get_velocity()
    lspeed_lon = np.dot([v.x, v.y], w)
    r_fast = -1 if lspeed_lon > desired_speed else 0
    r_lat  = -abs(env.vehicle.get_control().steer) * lspeed_lon ** 2

    return r_collision + lspeed_lon + 10 * r_fast + r_out + 5 * r_steer + 0.2 * r_lat


reward_functions["reward_fn_chatscene"] = create_reward_fn(_reward_fn_chatscene)