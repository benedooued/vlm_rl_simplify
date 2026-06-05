"""
carla_env/state_commons.py — Encodage de l'état de l'environnement

Produit :
  • observation_space : gym.spaces.Dict décrivant chaque sous-espace
  • encode_state      : fonction env → dict numpy prête pour SB3
"""

import numpy as np
import gym

from carla_env.wrappers import vector, get_displacement_vector


def create_encode_state_fn(measurements_to_include: list, CONFIG):
    """
    Construit l'espace d'observation et la fonction d'encodage
    à partir de la liste de mesures demandées.

    Mesures supportées :
      steer, throttle, speed, angle_next_waypoint,
      waypoints, seg_camera, distance_goal
    """
    flags = {m: (m in measurements_to_include) for m in [
        "steer", "throttle", "speed", "angle_next_waypoint",
        "waypoints", "seg_camera", "distance_goal",
    ]}

    # ── Construction de l'espace d'observation ──────────────────
    def build_observation_space() -> gym.spaces.Dict:
        spaces = {}

        # Mesures scalaires du véhicule
        low, high = [], []
        if flags["steer"]:              low.append(-1);    high.append(1)
        if flags["throttle"]:           low.append(0);     high.append(1)
        if flags["speed"]:              low.append(0);     high.append(120)
        if flags["angle_next_waypoint"]:low.append(-3.14); high.append(3.14)
        if low:
            spaces["vehicle_measures"] = gym.spaces.Box(
                np.array(low), np.array(high), dtype=np.float32
            )

        # Waypoints relatifs (15 points × 2 coordonnées)
        if flags["waypoints"]:
            spaces["waypoints"] = gym.spaces.Box(
                low=-50, high=50, shape=(15, 2), dtype=np.float32
            )

        # Caméra de segmentation BEV
        if flags["seg_camera"]:
            if getattr(CONFIG, "use_seg_bev", False):
                # 6 masques 192×192 empilés
                spaces["seg_camera"] = gym.spaces.Box(
                    0, 255, shape=(192, 192, 6), dtype=np.uint8
                )
            else:
                obs_h, obs_w = CONFIG.obs_res[1], CONFIG.obs_res[0]
                spaces["seg_camera"] = gym.spaces.Box(
                    0, 255, shape=(obs_h, obs_w, 3), dtype=np.uint8
                )

        # Distance restante jusqu'au but (en nombre de waypoints)
        if flags["distance_goal"]:
            spaces["distance_goal"] = gym.spaces.Box(
                0, 1500, shape=(1, 1), dtype=np.float32
            )

        return gym.spaces.Dict(spaces)

    # ── Fonction d'encodage ──────────────────────────────────────
    def encode_state(env) -> dict:
        state = {}

        # --- Mesures scalaires ---
        scalars = []
        if flags["steer"]:               scalars.append(env.vehicle.control.steer)
        if flags["throttle"]:            scalars.append(env.vehicle.control.throttle)
        if flags["speed"]:               scalars.append(env.vehicle.get_speed())
        if flags["angle_next_waypoint"]: scalars.append(
            env.vehicle.get_angle(env.current_waypoint)
        )
        if scalars:
            state["vehicle_measures"] = scalars

        # --- Waypoints relatifs ---
        if flags["waypoints"]:
            future = env.route_waypoints[
                env.current_waypoint_index: env.current_waypoint_index + 15
            ]
            locations = [vector(wp.transform.location) for wp, _ in future]
            vehicle_loc = vector(env.vehicle.get_location())
            theta = np.deg2rad(env.vehicle.get_transform().rotation.yaw)

            rel = np.zeros((15, 2))
            for i, loc in enumerate(locations):
                rel[i] = get_displacement_vector(vehicle_loc, loc, theta)[:2]

            # Prolonger si la route est plus courte que 15 points
            if len(locations) < 15:
                ref = rel[len(locations) - 1] - rel[max(len(locations) - 2, 0)]
                for i in range(len(locations), 15):
                    rel[i] = rel[i - 1] + ref

            state["waypoints"] = rel

        # --- Caméra ---
        if flags["seg_camera"]:
            state["seg_camera"] = env.observation

        # --- Distance au but ---
        if flags["distance_goal"]:
            state["distance_goal"] = [[len(env.route_waypoints) - env.current_waypoint_index]]

        return state

    return build_observation_space(), encode_state