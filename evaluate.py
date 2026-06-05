"""
evaluate.py — Script d'évaluation d'un agent entraîné

Charge un modèle sauvegardé et le fait tourner sur des routes d'évaluation.
Affiche et sauvegarde les métriques : routes complétées, distance, vitesse,
déviation, taux de collision.

Exemples :
  python evaluate.py --model_path logs/PPO_ppo_xxx/model_final.zip --config ppo
  python evaluate.py --model_path logs/CLIPRewardedSAC_clip_sac_xxx/model_final.zip \\
                     --config clip_sac --episodes 20 --no_render
"""

import argparse
import json
import os
import warnings

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

parser = argparse.ArgumentParser(description="Évaluation d'un agent CARLA")
parser.add_argument("--model_path",  type=str,  required=True,
                    help="Chemin vers le fichier .zip du modèle")
parser.add_argument("--config",      type=str,  required=True,
                    choices=["ppo", "sac", "clip_ppo", "clip_sac"])
parser.add_argument("--host",        type=str,  default="localhost")
parser.add_argument("--port",        type=int,  default=2000)
parser.add_argument("--episodes",    type=int,  default=10,
                    help="Nombre d'épisodes d'évaluation")
parser.add_argument("--fps",         type=int,  default=15)
parser.add_argument("--device",      type=str,  default="cuda:0")
parser.add_argument("--no_render",   action="store_true")
parser.add_argument("--output_json", type=str,  default="eval_results.json",
                    help="Fichier de sortie pour les résultats")
args = vars(parser.parse_args())

# ── Config ───────────────────────────────────────────────────
import config as cfg
CONFIG = cfg.set_config(args["config"])
CONFIG.algorithm_params.device = args["device"]

from stable_baselines3 import PPO, SAC
from clip.clip_rewarded_sac import CLIPRewardedSAC
from clip.clip_rewarded_ppo import CLIPRewardedPPO
from carla_env.envs.carla_route_env import CarlaRouteEnv
from carla_env.state_commons import create_encode_state_fn
from carla_env.rewards import reward_functions

# ── Environnement (mode eval=True) ───────────────────────────
render = not args["no_render"]
observation_space, encode_state_fn = create_encode_state_fn(CONFIG.state, CONFIG)

env = CarlaRouteEnv(
    host=args["host"],
    port=args["port"],
    obs_res=CONFIG.obs_res,
    reward_fn=reward_functions[CONFIG.reward_fn],
    observation_space=observation_space,
    encode_state_fn=encode_state_fn,
    fps=args["fps"],
    action_smoothing=CONFIG.action_smoothing,
    activate_spectator=render,
    activate_render=render,
    activate_bev=False,
    activate_seg_bev=CONFIG.use_seg_bev,
    activate_traffic_flow=False,   # pas de trafic en éval
    eval=True,
)

# ── Chargement du modèle ─────────────────────────────────────
LOADERS = {
    "ppo":      (PPO,            dict()),
    "sac":      (SAC,            dict()),
    "clip_ppo": (CLIPRewardedPPO, dict(load_clip=False)),
    "clip_sac": (CLIPRewardedSAC, dict(load_clip=False)),
}
ModelClass, extra = LOADERS[args["config"]]

print(f"Chargement du modèle : {args['model_path']}")
model = ModelClass.load(args["model_path"], env=env,
                        device=args["device"], **extra)

# ── Boucle d'évaluation ──────────────────────────────────────
episode_results = []
print(f"\n▶ Évaluation sur {args['episodes']} épisodes\n{'─'*50}")

for ep in range(args["episodes"]):
    obs   = env.reset()
    done  = False
    info  = {}

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, info = env.step(action)

    result = {
        "episode":          ep + 1,
        "routes_completed": round(info.get("routes_completed", 0), 3),
        "total_distance_m": round(info.get("total_distance",   0), 1),
        "avg_speed_kmh":    round(info.get("avg_speed",        0), 2),
        "avg_center_dev_m": round(info.get("avg_center_dev",   0), 3),
        "total_reward":     round(info.get("total_reward",     0), 3),
        "collision":        int(info.get("collision_state",    False)),
        "episode_length":   info.get("episode_length", 0),
    }
    episode_results.append(result)

    status = "💥 COLLISION" if result["collision"] else "✔ OK"
    print(f"Ep {ep+1:02d} | {status} | "
          f"routes={result['routes_completed']:.2f} | "
          f"dist={result['total_distance_m']:.0f}m | "
          f"speed={result['avg_speed_kmh']:.1f}km/h | "
          f"dev={result['avg_center_dev_m']:.3f}m")

# ── Statistiques globales ─────────────────────────────────────
n = len(episode_results)
summary = {
    "model_path":           args["model_path"],
    "config":               args["config"],
    "n_episodes":           n,
    "collision_rate":       round(sum(r["collision"] for r in episode_results) / n, 3),
    "mean_routes":          round(sum(r["routes_completed"] for r in episode_results) / n, 3),
    "mean_distance_m":      round(sum(r["total_distance_m"] for r in episode_results) / n, 1),
    "mean_speed_kmh":       round(sum(r["avg_speed_kmh"]    for r in episode_results) / n, 2),
    "mean_center_dev_m":    round(sum(r["avg_center_dev_m"] for r in episode_results) / n, 3),
    "mean_total_reward":    round(sum(r["total_reward"]      for r in episode_results) / n, 3),
    "episodes":             episode_results,
}

print(f"\n{'─'*50}")
print(f"  Taux de collision   : {summary['collision_rate']:.1%}")
print(f"  Routes complétées   : {summary['mean_routes']:.3f}")
print(f"  Distance moyenne    : {summary['mean_distance_m']:.0f} m")
print(f"  Vitesse moyenne     : {summary['mean_speed_kmh']:.1f} km/h")
print(f"  Déviation centrale  : {summary['mean_center_dev_m']:.3f} m")
print(f"{'─'*50}\n")

# ── Sauvegarde des résultats ──────────────────────────────────
with open(args["output_json"], "w") as f:
    json.dump(summary, f, indent=4)
print(f"✔ Résultats sauvegardés : {args['output_json']}")

env.close()