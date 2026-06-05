"""
train.py — Script d'entraînement principal

Exemples d'utilisation :
  python train.py --config ppo
  python train.py --config sac --total_timesteps 500000
  python train.py --config clip_sac --device cuda:0
  python train.py --config clip_ppo --port 2001 --no_render
"""

import argparse
import os
import warnings
from datetime import datetime

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# ── Arguments CLI ────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Entraînement d'un agent CARLA")
parser.add_argument("--config",           type=str,  default="ppo",
                    choices=["ppo", "sac", "clip_ppo", "clip_sac"],
                    help="Configuration à utiliser")
parser.add_argument("--host",             type=str,  default="localhost")
parser.add_argument("--port",             type=int,  default=2000)
parser.add_argument("--total_timesteps",  type=int,  default=1_000_000)
parser.add_argument("--fps",              type=int,  default=15)
parser.add_argument("--num_checkpoints",  type=int,  default=100)
parser.add_argument("--log_dir",          type=str,  default="logs")
parser.add_argument("--device",           type=str,  default="cuda:0")
parser.add_argument("--no_render",        action="store_true",
                    help="Désactiver le rendu pygame")
parser.add_argument("--start_carla",      action="store_true",
                    help="Lancer le serveur CARLA automatiquement")
args = vars(parser.parse_args())

# ── Configuration ────────────────────────────────────────────
import config as cfg
CONFIG = cfg.set_config(args["config"])
CONFIG.algorithm_params.device = args["device"]

# ── Imports après set_config (CONFIG est utilisé dans les modules) ──
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.logger import configure

from carla_env.envs.carla_route_env import CarlaRouteEnv
from carla_env.state_commons import create_encode_state_fn
from carla_env.rewards import reward_functions
from clip.clip_rewarded_sac import CLIPRewardedSAC
from clip.clip_rewarded_ppo import CLIPRewardedPPO
from utils import HParamCallback, TensorboardCallback, write_json

# ── Construction de l'environnement ─────────────────────────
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
    activate_bev=CONFIG.use_rgb_bev,
    activate_seg_bev=CONFIG.use_seg_bev,
    activate_traffic_flow=True,
    start_carla=args["start_carla"],
)

# ── Construction du modèle ───────────────────────────────────
algorithm = CONFIG.algorithm  # "PPO", "SAC", "CLIP-PPO", "CLIP-SAC"

if algorithm == "CLIP-SAC":
    model = CLIPRewardedSAC(env=env, config=CONFIG)
elif algorithm == "CLIP-PPO":
    model = CLIPRewardedPPO(env=env, config=CONFIG)
elif algorithm == "SAC":
    model = SAC("MultiInputPolicy", env, verbose=1, seed=CONFIG.seed,
                tensorboard_log=args["log_dir"], **CONFIG.algorithm_params)
elif algorithm == "PPO":
    model = PPO("MultiInputPolicy", env, verbose=1, seed=CONFIG.seed,
                tensorboard_log=args["log_dir"], **CONFIG.algorithm_params)
else:
    raise ValueError(f"Algorithme inconnu : {algorithm}")

# ── Logger & dossier de sauvegarde ──────────────────────────
os.makedirs(args["log_dir"], exist_ok=True)
timestamp  = datetime.now().strftime("%Y%m%d_%H%M%S")
model_name = f"{model.__class__.__name__}_{args['config']}_{timestamp}"
model_dir  = os.path.join(args["log_dir"], model_name)

new_logger = configure(model_dir, ["stdout", "csv", "tensorboard"])
model.set_logger(new_logger)
write_json(CONFIG, os.path.join(model_dir, "config.json"))
print(f"\n▶ Entraînement : {model_name}")
print(f"  Algorithme   : {algorithm}")
print(f"  Timesteps    : {args['total_timesteps']:,}")
print(f"  Logs         : {model_dir}\n")

# ── Entraînement ─────────────────────────────────────────────
checkpoint_freq = args["total_timesteps"] // args["num_checkpoints"]

model.learn(
    total_timesteps=args["total_timesteps"],
    reset_num_timesteps=False,
    callback=[
        HParamCallback(CONFIG),
        TensorboardCallback(verbose=1),
        CheckpointCallback(save_freq=checkpoint_freq,
                           save_path=model_dir,
                           name_prefix="model"),
    ],
)

# ── Sauvegarde finale ─────────────────────────────────────────
final_path = os.path.join(model_dir, "model_final")
model.save(final_path)
print(f"\n✔ Modèle sauvegardé : {final_path}.zip")