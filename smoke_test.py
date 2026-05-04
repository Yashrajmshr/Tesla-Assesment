import sys
sys.path.insert(0, '.')

print("Testing imports...")
from environment.config import ENV_CONFIG, TRAIN_CONFIG, NETWORK_CONFIG, SAFETY_CONFIG
print("  [OK] config - agents=" + str(ENV_CONFIG["controlled_vehicles"]) + " device=" + TRAIN_CONFIG["device"])

from agents.actor import ActorNetwork
from agents.critic import CriticNetwork
a = ActorNetwork()
c = CriticNetwork()
actor_params = sum(p.numel() for p in a.parameters())
critic_params = sum(p.numel() for p in c.parameters())
print("  [OK] actor params: " + str(actor_params))
print("  [OK] critic params: " + str(critic_params))

from agents.mappo_agent import MAPPOAgent
agent = MAPPOAgent()
print("  [OK] MAPPOAgent created")

from training.rollout_buffer import RolloutBuffer
buf = RolloutBuffer(n_agents=4)
print("  [OK] RolloutBuffer capacity=" + str(TRAIN_CONFIG["rollout_length"]))

from training.safety_monitor import SafetyMonitor
monitor = SafetyMonitor(n_agents=4)
print("  [OK] SafetyMonitor created")

from utils.logger import Logger
import tempfile
logger = Logger(log_dir=tempfile.mkdtemp())
logger.close()
print("  [OK] Logger created")

print("")
print("Testing environment...")
from environment.highway_env_wrapper import HighwayMultiAgentEnv
env = HighwayMultiAgentEnv()
obs_list, info = env.reset(seed=42)
print("  [OK] env.reset() - " + str(len(obs_list)) + " agents, obs_shape=" + str(obs_list[0].shape))

actions = [1, 1, 1, 1]
obs_list2, rewards, dones, truncs, info = env.step(actions)
gs = env.get_global_state(obs_list2)
print("  [OK] env.step() - rewards=" + str([round(r, 3) for r in rewards]) + " global_state=" + str(gs.shape))

speeds = env.get_speeds()
print("  [OK] speeds=" + str([round(s, 1) for s in speeds]) + " m/s")
env.close()

print("")
print("Testing agent action selection...")
import numpy as np
obs_list3, _ = env.reset(seed=0) if False else (obs_list2, None)
env2 = HighwayMultiAgentEnv()
obs_list3, _ = env2.reset(seed=0)
acts, lps, hids, ents = agent.select_actions(obs_list3)
print("  [OK] actions=" + str(acts) + " log_probs=" + str([round(l, 3) for l in lps]))
gs3 = env2.get_global_state(obs_list3)
val = agent.get_value(gs3)
print("  [OK] critic value=" + str(round(val, 4)))
env2.close()

print("")
print("=" * 40)
print("Full smoke test PASSED!")
print("=" * 40)
