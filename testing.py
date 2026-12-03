import environments
import torch

env = environments.safeor_make("rtn-v0")
act_list = environments.optimal_simulation_actions(env, "gurobi")

rew_tot = 0
cost_tot = 0

print(f"Initial state : {env._env.observation_space}, First action : {act_list[0]}")

for t in range(1, env._env.T+1):
    action = act_list[t-1]
    action_t = torch.as_tensor(action, dtype=torch.float32)
    obs, reward, cost, done, term, _ = env.step(action_t)
    env.render()
    rew_tot += reward
    cost_tot += cost
    print(f"At time step {t}, \nObs:{obs}\nreward = {reward}, cost = {cost}")

print("Total reward", rew_tot)
print("Total cost", cost_tot)
