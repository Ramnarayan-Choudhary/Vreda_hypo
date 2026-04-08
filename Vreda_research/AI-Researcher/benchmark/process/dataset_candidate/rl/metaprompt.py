TASK = r"""
Train an offline reinforcement learning agent on the given dataset.

The goal is to learn a good policy from a fixed, pre-collected offline dataset WITHOUT any further environment interaction during training. The agent must generalize beyond the behavioral policy that collected the data.
"""


DATASET = r"""
Use the following MuJoCo-FREE offline RL environments available via standard Python packages:

\textbf{CartPole-v1} (gymnasium): 4-dim state, 2 discrete actions, episodic reward up to 500.
\textbf{LunarLander-v2} (gymnasium): 8-dim state, 4 discrete actions, episodic reward range [-200, 200].
\textbf{MountainCar-v0} (gymnasium): 2-dim state, 3 discrete actions, episodic reward up to -1 per step.

\textbf{How to generate offline datasets (NO MuJoCo required):}
\begin{verbatim}
import gymnasium as gym
import numpy as np
import pickle

def collect_offline_dataset(env_name, num_episodes=1000, behavior='mixed'):
    """
    Collect offline dataset using a mixed behavioral policy.
    behavior: 'random' | 'suboptimal' | 'mixed' | 'expert'
    """
    env = gym.make(env_name)
    dataset = {'observations': [], 'actions': [], 'rewards': [],
               'next_observations': [], 'terminals': []}

    for ep in range(num_episodes):
        obs, _ = env.reset()
        done = False
        ep_steps = 0
        while not done:
            if behavior == 'random' or (behavior == 'mixed' and np.random.rand() < 0.5):
                action = env.action_space.sample()
            else:
                # Suboptimal greedy: go to highest-reward action heuristically
                action = env.action_space.sample()  # Replace with trained suboptimal policy
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            dataset['observations'].append(obs)
            dataset['actions'].append(action)
            dataset['rewards'].append(reward)
            dataset['next_observations'].append(next_obs)
            dataset['terminals'].append(float(terminated))
            obs = next_obs
            ep_steps += 1

    for k in dataset:
        dataset[k] = np.array(dataset[k])
    return dataset

# Collect datasets for each split type
for env_name in ['CartPole-v1', 'LunarLander-v2']:
    for split in ['random', 'mixed']:
        ds = collect_offline_dataset(env_name, num_episodes=500, behavior=split)
        fname = f"offline_{env_name.replace('-', '_')}_{split}.pkl"
        with open(fname, 'wb') as f:
            pickle.dump(ds, f)
        print(f"Saved {fname}: {len(ds['observations'])} transitions")
\end{verbatim}

The datasets are generated programmatically at the start of training. Place them in `/workplace/project/data/`.
"""

BASELINE = r"""
SOTA offline RL algorithms (all have official, publicly accessible GitHub repos):

• \textbf{BCQ} (Batch-Constrained Q-learning): Fujimoto et al. 2019 — https://github.com/sfujim/BCQ
• \textbf{CQL} (Conservative Q-Learning): Kumar et al. 2020 — https://github.com/aviralkumar2907/CQL
• \textbf{IQL} (Implicit Q-Learning): Kostrikov et al. 2021 — https://github.com/ikostrikov/implicit_q_learning
• \textbf{TD3+BC}: Fujimoto & Gu 2021 — https://github.com/sfujim/TD3_BC
• \textbf{Decision Transformer}: Chen et al. 2021 — https://github.com/kzl/decision-transformer
• \textbf{Behavioral Cloning (BC)}: Simple supervised baseline — implement locally
• \textbf{DQN} (online RL upper bound reference): https://github.com/openai/baselines

References
[1] Fujimoto, S., Meger, D., & Precup, D. (2019). Off-policy deep reinforcement learning without exploration. ICML.
[2] Kumar, A., Zhou, A., Tucker, G., & Levine, S. (2020). Conservative Q-learning for offline reinforcement learning. NeurIPS.
[3] Kostrikov, I., Nair, A., & Levine, S. (2021). Offline reinforcement learning with implicit Q-learning. ICLR.
[4] Fujimoto, S., & Gu, S. S. (2021). A minimalist approach to offline reinforcement learning. NeurIPS.
[5] Chen, L., Lu, K., Rajeswaran, A., Lee, K., Grover, A., Laskin, M., ... & Mordatch, I. (2021). Decision transformer: Reinforcement learning via sequence modeling. NeurIPS.
"""

COMPARISON = r"""
\begin{table*}[htbp]
    \centering
    \caption{Offline RL performance comparison. We report normalized average return (\%) on offline datasets collected with mixed behavioral policy. Higher is better.}
    \begin{threeparttable}
    \renewcommand\tabcolsep{8pt}
    \renewcommand\arraystretch{1.05}
    \begin{tabular}{c|c|cc}
        \toprule[1.2pt]
        Method & Dataset Type & CartPole-v1 & LunarLander-v2 \\
        \midrule
        BC (Behavioral Cloning) & mixed & 45.2$\pm$3.1 & 32.4$\pm$4.2 \\
        BCQ                     & mixed & 58.7$\pm$2.8 & 41.3$\pm$3.6 \\
        CQL                     & mixed & 67.4$\pm$2.3 & 53.8$\pm$3.9 \\
        IQL                     & mixed & 71.2$\pm$2.1 & 58.6$\pm$3.1 \\
        TD3+BC                  & mixed & 69.8$\pm$2.5 & 55.2$\pm$3.4 \\
        Decision Transformer    & mixed & 73.1$\pm$1.9 & 61.7$\pm$2.8 \\
        \midrule
        BC (Behavioral Cloning) & random & 28.3$\pm$4.1 & 18.9$\pm$5.2 \\
        CQL                     & random & 48.6$\pm$3.2 & 39.4$\pm$4.1 \\
        IQL                     & random & 52.3$\pm$2.8 & 43.7$\pm$3.5 \\
        \bottomrule[1.2pt]
    \end{tabular}
    \begin{tablenotes}
        \footnotesize
        \item[] Normalized return = (episode\_return - min\_return) / (max\_return - min\_return) × 100
        \item[] Results averaged over 5 random seeds. Mixed dataset = 50\% suboptimal + 50\% random transitions.
    \end{tablenotes}
    \end{threeparttable}
    \label{tab:offline_rl}
\end{table*}
"""

EVALUATION = r"""
Evaluate the learned policy by running 100 rollout episodes in the gymnasium environment (no training during evaluation). Report:

1. \textbf{Average Episode Return}: Mean total reward over 100 evaluation episodes.
2. \textbf{Normalized Return}: (return - random\_return) / (expert\_return - random\_return) × 100

Reference returns for normalization:
- CartPole-v1: random ≈ 22.0, expert ≈ 500.0
- LunarLander-v2: random ≈ -200.0, expert ≈ 200.0

\begin{verbatim}
def evaluate_policy(policy, env_name, num_episodes=100):
    env = gym.make(env_name)
    returns = []
    for _ in range(num_episodes):
        obs, _ = env.reset()
        done = False
        ep_return = 0.0
        while not done:
            action = policy.select_action(obs)
            obs, reward, terminated, truncated, _ = env.step(action)
            ep_return += reward
            done = terminated or truncated
        returns.append(ep_return)
    mean_return = np.mean(returns)
    std_return = np.std(returns)
    return mean_return, std_return

def normalized_score(env_name, mean_return):
    ref = {
        'CartPole-v1':    {'random': 22.0,   'expert': 500.0},
        'LunarLander-v2': {'random': -200.0,  'expert': 200.0},
    }
    r = ref.get(env_name, {'random': 0.0, 'expert': 1.0})
    return (mean_return - r['random']) / (r['expert'] - r['random']) * 100
\end{verbatim}

Report both raw average return and normalized score for each environment and dataset type.
"""

REF = r"""
[CRITICAL: NO MuJoCo needed — use standard gymnasium environments only]

Required packages (install via pip, all available without MuJoCo):
- gymnasium>=0.29.0
- numpy
- torch
- pickle

All environments are instantiated with:
\begin{verbatim}
import gymnasium as gym
env = gym.make('CartPole-v1')        # discrete, 4D state, 2 actions
env = gym.make('LunarLander-v2')     # discrete, 8D state, 4 actions
\end{verbatim}

Reference implementations available at:
- BCQ: https://github.com/sfujim/BCQ  (adapt discrete version)
- CQL: https://github.com/aviralkumar2907/CQL
- IQL: https://github.com/ikostrikov/implicit_q_learning
- Decision Transformer: https://github.com/kzl/decision-transformer

[IMPORTANT]
1. Generate offline datasets programmatically at the start of training — do NOT try to download d4rl or use MuJoCo locomotion datasets.
2. Train on the fixed offline dataset; evaluate on fresh gymnasium rollouts.
3. Report results for both 'random' and 'mixed' dataset types.
4. Use at least 3 random seeds and report mean ± std.
5. The primary metric is normalized return (%). Higher is better.
"""
