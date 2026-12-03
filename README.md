# SafeOR-Gym: A Benchmark Suite for Safe Reinforcement Learning Algorithms on Practical Operations Research Problems

SafeOR-Gym benchmarks sequential decisions in nine operations research environments. Each environment reports operating reward and safety cost separately. Seeded scenarios support matched comparisons between rolling solvers, trained reinforcement learning policies, and a direct Qwen policy.

## Installation

SafeOR-Gym requires Python 3.10 or later and PyTorch 2.1 or later.

```bash
git clone https://github.com/li-group/SafeOR-Gym.git
cd SafeOR-Gym
python -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e .
```

For the test suite and plotting dependencies, install `python -m pip install -r tests/requirements.txt ".[analysis]"`. See the [OmniSafe setup](BENCHMARKING.md#reproducing-the-benchmark-from-a-clean-checkout) for RL training and the [Qwen setup](BENCHMARKING.md#qwen-weights-and-inference) for GPU inference.

## Quick start

```python
from environments import make_gymnasium_env

with make_gymnasium_env("rtn", difficulty="xxs") as env:
    observation, info = env.reset(seed=7)
    observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
    print(reward, info["cost"])
```

With the optional OmniSafe stack installed, use `environments.safeor_make("rtn-v0")` for the CMDP interface, or pass `config_file="path/to/config.json"` to load a custom instance. Existing scripts should import `environments` in place of `SafeOR_Gym` and update bundled config paths to `environments/envs/`.

## Environments

- **Production Scheduling in Air Separation Unit (ASUEnv)**: Optimize liquid production to minimize electricity and production costs, while fulfilling demand and respecting unit capacities across time.
- **Generation and Transmission Expansion Planning (GTEPEnv)**: Plan capacity expansion in power systems under long-term investment and operational constraints.
- **Grid Integrated Energy Storage (GridStorageEnv)**: Manage storage dispatch in a grid setting with price arbitrage and safety limits.
- **Integrated Scheduling and Maintenance**: Jointly optimize production schedules and maintenance windows under equipment availability constraints.
- **Multi-Echelon Supply Chain (InvMgmtEnv)**: Simulate inventory dynamics across multiple tiers of a supply chain network.
- **Multiperiod Blending Problem (BlendingEnv)**: Solve a multi-time-step blending optimization under ratio, availability, and demand constraints.
- **Resource Task Network**: Schedule resource-consuming tasks across time with bounded inventories and task delays.
- **State Task Network**: Model discrete-time transitions of material states via tasks executed on shared units.
- **Unit Commitment**: Optimize on/off decisions for generators over time while meeting demand and respecting ramping and reserve constraints.


The table lists the OmniSafe CMDP IDs. Use the runners under `Benchmarks/` for matched experiments.

| Environment                                   | env_id(s)                |
|-----------------------------------------------|--------------------------|
| Production Scheduling in Air Separation Unit | `ASU1`                   |
| Generation & Transmission Expansion          | `Capacity-Expansion`     |
| Grid Integrated Energy Storage               | `Battery-v0`             |
| Integrated Scheduling and Maintenance        | `GASU-v0`, `GASU-v1`     |
| Multi-Echelon Supply Chain                   | `SupplyChain-v0`         |
| MultiPeriod Blending                         | `Blending-simple`        |
| Resource Task Network                        | `rtn-v0`                 |
| State Task Network                           | `stn-v0`                 |
| Unit Commitment                              | `UC-v0`, `UC-v1`         |

## Running benchmarks

Stage 1 includes 24- and 48-period Easy, Medium, and Hard cases in all nine environments. These cases use four-period lookahead with deterministic and stochastic forecast variants. Operating charges are enabled by default.

Run a small RTN planning comparison from the repository root with a working Gurobi installation and license.

```bash
python -m Benchmarks.run_planning_comparison --families rtn --horizon 24 \
  --case easy --episode 0 --policies rolling_lp rolling_milp \
  --output output/test_results/rtn-planning
```

See [BENCHMARKING.md](BENCHMARKING.md) for batched CPU and CUDA execution, the complete planning panel, RL training, Qwen inference, and cluster jobs. The [Stage 1 manifest](Benchmarks/STAGE1_MANIFEST.md) lists the published scenarios and results. [SEEDS.md](SEEDS.md) documents how to replay and vary matched scenarios.

## Cite us
<a name="citation"></a>
Cite us ❤️
```bibtex
@article{ramanujam2025safeor,
  title={SafeOR-Gym: A Benchmark Suite for Safe Reinforcement Learning Algorithms on Practical Operations Research Problems},
  author={Ramanujam, Asha and Elyoumi, Adam and Chen, Hao and Kompalli, Sai Madhukiran and Ahluwalia, Akshdeep Singh and Pal, Shraman and Papageorgiou, Dimitri J and Li, Can},
  journal={arXiv preprint arXiv:2506.02255},
  year={2025}
}
```


## License

This repository is licensed under the MIT License.

## How to Contribute

We welcome contributions and bug reports. If you'd like to extend the environments or benchmark new algorithms for any environment, please open a pull request or issue.

Environment dynamics and bundled inputs live under `environments/envs/`.
Gymnasium adapters and scenario generators live under `environments/`, and
policies live under `algorithms/`. When adding an environment or changing
the transition rules, include a small case that checks reset, step, reward,
and safety cost. See the [test guide](tests/README.md) for the test layout.
