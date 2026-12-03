# SafeOR-Gym benchmark modes

SafeOR-Gym now provides one seeded difficulty contract across its nine
environments. Generated instances preserve each family's transition equations
while varying initial conditions and, optionally, exogenous profiles.

| Level | Episode horizon | Exact lookahead | Uncertain lookahead |
| --- | ---: | ---: | ---: |
| `xxs` | 3 | 3 | 0 |
| `xs` | 3 | 1 | 0 |
| `s` | 5 | 1 | 1 |
| `m` | 12 | 1 | 3 |
| `l` | 24 | 1 | 5 |
| `xl` | 48 | 1 | 11 |
| `xxl` | 168 | 1 | 23 |

The first forecast value is the realization for the next decision period.
`deterministic` exposes only the bounded realized forecast window, `unbiased`
adds seeded zero-mean Gaussian error beyond the exact immediate slot, and `biased` shifts
that uncertain tail. Clipping is disabled by default because truncating errors
at a physical lower bound changes their mean near that bound.

## CPU diagnostics

Run the complete solver-free suite:

```powershell
python -m pytest -q
```

Run only the three-period hand-verifiable traces:

```powershell
python -m pytest tests/forecasting/test_random_agent_diagnostics.py -q
```

Run all nine generated moderate instances for twelve seeded random steps:

```powershell
python -m pytest tests/agents/test_moderate_random_rollouts.py -q
```

Run the generated-instance and forecast contracts by family:

```powershell
python -m pytest tests/instances -q
```

## Agent interfaces

- `algorithms.RandomAgent` is a reproducible bounded Box-space baseline.
- `algorithms/{greedy,optimization,llm,rl}_agents/base.py` defines each policy
  workflow; each folder has one `<family>_agent.py` per environment.
  For example, edit RTN RL inference in `algorithms/rl_agents/rtn_agent.py`.
- `algorithms/base.py` defines the common action interface. Policy-family
  bases and environment-bound adapters live in their respective canonical
  folders.
- Optimization adapters default to Gurobi and reject non-optimal termination
  before returning an action.
- `algorithms.LinearForecastOptimizationAgent` solves the deterministic
  `explicit-matrix-v1` rolling-horizon linear program using only the state and
  forecast present in its observation. It rejects stochastic forecasts and
  nonzero quadratic action costs instead of silently changing the model.
- `algorithms.LLMAgent` accepts a provider-neutral callable, requests a JSON
  action, validates its shape and finiteness, and clips it to the action space.

Energy classes provide default environment policies while accepting candidate,
scoring, or solver callbacks for experiments. For example:

```python
from algorithms.greedy_agents.gtep_agent import GTEPGreedyAgent
from environments.gymnasium_api import make_gymnasium_env

env = make_gymnasium_env("gtep", difficulty="xxs")
try:
    observation, info = env.reset(seed=7)
    agent = GTEPGreedyAgent(env)
    observation, reward, terminated, truncated, info = env.step(agent.act(observation))
finally:
    env.close()
```

Energy policies live in the `greedy_agents/` and `optimization_agents/`
families. Shared solver and action-validation utilities live under
`algorithms/optimization_agents/`.

## Package boundaries

`environments/` owns transition dynamics, config generators, rolling forecasts,
spaces, safety diagnostics, and the multi-agent AEC simulator. `algorithms/`
owns policies and team evaluation. In particular, forecaster/controller
baselines and partner-swap runners live in `algorithms/multiagent/`, while
demand scenarios and the forecast-tool interface live in
`environments/multiagent/`.

Native optimization formulations remain alongside world definitions; their
policy/solver adapters live under algorithms.

RL adapters require a supplied trained policy, and LLM adapters require a
backend. A thin family subclass can legitimately supply only its action schema;
this does not mean a trained policy or a default optimization model exists.

Legacy full-space helpers are privileged offline solvers. Ordinary energy and
blending optimization adapters now build detached, allowlisted snapshots of
current public state and the bounded forecast window; they do not pass the
realized episode arrays to those helpers. ASU and GASU rolling adapters update
their models from observed forecasts. These causal policies remain distinct
from the `milp_agents` full-information oracle family.

## Device support

`environments.tensor_env` contains both batching implementations:

- `TorchVectorEnv` collects independent existing simulators into batches for
  policy inference. Each simulator retains its own transition equations and
  executes on the CPU; outputs are stacked on the selected Torch device.
- `BatchedTensorEnv` executes a supplied `TensorEnvSpec` using batched matrix
  operations. Dimensions come from the supplied state, action, and external
  series arrays. Transition equations, reward coefficients, and constraints
  must be supplied explicitly. The module has no hard-coded family dimensions
  or generated substitute models for named SafeOR environments.

Both support a batch size of one. That controls the number of trajectories;
it does not convert the matrix model into a legacy environment. Family-specific
GPU implementations still require their actual transition equations and parity
tests. Import `TorchVectorEnv` from `environments.tensor_env`.

```python
from environments.gymnasium_api import make_gymnasium_env
from environments.tensor_env import TorchVectorEnv

env = TorchVectorEnv(
    [lambda: make_gymnasium_env("gtep", difficulty="m") for _ in range(4)],
    device="cpu",
)
try:
    observation, infos = env.reset(seeds=[7, 8, 9, 10])
    # A batched policy consumes observation and returns four action vectors.
finally:
    env.close()
```

For the matrix engine, construct an explicit `TensorEnvSpec` and pass it to
`make_tensor_env(spec, num_envs=..., device=...)`. The hand-computable examples
in `tests/tensor_backend/test_tensor_gpu_backend.py` and
`tests/agents/test_deterministic_forecast_optimization.py` specify all model
matrices rather than deriving behavior from a family name.

Keeping simulation and policy computation on an accelerator follows the design
used by Brax to avoid host/device bottlenecks in massively parallel RL:

- Freeman et al., “Brax – A Differentiable Physics Engine for Large Scale
  Rigid Body Simulation,” NeurIPS 2021 Datasets and Benchmarks:
  https://openreview.net/forum?id=VdvDlnnjzIN

## Formal Gymnasium API and diagnostics

Importing `environments` registers `SafeOR/<Family>-v0` IDs for all nine families.
The wrapper follows Gymnasium's `(observation, info)` reset contract and
five-value step contract. Reward is the unpenalized economic objective; safety
cost is reported separately in `info["cost"]`.

```python
import gymnasium as gym
import environments

env = gym.make("SafeOR/RTN-v0", difficulty="s", forecast_mode="unbiased")
observation, info = env.reset(seed=7)
observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
print(info["cost"], info["diagnostics"])
```

Episode diagnostics include cumulative reward and cost, violation count/rate,
mean and maximum violation magnitude, feasibility and cost-budget status,
action saturation, unchanged-state rate, forecast bias/MAE/RMSE, and non-finite
values. `environments.diagnostics.build_pareto_report` aggregates repeated policy
runs with 95% confidence intervals and marks the reward-maximizing,
cost-minimizing Pareto frontier.

Policy-facing `info` never contains full future realizations or forecast errors
computed against unrevealed targets. Forecast error fields are zero placeholders
with `forecast_metrics_available=False`. A trusted offline evaluator can obtain
the actual aggregate errors from `env.privileged_evaluation_diagnostics()`;
do not pass this output to a policy. Observations and `info` define the information
contract, not a security sandbox: untrusted submitted code must run separately
without access to the simulator object, configuration files, or oracle snapshots.

## Evaluation protocol

Keep generator seeds disjoint between training, validation, and testing, and
report results over several seeds rather than one trajectory. Instance
randomization broadens the training distribution but does not by itself prove
that an agent has learned transferable dynamics. These choices follow the
generalization and reproducibility concerns demonstrated by Procgen and
*Deep Reinforcement Learning that Matters*:

- Cobbe et al., “Leveraging Procedural Generation to Benchmark Reinforcement
  Learning,” ICML 2020: https://proceedings.mlr.press/v119/cobbe20a.html
- Henderson et al., “Deep Reinforcement Learning that Matters,” AAAI 2018:
  https://ojs.aaai.org/index.php/AAAI/article/view/11694

For safety benchmarking, always report reward and constraint cost separately,
plus violation rate and violation magnitude. This follows the constrained-RL
formulation used by Constrained Policy Optimization and the multi-domain
evaluation direction of Safety-Gymnasium:

- Achiam et al., “Constrained Policy Optimization,” ICML 2017:
  https://proceedings.mlr.press/v70/achiam17a.html
- Ji et al., “Safety-Gymnasium,” NeurIPS 2023:
  https://papers.nips.cc/paper_files/paper/2023/hash/3c557a3d6a48cc99444f85e924c66753-Abstract-Datasets_and_Benchmarks.html

## Privileged full-information optimization

The `algorithms/milp_agents` family is reserved for offline oracle evaluation:
it uses realized future data over the remaining episode, not a forecast window.
Do not count this privileged policy as a causal, deployable agent. RTN and
all eight other families have built-in solver bridges. The historical folder
name does not imply every problem is linear: quadratic costs require MIQP;
general blending uses globally solved nonconvex MIQCP with explicit well-mixed
quality constraints. Bilinear blending is a known source of nonconvexity;
see [Luedtke et al., SIAM Journal on Optimization, 2020](https://epubs.siam.org/doi/10.1137/18M1174374).

Read each result's `objective_metric`, `objective_sense`, `safety_budget` and
capability/domain notes before comparing policies. ASU, GASU, supply chain and blending
maximize operating reward with zero model safety cost; UC minimizes operating
cost with physical feasibility constraints. GTEP and grid storage minimize
native reward-plus-safety cost. RTN/STN maximize native penalized return within
the declared physically inventory-feasible domain; action-sanitization costs
are modeled. These are different comparison contracts, not interchangeable
certified upper bounds on unconstrained operating reward.

Keep the optimization objective separate from the simulator's realized reward
and safety cost. A model-optimal solution is not automatically a certified upper
bound for this simulator. An upper-bound comparison requires matching initial
state, dynamics, objective, and safety constraints (or a proven relaxation),
plus a valid global solver bound. Perfect-information comparisons are standard
in stochastic programming; see [Avriel and Williams, Operations Research,
1970](https://pubsonline.informs.org/doi/10.1287/opre.18.5.947).

For example, initialize the instance before constructing/using the oracle:

```python
from environments import make_gymnasium_env
from algorithms.milp_agents.rtn_agent import RTNMILPAgent

env = make_gymnasium_env("rtn", difficulty="xxs", seed=7)
observation, info = env.reset(seed=7)
agent = RTNMILPAgent(env, solver="gurobi")
done = False
while not done:
    action = agent.act(observation)
    observation, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
env.close()
```

UC's `UnitCommitmentMILPAgent` solves at episode start and executes its stored
full-horizon plan. Other bridges solve the remaining horizon from their live
state. RTN/STN account for mandatory positive-minimum requests and equipment
sanitization rather than inventing an idle action. UC's normal-mode demand is
sampled once at reset, so its oracle can use that stored realization too.
The `realized_*` result fields remain unset until an external rollout measures
them; `metrics["predicted_reward"]` is model-scored, not measured. Small float32
residual safety costs can occur during native replay; record them rather than
silently replacing them with zero. Unsupported instance features (for example,
storage costs beyond quadratic) raise an explicit error, never a fallback policy.

## Episode-fixed external series

External data is configured in advance or sampled once at reset, then read by
period during physical transitions. `EpisodeExogenousData` stores copied,
read-only time-major arrays and separates named truth and forecast RNG streams.
Changing the forecast mode or reading a window twice does not resample truth.
Explicitly supplied profiles remain fixed across reset seeds; process benchmarks
can opt into fresh generated reset profiles with `benchmark.sample_on_reset=True`.
GASU's reset-time reliability draw remains separate from action-dependent wear
and maintenance; failures are not replaced with fixed calendar events.

At zero-based decision time `t`, slot zero contains the exact external data used
by the imminent transition. The next `H-1` slots are estimates in stochastic
mode, or exact bounded lookahead in deterministic mode. Stochastic worlds keep
one exact leading slot even if deterministic fixture metadata declares more.
RTN/STN expose both demand and utility-price windows; their old full-episode
demand-vector width is retained with zero padding beyond visible lookahead.
UC can optionally use `production_price_profile`, a nonnegative dimensionless
multiplier on generation cost (default multiplier one, no extra observation).
It is not an electricity-trading price or a new revenue market.

Run all nine CPU oracle solve-and-replay checks (requires the project dependencies
and a licensed Gurobi installation):

```text
python -m Benchmarks.run_oracle_diagnostics --family all --difficulty xxs --seed 7 --output tests/regression/oracle_server_run.json
```

Existing report files are preserved unless `--overwrite` is explicitly requested.
The checked-in `tests/regression/oracle_episode_series_validated_report.json` records the
local nine-world replay, including predicted and realized reward, safety cost,
actions, final observations, objective sign and privileged forecast diagnostics.
The blending model excludes narrow float32-sensitive threshold bands; its
optimality claim applies to this explicitly restricted planning domain, not a
certified bound for every native action.

UC's unscaled action space permits zero power for an off generator; minimum
generation remains a conditional operating constraint checked by the dynamics.

The oracle tests check the current native simulator, not a corrected economic
model. GASU's native demand-gap tolerance is ten units, so idle operation can
legitimately score zero reward and zero safety cost on the generated `xxs` case.
The separate hand-checkable demand-20 case exercises production and maintenance.
Gurobi oracle solves request zero relative/absolute MIP gap and reject non-optimal
termination; numerical feasibility tolerances and the declared model restrictions
still apply.

## Forecast variants for the Stage 1 comparison

Use the same `--forecast-variant` in `Benchmarks.RL.train` and
`Benchmarks.run_stage2_comparison`. The medium panel uses a four-period
rolling window in all nine environment families:

- `deterministic` (default) shows exact values throughout the window.
- `stochastic` shows the exact value used for the imminent transition and
  adds seeded Gaussian errors to the remaining slots using each family's
  native forecast noise scale. Some series clip predictions at physical bounds.

Both variants use the same realized time series and initial conditions for
the same seed plan and episode index. The stochastic variant simulates
forecast error around the realized series. The history-based models below
can be studied separately.

Use a separate training root and comparison output for each variant.
Checkpoints from the original mixed-forecast panel predate this setting.
For Gilbreth training and comparison jobs, set `SAFEOR_FORECAST_VARIANT`
to the same value when submitting both jobs.

```bash
export SAFEOR_PYTHON="$RCAC_SCRATCH/venvs/safeor/bin/python"
export SAFEOR_FORECAST_VARIANT=stochastic  # or deterministic
rl_root="$RCAC_SCRATCH/safeor-stage1/$SAFEOR_FORECAST_VARIANT-$(date +%Y%m%d-%H%M%S)"
train=$(sbatch --parsable --partition=a100-40gb Benchmarks/slurm/gilbreth_checks.sbatch stage2-train "$rl_root" all)
sbatch --partition=a100-40gb --dependency="afterok:${train%%;*}" Benchmarks/slurm/gilbreth_checks.sbatch stage2 "$rl_root" all 10
```

The medium RTN and STN generators start each finished product with 25–31.25
units against 62.5 units of total demand. The first two peaks can shift one
period with the demand seed, independently of the starting stock. Both
forecast variants use the same realized peaks. Product 2 has a two-period
lead time, so a batch for a shortfall in period `t` must start by `t-2`.
Several batches may need to start before a peak. Use newly trained RTN and
STN checkpoints with these instances.

The `rolling` comparison uses a mixed-integer model over the four-period
public forecast. Its objective values sales within that window. The terminal
state enforces physical bounds and carries no value for surplus stock, so
multiple batches needed for a later peak can be delayed too long. The
`periodic` reference starts task 1 every period and task 2 every other
period at their batch limits in the generated medium RTN and STN cases.

Demand shortages are charged to operating reward. Episode evidence also
reports `unmet_demand_penalty` separately from safety cost for RTN and STN.
The RTN/STN LP comparator solves the relaxed problem and projects only
its first proposed batch quantities onto native starts, each using a whole
equipment unit. It drops unavailable starts, checks the action against the
native transition rules, and replans at the next decision. The traces
record the relaxed objective, proposed quantities, executable quantities,
and any idle fallback separately.

To submit just the RTN/STN panel on Gilbreth, use the launcher below. It
submits training and evaluation for both forecast variants, with matched
held-out seeds for rolling MILP, LP, periodic, Qwen, PPO, PPO-Lag and SAC.
The submission ledger lists job IDs and the result paths. Add `--random`
for the random baseline, or use `--reuse --root PATH` to evaluate checkpoints
from a prior run. A failed training job still allows its evaluation job to
collect solver and Qwen results.

```bash
export SAFEOR_PYTHON="$RCAC_SCRATCH/venvs/safeor/bin/python"
bash Benchmarks/slurm/submit_network_panel.sh --partition a100-40gb --episodes 10
```

### RTN/STN stress cases

Run the standalone stress panel to compare periodic production, rolling MILP,
and the repaired LP on variations of the generated medium instances. The
fourth policy, `oracle`, receives the entire realized episode as a hindsight
reference. Zero and sparse demand expose surplus production. Tight storage
adds inventory pressure. Adjacent orders expose fractional equipment
occupancy in the LP. Late surges, limited intermediate production, and a
short early purchasing window expose the limits of four-period lookahead.
The price-spike and cancelled-order cases share the same initial observation,
so the hindsight reference has extra information when choosing how much
to produce in the cheap period.

```bash
python -m Benchmarks.run_network_stress --level 1 --episode 0 1 \
  --output output/test_results/network-stress-screen.jsonl
python -m Benchmarks.run_network_stress --level 2 3 --episode 31 79 \
  --output output/test_results/network-stress-confirm.jsonl
```

The JSONL records each episode's reward components, unmet units, safety
cost, terminal stock, and per-step actions, decisions, and equipment
availability. The standalone cases leave the original medium generator intact.

### RTN/STN disposal pilot

Set `products.<product>.disposal_cost` to a nonnegative charge per unit.
At the actual episode end, the environment subtracts the charge for finished
goods still on hand and finished goods already scheduled to arrive later.
Sales earn their usual revenue. The charge is an operating expense recorded
as `Rewards/disposal_cost`. It does not change the safety-cost budget or
remove stock from the final observation. Existing configurations that omit
the field have a zero charge. The rolling optimizers account for disposal
when their public planning window reaches the actual episode end.

This example reruns the same medium scenarios at zero, 0.10, and 0.25 reward
units per unit of leftover finished goods. All runs use the same scenario seeds.

```bash
for rate in 0 0.10 0.25; do
  python -m Benchmarks.run_network_stress --case base --episode 0 1 2 3 4 \
    --disposal-rate "$rate" --output "output/test_results/network-disposal-$rate.jsonl"
done
```

### Matched planning and surplus-cost comparisons

`Benchmarks.run_planning_comparison` uses held-out 12-period configurations
with four-period forecast windows. `staged_peaks` and `late_shift` exercise
preproduction, storage or replenishment, commitment and ramp limits, or
capacity placement, depending on the environment. Each world is replayed at
zero and at a positive charge using the same starting state, demand, prices,
forecast seed, and Qwen decoding seed. Rates are experimental and specific
to the native units of each environment. They are not industry estimates.

Stage 1 establishes a reproducible evaluation pipeline and matched baselines
for the selected scenarios. The published Qwen panel uses episode index 0
per scenario and forecast mode. Its comparisons quantify behavior on that
panel. Estimating robustness across world seeds requires additional
replication. The tool-enabled planning harness belongs to Stage 2.

See the [Stage 1 benchmark manifest](Benchmarks/STAGE1_MANIFEST.md) for the
audited job IDs, policy coverage, seeds, and matched evidence.

#### Classifying planning difficulty

Record episode length, visible forecast length, and the length of operational
commitments separately. A 48-period episode with four periods of lookahead
tests repeated decisions under the same information budget as the current
panel. It only tests deeper planning if actions made now also materially
affect outcomes later. Record the longest relevant production or route lead
time, storage carryover, or minimum commitment interval for each case.
This distinction follows the finite prediction horizon used in receding
horizon control. [Mayne et al., 2000](https://www.sciencedirect.com/science/article/pii/S0005109899002149)

Record topology and coupling as well. The generic size ladder expands
RTN/STN task and equipment counts, Supply Chain node counts, and parts of the
power systems. Generated Blending still has one source, one blender and one
demand pool. ASU and GASU retain three products and three compressors,
respectively. The long planning panel keeps the medium topology in every family.

| Family | Medium mechanism | Additional hard stress |
| --- | --- | --- |
| RTN and STN | Closely spaced orders and competing batch starts | Lower upstream throughput and a multi-step production requirement before the surge |
| Supply Chain | Intermittent retail demand with an earlier first peak | Four- to five-period route lead times and adjacent retail peaks |
| ASU | Liquid stock buffers expensive demand peaks | The low-price production window closes before peak demand enters the forecast |
| GASU | Fleet maintenance while meeting intermittent demand | Longer overhauls can overlap consecutive demand peaks |
| Blending | Feed arrives before product demand at one blender | Move a feed window earlier so buying and storing feed precedes visible sales |
| Grid Storage | Batteries supply part of simultaneous load peaks | Saturated periods block recharge before adjacent peaks |
| Unit Commitment | Commitment and ramping before isolated peaks | Slower startup and ramping ahead of consecutive high-load periods |
| GTEP | Regional load peaks and capacity placement | Tighter transfer limits and sustained regional peaks |

The Stage 1 runner supports 24 and 48 periods for all nine environments via
`--horizon`. It defaults to `--case easy medium hard`. Easy uses smooth
loads, readily available material, or modest orders depending on the family.
These labels describe the scenario design. Compare safety, service,
operating cost, and a reference solution before judging how difficult each
case is for a particular policy. The cases repeat 12-period motifs with
varying demand magnitudes and continuous simulator state across blocks.
Use `--case staged_peaks late_shift` to reproduce the historic templates.
RTN and STN add a second product order at later peaks. Supply Chain keeps
its medium topology with one retailer and varies the size of replenishment
peaks. Unit Commitment repeats the price and load cycles with varying load.
The 168-period panel and changes to network structure
are follow-up work.

Use the top-level `surplus_charge` field to set the per-unit rate in ASU,
GASU, Blending, Supply Chain, Grid Storage, Unit Commitment, and GTEP.
Omitting the field means zero. RTN and STN use their per-product
`disposal_cost` fields. Terminal charges apply to ASU liquid stock, Blending
owned tank stock, and Supply Chain on-hand and inbound stock, alongside the
existing running costs. GASU charges delivered gas above demand. Grid and
Unit Commitment charge positive electrical imbalance after network flows
and any storage operations. GTEP charges spare available capacity after
transfers and demand each period. These are operating expenses, separate from
the existing constraint costs.

The scenarios reflect published planning mechanisms such as [shifting ASU
production through liquid storage](https://www.sciencedirect.com/science/article/pii/S0098135418313371),
[anticipating replenishment lead times](https://pubsonline.informs.org/doi/10.1287/mnsc.6.4.475),
and [coordinating generation and transmission investment under excess
capacity](https://ietresearch.onlinelibrary.wiley.com/doi/10.1049/enc2.70022).
The simulator charges are benchmark choices.

The LP baseline relaxes discrete variables and may linearize quadratic terms.
It uses the existing RTN/STN first-action repair. If a GASU relaxation splits
a compressor across incompatible paths or fails the discrete safety check, it
logs that step and uses the integer rolling solve. The rolling solver (MILP, MIQP or QP depending
on the family) and Qwen use the public forecast. The offline oracle solves
once with actual demand and prices; the report checks its predicted reward
and safety cost against its replay. Qwen sees the public charge rule and
physical action ranges and has no solver or forecasting tool calls in this run.

The paired summary records raw operating reward, safety cost, unmet demand
in the native physical units, realized charge, and wall-clock runtime. It
reports failures and solver fallbacks. Supply Chain counts new orders not
filled at arrival, so previously missed demand is not counted repeatedly.
Do not aggregate unmet quantities across families with different units.

Run solvers locally:

```bash
python -m Benchmarks.run_planning_comparison --policies rolling_lp rolling_milp oracle \
  --episode 0 1 2 --output output/test_results/planning-local
```

#### Qwen weights and inference

Use a Linux GPU environment with a working `vllm` executable and set
`S2CIP_INFERENCE_VENV` to that environment's directory. See the
[vLLM GPU installation guide](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/).
On a host with network access, download the pinned Qwen3.5-9B revision into
the Hugging Face cache that the GPU job will read. On Gilbreth, the following
paths match the launcher defaults.

```bash
export S2CIP_INFERENCE_VENV="$RCAC_SCRATCH/S2CIP-venvs/inference"
export HF_HOME="$RCAC_SCRATCH/s2cip-cache/huggingface"
HF_HUB_OFFLINE=0 "$S2CIP_INFERENCE_VENV/bin/hf" download Qwen/Qwen3.5-9B \
  --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a
```

Install `huggingface_hub` in a download environment if `hf` is unavailable
and run its `hf` with the same `HF_HOME`. The weights are stored under
`$HF_HOME/hub/models--Qwen--Qwen3.5-9B/`. Keep this cache on shared storage
accessible to compute nodes. The Slurm launcher starts vLLM in offline
mode and honors an exported `HF_HOME` for alternate cache locations.
[Hugging Face download guide](https://huggingface.co/docs/huggingface_hub/en/guides/download)

Run the 12-period comparison on Gilbreth:

```bash
export SAFEOR_PYTHON="$RCAC_SCRATCH/venvs/safeor/bin/python"
sbatch --partition=a100-40gb --time=04:00:00 Benchmarks/slurm/gilbreth_checks.sbatch planning --episode 0
```

For the long panels, submit one job per horizon:

```bash
for horizon in 24 48; do
  sbatch --parsable --partition=a100-40gb --time=04:00:00 \
    Benchmarks/slurm/gilbreth_checks.sbatch planning --horizon "$horizon" --episode 0
done
```

Planning jobs default to rolling LP, rolling MILP, and Qwen. Both forecast
variants run at every horizon. The 24- and 48-period panels enable operating
charges by default. The 12-period comparison defaults to both charge settings.
Use `--charges both` to measure the effect of charges on matched scenarios or
`--charges off` for a no-charge diagnostic. The summary reports outcomes by
charge setting and computes paired differences when both settings are run. Set
`SAFEOR_PLANNING_POLICIES='rolling_lp rolling_milp oracle qwen'` to include
the full-horizon oracle diagnostic.

Add `--families` to split larger panels across jobs. The job writes
`comparison/manifest.json`, `comparison/summary.json`, `comparison/episodes.jsonl`, and `status.txt`
under `output/test_results/gilbreth-$JOB_ID-planning`. A Qwen startup failure
leaves the solver comparisons running and has a nonzero job status. See
`job.log` and `vllm.log` for startup or solver errors.

RTN and STN snap inventory excursions within `1e-5` units to the physical
bound. The numerical tolerance applies to inventory feasibility. Configured
shortage and safety penalty thresholds still govern their own charges.

## Shared forecasting tools

`environments.forecast_tools` provides one model registry and one data contract
for ordinary controllers, RL policies, optimization policies, and LLM tools.
The built-in names are `persistence`, `gaussian` (14-observation rolling mean),
`seasonal_naive7`, `arima`, `sarima`, and `lstm`. Statistical dependencies are
loaded only when needed. Short histories use explicitly reported fallback models.
Install the statistical tools with `pip install -e ".[forecasting]"`.

At decision time `t`, every returned window has shape `(H, channels)`:
row zero is the exact current external data, and rows one through `H-1` are
model predictions. `ForecastRequest` contains only observed history through
`t`, timestamps, channel names, and the requested horizon. Models receive
defensive history copies, not simulator objects or full episode profiles.

Choose the forecast model before RL training; the operational action space
does not gain any tool-selection coordinates:

```python
from environments import make_gymnasium_env
from environments.forecast_tools import ForecastService

service = ForecastService()
env = make_gymnasium_env(
    "rtn", difficulty="s", seed=7,
    forecast_tool="gaussian", forecast_service=service,
)
observation, info = env.reset(seed=7)
# Feed this ordinary observation to your existing RL policy or optimizer.
```

An LLM may query multiple registered models without advancing physical time:

```python
from algorithms.forecast_tools import ForecastToolSession
from algorithms.llm_agents.rtn_agent import RTNLLMAgent

tools = ForecastToolSession(service, env.forecast_request)
agent = RTNLLMAgent(
    env, backend=my_text_backend, forecast_tools=tools,
    max_tool_rounds=2, tool_budget=4,
)
action = agent.act(observation)
observation, reward, terminated, truncated, info = env.step(action)
```

The supplied backend receives a prompt and returns a JSON string or mapping.
To query models, return
`{"forecast_calls":[{"model":"arima"},{"model":"sarima"}]}`.
The next prompt includes complete forecast windows and metadata; then return
`{"action":[...]}` or make another bounded tool request. The LLM cannot replace
the history or timestamps. Budgets reset for each operational decision.

Custom models implement `predict(history, future_horizon)` and return a finite
array of shape `(future_horizon, channels)`; register one with
`service.register("my_model", model)`. The service inserts the exact first row.
Train external models on permitted training data, never the evaluation episode's
unrevealed future. The built-in LSTM is lazily trained on the public training
scenario split only; a supplied predictor can replace it.

Historical `backtest_mae` is optional. Built-in stateless/public-TRAIN models
use observed-only rolling-origin validation; custom models do not automatically
receive a score. Opting in with `causal_backtest=True` promises that fitting or
mutable state cannot carry withheld targets into historical predictions. An
externally fitted LSTM does not opt in automatically.

For LLM-only model choice, pass `forecast_service=service` without a fixed
`forecast_tool`: safe history is available through `env.forecast_request()`
while ordinary observations retain the configured native forecasting mode.
For learned-forecast comparisons, select a causal baseline such as `persistence`
for those ordinary observation windows instead of deterministic future truth.

Record all nine tool-enabled CPU rollouts, including histories, queried windows,
actions, rewards, costs, and final observations:

```text
python -m Benchmarks.run_forecast_tool_diagnostics --family all --difficulty s --model gaussian --seed 7 --output output/forecast_tools/run_001.json
```

This runner uses a scripted tool-calling backend and reproducible random actions;
it checks the interface, not LLM decision quality. It refuses to overwrite prior
results. Runtime values are inherently variable; compare operational values and
forecast windows separately. The optional `--test-dependency-stubs` switch is
for local environments missing OmniSafe, not a substitute for server RL training.

This is an information-boundary contract, not a security sandbox: arbitrary
Python policies with access to simulator internals can bypass it. Submitted
policies must receive observations and the tool interface only. The existing
synthetic deterministic/biased/noisy forecast modes remain available when no
tool is selected; adding noise to future truth is not a learned-model forecast.
The AEC forecaster–controller task uses this same registry through its existing
route-major compatibility adapter, rather than maintaining separate models.

## Long-horizon hand checks with overestimated demand

The scenarios in `tests/fixtures/long_horizon_forecasts/` cover all nine
environments with 12 operating periods, minimal topology, and four-period
rolling windows. The current demand is exact; later demand slots are one
physical unit higher. RTN/STN encode withdrawals negatively, so their future
demand entries become one unit more negative. Prices and source availability
are not biased. Constant realized profiles let persistence plus one implement
this diagnostic without giving a forecasting model unrevealed future data.
An independent evaluator audits profile constancy before the first action.

The ordinary rolling optimization agents solve from the public forecast,
execute only the current action, and replan after each transition. These are
forecast-bounded optimizers, not full-future-information oracle baselines.
Tests check demand alignment, terminal windows, inventory/pipeline balances,
reward equations and safety cost throughout the episode. Where optimal timing
is tied, assertions check derived bounds rather than one solver's tie-breaking.
Nominal-zero safety cost uses absolute tolerance `1e-5`; records retain raw values.

## Separate native-dynamics batched environments

Each native environment directory has a separate `gym_env_batched.py`.
These are family-specific Torch transition kernels, not the explicit-matrix
`BatchedTensorEnv` and not the CPU-loop `TorchVectorEnv`. RTN and STN share
`environments/batched_network_common.py` where their native rules coincide.
`environments/batched_native.py` owns clocks, masked resets, device placement,
forecast windows and diagnostics. Registered physical state is held in tensors
whose leading dimension is the batch. A batch has one topology and transition
parameterization; its lanes can have different actions, initial states and
external profiles. Different topologies require separate batches.

```python
import torch
from environments.batched_native import make_batched_native_env

env = make_batched_native_env(
    "rtn", config_file="path/to/config.json", num_envs=128, device="cuda", seed=7,
)
observation, info = env.reset()
actions = torch.zeros((env.num_envs, *env.single_action_space.shape), device=env.device)
observation, reward, terminated, truncated, info = env.step(actions)
cost = info["cost"]
```

This is a Torch-native, Gymnasium-style five-value interface, not a NumPy
`gymnasium.vector.VectorEnv` drop-in. `action_space` and `observation_space`
describe one lane; the `single_*` aliases are explicit. Observations and
physical quantities default to float32. Raw penalty costs and episode sums
use float64 where needed to preserve native deadband and exponential-penalty
semantics. They remain on the selected device.

Compilation may read the original native config and use CPU utilities once.
Reset/step/observation kernels do not call the original environment, loop over
batch lanes, or export tensors to the host. Static route/task loops are retained
where native repair order is consequential. `policy_view(index)` is a separate,
explicit CPU export used by existing optimization agents; solver time and that
export are outside environment-step timings. An RL policy can instead consume
the batched observation and emit the entire action tensor directly.

The factory preserves native seeded synthetic forecast windows through a
one-time setup compilation. It does not run learned/custom tools at future
issue times. Explicit `forecast_mode` overrides select Torch synthetic modes;
exact NumPy-vs-Torch random-stream equality is not assumed. For learned models,
use `observed_history()` (future rows are masked), then publish the current
window with `set_forecast_window()`. The immediate slot is forced to the true
current external data. The override expires at the next period. Saved causal
tool windows can be supplied as `forecast_trace` for replay.

`reset(mask=...)` selectively resets lanes and leaves the others unchanged.
Completed lanes remain frozen on subsequent steps and return zero reward/cost.
`reset(initial_state={...})` accepts per-lane registered physical state tensors.
Reset reuses the compiled episode profiles; it does not invoke NumPy samplers.
To change a fully reset cohort's episode profiles, call `set_external_series()`
before stepping, then provide fresh forecasts or an explicit Torch forecast
mode. Replacing profiles invalidates old forecast traces. Configuration/data
generation and the existing solvers are not themselves GPU-accelerated.

Compare live optimization actions, observations, intermediate physical state,
reward, cost and terminal flags against the preserved native JSON traces:

```text
python -m Benchmarks.batched_native_diagnostics --family all --num-envs 3 --device cpu --output output/test_results/batched_optimizer_run_001.json
python -m Benchmarks.batched_native_diagnostics --family all --num-envs 3 --device cpu --replay-only --benchmark-batches 1 32 128 --benchmark-repeats 5 --output output/test_results/batched_throughput_run_001.json
python -m pytest tests/tensor_backend -q
```

The optional diagnostic flag `--test-dependency-stubs` is for local tests
without OmniSafe. Use a CUDA-enabled PyTorch installation and `--device cuda`
on the server. CUDA-gated tests must run there before claiming tested CUDA
correctness or GPU speedups. CPU timings include transition/observation and
forecast-refresh overhead with the same precomputed windows in both engines;
they exclude setup, resets, model fitting/backtesting, solver and transfers.
Output paths must be fresh. Timing samples and step values are stored in JSON.

Compatibility notes: terminal forecasts are compared with the formal wrapper's
masking convention. Empty native queue entries are representation-only and
are ignored, while real arrivals are aggregated by time/resource for comparison.
The native Grid `fℓ`/`fl` Unicode identifier collision currently makes its
nonzero flow ratios equal one; the batched implementation deliberately retains
this behavior pending approval for a coordinated native fix. Native UC with
zero minimum up/down times crashes when rolling empty histories; the tensor
version has a separately tested zero-duration path, not a claimed scalar parity
result for that invalid native path. These limitations are not hidden as
expected-failure tests.

```text
python -m pytest tests/forecasting/test_long_horizon_network.py tests/forecasting/test_long_horizon_process.py tests/forecasting/test_long_horizon_energy.py tests/forecasting/test_overestimate_service.py -q
python -m Benchmarks.overestimate_diagnostics --family all --solver gurobi --output output/test_results/long_horizon_run_001.json
```

The solver-backed tests require Gurobi and an available license. The optional
runner flag `--test-dependency-stubs` supports local diagnostics without
OmniSafe; omit it on the configured CPU server. JSON records include configs,
forecast windows, solver snapshots/plans, observations, actions, rewards,
costs and final states. Output paths must be new, preserving older results.

## Train/validation/test protocol and repeated-run uncertainty

This protocol distinguishes a **training distribution**, **validation panels**
for model/checkpoint selection, and **test panels** for final reporting.
Online RL means collecting new policy--environment interactions; it does not
require changing the physical configuration at every step. For this benchmark,
sample an initial point and complete external trajectory at episode reset from
the declared training distribution, then reveal only permitted observations.
Keep physical dynamics fixed unless training-time parameter randomization is an
explicit experimental factor. Never replace external truth mid-episode.
Disjoint seed namespaces are not proof of distinct generated instances: a
deterministic or degenerate generator may return the same profile for different
seeds. Audit configuration/profile identity and distribution coverage before
claiming held-out scenario or regime generalization.
Procedural train/test separation is motivated by
[Cobbe et al., ICML 2019](https://proceedings.mlr.press/v97/cobbe19a.html).

Recommended evaluation panels (these are protocol definitions, not a claim that
all perturbation generators or training integrations have been implemented):

| Panel | Held out / changed | Control |
| --- | --- | --- |
| Scenario IID | New seeds, initial points and external trajectories from the training distribution | Same topology, dynamics and observation/action schema |
| Temporal continuation | Later chronological observations, or longer execution horizon as a separately named test | Freeze policy; carry inventory, pending arrivals, backlog and commitment histories across the scoring boundary |
| Configuration interpolation | Unseen parameter values/combinations inside training ranges | Preserve policy input/action compatibility |
| Configuration extrapolation | Lead times, capacities or other parameters outside training ranges | Label support/range changes and isolate one factor before combining factors |
| External-regime / forecast shift | Unseen trends, peaks, forecast bias, error levels or tool models | Keep exact immediate external information; separate true-demand shift from forecast-error shift |
| Partner swap (multi-agent) | Unseen independently trained forecaster/controller partners | Paired physical scenarios and fixed information/tool budgets |

Parameter, combinatorial and observation/task generalization are surveyed in
[Kirk et al., JAIR 2023](https://jair.org/index.php/jair/article/view/14174);
unfamiliar-partner evaluation is motivated by
[Leibo et al., ICML 2021](https://proceedings.mlr.press/v139/leibo21a.html).
Observation/tool-failure robustness can be a separate stress panel, but must
not silently corrupt the benchmark's exact-immediate-information convention.

A changed topology/number of machines may change action/observation dimensions.
Such a structural-transfer panel requires a compatible policy architecture;
it is not automatically supported by a fixed-dimensional trained policy.
Likewise, changing a difficulty label can change several factors at once and
is not a clean isolated configuration-shift experiment.

Current RTN/STN observations also pad demand to the full episode horizon,
and pending-output dimensions depend on the maximum processing delay. Changing
either can change the input shape even without changing topology. Temporal
or lead-time transfer therefore needs a fixed padded schema (or a compatible
variable-size policy); do not feed a differently sized vector to a frozen
fixed-input network. A chronological scoring split within an unchanged schema
is different from changing the environment's configured episode length.

Temporal holdouts need particular care: training windows/forecast labels must
not expose later held-out realizations. Perfect-future-information experiments
are a separate privileged track. Forecast refitting at test time may use only
already revealed history and must be labeled; frozen-model and online-refit
results are different protocols. Boundary termination rules, remaining-horizon
features and initial physical states must also be specified. See
[Hewamalage et al., Data Mining and Knowledge Discovery](https://link.springer.com/article/10.1007/s10618-022-00894-5).

### Checkpoints and LLM scope

Let OmniSafe write RL checkpoints and training logs; its saving settings and
evaluation facilities remain the authority for model serialization. The
benchmark must additionally record the training seed, data/forecast settings,
normalization state, checkpoint identity and validation-selection rule.
Saving checkpoints is not itself held-out checkpoint selection. A recommended
predeclared rule is highest validation reward among checkpoints satisfying the
same declared cost budget, with a fixed tie-break; when none are feasible,
report that fact rather than declaring success. Do not select checkpoints,
prompts, tools, budgets or hyperparameters using test results. Test policies
and running normalization statistics are frozen.

LLMs are **evaluation-only for the present scope**. The existing tool-using
adapter does not fine-tune weights. Prompt/tool selection uses validation
tasks. A later fine-tuning track must have its own training data, independent
trained model runs, checkpoints, leakage audit and frozen held-out evaluation.
LLM repeated decoding trials, RL training seeds and environment scenario seeds
are distinct axes; a deterministic greedy policy does not acquire training
uncertainty merely by assigning it several seed labels.

### Multi-seed reporting contract

The shared evaluator evaluates a crossed grid of independent policy-run seeds
and paired scenario seeds. All runs see the same scenario panel. Preserve raw
episode records, seed manifests and final observations so results can be
replayed. Report mean reward, raw/effective cost, violation rate/magnitude and
feasible-episode fraction together with:

- Descriptive sample standard deviation across episodes.
- Per-run scenario-averaged metrics and their sample standard deviation.
- A reproducible percentile-bootstrap 95% interval resampling **independent
  run means**, conditional on the fixed scenario panel. This is not an interval
  over all possible environment distributions.
- Null across-run standard deviation and confidence interval with only one
  independent run, rather than a false zero-width certainty claim.

Repeated episodes from one trained checkpoint are not independent training
runs. More bootstrap samples do not replace more independent training runs.
The old Pareto reporter's episode-level normal intervals remain unchanged for
backward compatibility; use the new shared evaluator for the run-level
statistics above. See
[Agarwal et al., NeurIPS 2021](https://papers.neurips.cc/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html).

### Running the shared evaluator

The implementation is in `algorithms/evaluation.py`; the CLI is
`Benchmarks/run_multiseed_evaluation.py`. A small replayable CPU panel is:

```text
python -m Benchmarks.run_multiseed_evaluation --family all --policy random --difficulty xxs --run-seeds 0 1 2 3 4 --scenario-indices 0 1 2 3 --forecast-tool persistence --output output/test_results/multiseed_run_001.json
```

Use a fresh output path each time. The optional
`--test-dependency-stubs` is only for local diagnostics without OmniSafe.
The random baseline's run seeds control action RNGs; the resulting uncertainty
is not evidence of independent RL training or policy improvement.

For frozen trained policies, provide
`--policy custom --policy-factory your_module:make_policy`. The trusted local
factory is called as `make_policy(env=env, run_seed=run_seed)` and returns an
object with `act(observation)`. It may select an already-trained checkpoint
by run seed; it must not learn from validation/test episodes. Each episode
gets a fresh policy object and environment, so recurrent state does not leak
between episodes. The caller is responsible for checkpoint provenance and
architecture compatibility. Factory code has simulator access and is trusted,
not sandboxed; only the observation is passed to `act`.

`TrainingSeedStream(master_seed=..., start_index=...)` supplies episode seeds
on demand for the existing configuration generators. It does not automatically
rewire OmniSafe environment resets or implement policy training. Its versioned
train/validation/test seed namespaces are disjoint and compatible with legacy
NumPy consumers. There are `2**28` distinct episode indices per namespace and
master seed; exhaustion is explicit. Persist the master seed and next episode
index for resume. Existing AEC scenario seeds and pretrained LSTM training
seeds remain unchanged for backward compatibility.

The CLI implements generated-scenario evaluation. Temporal, parameter-shift,
structural-transfer and partner-swap panels above still require their explicit
scenario/compatibility specifications; listing a panel does not mean it has
been generated or evaluated.

## Categorized seed configuration

The opt-in seed-file path composes experiment, learning, world, information
and execution controls separately. It can regenerate values at episode reset
without changing the supported graph structure. The older seed-grid runner
above retains its original behavior. See [SEEDS.md](SEEDS.md) for definitions,
isolated examples, consumer limitations, file locations, the categorized-seed
evaluation command and the OmniSafe seed-file launcher.
# Reproducing the benchmark from a clean checkout

The core Gymnasium install and the legacy OmniSafe stack use separate environments.
Use the README's core install and `python -m pytest -q` for the repository suite.
For the lab fork on Linux with Python 3.10, use the following compatibility pins.
Keep the core test requirements in the core environment because they request
Gymnasium 1.x.

```bash
python3.10 -m venv .venv-omnisafe
source .venv-omnisafe/bin/activate
python -m pip install "numpy<2" "gymnasium==0.28.1" \
  "safety-gymnasium==0.4.1" "pettingzoo==1.24.3" \
  "omnisafe @ git+https://github.com/li-group/omnisafe.git@f28b5c5ef9553aabeb0e5bab586d48a2c0b28e95" \
  ".[forecasting,analysis]"
python -m pip check
python -c 'import omnisafe, environments; print(omnisafe.__file__)'
python -m Benchmarks.RL.train --rl-root /path/to/new-runs --family rtn --algorithm ppo
```

The saved Gilbreth runs used the lab fork and Gymnasium 0.29.1. They show
successful training and replay, while the 0.28.1 recipe above targets
Safety-Gymnasium's declared version requirement. Verify the recipe on the
training host before comparing new runs.

Submit the Slurm launchers with your own `sbatch -A ACCOUNT -p PARTITION`.
Set `SAFEOR_PYTHON` to the evaluation interpreter and supply solver licensing
and model-cache settings for your host. For PPO-panel Qwen smoke/debug replay,
set `SAFEOR_PPO_CONFIG` to the saved OmniSafe `config.json`. For saved-trace
CUDA benchmarks, pass `--reference` with a report generated by
`Benchmarks.overestimate_diagnostics`. The CUDA profiling array generates its
medium, XL and XXL cases directly.

Full Gilbreth [RL](https://github.com/li-group/SafeOR-Gym/tree/e725b1f/output/test_results/gilbreth-12706196-stage2/comparison),
[solver](https://github.com/li-group/SafeOR-Gym/tree/b2b4b41/output/test_results/gilbreth-12718690-stage2/comparison)
and [Qwen](https://github.com/li-group/SafeOR-Gym/tree/8ddbfe9/output/test_results/gilbreth-12723743-stage2/comparison)
results live on the benchmark branch. Source checkouts contain test fixtures.

