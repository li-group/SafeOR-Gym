# Seed configuration and controlled experiments

SafeOR-Gym separates five sources of randomness: experiment orchestration,
learning, physical world values, forecast information, and policy execution.
Seed files choose which sources remain fixed and which vary across runs,
episodes, trials or workers. A seed is an experimental control, not a promise
that two outcomes must differ.

Ordinary world seeds change numerical values on a fixed problem structure.
They do not add machines, routes, products, buses or action coordinates.
Changing graph structure belongs to an explicit structural-transfer task, not
to a different draw from the same instance family.

## Configuration files

- `environments/seed_configs/experiment.json`: experiment master seed and
  information seeds.
- `environments/seed_configs/<family>.json`: one physical-world seed
  configuration for each of the nine environment families.
- `algorithms/seed_configs/<agent>.json`: learning and execution seeds for
  RL, random, LLM, greedy, optimization and offline-oracle agent families.

The files are combined in memory. Runtime advancement must not rewrite the
source JSON. Preserve the resolved plan and episode cursor in experiment
artifacts so randomized choices and resumed runs can be replayed.

A role entry has a base seed and a list of axes that may change it:

```json
{
  "physical_world": {
    "initial_state": {"seed": 11, "vary_by": ["split", "episode"]},
    "demand": {"seed": 100, "vary_by": ["split", "episode"]},
    "prices": {"seed": 200, "vary_by": ["split", "episode"]},
    "parameters": {"seed": 0, "vary_by": []}
  }
}
```

An empty `vary_by` means a literal fixed seed. Supported axes are `split`,
`run`, `episode`, `trial` and `worker`. For example, remove `episode`
to repeat one world, or add `run` to give each policy-training run a different
scenario sequence. Use the same scenario indices and world settings for paired
comparisons. With parallel workers, either allocate global episode indices or
include the worker axis in the world streams; independent local counters alone
can repeat the same scenario.

The value `"random"` requests a fresh base seed when loading the plan. It is
materialized once and recorded; it is not redrawn at every `resolve` call.
Fixed integer seeds and deterministic counter advancement remain available for
regression tests. A changed master seed changes derived streams, not roles
deliberately fixed to literal seeds. Independently derived streams avoid the
fragility of depending on the order of calls to one global RNG; see the
[NumPy random-stream documentation](https://numpy.org/doc/stable/reference/random/parallel.html).

## Seed roles and isolated examples

In every example below, hold all other seed roles and the experimental settings
fixed. A changed input can leave the final reward unchanged: for example, an
idle controller can ignore different forecasts. Compare the affected model,
input or action as well as the return.

| Role | Meaning | Example when only this seed changes | Interpretation |
| --- | --- | --- | --- |
| `experiment.master_seed` | Parent for derived streams | Generate another fully replayable experiment plan while preserving literal fixed roles | Broad replication, not a single-factor ablation |
| `learning.initialization` | Initial learned-policy weights | Same RTN scenarios and learning randomness, but a different initial neural-network weight tensor | Sensitivity to initialization; this alone is not all sources of training variability |
| `learning.training_order` | Minibatch, replay-sampling or other learner randomness when a trainer exposes this stream | Same initial weights and collected experience, but a different replay/minibatch sequence | Sensitivity to the optimization/data-order process |
| `physical_world.initial_state` | Numerical initial inventories, stored energy or health state supported by the family | RTN starts with less product but the same graph, demand, prices and batch capacities | Different operating starting condition |
| `physical_world.demand` | Predetermined demand or availability series supported by the family | Same RTN factory and initial inventory, but demand is concentrated earlier | A different workload on the same physical system |
| `physical_world.prices` | Predetermined external price series supported by the family | Same ASU inventory and demand, but electricity is expensive in earlier periods | Different market conditions without changing demand or equipment |
| `physical_world.parameters` | Supported numerical physical/economic parameters, fixed by default | RTN batch capacity changes while task names, resource connections and stoichiometry stay fixed | Explicit parameter variation, not graph generation |
| `information.forecast_error` | Synthetic forecast-error realization | True demand is identical, but farther-horizon estimates differ; the immediate slot remains exact | Information-quality sensitivity, not a different physical demand |
| `information.forecaster_initialization` | Initial weights of a learned forecasting model | Fit an LSTM to the same permitted history from different initial weights | Forecast-model training variability, not policy variability |
| `information.forecaster_training_order` | Forecast-model training-order randomness when supported | Same initial LSTM weights and historical training examples, but a different minibatch order | Forecast-optimizer sensitivity; a deterministic full-batch fit has no such variation |
| `execution.action_sampling` | Stochastic action selection | Same random policy or frozen stochastic RL policy and world, but different sampled actions | Within-policy execution variation, not independent learning |
| `execution.llm_decoding` | Requested backend decoding seed, where supported | Same task, prompt, tools and model checkpoint, but another model completion/tool sequence | Repeated LLM-agent trial |
| `execution.tool` or `execution.partner` | Optional user-defined stochastic tool or partner stream | Same controller and physical world, but a stochastic user/partner chooses another permitted interaction | Interaction variability; a deterministic tool or fixed partner checkpoint may not use a seed |

Custom role names may be added to a plan, but a role has an effect only when its
consumer uses it. Configuration acceptance must not be reported as evidence
that a backend honors a seed. Changing a partner checkpoint or a prompt is
another experimental factor, not equivalent to changing an RNG seed.

## Family meaning of physical streams

| Family | Initial condition examples | External-data examples | Structure that stays fixed |
| --- | --- | --- | --- |
| RTN and STN | Raw, intermediate and product inventories | Product demand; utility prices | Resources, tasks, task-resource links and output delays |
| Supply chain | Node inventories | Customer demand; generated prices are currently constant | Nodes, routes, lead times and action coordinates |
| ASU | Liquid-product inventory | Product demand and electricity prices | Products and production vertices |
| GASU | Compressor health and maintenance history | Demand and electricity prices | Compressor/machine identities and decision coordinates |
| Blending | Currently fixed by its generator | Source availability and sales demand | Tanks, connections, products and property names |
| GTEP | Not randomized by its current generator | Regional demand | Regions, generator types and transmission links |
| Grid storage | Stored energy | Bus demand; price-seed variation is unsupported | Buses, lines, generators and battery placement |
| Unit commitment | Initial dispatch and dispatch history | Load; price-seed variation is unsupported | Units, buses, lines and history/input layout |

Some existing generators return constant initial values or constant prices.
Those roles can be inactive or degenerate for that family/configuration.
A different seed must not invent an unsupported physical random process merely
to force different results. Use the composer capability report and inspect
component fingerprints when interpreting an ablation.

At present, parameter-seed variation is active for RTN, STN and GTEP;
it is degenerate for the other six generators. Price-seed variation is active
for RTN, STN, ASU and GASU, degenerate for supply chain, and unsupported for
Blending, GTEP, Grid storage and Unit commitment. These are explicit capability
limits, not silently simulated effects.

A data split is not established solely by unequal integer seeds. Check for
duplicate configurations/series and verify the intended distribution. Temporal
test targets must not occur in training forecast labels or perfect-information
windows. Forecast models receive only permitted history; complete episode truth
and resolved physical seeds are privileged evaluator data.

## Comparison with established benchmarks

Procgen separates training and test instances and deliberately varies level
layout. SafeOR-Gym instead keeps graph/layout variation out of ordinary world
seeds so inventory, demand and price sensitivity can be isolated. Structural
transfer remains a separately labeled task.
[Cobbe et al., ICML 2020](https://proceedings.mlr.press/v119/cobbe20a.html)

Independent RL training runs and reporting all runs address learning
variability. Initialization-only tests are narrower: holding collected data
fixed is an optimizer experiment; during on-policy learning, changed weights
can change the actions and therefore the subsequently collected trajectories.
[Henderson et al., AAAI 2018](https://arxiv.org/abs/1709.06560)

The shared evaluator separates policy runs from paired scenarios. Its
run-mean bootstrap interval is conditional on that scenario panel; it is not an
interval covering every possible demand regime. More episodes from one
checkpoint do not become more independent training runs.
[Agarwal et al., NeurIPS 2021](https://arxiv.org/abs/2108.13264)

For LLM agents, distinguish fixed task/world state from repeated model trials
and stochastic simulated-user behavior. A provider seed is a requested control,
not a guarantee of bitwise replay across serving systems or model versions.
Record model/version, decoding settings, prompt/tool versions and observed
outputs. Tau-bench evaluates repeated trials and checks resulting world state,
rather than treating one successful completion as reliability.
[Yao et al., tau-bench](https://arxiv.org/abs/2406.12045)

Unfamiliar-partner evaluation should record partner identity/checkpoint as well
as stochastic interaction streams.
[Leibo et al., ICML 2021](https://proceedings.mlr.press/v139/leibo21a.html)

## Reporting randomness

There is no required sixth agent/world category. The existing
`bootstrap_seed` remains an optional analysis argument. It controls which
recorded run means are resampled and can affect numerical interval endpoints;
it must not change simulations, policy weights, forecasts or saved raw returns.
Keep it in analysis metadata alongside the confidence-interval method and sample
count, not in policy observations or the physical-world config.

## Runtime boundaries

Seed-driven regeneration is opt-in. Legacy constructors retain their existing
reset behavior when no seed configuration is supplied. A seed-driven reset
creates the episode's numerical configuration, validates a compatible
observation/action schema, then resets the new world before committing it.
Episode data remain fixed for the episode; only the forecast window rolls.

World recreation must not recreate learned policies. Initialization seeds are
consumed when constructing a policy/training run, not at every environment
reset. Frozen evaluation does not update policy weights or normalization
statistics. Select checkpoints and prompts using validation, not test returns.

An OmniSafe backend with one global training RNG cannot automatically provide
independent initialization, minibatch and exploration streams merely because
the config contains those keys. The training launcher records consumed and
unconsumed controls. Backend-specific hooks are required before claiming
initialization-only or minibatch-only RL ablations through that backend.
Similarly, the LLM caller must wire a requested decoding seed into a provider
that supports it; deterministic tools need no artificial randomization.

RNG replay also depends on code, configuration, solver/library versions and
device settings. Store the materialized plan, split/run/episode/trial/worker
indices, world config fingerprint and checkpoint identity. Cursor restoration
at reset boundaries is not a claim to restore a partially executed physical
episode or every learner/optimizer state.

## Using the seed plan

```python
from environments.seeding import SeedPlan
from environments.seeded_env import make_seeded_gymnasium_env

plan = SeedPlan.from_files(family="rtn", agent="rl")
env = make_seeded_gymnasium_env("rtn", difficulty="m", seed_plan=plan)
observation, info = env.reset()        # episode index 0
observation, info = env.reset()        # episode index 1
observation, info = env.reset(seed=0)  # replay episode index 0
env.close()
```

For this opt-in wrapper, `reset(seed=n)` selects an **episode index**, not a
new neural-network initialization. `reset()` advances the cursor. A
`SeedPlan` applies only the axes each role declares; fixed roles stay fixed.
For repeated evaluation, use the same split, indices and materialized plan.
The privileged `seed_manifest` contains resolved seeds, component capabilities
and a configuration hash. It is not included in policy observations or info.

The cohort observation space is a fixed, unbounded flat numeric Box because
some native families derive observation-space metadata bounds from each demand
profile. Shapes, dtypes, ordering and action semantics are validated; actual
physical bound checks and costs still use the native environment's constraints.
This does not clip observations, normalize them or remove safety checks.

A fresh random-policy evaluation through the categorized files is:

```text
python -m Benchmarks.run_seed_plan_evaluation --family all --difficulty xxs --run-indices 0 1 2 --episode-indices 0 1 2 --output output/test_results/seed_plan_run_001.json
```

This command reuses the existing episode metrics and run-level uncertainty
estimator. Run/episode arguments are identifiers; the actual resolved seeds
are in the artifact. It consumes the random agent's action-sampling seed, not
an RL training seed. Use `--experiment-file`, `--world-file`,
`--agent-file` and `--overrides-file` for custom configs; a family-specific
world file requires selecting one family. The optional
`--test-dependency-stubs` is for local tests without OmniSafe.

The OmniSafe configuration can be inspected without starting training:

```text
python -m Benchmarks.train_seeded_rl --family rtn --difficulty m --total-steps 12000 --steps-per-epoch 120
```

On a server with real OmniSafe, add `--train` and a fresh `--log-dir`.
Use this seeded launcher for this protocol; the older benchmark launchers
retain their legacy single-seed behavior for compatibility.
The launcher passes the already-materialized seed plan to the registered CMDP;
it does not redraw `"random"` values when the environment is constructed.
Its default is a generated instance family, not a potentially incompatible
legacy example file. An explicit `--base-config-file` must match the supported
family/difficulty structure. Unselected numerical fields remain as provided;
declared seeded fields are replaced by their corresponding stream.
Arbitrary custom graphs need their own compatible component-generation adapter.

The current seeded-reset adapters construct native worlds on the CPU by
default. They do not turn configuration generation or native OmniSafe stepping
into the separate GPU batched backend. CUDA execution and backend-specific
learner RNG isolation require their own validation.

## A fixed-instance initialization study

To study initialization while keeping the instance fixed, use literal
`vary_by: []` entries for initial state, demand, prices, parameters and
forecast error. Vary only `learning.initialization` by `run`; keep the
training-order and action-sampling streams fixed across runs in a trainer that
supports those independent controls. For a fixed **set** of instances, allow
the world roles to vary by episode but not run. Every initialization then sees
the same ordered panel or the same declared sampling schedule.

If only the initialization RNG is changed during on-policy RL, subsequent
actions and collected data can still diverge. That is part of initialization
sensitivity, not evidence that the physical scenario schedule changed.
The present OmniSafe adapter uses a global learning seed, so its independent
runs must be labeled **coupled learning-RNG replications**, not strict
initialization-only replications. Keep that distinction when reporting the
mean and standard deviation across trained agents.


