# Test suite

Tests are grouped by the behavior they verify, with each group covering the
relevant environment families:

| Folder | Purpose |
| --- | --- |
| `contracts/` | Repository structure and shared difficulty definitions |
| `instances/` | Generated benchmark configurations and their smoke tests |
| `dynamics/` | Hand-computable transitions, balances, rewards, and costs |
| `forecasting/` | Rolling information patterns and three-period random traces |
| `agents/` | Policy interfaces, optimization adapters, and agent rollouts |
| `api/` | Gymnasium compliance and reward/safety diagnostics |
| `tensor_backend/` | Batched tensor transitions, forecasts, and device behavior |
| `visualization/` | Renderers, dispatch, and rollout recording |
| `regression/` | Deterministic rollout result snapshots and renderer metadata baselines |
| `multiagent/` | Forecaster/controller turn order, information integrity, tools, and paired evaluation |

`conftest.py`, `fixtures/`, and `requirements.txt` remain at the test root so
all groups use the same setup and hand-checkable inputs.

## Solver-free environment diagnostics

These tests use tiny deterministic instances whose transitions can be computed by
hand. They never invoke Pyomo or an external solver. The goal is to distinguish Gym
dynamics defects from optimization-model defects.

## Meaning of the current easiest instances

| Environment | Current easiest case | What is actually simplified | Hand-checkable replacement |
| --- | --- | --- | --- |
| ASU | `asuenv_config.json` | 168 hours, 3 liquids, 5 production points, daily shipment | Constant prices/demand and a selected convex production point |
| Generation expansion | `gen_config.json` | 5 regions and 2 technologies, but no transmission, so regions are separable | 1 region, 1 technology, 2 periods |
| Grid storage | `battery_config.json` | 3 buses/generators/batteries; one of 3 lines is de-energized | 1 bus/generator/battery, no lines, 2 periods, unit efficiency |
| Scheduling/maintenance | `GASU-v0` | 3 heterogeneous compressors; deterministic 31-day health trajectory | Constant demand/price with directly controlled compressor state |
| Supply chain | `supply_chain_config.json` | 1 market, 1 retailer, 2 distributors, 3 producers, 2 raw suppliers and 11 arcs | A deterministic one-route inventory/pipeline experiment |
| Blending | `Blending_prop_config.json` | 2 sources, 4 blenders, 2 products, no blender-to-blender arcs; proportional repair | 1 source, blender, product and quality over 2 periods |
| RTN | `easy_zero_environment_config.json` | 3 tasks and a 10-period process network; only minimum batch sizes are zero | 1 task with controlled raw/product/equipment arrays |
| STN | `easy_zero_environment_config.json` | RTN-like network with equipment-indexed bounds/delays; only minimum batches are zero | 1 task/unit with controlled state and delay arrays |
| Unit commitment | `UC-v0` | 5 generators on 1 bus, removing transmission but retaining commitment/ramping | 1-bus controlled two-step dispatch with exact violation costs |

## Common theoretical contract

1. A fixed seed reproduces the reset state.
2. One action advances exactly one physical period.
3. The returned observation describes the next decision period.
4. Material, inventory, equipment and energy balances close numerically.
5. Reward is economic performance; cost is the current safety violation, not a
   cumulative value accidentally emitted at every step.
6. Termination occurs after exactly `T` actions.
7. Strict `xfail` cases document known violations with a concrete expected result.

## Demand and forecast indexing

`forecasting/test_random_agent_diagnostics.py` uses three decision periods and the distinct
markers `11`, `22`, and `33`.  Its diagnostic observation exposes exactly one
forecast period, even where the benchmark class has a larger fixed forecast.
This distinguishes a legitimate internal indexing convention from a stale Gym
return: the observation used for action `a[t]` must expose marker `t`.

| Environment | Native data convention | Markers observed before actions 0, 1, 2 | Result |
| --- | --- | --- | --- |
| ASU | Config days/hours are 1-based; NumPy forecast positions are 0-based | `11, 22, 33` hourly prices | aligned |
| Generation expansion | Config demand keys are 1-based; internal `t` starts at 0 | `11, 22, 33` | aligned, except reset drops the final period in a one-period episode |
| Grid storage | Config demand keys are `(bus, 1..T)`; internal `t` starts at 1 | `11, 11, 22` | stale by one action after reset |
| GASU | Demand/price arrays are 0-based and `current_day` starts at 0 | `11, 22, 33` | aligned |
| Supply chain | Generated demand array is 0-based; simulation periods are 1-based | `0, 11, 22` | period 1 hidden at reset; subsequent observation lags the next action |
| Blending | Availability keys are 0-based; `step` increments then intentionally reads `t-1` | `.5, 1, 1.5` | aligned |
| RTN | Demand lists are 0-based | `-11, -11, -22` | stale by one action |
| STN | Demand lists are 0-based | `-11, -11, -22` | stale by one action |
| Unit commitment | Forecast model returns current row and then rolls | `11, 22, 33` | aligned |

The seeded random runner records full
`(observation[t], action[t], reward[t], cost[t], observation[t+1])` tuples,
checks finite and shape-stable transitions, and checks the returned scalar
against separate reward/cost accounting.  The existing environment-specific
tests provide the hand-computed balance and reward oracles.

## Deterministic rollout regression snapshots

`regression/rollout_baselines.json` stores fixed-action rollouts for all nine
environment families: ASU, GTEP, grid storage, GASU, supply chain, blending,
RTN, STN, and unit commitment. ASU, GTEP, grid, GASU, and blending use
hand-sized fixtures. Supply chain uses its packaged seeded configuration;
RTN/STN use their easy-zero configurations; unit commitment uses the deterministic
UC-v0 defaults with a two-action rollout. Each records its seed and provenance,
final state, per-step and total reward/cost, termination, and stable renderer
metadata (titles, labels, and plotted artist counts). The companion JSON Schema is
`regression/rollout_baseline.schema.json`; numeric comparisons use the baseline's
`comparison.atol` and `comparison.rtol` values. No random policy, sampled action,
image pixels, or wall-clock metadata is part of these baselines.

Run the comparison with:

```powershell
.\.venv-tests\Scripts\python.exe -m pytest tests/regression -q
```

Regeneration is an explicit opt-in operation. After reviewing an intentional
behavior change, run:

```powershell
.\.venv-tests\Scripts\python.exe tests/regression/test_rollout_snapshots.py --update-baselines
```

For a field-level report without changing the baseline, run the same script
without `--update-baselines`. Differences identify the case and field path and,
for numeric values, show the observed delta and allowed tolerance.

The 2026-10-03 package move is recorded in
`regression/package_reorganization_report.json`. Only three baseline fixture
paths changed from `SafeOR_Gym/envs/` to `environments/envs/`; restoring those
strings reproduces the previous file hash exactly. No rollout values were
regenerated.

The episode-fixed-series update retains that baseline in
`regression/rollout_baselines.before_episode_series.json`. The current baseline
changes only RTN/STN and UC observations: bounded demand windows, visible utility
prices, and UC's three-period default window. Rewards, costs, physical states,
termination and visualization metadata are unchanged in all nine saved rollouts.
See `regression/episode_series_baseline_changes.json` for the field-level comparison.

## Running

```powershell
python -m venv .venv-tests --system-site-packages
.\.venv-tests\Scripts\python.exe -m pip install -r tests\requirements.txt
.\.venv-tests\Scripts\python.exe -m pytest tests -ra
```

The tests provide a minimal OmniSafe import shim so native dynamics can be
checked locally without installing the trainer. Some native modules still
import OmniSafe interfaces. These tests do not establish compatibility with
the real customized OmniSafe trainer; that integration must be checked on the
server with its installed fork.

From the repository root on that server, run
`python -m Benchmarks.check_omnisafe_integration` to check generated three-period
RTN, STN, and GTEP configs through real OmniSafe registration. Then run
`python -m Benchmarks.check_omnisafe_integration --family rtn --train` for a
short CPU PPO training check (12 steps by default). Substitute `stn` or `gtep`
to check those training paths. The helper saves configs and local training
logs without enabling tracking uploads; it does not install OmniSafe.

Use `config_file=path` consistently when constructing a native environment or
calling `safeor_make`. The value is a filesystem path to JSON, not a config
dictionary. Nested OmniSafe settings use `env_init_cfgs.config_file` as well.
The old `config_path` constructor keyword is rejected with an actionable error;
change callers to `config_file` rather than relying on environment-specific aliases.
Blending configuration-error tests require the original `FileNotFoundError`
or JSON parsing error to propagate. They are normal passing tests, not
expected failures. Historical reports retain the old expected-failure count
so the improvement can be compared against earlier runs.

Episode-series coverage lives under `forecasting/test_*_episode_series.py`;
truth-isolation checks deliberately corrupt public forecasts while keeping
the same physical actions. `api/test_information_boundary.py` checks that
policy-facing information does not publish future targets or error aggregates.

The oracle hand calculations and native replay checks are grouped in
`agents/test_{energy,network,process}_oracles.py` and `agents/test_milp_agents.py`.
For a numerical CPU report over all nine generated three-period instances:

```text
python -m Benchmarks.run_oracle_diagnostics --family all --difficulty xxs --seed 7 --output tests/regression/oracle_server_run.json
```

This requires the project dependencies and Gurobi. Solver failures are recorded
as errors, not replaced by heuristic actions. Reports are explicitly privileged
offline artifacts, not policy inputs. See `oracle_episode_series_validated_report.json`
for the final local replay and `episode_series_baseline_changes.json` for the
justified observation-only baseline changes; the preceding reports are preserved.

## After-arrivals decision states

RTN, STN, and supply-chain decision observations include receipts due at the
current decision boundary in on-hand inventory. Those receipts are removed
from the pipeline exactly once; pipeline slot zero means the next boundary,
not the current boundary. Terminal observations use the same convention.
Supply-chain sales reduce inventory in the period they occur, and the returned
backlog is the outstanding quantity after those sales. Holding charges use
operating-end inventory before receipts for the next decision boundary.

Hand calculations are in `dynamics/test_process_arrival_timing.py` and
`dynamics/test_supply_chain_arrival_timing.py`. The cross-family formal-API
checks in `api/test_after_arrivals_contract.py` run seeded random policies on
both xxs and moderate instances, with deterministic and uncertain forecasts.
Oracle replay tests also check that planning does not double-count receipts.
Earlier numerical results remain in
`regression/rollout_baselines.before_after_arrivals.json` and
`regression/random_rollouts.before_after_arrivals.json`.

## Multi-seed evaluation

`evaluation/` checks split-seed replay/disjointness, on-demand training seed
streams, paired scenario panels and uncertainty across independent policy-run
means. It also checks the shared nine-family evaluation runner, including
finite metrics, environment cleanup and preservation of earlier JSON outputs.

```text
python -m pytest tests/evaluation -q
```

These are evaluation infrastructure tests, not evidence of RL learning or LLM
fine-tuning. Raw real-environment multi-seed runs are saved separately under
`output/test_results/`; see the split protocol in `BENCHMARKING.md`.

## Categorized seed controls

`seeding/` checks seed-file composition, isolated component changes, replay,
graph/schema preservation, reset transactions, global RNG isolation and
training/evaluation wiring. These tests distinguish a configured seed from a
seed actually consumed by a backend. They do not establish RL learning or
provider-level LLM determinism.

```text
python -m pytest tests/seeding -q
```

See `SEEDS.md` for the meanings and limits of the controls. Numerical rollout
records and counterfactual comparisons remain under `output/test_results/`.
