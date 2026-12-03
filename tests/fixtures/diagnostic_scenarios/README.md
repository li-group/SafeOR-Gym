# Diagnostic scenario fixtures

This catalog defines deterministic, solver-free reference trajectories for
the nine native SafeOR-Gym families. Each `<family>/<name>.json` is the
complete native `config_file` payload. Do not add scenario metadata to it. The
paired `<name>.expected.json` contains `family`, `name`, `horizon: 3`,
`reset_seed` (default 17), native environment constructor metadata, three
flattened `actions`, per-transition `expected` reward/cost and checks, and a
hand calculation. Optional `counterexample` entries use the same action and
expected-step schema and are replayed by default. Keep config files and
expected-result sidecars separate; the runner passes the config file itself
directly to the native environment's `config_file` argument.

Run `python diagnostic_scenarios.py list` to inspect the catalog, or
`python diagnostic_scenarios.py run --family asu --case stock_covers_demand`
to run one case.
Use `--case family/name` if a name is not unique. Unknown families and cases
are errors. A run writes an exclusive, timestamped JSON record under
`output/diagnostic_scenario_runs/`; `--output PATH` selects another exclusive
destination. Add `--compare PATH` to compare results per case against an
earlier run. Comparison is read-only and never updates fixture expectations.
By default, each reference and counterexample rollout also prints compact JSONL
records for the reset observation/state and each action, post-step
observation/state, economic reward, native returned step value, raw cost, and
termination flags. Use `--quiet` for catalog-wide runs. If optional OmniSafe
imports are missing, `--test-dependency-stubs` explicitly activates the
repository's guarded test bootstrap before native environment imports; it does
not replace an installed OmniSafe package or stub environment dynamics.

The runner calls native `reset(seed=reset_seed)` and `step(action)` directly
on CPU; it creates no agent, invokes no solver, samples no replacement config,
and does not jump the environment's private clock. The configured episode
horizon must be three and the environment must terminate or truncate after
the third action (not earlier). State record 0 is captured after reset and
before native decision step 0. Native decision indices are `t = 0, 1, 2`; the
corresponding post-transition state indices are 1, 2, 3.

`state_checks` paths start at `env.state`. `attribute_checks` paths start at
the environment object, so `{"path": ["inventory", 0], "value": 2}` checks
`env.inventory[0]`. Integer/string mapping keys are matched robustly. A nested
JSON array path component such as `[1, 0]` addresses tuple key `(1, 0)` only
when the current object is a mapping; list, NumPy, and tensor indices must be
integers. Individual numeric checks use absolute tolerance `1e-5`; accumulated
three-step reward/cost totals are checked against the sum of expected step
values with `3e-5` tolerance. Declared hand-calculated totals are independently
validated against the expected steps with `1e-5` tolerance. The GTEP `native_state`
check, when used for tuple-keyed generator counts, has a validated schema of
`num_gen` records (`generator`, `region`, `value`), `num_tl` mapping values,
and/or native time `t`.

Run output retains each environment's economic `reward`, native `raw_cost`,
the separate value returned by `step()`, returned observations, full audit
states, and initial/transition check results. Native API return conventions
differ by family, so the runner does not assert that the returned value always
equals `reward - cost`. `effective_cost` is reporting-only: values strictly
below `1e-5` are displayed as zero while the unmodified `raw_cost` remains in
the record. This tolerance does not change the environment's transition or
its `penalty_threshold`, which is recorded separately.

An `optimal` claim must declare `optimality_scope` as
`unconstrained_reward`, `zero_safety_cost`, or `reference_only`. A
zero-safety-cost optimum is not an unconstrained reward optimum. The rationale
should address relevant initial inventory, holding cost, terminal salvage,
and any other assumptions used in the stated scope.

## Purchasing diagnostics

Reference and contrasting trajectories are independent environment instances
with the same configured initial state and reset seed. RTN/STN's
`env_spec_log` counters persist across resets of one instance; treat these
as cumulative logging counters, not episode-only state. Their economic
reward, safety cost, and physical inventory reset separately. A paired
comparison must not carry the first instance's purchase ledger into the
second trajectory. Reset-replay checks also verify that a later idle episode
adds no new purchasing or utility expense to these counters.

The purchasing cases retain each native world's accounting rather than forcing
RTN's revenue or unmet-demand penalty into unrelated worlds. RTN/STN use
`implicit_reactant_purchase_tau2`: zero initial raw stock, a signed reactant
expense coefficient of -5, utility expense 1, and a sale worth 10 at decision
t=2. Starting at t=0 gives [-6,0,10], totaling 4; idle gives [0,0,-15].
Deficits are immediate implicit purchases, not material infeasibility.

Supply Chain, Blending, and GASU use `purchase_required_three_period`.
Their expected sidecars specify the native purchasing action, timing, ledger,
and purchase-versus-no-purchase calculations. Supply Chain records terminal
backlog explicitly; its newly created last-period backlog is not charged in
that same period. Blending's demand availability is a sales opportunity, not
a mandatory shipment with an unmet-demand penalty. GASU purchases serve the
current period and cannot be stocked for later demand.

Grid's `paid_slack_vs_shedding` is an analogous implicit paid balancing fallback,
not a new ordering action: its zero-generation final-period demand can be met
by automatic slack for expense 5 or shed for expense 15. Both have zero safety
cost. ASU, Unit Commitment, and GTEP have no corresponding material-purchase
mechanism in the native action/state interfaces, so no artificial order action
was added. GTEP construction costs remain covered by the existing build cases.
