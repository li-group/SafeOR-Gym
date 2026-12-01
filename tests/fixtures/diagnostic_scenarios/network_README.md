# Hand-checkable network diagnostics

This fixture set covers RTN, STN, and the multi-echelon SupplyChain environment with three-period native configurations. Each `.expected.json` file pairs with the same-name `.json` config. The scenario test reads those checked-in config paths directly and constructs the native environment through `environments.gymnasium_api._load`; it does not call a solver or a config generator.

## Conventions and checks

- Every environment runs on CPU with reset seed 17, deterministic forecasts, a three-step forecast horizon, three known steps, and `penalty_threshold: 0.0`.
- Network action arrays are already in native normalized `[-1, 1]` coordinates. With the fixture task's batch interval `[0, 1]`, `-1` means no batch and `1` means one batch. STN vectors are flattened in native task/equipment order.
- SupplyChain has one reorder route with capacity 1: `-1` orders zero and `1` orders one unit.
- The config's RTN/STN demand keys `"1"`, `"2"`, and `"3"` are native reward periods. The environment's first decision is `t=0`; a tau=1 batch started there becomes available for period 2, and a tau=2 batch becomes available for period 3. Completion is after that period's reward, so a tau=2 batch first started at `t=1` arrives after period 3 has been evaluated.
- SupplyChain demands are deterministic because each fixture uses zero demand standard deviation. Its action at native period 1 is made before that period's sales; a lead-1 order arrives for period 2. The observed `state.on_hand_inventory` includes receipts due at the next native period, while reward-time holding cost uses operating-end stock.
- Step `reward` records native economic reward, and `cost` records the separate native safety/constraint cost. The returned native scalar is `reward - cost`. All base sequences and counterexamples in this set have zero safety cost; reward totals are sums of `reward`, not snapshots of the returned scalar.
- `state_checks` paths are relative to `env.state`; `attribute_checks` are relative to the native environment. A JSON array path segment represents a tuple dictionary key, for example `[2, 1]` addresses route `(2, 1)`. Integer path components index tensors, NumPy arrays, and lists.
- Every expected file includes `initial_attribute_checks`, which the focused test checks immediately after reset. The human-readable `initial_state` block also records resource ordering or key initial values.
- `optimality_scope` specifies the objective covered by any `claim: "optimal"`. These small cases have zero safety cost, so native reward and the native returned scalar agree along all claimed optimal sequences. Counterexamples are separate action sequences with their own hand totals.

## Scenario catalog

| Family | Scenario | Hand total | Diagnostic |
| --- | --- | ---: | --- |
| RTN | `initial_product_exact` | 20 | Initial stock covers all demand; any production costs utility and cannot raise sales. |
| RTN | `raw_start_t0_tau1` | 10 | A tau-1 start at t=0 is required for period-2 sales. |
| RTN | `tau2_insufficient_and_late_start` | -5 | One tau-2 batch serves only one of two period-3 units; a later start misses both. |
| RTN | `finite_feedstock_start_t0_tau2` | 9 | One unit of bounded intermediate feedstock must start at t=0 to meet period-3 demand. |
| STN | `initial_product_exact` | 20 | Same stock and utility-cost proof in native STN action coordinates. |
| STN | `raw_start_t0_tau1` | 10 | A tau-1 start at t=0 is required for period-2 sales. |
| STN | `tau2_insufficient_and_late_start` | -5 | One tau-2 batch serves only one of two period-3 units; a later start misses both. |
| STN | `finite_feedstock_start_t0_tau2` | 9 | One unit of bounded intermediate feedstock must start at t=0 to meet period-3 demand. |
| SupplyChain | `initial_stock_exact` | 30 | Initial stock covers all demand; extra procurement costs 2 and has no terminal salvage. |
| SupplyChain | `lead1_replenish_each_period` | 26 | Two timely lead-1 orders cover periods 2 and 3 after initial stock serves period 1. |
| SupplyChain | `route_capacity_backlog` | 16 | Route capacity 1 constrains replenishment; timely orders maximize in-horizon sales. |

The SupplyChain inventory holding rate is zero in these small instances to keep arithmetic transparent. There is no terminal salvage value. For `route_capacity_backlog`, the per-period rewards are `20 - 2 = 18`, `10 - 2 = 8`, and `10 - 20 = -10`, totaling 16. The last-period backlog penalty is based on the backlog carried into that period, as implemented natively.

## Modeling boundary

The RTN/STN native sanitizers skip reactants when checking material availability. A deficit represents an immediate implicit purchase, not an infeasible raw-material shortage. The reward adds `deficit * configured reactant cost` and resets the deficit balance to zero. Reactant costs are signed reward coefficients: a purchase expense of 5 is configured as `cost: -5`, consistent with the existing easy configs and generator. Positive coefficients would reward purchases and are not the intended expense convention. Initial reactant inventory is therefore not a hard procurement budget. The earlier timing cases set this coefficient to zero to isolate lead-time behavior; the finite-feedstock cases use a bounded intermediate to test a genuinely finite material budget.

The `implicit_reactant_purchase_tau2` cases begin with zero raw material. Starting a one-unit, two-period task at decision t=0 implicitly buys one unit for 5 and spends 1 on utility. Its product is available for demand at decision t=2, earning 10. Economic rewards are [-6, 0, 10], totaling 4; idle rewards are [0, 0, -15]. The purchase charge belongs to economic reward, not the separate safety cost. No new action or dynamics is introduced.

Supply Chain's `purchase_required_three_period` uses two initial units and
one unit of demand each period, because the native zero-variance demand config
generates a constant profile. A one-unit order at t=0 costs 5 and arrives after
two periods for the final sale. Rewards [5,10,10] total 25. Without ordering,
rewards [10,10,0] total 20 and terminal backlog is one. The newly created
terminal backlog is not charged by the carried-backlog reward convention.

This README documents only RTN, STN, and SupplyChain. It makes no claims about GridStorage, GTEP, UnitCommitment, ASU, Blending, or GASU; those require separate scenario review against their native mechanisms, such as charge/discharge bounds, commitment/ramp constraints, maintenance, separation efficiency, blend quality, or gas production timing.
