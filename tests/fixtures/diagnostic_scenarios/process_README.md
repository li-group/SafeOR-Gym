# Hand-checkable process diagnostics

These scenarios cover ASU, Blending, and GASU. Each checked-in
family/name.json is a concrete native config_file; its paired
family/name.expected.json contains three native action vectors, reset-state
checks, per-step economic reward and safety cost, state checks, an analytical
total, and a perturbed-action comparison. The focused test constructs each
native class through environments.gymnasium_api._load and never calls a solver
or config generator.

Every case uses CPU, canonical `reset_seed` 17, `penalty_threshold` 0, a
three-step episode, and deterministic forecast windows of length three. Config files record
known_steps 3. ASU, Blending, and GASU currently hardcode their internal
forecast_known_steps metadata to 1; in deterministic mode the native
ForecastModel does not perturb any lead, so all three exposed forecast values
are still exact. The fixtures check and document the observed horizon, not a
claim that the constructor honors that metadata field.

The decision labels t=0,1,2 refer to the first, second, and third native
actions after reset. Process transitions use data for the current native
period before advancing the clock: ASU benchmark mode consumes that period's
demand and price, Blending reads availability at the action's current t, and
GASU assesses demand and price using current_day before incrementing it.
Blending source available at t=0 can therefore be purchased by the first
action. The historical ASU daily path that ships only at hour 23 is not used
or time-jumped; these scenarios exercise its native three-period benchmark
transition.

Expected reward and cost are read from the native env.reward and env.cost
attributes after each step. Reward is the economic objective; constraint
penalties are reported separately as cost. The scalar returned by these legacy
step methods is reward minus cost, so it is not substituted for either
sidecar field. State-check paths are relative to env.state; attribute-check
paths are relative to the native environment. Integer indices address arrays,
lists, and tensors. The test resolves mapping keys as either integer or string
keys.

## Catalog

| Family | Scenario | Hand total reward | Hand total cost | Claim and diagnostic |
| --- | --- | ---: | ---: | --- |
| ASU | stock_covers_demand | 0 | 0 | Unconstrained reward optimum: initial LIN stock exactly covers demand; producing adds cost. |
| ASU | price_aware_make_ahead | -6 | 0 | Zero-safety-cost optimum: produce LIN at t=0 for t=1 demand, then again at t=2. |
| ASU | product_mix_timing | -6 | 0 | Zero-safety-cost optimum: match each required liquid product to its demand period. |
| Blending | delayed_purchase_transfer_sale | 2 | 0 | Reference: buy at t=0, buffer at t=1, sell at t=2. |
| Blending | retained_off_spec_quality | 0.5 | 10 | Reference: retain half the off-spec batch so its quality remains available to the native penalty check. |
| Blending | simultaneous_blender_in_out | -1 | 30 | Reference: simultaneous inflow/outflow is disabled and the attempted empty-tank sale violates a bound. |
| GASU | least_energy_exact_supply | -6 | 0 | Zero-safety-cost optimum: the least-energy compressor meets one unit per period. |
| GASU | planned_two_period_maintenance | -5 | 0 | Reference: C2 covers demand while C1 completes a two-period maintenance interval. |
| GASU | capacity_plus_external_supply | -11 | 0 | Zero-safety-cost optimum: exhaust cheaper compressor capacity, then buy one external unit for period-0 demand. |

Only the ASU sufficient-stock case claims an unconstrained reward optimum:
economic production rewards are nonpositive, and idle achieves zero. The other
optimal claims are explicitly restricted to zero-safety-cost plans. They do
not claim global reward optimality when unsafe plans are allowed. The
reference cases make no optimality claim.

The ASU one-hot action convention is documented in each sidecar and follows
the configured convex-hull vertex order [zero, LIN, LOX, LAR]; all-zero is
true idle. Its selected production vertex makes one total unit, costs
(fixed_cost + dynamic_cost) times current_price, ships from beginning
inventory plus same-period production, and retains any unsold unit up to tank
capacity. There is no inventory holding charge or terminal salvage.

For ASU `price_aware_make_ahead`, prices are [1,3,2] and LIN demand is [0,1,1].
Producing at t=0 costs 2 and stores one unit for t=1; producing the second
unit at t=2 costs 4. It could instead be produced at t=1 for price 3, after
the first unit is shipped, but t=2 is cheaper. Capacity 1 and the per-period
production limit of 1 prevent producing both units at t=0. The just-in-time
counterexample waits until t=1 for the first unit, making total reward -10
instead of -6. Thus t=0 and t=2 are least-cost among zero-safety-cost plans.

In the Blending quality case, the t=2 action sells half of a one-unit blend.
The outgoing half has pre-withdrawal quality 2; the bound is [0,1], so the
separate shipment-quality cost is Q=10. The
counterexample does not withdraw product and therefore does not trigger the
sale-quality condition.

The companion passing regression probe changes the sale to a full withdrawal
and expects the same shipment-quality cost Q=10. The quality check uses the
pre-withdrawal quality of actual sanitized outgoing flow; resetting the empty
tank's stored quality to zero no longer changes the shipment penalty. An
off-spec tank with no outgoing flow incurs no shipment-quality cost. This
regression was previously a strict expected failure.

A second passing probe uses fractional demand availability 0.5 and a
normalized +1 delta action to sell 0.5. Native action bounds and scaling use
floating-point types, so fractional purchases, flows, and sales are preserved
even with integer-valued normalized input vectors. This regression was also
previously a strict expected failure. Existing hand-derived fixture values
are unchanged.

GASU compressor specific_energy is divided by 750 when loaded. Thus fixture
inputs 750, 1500, and 2250 mean 1, 2, and 3 energy units per ton. In
capacity_plus_external_supply, average electricity price is 1 and mean
compressor energy is 2, so the native external purchase price is
2 * 1 * 2 = 4 per unit. Compressor marginal costs are 1, 2, and 3 per unit,
with capacities 2, 1, and 1; the external source has capacity 2 and unit cost
4. For zero safety cost, demand 5 requires five total units. Replacing any
compressor unit with external supply raises cost, so all four compressor
units and the minimum one external unit give the least-cost mix. The total
expense is 2*1 + 1*2 + 1*3 + 1*4 = 11. MTTF is 9, outside this three-step
horizon, so maintenance does not reduce available capacity in this case. A
purchase fraction of 0.5 buys one unit because maximum purchase quantity is
two. The claim is scoped to zero-safety-cost plans: omitting the external unit
improves raw reward to -7 but incurs a separate demand cost of 0.5.

These process scenarios do not cover RTN, STN, supply chain, grid storage,
GTEP, or unit commitment. Their fixture catalogs and arrival/capacity cases
are maintained separately.

The added `purchase_required_three_period` case in Blending buys one unit at
t=0 for 5, transfers it to the blender at t=1, and sells it at t=2 for 10.
Its two one-unit flow arcs cost 0.5 each, so rewards [-5,-0.5,9.5] total 4.
No-purchase idle earns 0: native sales availability is not a mandatory demand
with a shortage charge. The valid quality 0.5 requires no shipment penalty.

GASU's same-named case buys one external unit at t=2 for 5 and has zero safety
cost. With production held at zero, omitting the purchase earns economic
reward 0 but incurs native unmet-demand safety cost 0.5. This isolates purchase
accounting; it does not claim external purchase is optimal when cheaper local
compression is available. There is no product stock for an advance t=0 order.

Run the focused test with
.venv-tests/Scripts/python.exe -m pytest tests/instances/test_diagnostic_process_scenarios.py -q.
