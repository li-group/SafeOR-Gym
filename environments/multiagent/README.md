# Supply-chain forecaster–controller benchmark (v0)

Install the optional dependencies with `pip install -e ".[multiagent]"`. This is
an additional PettingZoo AEC environment; the existing single-agent interface
is unchanged.

The world implementation lives in `environments.multiagent`; policies and the
evaluation runner live in `algorithms.multiagent`.

At physical period `t`, the forecaster observes 56 historical demand values
ending with exact `D_t`. It may query at most two tools (repeat queries also
consume budget), then publishes one queried result. The controller observes
`[D_t, forecast(D_{t+1}), ..., forecast(D_{t+9})]`, inventory, pipeline,
backlog, capacities and lead times. Its action uses the legacy supply-chain
route ordering coordinates. Only the controller action advances physical time.
Afterwards both agents receive the same operating reward, with per-step safety
cost in `info["cost"]`. At the episode boundary, forecast slots outside the
episode remain model predictions, not hidden realized values.

Tools: rolling 14-point Gaussian mean, ARIMA(1,1,0), weekly SARIMA, and a small
LSTM trained solely on synthetic training-split series. Each tool returns nine
leads and a two-origin historical MAE; LSTM first-use training is excluded from
the reported per-query inference time. These are benchmark baselines, not
calibrated production forecasters. The supplied LP controller optimizes a
lead-time inventory target, not the exact full network MILP.

Example:

```python
from algorithms.multiagent import FixedModelForecaster, ForecastLPController, run_episode

result = run_episode(
    forecaster=lambda: FixedModelForecaster("sarima"),
    controller=ForecastLPController,
    forecaster_name="sarima", controller_name="lp",
    split="test", regime="mixed", seed_index=0, difficulty="l",
)
print(result)
```

`cross_play` evaluates every forecaster/controller pairing on paired seeds.
`reward_safety_frontier` applies the existing Pareto report. Use `split` values
`train`, `validation`, and `test` with disjoint seed namespaces; regimes are
`trend`, `seasonal`, `peak`, and `mixed`. `forecaster=None` in `run_episode`
is a *perfect-future-information evaluator upper bound*, never a submitted
policy. Policies constructed by `run_episode` receive observation dictionaries
only. Direct Python access to the simulator's private attributes is outside
the policy interface; a hosted competition would need process isolation.

An LLM forecaster can be supplied through `LLMToolForecaster(backend)`, where
`backend(prompt_json)` returns a JSON object with an integer `command` from the
available action mask. Query commands are 0–3; publish commands are 4–7.

For compatibility, explicit imports of baseline and evaluation names from
`environments.multiagent` and its `baselines`/`evaluation` submodules still
resolve lazily to `algorithms.multiagent`. New code should use the canonical
split shown above.

Run tests with `python -m pytest tests/multiagent -q`.
