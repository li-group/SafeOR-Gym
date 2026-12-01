# SafeOR-Gym visualizations

This folder contains solver-free Matplotlib views for all nine environments.
The plots inspect an environment, state, or recorded trajectory; they do not
call an optimization model and never call `plt.show()` themselves.

| Family module | Environments | Main functions |
| --- | --- | --- |
| `energy.py` | GTEP, grid storage, unit commitment | `plot_gtep`, `plot_grid`, `plot_uc` |
| `process.py` | ASU, GASU, blending | `plot_asu`, `plot_gasu`, `plot_blending` |
| `network.py` | supply chain, RTN, STN | `plot_supply_chain`, `plot_rtn`, `plot_stn` |

## Plot an agent trajectory

```python
from algorithms.random_agents.base import RandomAgent
from visualization import plot_environment, record_rollout

agent = RandomAgent(env.action_space, seed=2026)
trace = record_rollout(env, agent, periods=3, reset_seed=17)
figure, axes = plot_environment("grid", trace)
figure.savefig("grid_rollout.png", dpi=150, bbox_inches="tight")
```

Replace `"grid"` with `asu`, `gtep`, `gasu`, `supply_chain`, `blending`,
`rtn`, `stn`, or `uc`. The dispatcher also accepts the full environment folder
names from `environments/environments.py`.

## Explicit RTN random-agent debug run

For a small CPU-only RTN rollout, run:

```powershell
python -m visualization.debug_rtn --output-dir artifacts/rtn-debug
```

The default is a generated `xxs` instance with a three-period episode and a
deterministic three-period forecast. The environment seed defaults to `17` and
the `RTNRandomAgent` seed defaults to `42`. Supply the original easy-zero config
when you want to inspect that instance instead:

```powershell
python -m visualization.debug_rtn `
  --config-file "environments/envs/Resource Task Network/easy_zero_environment_config.json" `
  --output-dir artifacts/rtn-easy-zero
```

The standalone RTN Gymnasium runner does not require the OmniSafe trainer. It
also does not create or call a solver.

Each run writes `step_000.png` for the initial state and one additional PNG
after every transition, plus the agent-visible `summary.png`, the privileged
`auditor_summary.png`, `trace.json`, `console.txt`, and a copy of the active
`config.json`. Existing matching artifacts are preserved; pass `--overwrite`
to replace them. The console and JSON trace keep full observations and named
policy-visible demand and utility windows. The plotting trace gives `plot_rtn`
only the current scalar forecast for each product. The auditor view shows all
queued outputs, including entries due at the current time, and is explicitly
labeled as privileged rather than an agent observation. A console warning
flags positive due-now outputs still left in the queue. Under the after-arrivals
convention, these must already be in inventory; pending slots begin at `t+1`.
RTN demand is signed, so negative values represent
withdrawals. The log reports raw operating reward and safety cost separately,
and also includes their difference for each transition.

Install plotting dependencies with `python -m pip install -e ".[analysis]"`.
Run the focused suite with `python -m pytest tests/visualization -q`.
