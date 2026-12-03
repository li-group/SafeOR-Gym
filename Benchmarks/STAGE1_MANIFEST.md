# Stage 1 benchmark manifest

The table identifies the historical comparison panels by Gilbreth job and
source revision. Each job's `comparison/episodes.jsonl` and `summary.json`
live under `output/test_results/gilbreth-<job>-<runner>` on the results branch.
These panels used the test split, size `m`, four visible periods, Qwen3.5-9B,
and Gurobi Direct. Deterministic forecasts reveal the realized window.
Stochastic forecasts keep the current period exact and use unbiased
perturbations for the remaining periods.

| Panel | Job(s), runner | Revision | Worlds and charge settings | Policy coverage |
| --- | --- | --- | --- | --- |
| 12-period RTN and STN | 12759982 RTN deterministic, 12759984 STN deterministic, 12759986 RTN stochastic, 12759988 STN stochastic, all `stage2` | `2ef607d` | Generated medium instances, episode indices 0–9 per family and forecast variant, before the planning surplus charges | PPO, PPO-Lag, SAC, Qwen, rolling MILP, repaired LP, periodic production. 280/280 completed. |
| 12-period planning | 12763901, `planning` | `a6a6090` | All nine families, `staged_peaks` and `late_shift`, both forecast variants, charges off and on, episode 0 | Qwen with original prompt, rolling LP, rolling MILP, and full-information oracle diagnostic. 284/288 completed. |
| Supply Chain LP repair | 12798663, `planning` | `7df5117` | Both 12-period cases with deterministic forecasts, charges off and on, episode 0 | Replaces the four failed LP rows in 12763901. 4/4 completed. |
| Qwen prompt revision | 12799330, `planning` | `d351949` | Same 12-period scenario selections as 12763901 | Qwen with operating constraints and safety penalties in the prompt. 72/72 completed. |
| 24-period planning | 12807665, `planning` | `785d84a` | RTN, STN, Supply Chain, Unit Commitment, both case templates and forecast variants, charges on, episode 0 | Qwen, rolling LP, rolling MILP. 48/48 completed. |
| 48-period planning | 12807666, `planning` | `785d84a` | Same selections as the 24-period planning job | Qwen, rolling LP, rolling MILP. 48/48 completed. |

The 12-period RTN/STN RL panel matched the configuration hash across all
seven policies in each of its 40 scenarios. Its episode records keep the
resolved world seeds. The four LP repair rows and all 72 revised Qwen rows
matched the world and initial observation hashes in the original planning
panel. The long panels matched both hashes across all three policies in all
32 scenarios. Historic planning records store the reset seed and Qwen call
records store the decoding seed. Resolve the other seed roles from the
recorded revision's family seed configuration and test episode index.

For new runs, `comparison/manifest.json` lists the resolved seeds, scenario
hashes, charged configuration hashes, forecast modes, policies, run revision,
and rollout counts. The runner checks matching world and starting observation
hashes across policies. Use the per-episode records to check completion,
solver fallbacks and within-scenario metrics. The RL results support claims
about RTN/STN on the historical 12-period panel. The historical long runs
support comparisons for the three listed policies at one episode seed.

## Long-panel difficulty calibration

Local calibration used Gurobi Direct, both forecast variants, charges on,
test episode 0, all nine families, and both rolling policies at 24 and 48
periods. All 216 rollouts reached the specified episode end. GASU's LP
called its existing integer repair on 24 steps at horizon 24 and 53 steps
at horizon 48. The full-information solves below are spot diagnostics on
the 24-period deterministic hard cases.

| Family | Observed difficulty signal |
| --- | --- |
| ASU | Hard rolling MILP earned −16.76 versus −1.63 with full information. |
| GASU | Hard rolling MILP earned −45.34 versus −42.96 with full information. |
| Blending | Hard rolling MILP missed 4.20 units versus 0.24 on medium at 24 periods. Rolling LP missed sales at every tier. A hard full-information solve failed its replay safety check. |
| Grid Storage | Hard rolling MILP earned −216.22 versus −50.40 with full information. Both met demand because backup generation is available. |
| GTEP | Rolling LP safety cost rose from 0 on easy to 572.40 on medium and 681.03 on hard at 24 periods. Rolling MILP met demand and matched the hard full-information reward. |
| RTN and STN | At 24 periods, LP missed 0 units on easy, 8 on medium, and 52 on hard. Hard rolling MILP also missed 52 units. The full-information diagnostic met all demand. |
| Supply Chain | Hard rolling MILP missed 17.92 units versus 0 under full information at 24 periods. At 48 periods it missed 58.91 units. |
| Unit Commitment | At 48 periods LP met easy demand and missed 97.58 units on hard. Hard rolling MILP missed 7.32 units. The 24-period full-information diagnostic met all demand. |

These are results from the calibration seed. An execution check at episode
index 1 also completed all 18 hard, 48-period rolling MILP rollouts across
both forecast variants. Medium and hard labels describe
the designed stressors. In particular, GTEP hard exposes the LP relaxation
more strongly than rolling MILP, and GASU shows a modest hard-case gap.
The expanded panels await matched Qwen runs.
