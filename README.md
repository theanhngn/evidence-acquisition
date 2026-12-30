# When is another observation worth its cost?

A low-confidence answer can mean two different things. A lookup might settle the question, or the source itself might be incomplete. Can a policy tell those cases apart before spending a call?

## A stress test for a learned policy

At a cost of 0.25, the learned rule makes 41 calls per 100 cases under stable conditions. It beats always retrieving on utility, while answering fewer cases correctly. Reverse the reliability of one cue and it does worse than never retrieving.

| Policy | Correct / all | Calls / all | Useless calls / all | Unsupported / all | Abstain | Utility | Utility after reversal |
|---|---:|---:|---:|---:|---:|---:|---:|
| Never |49.6%|0%|0%|10.8%|49.0%|.293|.295|
| Always |79.1%|100%|65.0%|4.4%|20.4%|.458|.455|
| Confidence below .8 |78.2%|69.1%|40.4%|10.8%|20.4%|.407|.409|
| Learned |75.0%|40.7%|10.6%|5.4%|24.3%|.547|.215|

![Stable and reversed cue, cost 0.25](comparison.png)

## How the decision works

Each simulated binary question has local proof (40%), proof available only remotely (35%), or no proof (25%). A call is useful only in the middle group. Every policy sees the same cases. The selector sees a confidence score and a noisy availability hint. The answer stage uses proof if available, guesses above or at .8 confidence, and otherwise abstains. A lucky guess counts as correct and unsupported.

A supported answer earns 1, an unsupported answer loses 1 and abstention earns 0. Subtract the price of every call. Logistic regression learns the probability of remote-only proof from 6,000 labeled examples. Buy evidence when this probability times the gain exceeds the cost. The gain is 2 if the alternative is guessing and 1 if it is abstaining.

The hint agrees with remote-only status 85% of the time in training. Test on 4,000 new cases per condition with either 85% or 15% agreement. Seeds 0–9, prices .05, .25 and .50. The learned policy's utility at .25 is .547 ± .008 under stable conditions and .215 ± .012 under reversal.

Perfect proof recognition, known acquisition labels and the reward for abstention are modeling choices. This simulation evaluates a single lookup decision. It does not measure language-model reasoning or production performance.

## How far does the cue have to drift?

![Mean utility plus or minus one across-seed SD](reliability.png)

At price .25 the frozen policy falls below always calling even when the hint is correct **65%** of the time. The crossover is bracketed by tested points, not estimated to an exact threshold.

| Hint reliability | Frozen | Always | Random, same calls | Paid audit |
|---|---:|---:|---:|---:|
|85%|.547|.458|.360|.538|
|70%|.474|.458|.367|.475|
|65%|.450|.458|.369|.466|
|50%|.378|.458|.377|.456|
|15%|.211|.458|.392|.537|

The sweep holds cases, guesses and uniform hint draws fixed within seed. The earlier reversal experiment resamples cases, which explains its slightly different endpoint. At price .05 the learned rule never beats always calling on this grid. At .50 the first tested win is at 45% reliability.

**What does feedback buy?** The audit buys all first 400 calls, charges for them, then fits a new logistic model using those outcomes alone. It assumes each purchase reveals whether the source supplied missing proof and that the batch represents the next 3,600 cases. Without such feedback this comparison is unavailable. The oracle in the CSV has hidden state and serves only as an upper bound.

Run `python sweep.py` after setup to regenerate [the paired sweep](sweep.csv) and figure. The hint-only **probability model** still uses confidence to price the gain from proof. In a separate acquisition rule, we replace the individual multiplier with its training mean among useful lookups. At 85% reliability and price .25 this gives .5472 utility versus .5469 for both features. Confidence remains part of the answer stage.

## When should the audit happen?

Suppose the cue is 85% reliable for the first 2,000 cases and 35% reliable for the next 2,000. A 400-case audit at the start has no way to observe the reversal.

| Policy | Stable | Reversed throughout | Shift halfway |
|---|---:|---:|---:|
| Frozen |.547|.211|.426|
| First 400 |.538|.537|.415|
| 100 every 1,000 |.533|.535|.475|
| 400 scattered |.530|.528|.449|

These are ten-seed means at price .25, including every call. Scheduled audits refit on earlier audit labels only, in blocks of 100. Until two outcome classes are available the policy buys every lookup. The scheduled label budget is identical, but total calls can differ. Timing is favorable to the periodic rule here because a scheduled batch coincides with the shift.

[Feedback results](feedback.csv) also compare initial budgets of 10, 25, 50, 100, 200, 400 and 800. In the reversed stream, mean utility rose from .483 at 10 to .539 at 200 and fell to .528 at 800. The CSV separates the post-audit interval and the final half from full-stream utility. Post-audit windows differ in length.

## What if the hint changes just after an audit?

Move the change from case 2,001 to 2,101. The same 400 scheduled labels now favor a different policy.

| Cases before change | Periodic | Scattered | Frozen | Seeds where periodic beat scattered |
|---:|---:|---:|---:|---:|
| 1,000 | .4700 | .4481 | .3658 | 10/10 |
| 1,100 | .4213 | .4480 | .3717 | 1/10 |
| 2,000 | .4752 | .4493 | .4256 | 9/10 |
| 2,100 | .4349 | .4511 | .4314 | 2/10 |
| 3,100 | .4774 | .4808 | .4918 | 2/10 |

![Full-stream utility and within-seed differences across 22 change points](timing.png)

Every thousand cases the periodic policy audits the first hundred. A change after case 2,000 reaches the next refit at 2,101. One after 2,100 leaves 900 cases before the next audit even starts. At 3,100 the last batch has already ended. The frozen policy then has the highest mean utility of the three.

[Replay the sweep](timing.py) · [All 660 policy runs](timing.csv). Within each seed, the 22 streams share the same cases, hint draws and audit positions. Hint reliability falls from .85 to .35. Utility includes all 4,000 cases at .25 per lookup. Moving the change also changes how long the policy spends under the new conditions. Compare policies at the same point along the horizontal axis. The lower panel shows the paired gap and individual seeds. The zero crossing depends on this simulator and refit schedule.

## What does waiting for the same labels cost?

At case 2,001 the hint becomes unreliable. Suppose the next 100 audits have already been paid for. How much does it matter when their results reach the model?

I fixed the change point and ran two paired comparisons. **Move audit** shifts the third batch to later cases. **Hold labels** buys the original cases 2,001–2,100 on schedule and delays only when the model can learn from them. The other three batches start at cases 1, 1,001 and 3,001. A lookup can still supply evidence for the current decision immediately. Only training feedback waits.

| Extra cases before feedback | Move audit | Hold labels |
|---:|---:|---:|
| 0 | .4752 | .4752 |
| 100 | .4741 | .4732 |
| 300 | .4710 | .4687 |
| 500 | .4649 | .4641 |
| 700 | .4580 | .4595 |
| 900 | .4546 | .4546 |

![Mean utility by delay and paired gains for each seed](delay.png)

With no extra delay the first refit using those labels serves case 2,101. With 900 cases of delay it serves case 3,001. In **each of ten seeds** earlier feedback won in both comparisons. Holding the same labels cost .0206 mean utility per case over the whole stream, even though the lookup rate fell from 68.98% to 64.07%. The two endpoint means coincide to four decimals. Their individual seed results differ.

The cleanest comparison is within the hold arm. It fixes the audited examples, their costs and the duration of the new regime. Subsequent discretionary purchases can change and all are charged. The move arm also changes which examples are purchased. These schedules are aligned to a known simulated shift. How to detect that shift with a limited budget remains open.

[Protocol](delay.py) · [All ten delays and per-seed costs](delay.csv) · [Release and replay tests](test_delay.py)

## Reproduce on CPU

From the repository root with Python 3.12 in a fresh virtual environment:

```bash
python -m pip install -r requirements.txt
python -m unittest
python study.py
python report.py
python sweep.py
python feedback.py
python timing.py
python delay.py
```

[Study](study.py) contains the seed schedule and simulation or training parameters. [Per-seed results](results.csv) and [means and sample SDs](summary.csv) are checked in. The commands regenerate the outputs locally. No API keys or GPU required.
