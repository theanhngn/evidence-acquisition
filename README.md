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

## Reproduce on CPU

From the repository root with Python 3.12 in a fresh virtual environment:

```bash
python -m pip install -r requirements.txt
python -m unittest
python study.py
python report.py
```

[Study](study.py) contains the seed schedule and simulation or training parameters. [Per-seed results](results.csv) and [means and sample SDs](summary.csv) are checked in. The commands regenerate the outputs locally. No API keys or GPU required.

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

Run `python sweep.py` after setup to regenerate [the paired sweep](sweep.csv) and figure. The CSV includes confidence-only and hint-only model variants. At 85% reliability and price .25, hint-only utility is .547, essentially tied with the two-feature policy. The cue deserves scrutiny before adding model complexity.
