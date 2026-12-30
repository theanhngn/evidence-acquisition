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

Independent exploratory experiment. Implementation and documentation developed with AI assistance.
