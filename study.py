"""Paired potential outcomes in a synthetic evidence environment."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

SEEDS = range(10)
COSTS = [.05, .25, .5]


def simulate(n, rng, signal):
    # State 0: local proof. State 1: remote proof. State 2: neither.
    state = rng.choice(3, n, p=[.4, .35, .25])
    confidence = rng.beta(np.choose(state, [7, 3, 3]), 2)
    hint = rng.random(n) < np.where(state == 1, signal, 1 - signal)
    features = np.column_stack([confidence, hint])
    truth = rng.integers(2, size=n)
    guess = np.where(rng.random(n) < confidence, truth, 1 - truth)
    return features, state, truth, guess


def evaluate(batch, call, cost):
    x, state, truth, guess = batch
    proof = (state == 0) | (call & (state == 1))
    answer = proof | (x[:, 0] >= .8)
    correct = answer & (np.where(proof, truth, guess) == truth)
    unsupported = answer & ~proof
    # Reward supported answers, penalize guesses even when lucky.
    return dict(accuracy=correct.mean(), calls=call.mean(), expense=cost*call.mean(),
                unnecessary=(call & (state != 1)).mean(), abstain=(~answer).mean(),
                unsupported=unsupported.mean(), missed=((state == 1) & ~call).mean(),
                utility=proof.mean()-unsupported.mean()-cost*call.mean())


def run(seed):
    rng = np.random.default_rng(seed)
    x, state, *_ = simulate(6000, rng, .85)
    model = LogisticRegression().fit(x, state == 1)
    for scenario, signal in [('stable', .85), ('reversed', .15)]:
        batch = simulate(4000, rng, signal)
        obs = batch[0]
        gain = model.predict_proba(obs)[:, 1] * (1 + (obs[:, 0] >= .8))
        for cost in COSTS:
            policies = dict(never=np.zeros(len(obs), bool), always=np.ones(len(obs), bool),
                            confidence=obs[:, 0] < .8, learned=gain > cost)
            for method, call in policies.items():
                yield dict(seed=seed, scenario=scenario, cost=cost, method=method,
                           **evaluate(batch, call, cost))


if __name__ == '__main__':
    pd.DataFrame(row for seed in SEEDS for row in run(seed)).to_csv('results.csv', index=False)
