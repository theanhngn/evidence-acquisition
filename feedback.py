"""Audit prefixes and feedback timing in a paired 4,000-case stream."""
import numpy as np
import pandas as pd
from study import simulate, evaluate, SEEDS
from sweep import fit, purchase, audit

SIZES = [10, 25, 50, 100, 200, 400, 800]


def decisions(x, useful, mask, price, release=None):
    # Process in blocks. Only paid audit labels become training data.
    if release is None:
        release = np.arange(len(x)) + 1
    if release.shape != mask.shape or (release <= np.arange(len(x))).any():
        raise ValueError("Labels must arrive after their cases")
    calls = mask.copy()
    for start in range(0, len(x), 100):
        stop = start+100
        ids = np.flatnonzero(mask & (release <= start))
        if len(ids) == 0 or np.unique(useful[ids]).size < 2:
            calls[start:stop] = True
        else:
            calls[start:stop] |= purchase(fit(x[ids], useful[ids]), x[start:stop],
                                          x[start:stop, 0], price)
    return calls


def trial(seed, price=.25):
    rng = np.random.default_rng(seed)
    train, y, *_ = simulate(6000, rng, .85)
    model = fit(train, y == 1)
    hint_model = fit(train[:, [1]], y == 1)
    gain = 1+(train[y == 1, 0] >= .8).mean()
    obs, state, truth, guess = simulate(4000, rng, .85)
    u = rng.random(len(obs))
    index = np.arange(len(obs))
    for scenario, reliability in [('stable', .85), ('reversed', .15),
                                  ('late_shift', np.where(index < 2000, .85, .35))]:
        x = obs.copy()
        useful = state == 1
        x[:, 1] = u < np.where(useful, reliability, 1-reliability)
        policies = {
            'frozen': purchase(model, x, x[:, 0], price),
            'hint_without_confidence': hint_model.predict_proba(x[:, [1]])[:, 1]*gain > price,
            'periodic': decisions(x, useful, index % 1000 < 100, price),
            'scattered': decisions(x, useful, rng.permutation(len(index)) < 400, price)}
        for size in SIZES:
            policies[f'prefix_{size}'] = audit(x, useful[:size], price, size)
        for name, call in policies.items():
            size = int(name.split('_')[-1]) if name.startswith('prefix_') else 0
            def score(start):
                return evaluate(tuple(a[start:] for a in [x,state,truth,guess]), call[start:], price)
            yield dict(seed=seed, scenario=scenario, policy=name, **score(0),
                       post_audit=score(size)['utility'] if size else np.nan,
                       last_half=score(2000)['utility'])


if __name__ == '__main__':
    pd.DataFrame(r for seed in SEEDS for r in trial(seed)).to_csv('feedback.csv',index=False)
