"""Shift after 2,000 cases. Vary collection time or only label release."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from feedback import decisions
from study import simulate, evaluate, SEEDS


def schedule(delay, mode):
    if delay not in range(0, 901, 100) or mode not in ('move', 'hold'):
        raise ValueError('Expected a block-aligned delay and move or hold')
    index = np.arange(4000)
    mask = index % 1000 < 100
    release = index + 1
    if mode == 'move':
        mask[2000:2100] = False
        mask[2000+delay:2100+delay] = True
    else:
        release[2000:2100] += delay
    return mask, release


def trial(seed, price=.25):
    rng = np.random.default_rng(seed)
    simulate(6000, rng, .85)  # preserve timing.py's stream
    x, state, truth, guess = simulate(4000, rng, .85)
    useful = state == 1
    reliability = np.where(np.arange(len(state)) < 2000, .85, .35)
    x[:, 1] = rng.random(len(state)) < np.where(useful, reliability, 1-reliability)
    for mode in ('move', 'hold'):
        for delay in range(0, 901, 100):
            mask, release = schedule(delay, mode)
            call = decisions(x, useful, mask, price, release)
            assert mask.sum() == 400 and call[mask].all()
            score = evaluate((x, state, truth, guess), call, price)
            yield dict(seed=seed, mode=mode, delay=delay, **score)


def plot(d):
    fig, (a,b) = plt.subplots(1, 2, figsize=(10, 3.7), layout='constrained')
    for mode, color, name in [('move','#005d75','Move audit'), ('hold','#bf531b','Hold labels')]:
        g = d[d['mode']==mode].pivot(index='delay', columns='seed', values='utility')
        a.plot(g.index, g.mean(axis=1), 'o-', color=color, label=name)
        gain = g.loc[0]-g.loc[900]
        b.scatter(gain.index, gain, label=name, color=color, s=30,
                  marker='o' if mode=='move' else 'x')
    a.legend(frameon=False)
    a.set(xlabel='Delay in cases', ylabel='Mean utility', title='Same shift, different timing')
    b.axhline(0, color='gray', linewidth=.8)
    b.set(xlabel='Seed', xticks=list(SEEDS), ylabel='Utility at 0 minus utility at 900',
          title='Benefit of acting early')
    for ax in (a,b):
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y', alpha=.2)
    fig.savefig('delay.png', dpi=160)


if __name__ == '__main__':
    data = pd.DataFrame(r for seed in SEEDS for r in trial(seed))
    data.to_csv('delay.csv', index=False)
    plot(data)
