"""Paired change-point sweep with the late-shift stream in feedback.py."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from feedback import decisions
from study import simulate, evaluate, SEEDS
from sweep import fit, purchase


def schedules(rng, n=4000):
    # Match the third (late_shift) draw in feedback.trial.
    for _ in range(3):
        order = rng.permutation(n)
    return {'periodic': np.arange(n) % 1000 < 100, 'scattered': order < 400}


def trial(seed, shifts=range(1000, 3101, 100), price=.25):
    rng = np.random.default_rng(seed)
    train, y, *_ = simulate(6000, rng, .85)
    model = fit(train, y == 1)
    obs, state, truth, guess = simulate(4000, rng, .85)
    useful = state == 1
    u = rng.random(len(obs))
    masks = schedules(rng)
    for shift in shifts:
        reliability = np.where(np.arange(len(obs)) < shift, .85, .35)
        x = obs.copy()
        x[:, 1] = u < np.where(useful, reliability, 1 - reliability)
        policies = {'frozen': purchase(model, x, x[:, 0], price)}
        for name, mask in masks.items():
            policies[name] = decisions(x, useful, mask, price)
        for name, calls in policies.items():
            yield dict(seed=seed, shift=shift, policy=name,
                       **evaluate((x, state, truth, guess), calls, price))


def plot(d):
    paired = d.pivot(index=['seed', 'shift'], columns='policy', values='utility')
    delta = paired.periodic - paired.scattered
    fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(9, 6),
                                      height_ratios=[2, 1], layout='constrained')
    for name, color in [('periodic', '#005d75'), ('scattered', '#c55720'), ('frozen', '#777384')]:
        y = paired[name].groupby('shift').mean()
        top.plot(y.index, y, '.-', label=name.capitalize(), color=color)
    for ax in (top, bottom):
        for start in (1000, 2000, 3000):
            ax.axvspan(start, start + 100, color='#88a6bd', alpha=.19)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=.2)
    top.set_title('When does the hint change?   Shading marks periodic audit batches', loc='left')
    top.legend(ncol=3, frameon=False)
    top.set_ylabel('Mean utility')
    bottom.axhline(0, color='black', lw=.7)
    for _, g in delta.groupby('seed'):
        bottom.scatter(g.index.get_level_values('shift'), g, s=7, alpha=.25, color='#425876')
    delta.groupby('shift').mean().plot(ax=bottom, color='#142f4a', marker='.')
    bottom.set(ylabel='Periodic − scattered', xlabel='Cases before the shift   ·   dots show individual seeds',
               xticks=np.arange(1000, 3101, 200))
    fig.savefig('timing.png', dpi=160)


if __name__ == '__main__':
    data = pd.DataFrame(r for seed in SEEDS for r in trial(seed))
    data.to_csv('timing.csv', index=False)
    plot(data)
