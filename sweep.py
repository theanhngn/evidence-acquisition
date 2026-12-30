"""Paired hint sweep. The audit policy learns only from purchased feedback."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from study import simulate, evaluate, COSTS, SEEDS


def fit(x, y):
    return LogisticRegression().fit(x, y)


def purchase(model, x, confidence, cost):
    return model.predict_proba(x)[:, 1] * (1 + (confidence >= .8)) > cost


def audit(x, feedback, cost, size=400):
    # Pay for the first batch, then refit only on these verified calls.
    # Assumes a tool can flag whether it supplied previously missing proof.
    if len(feedback) != size or len(x) < size:
        raise ValueError('Expected exactly one audit batch')
    calls = np.ones(len(x), bool)
    if np.unique(feedback).size == 1:
        calls[size:] = feedback[0]
    else:
        calls[size:] = purchase(fit(x[:size], feedback), x[size:], x[size:, 0], cost)
    return calls


def sweep(seed):
    rng = np.random.default_rng(seed)
    train, state, *_ = simulate(6000, rng, .85)
    models = {name: (cols, fit(train[:, cols], state == 1))
              for name, cols in [('learned', [0, 1]), ('hint', [1]), ('score', [0])]}
    obs, state, truth, guess = simulate(4000, rng, .85)
    u = rng.random(len(state))
    random_order = rng.permutation(len(state))
    for reliability in np.arange(15, 96, 5)/100:
        x = obs.copy()
        x[:, 1] = u < np.where(state == 1, reliability, 1-reliability)
        for cost in COSTS:
            policies = {name: purchase(model, x[:, cols], x[:, 0], cost)
                        for name, (cols, model) in models.items()}
            policies.update(always=np.ones(len(x), bool), never=np.zeros(len(x), bool),
                            threshold=x[:, 0] < .8, oracle=state == 1,
                            audit=audit(x, state[:400] == 1, cost),
                            random=random_order < policies['learned'].sum())
            for name, call in policies.items():
                yield dict(seed=seed, reliability=reliability, cost=cost, policy=name,
                           **evaluate((x, state, truth, guess), call, cost))


if __name__ == '__main__':
    d = pd.DataFrame(row for seed in SEEDS for row in sweep(seed))
    d.to_csv('sweep.csv', index=False)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True, layout='constrained')
    for ax, cost in zip(axes, COSTS):
        for style, method, color in zip(['-','--','-.',':',(0,(4,2,1,2))],['learned','always','audit','random','score'],
                                 ['#0f766e','#dc6236','#4338ca','#9d577d','#6b7280']):
            g = d[(d.cost == cost) & (d.policy == method)].groupby('reliability').utility
            m, sd = g.mean(), g.std()
            ax.plot(m.index, m, label=method, color=color, linestyle=style)
            ax.fill_between(m.index, m-sd, m+sd, alpha=.11, color=color)
        ax.set(title=f'Price per call = {cost}', xlabel='Hint reliability')
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Utility per case')
    axes[2].legend(frameon=False, fontsize=9, loc='center left', bbox_to_anchor=(1, .5))
    axes[1].axvspan(.65,.70,color='#e9ae45',alpha=.2)
    axes[0].text(.5,.07,'Policies overlap near 0.66',ha='center',transform=axes[0].transAxes,fontsize=9)
    fig.savefig('reliability.png', dpi=160)
