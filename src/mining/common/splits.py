import numpy as np


def chrono_group_split(df, date_col, group_col, fractions=(0.64, 0.16, 0.20)):
    first = df.groupby(group_col)[date_col].min().sort_values(kind="stable")
    groups = first.index.to_numpy()
    n = len(groups)
    a, b = int(n * fractions[0]), int(n * (fractions[0] + fractions[1]))
    sets = [set(groups[:a]), set(groups[a:b]), set(groups[b:])]
    masks = [df[group_col].isin(s).to_numpy() for s in sets]
    assert not (set(df[group_col][masks[0]]) & set(df[group_col][masks[2]]))
    return masks


def subsample(X, y, n, seed):
    if len(y) <= n:
        return X, y
    idx = np.random.default_rng(seed).choice(len(y), n, replace=False)
    return X[idx], y[idx]
