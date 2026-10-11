import pandas as pd
import numpy as np

df = pd.read_csv("tennisdata.csv", dtype=str)

def H(y):
    p = y.value_counts(normalize=True)
    return -(p * np.log2(p)).sum()

def id3(d, lvl=0):
    t = d.columns[-1]

    if d[t].nunique() == 1:
        print("  " * lvl, f"b'{d[t].iloc[0]}'")
        return

    a = max(
        d.columns[:-1],
        key=lambda c: -sum(
            len(g) / len(d) * H(g[t])
            for _, g in d.groupby(c)
        )
    )

    print("  " * lvl, a)

    for v, g in d.groupby(a):
        print("  " * (lvl + 1), v if lvl == 0 else f"b'{v}'")
        id3(g.drop(columns=a), lvl + 2)

id3(df)
