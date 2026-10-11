
import numpy as np
import pandas as pd

data = pd.read_csv('trainingdata.csv')
X = np.array(data.iloc[:, :-1])
y = np.array(data.iloc[:, -1])

s = X[0].copy()
g = [["?"] * len(s) for _ in s]

for i, h in enumerate(X):
    for x in range(len(s)):
        if y[i] == "Yes":
            if h[x] != s[x]:
                s[x] = '?'
                g[x][x] = '?'
        else:
            g[x][x] = s[x] if h[x] != s[x] else '?'

g = [r for r in g if r != ['?'] * len(s)]

print("Final Specific_h:", s, sep="\n")
print("Final General_h:", g, sep="\n")
