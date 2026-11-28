
import pandas as pd
import numpy as np

data = pd.read_csv("trainingdata.csv")
X = np.array(data.iloc[:, :-1])
y = np.array(data.iloc[:, -1])

S = X[0].copy()
G = [['?' for _ in S] for _ in S]

for i, h in enumerate(X):
    if y[i] == "Yes":
        for j in range(len(S)):
            if S[j] != h[j]:
                S[j] = '?'
                G[j][j] = '?'
    else:
        for j in range(len(S)):
            if S[j] != h[j]:
                G[j][j] = S[j]
            else:
                G[j][j] = '?'

print("Specific:", S)
print("General:", G)
