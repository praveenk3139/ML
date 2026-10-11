
import numpy as np
import pandas as pd

data = pd.read_csv('trainingdata.csv')
concepts = np.array(data.iloc[:, :-1])
target = np.array(data.iloc[:, -1])

def learn(concepts, target):
    S = concepts[0].copy()
    G = [['?' for _ in S] for _ in S]

    for i, h in enumerate(concepts):
        if target[i] == 'Yes':
            for j in range(len(S)):
                if S[j] != h[j]:
                    S[j] = '?'
                    G[j][j] = '?'
        else:
            for j in range(len(S)):
                G[j][j] = S[j] if S[j] != h[j] else '?'

        print("Step", i + 1, "\nS:", S, "\nG:", G)

    G = [g for g in G if g != ['?'] * len(S)]
    return S, G

S, G = learn(concepts, target)
print("Final Specific Hypothesis:", S)
print("Final General Hypothesis:", G)
