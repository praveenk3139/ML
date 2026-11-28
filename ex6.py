
import pandas as pd
import numpy as np
from pgmpy.models import BayesianNetwork
from pgmpy.estimators import MaximumLikelihoodEstimator
from pgmpy.inference import VariableElimination

np.random.seed(42)
n = 1000

data = pd.DataFrame({
    "Fever": np.random.randint(0, 2, n),
    "Cough": np.random.randint(0, 2, n),
    "Fatigue": np.random.randint(0, 2, n),
    "Travel": np.random.randint(0, 2, n)
})

data["COVID"] = (
    data["Fever"] & data["Cough"] &
    (data["Travel"] | data["Fatigue"])
).astype(int)

model = BayesianNetwork([
    ("Fever", "COVID"), ("Cough", "COVID"),
    ("Fatigue", "COVID"), ("Travel", "COVID")
])

model.fit(data, estimator=MaximumLikelihoodEstimator)

infer = VariableElimination(model)
result = infer.query(
    ["COVID"], evidence={"Fever": 1, "Cough": 1, "Travel": 1}
)

print(result)
