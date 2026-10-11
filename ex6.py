import pandas as pd
import numpy as np
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.estimators import MaximumLikelihoodEstimator
from pgmpy.inference import VariableElimination
np.random.seed(42)
n = 1000
data = pd.DataFrame({
    "Fever": np.random.choice([0, 1], n, p=[0.3, 0.7]),
    "Cough": np.random.choice([0, 1], n, p=[0.4, 0.6]),
    "Fatigue": np.random.choice([0, 1], n, p=[0.5, 0.5]),
    "Travel_History": np.random.choice([0, 1], n, p=[0.8, 0.2])
})
data["COVID19"] = (
    data["Fever"] & data["Cough"] &
    (data["Travel_History"] | data["Fatigue"])
).astype(int)

data.to_csv("covid19_dataset.csv", index=False)

model = DiscreteBayesianNetwork([
    ("Fever", "COVID19"),
    ("Cough", "COVID19"),
    ("Fatigue", "COVID19"),
    ("Travel_History", "COVID19")
])
model.fit(data)
print("Network Structure:", list(model.edges()))
inference = VariableElimination(model)
result = inference.query(
    variables=["COVID19"],
    evidence={
        "Fever": 1,
        "Cough": 1,
        "Travel_History": 1
    }
)
print("COVID-19 Probability:\n", result)