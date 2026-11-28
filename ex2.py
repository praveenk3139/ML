import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder

data = pd.read_csv("tennisdata.csv")

X = data.iloc[:, :-1]
y = data.iloc[:, -1]

X = X.apply(LabelEncoder().fit_transform)
y = LabelEncoder().fit_transform(y)

model = DecisionTreeClassifier(criterion="entropy")
model.fit(X, y)

print("Accuracy:", model.score(X, y))
print("Prediction:", model.predict(X.iloc[[0]]))
