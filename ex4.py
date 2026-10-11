# import necessary libraries
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
data = pd.read_csv('tennisdata.csv')
print("The first 5 values of data is :\n", data.head())
X = data.iloc[:, :-1]
print("\nThe First 5 values of train data is\n", X.head())
y = data.iloc[:, -1]
print("\nThe first 5 values of Train output is\n", y.head())
for col in X.columns:
    X[col] = LabelEncoder().fit_transform(X[col])
print("\nNow the Train data is :\n", X.head())
y = LabelEncoder().fit_transform(y)
print("\nNow the Train output is\n", y)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20)
classifier = GaussianNB()
classifier.fit(X_train, y_train)
print("Accuracy is:", accuracy_score(classifier.predict(X_test), y_test))