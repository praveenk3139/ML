import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
msg = pd.read_csv('document.csv', names=['message', 'label'])
print("Total Instances:", len(msg))

Xtrain, Xtest, ytrain, ytest = train_test_split(
    msg.message, msg.label.map({'pos': 1, 'neg': 0}),
    random_state=42
)
cv = CountVectorizer()
Xtrain = cv.fit_transform(Xtrain)
Xtest = cv.transform(Xtest)
model = MultinomialNB()
model.fit(Xtrain, ytrain)
pred = model.predict(Xtest)
print("Accuracy:", accuracy_score(ytest, pred))
print("Recall:", recall_score(ytest, pred))
print("Precision:", precision_score(ytest, pred))
print("Confusion Matrix:\n", confusion_matrix(ytest, pred))
