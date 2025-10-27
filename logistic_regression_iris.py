from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import numpy as np


iris = load_iris()
X = iris.data        # Features
y = iris.target      # Labels

#two classes setosa and versicolor
X = X[y != 2]
y = y[y != 2]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=20, stratify=y
)


C_values = np.logspace(-3, 3, 15)
accuracies = []

for C in C_values:
    model = LogisticRegression(C=C, solver='liblinear')
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    accuracies.append(acc)


plt.figure(figsize=(10, 6))
plt.plot(C_values, accuracies, marker='o', linestyle='-', color='blue')
plt.xscale('log')
plt.title('Logistic Regression Accuracy vs. Regularization Strength (C)')
plt.xlabel('Regularization parameter (C)')
plt.ylabel('Accuracy on Test Set')
plt.grid(True)
plt.show()


best_C = C_values[np.argmax(accuracies)]
print(f"Best C value: {best_C:.4f}  -->  Accuracy: {max(accuracies):.3f}")