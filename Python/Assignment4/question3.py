from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import numpy as np

data = load_breast_cancer()

x_feature_matrix = data.data
y_target_vector = data.target

x_train, x_test, y_train, y_test = train_test_split(x_feature_matrix, y_target_vector, test_size= 0.20, stratify=y_target_vector, random_state=42)

entropy_data = DecisionTreeClassifier(criterion='entropy', random_state=42, max_depth=4)
entropy_data.fit(x_train, y_train)

# predictions and accuracy
train_predictions = entropy_data.predict(x_train)
test_predictions = entropy_data.predict(x_test)

accuracy_train = accuracy_score(y_train, train_predictions)
accuracy_test = accuracy_score(y_test, test_predictions)

print("Constrained training accuracy: ", round(accuracy_train, 4))
print("Constrained test accuracy: ", round(accuracy_test, 4))

# feature importance
importance = entropy_data.feature_importances_
feature_names = data.feature_names

top5_indices = np.argsort(importance)[::-1][:5]

print("Top 5 Important Features: ")
for i in top5_indices:
    print(f"{feature_names[i]}: {importance[i]:.4f}")

'''
1. Controlling model complexity affects overfitting
    Decision trees with no constraints can easily lead to overfitting due to memorizing the data. Setting a constraint
    won't be able to memorize training data easily so it will be forced to learn more general-like patterns. This would
    lead to lower training accuracy in exchange for a more stable test accuracy. 
    
2. Feature importance contributes to the interpretability of decision trees.
    Feature importance acts like a guide, and shows us which specific variables the model relied on the most to make the
    splits. Instead of treating the model like a black box, it lets data scientists to understand the logic behind the 
    predictions and verify that the model is making decisions based on medically relevant features.
'''