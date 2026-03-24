# imports
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

data = load_breast_cancer()

x_feature_matrix = data.data
y_target_vector = data.target

# train decision tree using entropy
x_train, x_test, y_train, y_test = train_test_split(x_feature_matrix, y_target_vector, test_size= 0.20, stratify=y_target_vector, random_state=42)

entropy_data = DecisionTreeClassifier(criterion='entropy', random_state=42)
entropy_data.fit(x_train, y_train)

# predictions and accuracy
train_predictions = entropy_data.predict(x_train)
test_predictions = entropy_data.predict(x_test)

accuracy_train = accuracy_score(y_train, train_predictions)
accuracy_test = accuracy_score(y_test, test_predictions)

print("Training accuracy: ", round(accuracy_train, 4))
print("Test accuracy: ", round(accuracy_test, 4))

'''
1. In the context of decision trees, entropy quantifies how "random" the target classes can be within a particular node.
    It determines how much information is gained by splitting the data on a certain feature. Zero entropy means a perfect 
 split.

2. When training accuracy is higher than test accuracy, it results in overfitting. This happens when the model 
    memorizes the training data rather than learning it, making it less usable to new test data. 
'''