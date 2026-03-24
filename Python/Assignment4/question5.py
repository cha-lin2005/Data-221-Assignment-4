from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import confusion_matrix
from sklearn.datasets import load_breast_cancer

data = load_breast_cancer()

x_feature_matrix = data.data
y_target_vector = data.target

x_train, x_test, y_train, y_test = train_test_split(x_feature_matrix, y_target_vector,
                                                    test_size= 0.20, stratify=y_target_vector, random_state=42)

# standardize again
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

# re train the decision tree with constraints
entropy_data = DecisionTreeClassifier(criterion='entropy', random_state=42, max_depth=4)
entropy_data.fit(x_train, y_train)

# grab and retrain the same neural network from q4
nn_model = MLPClassifier(hidden_layer_sizes=(100,), activation='logistic',
                         solver='adam', max_iter=1000, random_state=42)

nn_model.fit(x_train_scaled, y_train)

# predictions
y_pred_dt = entropy_data.predict(x_test)
y_pred_nn = nn_model.predict(x_test_scaled)

# now compute the confusion matrices
cm_dt = confusion_matrix(y_test, y_pred_dt)
print("\nConfusion Matrix - Constrained Decision Tree:")
print(cm_dt)

cm_nn = confusion_matrix(y_test, y_pred_nn)
print("\nConfusion Matrix - Neural Network:")
print(cm_nn)

'''
1. for this task i would choose the neural network because it usually gives higher accuracy and is able to 
    capture more complex patterns in the data.
    advantages: highly capable of capturing complex, non-linear relationships
    between features, usually leading to superior accuracy and generalization.
    disadvantages: Acts as a "black box." It is very difficult to interpret exactly
    how the model combines the 30 features to arrive at its final prediction.
    
    for decision trees:
    advantage: its easier to interpret  and you can easily see the exact threshold and feature used at every split.
    disadvantage: usually gives a lower predictive accuracy on complex, non-linear datasets compared to more advanced models.
'''

