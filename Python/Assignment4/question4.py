from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

data = load_breast_cancer()

x_feature_matrix = data.data
y_target_vector = data.target

x_train, x_test, y_train, y_test = train_test_split(x_feature_matrix, y_target_vector,
                                                    test_size= 0.20, stratify=y_target_vector, random_state=42)

# standardize features
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

# neural network model
nn_model = MLPClassifier(hidden_layer_sizes=(100,), activation='logistic',
                         solver='adam', max_iter=1000, random_state=42)

nn_model.fit(x_train_scaled, y_train)

# prediction and accuracy
y_train_pred= nn_model.predict(x_train_scaled)
y_test_pred= nn_model.predict(x_test_scaled)

train_acc= accuracy_score(y_train, y_train_pred)
test_acc= accuracy_score(y_test, y_test_pred)

print("Training accuracy: ", train_acc)
print("Test accuracy: ", test_acc)

'''
1. Feature scaling is necessary for neural networks because they use gradient-based optimization.
If the features are on a very different scale, the model may start to converge slowly or even get stuck. 

2. an epoch is one complete pass through the entire training dataset. During each pass, the neural network will see all
training examples once and update its weights.
'''