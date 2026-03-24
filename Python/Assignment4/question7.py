import numpy as np
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import fashion_mnist

(x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()

# normalize pixel values to be between 0 and 1
x_train = x_train / 255.0
x_test = x_test / 255.0

# reshape to include the channel dimension
x_train = x_train.reshape((-1, 28, 28, 1))
x_test = x_test.reshape((-1, 28, 28, 1))

# build the CNN model
cnn_model = models.Sequential([
    # convolutional layer learns local patterns/features
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),

    # MaxPooling reduces spatial dimensions
    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),
    layers.Dense(64, activation='relu'),

    # output layer for 10 classes
    layers.Dense(10, activation='softmax')
])

# compile the model
cnn_model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

cnn_model.fit(x_train, y_train, epochs=15, validation_split=0.1)

# 6. Report test accuracy
test_loss, test_acc = cnn_model.evaluate(x_test, y_test, verbose=2)
print("\nFinal Test Accuracy:", test_acc)

# predictions
y_pred_probs = cnn_model.predict(x_test)
y_pred = np.argmax(y_pred_probs, axis=1)

# confusion matrix
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:\n", cm)

# showing misclassified indices
misclassified = np.where(y_pred != y_test)[0]

# class names (Fashion MNIST labels)
class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

# showing misclassified images
plt.figure(figsize=(10, 4))

for i in range(3):
    idx = misclassified[i]

    plt.subplot(1, 3, i + 1)
    plt.imshow(x_test[idx].reshape(28, 28), cmap='gray')
    plt.title(f"True: {class_names[y_test[idx]]}\nPred: {class_names[y_pred[idx]]}")
    plt.axis('off')

plt.show()

'''
1. a common misclassification is that visually similar items, like t-shirts and sweaters or sneakers and boots can be 
    confusing. This happens because these classes have similar shapes and textures.

2. one way to improve performance is to use a better and deeper CNN with a more convolutional layer 
    so the model can learn more detailed characteristics. another way to improve is to include data augmentation or 
    to train for more epochs.
'''