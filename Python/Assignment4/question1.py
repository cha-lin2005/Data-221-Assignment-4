# imports
from sklearn.datasets import load_breast_cancer
import numpy as np

data = load_breast_cancer()

x_feature_matrix = data.data
y_target_vector = data.target

# report shape of x and y: this shows how many rows and columns we are working with.
print("The shape of x: ", x_feature_matrix.shape)
print("The shape of y: ", y_target_vector.shape)

# report the number of samples belonging to each class
unique, counts = np.unique(y_target_vector, return_counts=True)
class_counts = dict(zip(data.target_names, counts))

print("\nThe Number of samples per class: ")
for label, count in class_counts.items():
    print(f"{label}: {int(count)}")

'''
1. Dataset is balanced or imbalanced?
    The dataset is slightly imbalanced because there's more benign samples, although the difference isn't
    too big between 212 and 357, therefore making it extremely imbalanced.
2. Why is class balance is an important consideration for classification models?
    Class is important to consider for classification models as machine learning models tend to become biased
    towards the majority class. The machine may also become lazy, and rather than learning it may just end up predicting
    the majority class which may become dangerous especially when used in medical settings. 
'''