# Title: CS471_Assignment4
# Author: Marie Bethell
# Date: 9/27/2025
# Description: Decision Tree

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn import tree
import matplotlib.pyplot as plt

data = load_iris()

# Create two subplots for hyperparameters
fig, axs = plt.subplots(1, 2, figsize=(8, 6))

# Split data into main and testing set
features_main, features_test, labels_main, labels_test = train_test_split(data['data'], data['target'], test_size=0.2, random_state=42)

# Split main set into training and validation set
features_train, features_validation, labels_train, labels_validation = train_test_split(features_main, labels_main, test_size = 0.2, random_state=42)

# Fit a decision tree to the training set 
clf = tree.DecisionTreeClassifier()
clf = clf.fit(features_train, labels_train)

# Predict validation set
predictions_validation = clf.predict(features_validation)

# Compare predictions with actual values
accurate_predictions = 0
for predicted_value, actual_value in zip(predictions_validation, labels_validation):
    if predicted_value == actual_value:
        accurate_predictions += 1

# Find overall accuracy of model on validation data
accuracy_validation = accurate_predictions / len(labels_validation)

print("Model accuracy on validation set without hyperparameter tuning:")
print(f"{accuracy_validation:0.2f}")

# Test different max depth values 
max_depth = 1
x_max_depths = []

y_accuracies = []

while (max_depth <= 100):
    clf = tree.DecisionTreeClassifier(max_depth=max_depth)
    clf = clf.fit(features_train, labels_train)

    # Predict validation set
    predictions_validation = clf.predict(features_validation)

    # Compare predictions with actual values
    accurate_predictions = 0
    for predicted_value, actual_value in zip(predictions_validation, labels_validation):
        if predicted_value == actual_value:
            accurate_predictions += 1

    # Find overall accuracy of model on validation data
    accuracy_validation = accurate_predictions / len(labels_validation)

    x_max_depths.append(max_depth)
    y_accuracies.append(accuracy_validation)

    max_depth += 1

# Plot max_depth vs accuracy 
axs[0].plot(x_max_depths, y_accuracies)

min_samples_split = 2
x_min_samples_split = []

y_accuracies = []

while (min_samples_split <= 100):
    clf = tree.DecisionTreeClassifier(min_samples_split=min_samples_split)
    clf = clf.fit(features_train, labels_train)

    # Predict validation set
    predictions_validation = clf.predict(features_validation)

    # Compare predictions with actual values
    accurate_predictions = 0
    for predicted_value, actual_value in zip(predictions_validation, labels_validation):
        if predicted_value == actual_value:
            accurate_predictions += 1

    # Find overall accuracy of model on validation data
    accuracy_validation = accurate_predictions / len(labels_validation)
    x_min_samples_split.append(min_samples_split)
    y_accuracies.append(accuracy_validation)

    min_samples_split += 1

# Plot min_samples_split vs accuracy
axs[1].plot(x_min_samples_split, y_accuracies)

# Create new model and train on optimal hyper parameters (in this case, we choose max_depth to be 3 and min_samples_split to be 2)
clf = tree.DecisionTreeClassifier(max_depth = 3, min_samples_split=2)
clf = clf.fit(features_train, labels_train)

# Test on test data
predictions_test = clf.predict(features_test)
print("Prediction Test Set")
print(predictions_test)

print("Actual Test Set")
print(labels_test)

# Compare predictions with actual values
accurate_predictions = 0

names = ["Iris Setosa", "Iris Versicolour", "Iris Virginica"]
for predicted_value, actual_value in zip(predictions_test, labels_test):
    print(f"Predicted: {names[predicted_value]}, Actual: {names[actual_value]}")
    if predicted_value == actual_value:
        print("True")
        accurate_predictions += 1
    else:
        print("False")

# Find overall accuracy of model on validation data
accuracy_test = accurate_predictions / len(labels_test)
x_min_samples_split.append(min_samples_split)
y_accuracies.append(accuracy_test)

print(f"{accuracy_test:.2f}")

plt.show()