data = pd.read_csv('dataset.csv')
y = data['label']
y_pred = clf.predict(X_test)

# Decision Tree Classification for Play Tennis Dataset
# Author: [Your Name]
# Description: Complete Decision Tree classification program for Data Mining assignment

# 1. Import required libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 2. Load and display the dataset
data = pd.read_csv('dataset.csv')
print("\nDataset:")
print(data)

# 3. Separate features (X) and target (y)
X = data.drop('Play', axis=1)
y = data['Play']

# 4. Encode all categorical features using LabelEncoder
le_X = X.apply(LabelEncoder().fit_transform)
le_y = LabelEncoder().fit_transform(y)

# 5. Split data into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(le_X, le_y, test_size=0.2, random_state=42)

# 6. Train a Decision Tree Classifier using entropy criterion
clf = DecisionTreeClassifier(criterion='entropy', random_state=42)
clf.fit(X_train, y_train)

# 7. Predict the test data
y_pred = clf.predict(X_test)

# 8. Display accuracy score
accuracy = accuracy_score(y_test, y_pred)
print(f"\nAccuracy: {accuracy:.2f}")

# 9. Print confusion matrix and classification report
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=LabelEncoder().fit(y).classes_))

# 10. End of program
