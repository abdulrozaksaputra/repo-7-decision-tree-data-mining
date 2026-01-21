
# Decision Tree Classification: Play Tennis Dataset

## Project Overview
This project demonstrates the use of a Decision Tree classifier to predict the outcome of playing tennis based on weather conditions. It is designed as an academic assignment for a Data Mining course.

## Dataset Description
The dataset (`dataset.csv`) is based on the classic Play Tennis problem. It contains 14 samples with the following columns:
- **Outlook**: Sunny, Overcast, Rainy
- **Temperature**: Hot, Mild, Cool
- **Humidity**: High, Normal
- **Windy**: Yes, No
- **Play**: Play, Don't Play (target variable)

## Decision Tree Method
A Decision Tree is a supervised machine learning algorithm used for classification and regression tasks. It splits the data into branches based on feature values, aiming to maximize information gain (using the entropy criterion in this project). The tree structure makes it easy to interpret the decision-making process.

## Tools Used
- Python 3
- pandas
- numpy
- scikit-learn
- Jupyter Notebook (for interactive analysis)

## How to Run the Program
1. Ensure all required libraries are installed:
	- `pip install pandas numpy scikit-learn`
2. To run the script:
	- Open a terminal in the project directory.
	- Run: `python decisiontree.py`
3. To use the Jupyter Notebook:
	- Open `decisiontree.ipynb` in VS Code or Jupyter Lab/Notebook.
	- Run each cell to see step-by-step results and explanations.

## Purpose
This project is intended for academic purposes as part of a Data Mining assignment. It demonstrates data preprocessing, encoding, model training, and evaluation using a Decision Tree classifier.
