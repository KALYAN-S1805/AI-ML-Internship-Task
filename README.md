# AI/ML Tasks

## Project Structure

```text
.
├── task1_iris_classification.py      # Task 1: Iris Flower Classification
├── task2_house_price_prediction.py   # Task 2: House Price Prediction
└── README.md                         # Documentation
```

## Prerequisites & Setup

Make sure you have **Python 3.8+** installed. Install the required libraries using `pip`:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

---

## Task 1: Iris Flower Classification

* **File:** `task1_iris_classification.py`
* **Objective:** Classify iris flowers into three species (*Setosa*, *Versicolor*, *Virginica*) based on sepal and petal measurements.
* **Dataset:** Built-in Iris dataset from `scikit-learn`.
* **Workflow:**
  1. Load the dataset and visualize feature relationships with a pairplot.
  2. Split the data into training (80%) and testing (20%) sets.
  3. Train a **Logistic Regression** classifier.
  4. Evaluate using accuracy score, classification report, and a confusion matrix heatmap.
* **Run Command:**
  ```bash
  python task1_iris_classification.py
  ```

---

## Task 2: House Price Prediction

* **File:** `task2_house_price_prediction.py`
* **Objective:** Predict median house prices based on numeric housing features.
* **Dataset:** California Housing dataset from `scikit-learn`.
* **Workflow:**
  1. Load the dataset, check for missing values, and plot the target price distribution.
  2. Split the data into training (80%) and testing (20%) sets.
  3. Normalize features using `StandardScaler`.
  4. Train a **Linear Regression** model.
  5. Evaluate using Mean Squared Error (MSE), Root Mean Squared Error (RMSE), $R^2$ score, and an Actual vs. Predicted scatter plot.
* **Run Command:**
  ```bash
  python task2_house_price_prediction.py
  ```
  *(Note: Requires an active internet connection on the first run to fetch the dataset via `scikit-learn`.)*
