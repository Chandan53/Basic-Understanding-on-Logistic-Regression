# Logistic Regression

## Definition
Logistic Regression is a supervised machine learning algorithm used for classification problems. It predicts the probability of an observation belonging to a particular class (0 or 1) using the Sigmoid Function.

## Hypothesis Function

Logistic Regression uses the Sigmoid Function to convert the output into a probability between 0 and 1.

**Formula:**

\[
h_\theta(x)=\frac{1}{1+e^{-\theta^T x}}
\]

## Cost Function

Logistic Regression uses Binary Cross-Entropy (Log Loss) to measure the error between actual and predicted values.

**Formula:**

\[
J(\theta)=-\frac{1}{m}\sum_{i=1}^{m}
[y^{(i)}\log(h_\theta(x^{(i)}))
+(1-y^{(i)})\log(1-h_\theta(x^{(i)}))]
\]

## Python Implementation

1. Load the dataset.
2. Separate X (features) and y (target).
3. Split the dataset into training and testing sets.
4. Create and train the Logistic Regression model.
5. Predict the output.
6. Evaluate using Accuracy and Precision scores.
