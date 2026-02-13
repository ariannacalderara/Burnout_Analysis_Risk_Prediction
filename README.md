# Burnout Analysis
This repository contains a comprehensive data science project that investigates the psychological impact of remote work. The primary goal is to predict Burnout Scores based on various employee metrics using both standard machine learning libraries and a custom "from-scratch" implementation of a Neural Network.
The transition to remote work post-COVID-19 has introduced new challenges regarding work-life balance and mental health. This project utilizes a dataset of 1,800 records to identify triggers for burnout and provides a predictive framework to assess risk levels.

## Dataset
The analysis uses the "Work from Home Burnout Dataset" (sourced from Kaggle).
- Features: Includes variables such as work hours, stress levels, physical activity, and social connection
- Target: burnout_score (Continuous value representing the level of exhaustion).

## Techniques & Methodology
Data Preprocessing
- Categorical Encoding: Transformation of non-numeric features (like day_type) into machine-readable formats
- Feature Scaling: Applied StandardScaler to ensure the neural network gradients remain stable and that features with larger ranges do not dominate the model
- Data Splitting: 80/20 Train-Test split to ensure unbiased evaluation

## Connectionist Approach (Custom Neural Network)
A key highlight of this project is the Pure Python/NumPy Implementation of a two-layer Feed-Forward Neural Network. The architecture comprises: 
- Input Layer: Matches the number of features in the dataset
- Hidden Layer: 16 units with Sigmoid activation functions
- Output Layer: 1 unit for regression (burnout score prediction)

Optimization: Implemented manual Backpropagation using Mean Squared Error (MSE) gradients and weight updates via Gradient Descent
Initialization: Weights are initialized using a scaled normal distribution to prevent signal saturation in the Sigmoid layers

## Comparative Machine Learning
To benchmark the performance of the custom Neural Network, three standard Scikit-Learn models were also trained and evaluated:
- Linear Regression (Baseline)
- Random Forest Regressor (Ensemble Learning)
- Gradient Boosting Regressor (Boosting)

## Results & Insights
- Accuracy: The model achieves high accuracy (approx. 96%), primarily due to its excellence in predicting "Low" and "Medium" burnout cases
- Challenges: The classification report highlights a "Blind Spot" for the "High" burnout category due to extreme class imbalance in the original dataset
- Conclusion: While the neural network is highly effective for general screening, future iterations would require techniques like SMOTE or weighted loss functions to improve sensitivity to high-risk individuals.

## How to Use
To run this analysis locally, ensure you have a Python environment with the following dependencies:
- Requirements: pip install numpy pandas seaborn matplotlib scikit-learn
