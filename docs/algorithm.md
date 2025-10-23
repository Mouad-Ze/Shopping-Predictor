# Algorithm Documentation

## Overview

This project implements a k-Nearest Neighbors (k-NN) classifier to predict customer purchase behavior based on website browsing patterns.

## Algorithm Details

### k-Nearest Neighbors (k-NN)

The k-NN algorithm is a non-parametric, lazy learning algorithm used for classification and regression. In this implementation, we use k=1, meaning we find the single nearest neighbor for each prediction.

#### How it works:

1. **Training Phase**: 
   - Store all training examples with their labels
   - No explicit model building occurs

2. **Prediction Phase**:
   - For each test instance, calculate distance to all training instances
   - Find the k nearest neighbors (k=1 in our case)
   - Use the label of the nearest neighbor as the prediction

#### Distance Metric:
- Uses Euclidean distance by default in scikit-learn's KNeighborsClassifier
- Formula: √(Σ(xi - yi)²) where xi and yi are feature values

### Feature Engineering

The algorithm processes 17 features from the shopping dataset:

1. **Administrative**: Number of administrative pages visited (integer)
2. **Administrative_Duration**: Time spent on administrative pages (float)
3. **Informational**: Number of informational pages visited (integer)
4. **Informational_Duration**: Time spent on informational pages (float)
5. **ProductRelated**: Number of product-related pages visited (integer)
6. **ProductRelated_Duration**: Time spent on product-related pages (float)
7. **BounceRates**: Percentage of single-page sessions (float)
8. **ExitRates**: Percentage of exits from the site (float)
9. **PageValues**: Average page value for the session (float)
10. **SpecialDay**: Proximity to special shopping days (float)
11. **Month**: Month of the visit (converted to integer 0-11)
12. **OperatingSystems**: Operating system used (integer)
13. **Browser**: Browser used (integer)
14. **Region**: Geographic region (integer)
15. **TrafficType**: Type of traffic source (integer)
16. **VisitorType**: New or returning visitor (binary: 0/1)
17. **Weekend**: Whether the visit occurred on a weekend (binary: 0/1)

### Data Preprocessing

1. **Categorical to Numerical Conversion**:
   - Month names (Jan, Feb, etc.) → integers (0, 1, 2, etc.)
   - VisitorType (New_Visitor, Returning_Visitor) → binary (0, 1)
   - Weekend (TRUE, FALSE) → binary (1, 0)

2. **Feature Scaling**:
   - No explicit scaling is applied in this implementation
   - k-NN is sensitive to feature scales, so this could be improved

### Performance Metrics

#### Sensitivity (True Positive Rate)
- Measures the proportion of actual purchases correctly identified
- Formula: TP / (TP + FN)
- Higher values indicate better detection of purchasers

#### Specificity (True Negative Rate)
- Measures the proportion of non-purchases correctly identified
- Formula: TN / (TN + FP)
- Higher values indicate better detection of non-purchasers

### Advantages of k-NN

1. **Simple to understand and implement**
2. **No assumptions about data distribution**
3. **Works well with non-linear decision boundaries**
4. **Can handle multi-class problems naturally**

### Disadvantages of k-NN

1. **Computationally expensive for large datasets**
2. **Sensitive to irrelevant features**
3. **Sensitive to feature scaling**
4. **Memory intensive (stores all training data)**

### Potential Improvements

1. **Feature Scaling**: Apply standardization or normalization
2. **Feature Selection**: Remove irrelevant or redundant features
3. **Cross-validation**: Use k-fold CV for better model evaluation
4. **Hyperparameter Tuning**: Experiment with different k values
5. **Distance Metrics**: Try different distance measures (Manhattan, Minkowski)
6. **Ensemble Methods**: Combine multiple k-NN models with different parameters
