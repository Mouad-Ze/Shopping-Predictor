# Dataset Documentation

## Overview

The shopping dataset contains information about online shopping sessions and whether they resulted in a purchase. This dataset is used to train a machine learning model to predict customer purchase behavior.

## Dataset Information

- **Total Records**: 12,330 shopping sessions
- **Features**: 17 attributes per session
- **Target Variable**: Revenue (TRUE/FALSE for purchase)
- **Data Type**: CSV format
- **Source**: Online shopping behavior research

## Feature Descriptions

### Administrative Features
- **Administrative**: Number of administrative pages visited during the session
- **Administrative_Duration**: Total time spent on administrative pages (in seconds)

### Informational Features
- **Informational**: Number of informational pages visited during the session
- **Informational_Duration**: Total time spent on informational pages (in seconds)

### Product-Related Features
- **ProductRelated**: Number of product-related pages visited during the session
- **ProductRelated_Duration**: Total time spent on product-related pages (in seconds)

### Session Quality Metrics
- **BounceRates**: Percentage of single-page sessions (sessions with only one page view)
- **ExitRates**: Percentage of exits from the site
- **PageValues**: Average page value for the session

### Temporal Features
- **SpecialDay**: Proximity to special shopping days (0.0 = not close, 1.0 = very close)
- **Month**: Month of the visit (Jan, Feb, Mar, Apr, May, June, Jul, Aug, Sep, Oct, Nov, Dec)
- **Weekend**: Whether the visit occurred on a weekend (TRUE/FALSE)

### Technical Features
- **OperatingSystems**: Operating system used (coded as integers)
- **Browser**: Browser used (coded as integers)
- **Region**: Geographic region (coded as integers)
- **TrafficType**: Type of traffic source (coded as integers)

### User Behavior Features
- **VisitorType**: Type of visitor (New_Visitor, Returning_Visitor)

### Target Variable
- **Revenue**: Whether the session resulted in a purchase (TRUE/FALSE)

## Data Quality

### Missing Values
- No missing values reported in the dataset

### Data Types
- **Numerical**: Administrative, Administrative_Duration, Informational, Informational_Duration, ProductRelated, ProductRelated_Duration, BounceRates, ExitRates, PageValues, SpecialDay, OperatingSystems, Browser, Region, TrafficType
- **Categorical**: Month, VisitorType, Weekend, Revenue

### Data Distribution
- **Class Imbalance**: The dataset likely has imbalanced classes (more non-purchases than purchases)
- **Feature Ranges**: Different features have different scales and ranges

## Preprocessing Applied

### Categorical Encoding
1. **Month**: Converted from month names to integers (0-11)
   - Jan → 0, Feb → 1, Mar → 2, ..., Dec → 11

2. **VisitorType**: Converted to binary
   - Returning_Visitor → 1, New_Visitor → 0

3. **Weekend**: Converted to binary
   - TRUE → 1, FALSE → 0

4. **Revenue**: Converted to binary
   - TRUE → 1, FALSE → 0

### Feature Engineering
- All features are converted to numerical format for machine learning
- No additional feature engineering is applied in the current implementation

## Data Split

- **Training Set**: 60% of the data (approximately 7,398 samples)
- **Test Set**: 40% of the data (approximately 4,932 samples)
- **Split Method**: Random split using scikit-learn's train_test_split

## Usage in Model

The dataset is used to:
1. Train a k-Nearest Neighbors classifier
2. Evaluate model performance on unseen data
3. Calculate sensitivity and specificity metrics

## Data Privacy and Ethics

- The dataset appears to be anonymized
- No personally identifiable information is included
- Suitable for research and educational purposes
- Follows standard data science practices for customer behavior analysis
