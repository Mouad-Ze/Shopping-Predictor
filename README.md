# Shopping Behavior Prediction

A machine learning project that predicts whether a website visitor will make a purchase based on their browsing behavior and session characteristics.

## Overview

This project uses a k-nearest neighbors (k-NN) classifier to predict customer purchase behavior on an e-commerce website. The model analyzes various features such as page visit patterns, session duration, traffic sources, and user demographics to determine the likelihood of a purchase.

## Features

- **Data Processing**: Converts categorical data (months, visitor types) into numerical features
- **Machine Learning**: Implements k-NN classifier with k=1 for purchase prediction
- **Performance Metrics**: Calculates sensitivity and specificity for model evaluation
- **Clean Architecture**: Well-documented code with clear separation of concerns

## Dataset

The dataset contains 12,330 shopping sessions with the following features:

- **Administrative**: Number of administrative pages visited
- **Administrative_Duration**: Time spent on administrative pages
- **Informational**: Number of informational pages visited  
- **Informational_Duration**: Time spent on informational pages
- **ProductRelated**: Number of product-related pages visited
- **ProductRelated_Duration**: Time spent on product-related pages
- **BounceRates**: Percentage of single-page sessions
- **ExitRates**: Percentage of exits from the site
- **PageValues**: Average page value for the session
- **SpecialDay**: Proximity to special shopping days
- **Month**: Month of the visit
- **OperatingSystems**: Operating system used
- **Browser**: Browser used
- **Region**: Geographic region
- **TrafficType**: Type of traffic source
- **VisitorType**: New or returning visitor
- **Weekend**: Whether the visit occurred on a weekend
- **Revenue**: Target variable (TRUE/FALSE for purchase)

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd shopping
```

2. Install the required dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Quick Start

Run the prediction model using the provided script:

```bash
python run_model.py
```

### Alternative Usage

You can also run the model directly:

```bash
python src/shopping.py data/shopping.csv
```

The script will:
1. Load and preprocess the data from the CSV file
2. Split the data into training (60%) and testing (40%) sets
3. Train a k-NN classifier with k=1
4. Make predictions on the test set
5. Display performance metrics including:
   - Number of correct and incorrect predictions
   - True Positive Rate (Sensitivity)
   - True Negative Rate (Specificity)

## Example Output

```
Correct: 1234
Incorrect: 456
True Positive Rate: 85.23%
True Negative Rate: 92.15%
```

## Project Structure

```
shopping/
├── README.md              # Project documentation
├── requirements.txt       # Python dependencies
├── .gitignore            # Git ignore file
├── run_model.py          # Main execution script
├── data/                 # Dataset directory
│   └── shopping.csv      # Shopping behavior dataset
├── src/                  # Source code directory
│   ├── __init__.py       # Package initialization
│   └── shopping.py       # Main prediction script
├── tests/                # Test directory
│   ├── __init__.py       # Test package initialization
│   └── test_shopping.py  # Unit tests
└── docs/                 # Documentation directory
    ├── algorithm.md      # Algorithm documentation
    └── dataset.md        # Dataset documentation
```

## Dependencies

- Python 3.6+
- scikit-learn
- numpy
- pandas
- csv (built-in)
- sys (built-in)

## Testing

Run the test suite to verify the implementation:

```bash
python -m pytest tests/
```

Or run tests with verbose output:

```bash
python -m pytest tests/ -v
```

## Algorithm Details

The project uses a **k-Nearest Neighbors (k-NN)** classifier with k=1:

- **Training**: Stores all training examples
- **Prediction**: For each test instance, finds the single nearest neighbor in the training set
- **Classification**: Uses the label of the nearest neighbor as the prediction

## Performance Metrics

- **Sensitivity (True Positive Rate)**: Proportion of actual purchases correctly identified
- **Specificity (True Negative Rate)**: Proportion of non-purchases correctly identified
- **Accuracy**: Overall proportion of correct predictions

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is open source and available under the [MIT License](LICENSE).

## Acknowledgments

- Dataset sourced from online shopping behavior research
- Built with scikit-learn machine learning library
- Inspired by e-commerce analytics and customer behavior prediction
