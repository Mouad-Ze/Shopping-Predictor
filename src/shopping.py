import csv
import sys
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix

TEST_SIZE = 0.4  # 40% of data will be used for testing

def main():

    # Check command-line arguments
    if len(sys.argv) != 2:
        sys.exit("Usage: python shopping.py data")

    # Load data from spreadsheet and split into train and test sets
    evidence, labels = load_data(sys.argv[1])
    X_train, X_test, y_train, y_test = train_test_split(
        evidence, labels, test_size=TEST_SIZE
    )

    # Train model and make predictions
    model = train_model(X_train, y_train)
    predictions = model.predict(X_test)
    sensitivity, specificity = evaluate(y_test, predictions)

    # Print results
    print(f"Correct: {(y_test == predictions).sum()}")
    print(f"Incorrect: {(y_test != predictions).sum()}")
    print(f"True Positive Rate: {100 * sensitivity:.2f}%")
    print(f"True Negative Rate: {100 * specificity:.2f}%")


def load_data(filename):
    """
    Load shopping data from CSV file and convert into numerical features and labels.
    
    Args:
        filename: Path to CSV file containing the dataset
        
    Returns:
        tuple: (evidence, labels) where evidence is a list of feature lists 
               and labels is a list of binary outcomes
    """
    evidence = []
    labels = []
    
    # Mapping of month abbreviations to numerical values
    month_mapping = {
        "Jan": 0, "Feb": 1, "Mar": 2, "Apr": 3,
        "May": 4, "June": 5, "Jul": 6, "Aug": 7,
        "Sep": 8, "Oct": 9, "Nov": 10, "Dec": 11
    }
    
    with open(filename) as file:
        reader = csv.reader(file)
        next(reader)  # Skip header row
        
        for row in reader:
            # Convert each row into numerical features
            evidence.append([
                int(row[0]),    # Administrative pages visited
                float(row[1]),  # Administrative duration
                int(row[2]),    # Informational pages visited
                float(row[3]),  # Informational duration
                int(row[4]),    # Product-related pages visited
                float(row[5]),  # Product-related duration
                float(row[6]),  # Bounce rate
                float(row[7]),  # Exit rate
                float(row[8]),  # Page value
                float(row[9]),  # Special day proximity
                month_mapping[row[10]],  # Month converted to number
                int(row[11]),   # Operating system
                int(row[12]),   # Browser
                int(row[13]),   # Region
                int(row[14]),   # Traffic type
                1 if row[15] == "Returning_Visitor" else 0,  # Visitor type
                1 if row[16] == "TRUE" else 0               # Weekend flag
            ])
            
            # Convert TRUE/FALSE to 1/0 for labels
            labels.append(1 if row[17] == "TRUE" else 0)
    
    return evidence, labels

def train_model(evidence, labels):
    """
    Train a k-nearest neighbors classifier with k=1.
    
    Args:
        evidence: List of feature vectors
        labels: List of corresponding labels
        
    Returns:
        KNeighborsClassifier: Trained model
    """
    model = KNeighborsClassifier(n_neighbors=1)
    model.fit(evidence, labels)
    return model

def evaluate(true_labels, predicted_labels):
    """
    Calculate sensitivity and specificity using confusion matrix.
    
    Args:
        true_labels: Actual correct labels
        predicted_labels: Labels predicted by the model
        
    Returns:
        tuple: (sensitivity, specificity) performance metrics
    """
    true_negatives, false_positives, false_negatives, true_positives = confusion_matrix(
        true_labels, predicted_labels
    ).ravel()
    
    sensitivity = true_positives / (true_positives + false_negatives)
    specificity = true_negatives / (true_negatives + false_positives)
    
    return sensitivity, specificity

if __name__ == "__main__":
    main()

