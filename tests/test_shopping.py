"""
Unit tests for the shopping behavior prediction model.
"""

import unittest
import sys
import os
import tempfile
import csv

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from shopping import load_data, train_model, evaluate


class TestShoppingPrediction(unittest.TestCase):
    """Test cases for shopping prediction functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Create a temporary CSV file with sample data
        self.temp_file = tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False)
        self.temp_file.write(
            "Administrative,Administrative_Duration,Informational,Informational_Duration,"
            "ProductRelated,ProductRelated_Duration,BounceRates,ExitRates,PageValues,"
            "SpecialDay,Month,OperatingSystems,Browser,Region,TrafficType,VisitorType,Weekend,Revenue\n"
            "0,0,0,0,1,0,0.2,0.2,0,0,Feb,1,1,1,1,Returning_Visitor,FALSE,FALSE\n"
            "1,10,0,0,2,5,0.1,0.1,10,0,Mar,2,2,2,2,New_Visitor,TRUE,TRUE\n"
        )
        self.temp_file.close()
    
    def tearDown(self):
        """Clean up test fixtures."""
        os.unlink(self.temp_file.name)
    
    def test_load_data(self):
        """Test data loading functionality."""
        evidence, labels = load_data(self.temp_file.name)
        
        # Check that we have the expected number of samples
        self.assertEqual(len(evidence), 2)
        self.assertEqual(len(labels), 2)
        
        # Check that evidence contains numerical features
        self.assertEqual(len(evidence[0]), 17)  # 17 features
        self.assertIsInstance(evidence[0][0], int)  # Administrative should be int
        self.assertIsInstance(evidence[0][1], float)  # Duration should be float
        
        # Check that labels are binary
        self.assertIn(labels[0], [0, 1])
        self.assertIn(labels[1], [0, 1])
    
    def test_train_model(self):
        """Test model training functionality."""
        evidence = [[0, 0, 0, 0, 1, 0, 0.2, 0.2, 0, 0, 1, 1, 1, 1, 1, 1, 0],
                   [1, 10, 0, 0, 2, 5, 0.1, 0.1, 10, 0, 2, 2, 2, 2, 2, 0, 1]]
        labels = [0, 1]
        
        model = train_model(evidence, labels)
        
        # Check that model is trained
        self.assertIsNotNone(model)
        self.assertEqual(model.n_neighbors, 1)
    
    def test_evaluate(self):
        """Test evaluation functionality."""
        true_labels = [0, 1, 0, 1]
        predicted_labels = [0, 1, 1, 1]
        
        sensitivity, specificity = evaluate(true_labels, predicted_labels)
        
        # Check that metrics are between 0 and 1
        self.assertGreaterEqual(sensitivity, 0)
        self.assertLessEqual(sensitivity, 1)
        self.assertGreaterEqual(specificity, 0)
        self.assertLessEqual(specificity, 1)


if __name__ == '__main__':
    unittest.main()
