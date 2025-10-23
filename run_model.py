#!/usr/bin/env python3
"""
Main script to run the shopping behavior prediction model.
This script provides a simple interface to execute the model with the dataset.
"""

import sys
import os

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from shopping import main

if __name__ == "__main__":
    # Set the data file path
    data_file = os.path.join("data", "shopping.csv")
    
    # Check if data file exists
    if not os.path.exists(data_file):
        print(f"Error: Data file not found at {data_file}")
        print("Please ensure the shopping.csv file is in the data/ directory")
        sys.exit(1)
    
    # Set command line arguments for the main function
    sys.argv = ["run_model.py", data_file]
    
    # Run the model
    main()
