
"""
MERCHANTGUARD - SAMPLE DATA GENERATOR

Creates a small, reproducible sample containing both
fraudulent and legitimate applications.

The sample is for demonstration and review purposes.
It is not intended to represent the original dataset's
exact class distribution.
"""

import pandas as pd
from pathlib import Path

# Define input and output file locations.
source = Path("data/raw/Base.csv")
destination = Path("data/sample/merchantguard_sample.csv")

# Verify that the original dataset exists.
if not source.exists():
    raise FileNotFoundError(f"Dataset not found: {source}")

# Create the sample folder if it does not already exist.
destination.parent.mkdir(parents=True, exist_ok=True)

# Load the original dataset.
df = pd.read_csv(source)

# Select 90 legitimate applications and 10 fraud applications.
# A fixed random_state makes the sample reproducible.
legitimate_sample = df[df["fraud_bool"] == 0].sample(
    n=90,
    random_state=42
)

fraud_sample = df[df["fraud_bool"] == 1].sample(
    n=10,
    random_state=42
)

# Combine both groups and shuffle the records.
sample = pd.concat(
    [legitimate_sample, fraud_sample]
).sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# Save the sample as a CSV file.
sample.to_csv(destination, index=False)

# Display a summary for verification.
print("MerchantGuard sample created successfully!")
print("File:", destination)
print("Rows:", len(sample))
print("Columns:", len(sample.columns))

print("\nTarget distribution:")
print(sample["fraud_bool"].value_counts().sort_index())

print("\nSample generation completed!")
