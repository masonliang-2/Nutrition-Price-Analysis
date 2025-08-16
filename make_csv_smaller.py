import pandas as pd

# Load full dataset
df = pd.read_csv("hammer-5-csv/hammer-4-raw.csv")

# Take first 10 rows
df_small = df.head(10)

# Save to new file
df_small.to_csv("hammer-5-csv/hammer-4-raw-small.csv", index=False)