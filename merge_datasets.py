import pandas as pd

# Load both datasets
crop_df = pd.read_csv(r"C:\ML Projects\Project-Data\crop.csv")
rain_df = pd.read_csv(r"C:\ML Projects\Project-Data\rainfall.csv")

# Merge using the region column
merged_df = pd.merge(crop_df, rain_df, left_on='Recommended Zone', right_on='SUBDIVISION', how='inner')

# Show merged data
print("✅ Merged data preview:")
print(merged_df.head())

# Save merged dataset
merged_df.to_csv(r"C:\ML Projects\Project-Data\merged_crop_rainfall.csv", index=False)
print("\n✅ Merged dataset saved as 'merged_crop_rainfall.csv'")
