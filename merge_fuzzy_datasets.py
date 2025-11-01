import pandas as pd

# Load datasets
crop_df = pd.read_csv(r"C:\ML Projects\Project-Data\crop.csv")
rain_df = pd.read_csv(r"C:\ML Projects\Project-Data\rainfall.csv")

# Clean up text (convert to lowercase for easier matching)
crop_df["Recommended Zone"] = crop_df["Recommended Zone"].astype(str).str.lower()
rain_df["SUBDIVISION"] = rain_df["SUBDIVISION"].astype(str).str.lower()

# Create an empty list to store merged rows
merged_rows = []

# Loop through rainfall zones and find matching crop zones
for _, rain_row in rain_df.iterrows():
    zone = rain_row["SUBDIVISION"]
    matching_crops = crop_df[crop_df["Recommended Zone"].str.contains(zone, na=False)]
    
    if not matching_crops.empty:
        for _, crop_row in matching_crops.iterrows():
            combined = pd.concat([crop_row, rain_row])
            merged_rows.append(combined)

# Convert to DataFrame
if merged_rows:
    merged_df = pd.DataFrame(merged_rows)
else:
    merged_df = pd.DataFrame()

# Save to CSV
merged_df.to_csv(r"C:\ML Projects\Project-Data\merged_crop_rainfall_fuzzy.csv", index=False)

print("✅ Fuzzy merge complete!")
print("Merged dataset saved as 'merged_crop_rainfall_fuzzy.csv'")
print(f"Total merged rows: {len(merged_df)}")
print("\n🔍 Sample preview:")
print(merged_df.head(10))
