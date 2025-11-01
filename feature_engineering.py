import pandas as pd

# Load cleaned data
df = pd.read_csv(r"C:\ML Projects\Project-Data\cleaned_crop_rainfall.csv")

print("✅ Loaded Cleaned Dataset")
print("Data Shape:", df.shape)

# Ensure rainfall columns exist
rainfall_cols = ['JAN','FEB','MAR','APR','MAY','JUN','JUL','AUG','SEP','OCT','NOV','DEC','ANNUAL','JF','MAM','JJAS','OND']
available_rain_cols = [col for col in rainfall_cols if col in df.columns]

# 1. Calculate average annual rainfall per crop zone
rainfall_summary = (
    df.groupby(['Crop', 'SUBDIVISION'])[available_rain_cols]
    .mean()
    .reset_index()
)

print("\n📊 Average Rainfall Summary:")
print(rainfall_summary.head(10))

# 2. Merge back rainfall summary with main dataset (optional for ML)
df_merged = df.merge(rainfall_summary, on=['Crop', 'SUBDIVISION'], suffixes=('', '_avg'))

# 3. Save feature-engineered dataset
output_path = r"C:\ML Projects\Project-Data\feature_engineered_crop_rainfall.csv"
df_merged.to_csv(output_path, index=False)

print("\n✅ Feature engineering completed successfully!")
print(f"💾 File saved as: {output_path}")
print("📊 Final Data Shape:", df_merged.shape)
