import pandas as pd

# Load the merged dataset
df = pd.read_csv(r"C:\ML Projects\Project-Data\merged_crop_rainfall_fuzzy.csv")

print("✅ Original Data Shape:", df.shape)

# 1. Drop unnecessary or unnamed columns
df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

# 2. Clean text columns (remove extra spaces, convert to lowercase for consistency)
text_cols = ['Crop', 'Variety', 'Season/ duration in days', 'Recommended Zone', 'SUBDIVISION']
for col in text_cols:
    if col in df.columns:
        df[col] = df[col].astype(str).str.strip().str.lower()

# 3. Handle missing values
# Fill missing rainfall values with column mean
rainfall_cols = ['JAN','FEB','MAR','APR','MAY','JUN','JUL','AUG','SEP','OCT','NOV','DEC','ANNUAL','JF','MAM','JJAS','OND']
for col in rainfall_cols:
    if col in df.columns:
        df[col] = df[col].fillna(df[col].mean())

# Fill text-based missing values with 'unknown'
df[text_cols] = df[text_cols].fillna('unknown')

# 4. Remove duplicates if any
df.drop_duplicates(inplace=True)

# 5. Save the cleaned dataset
output_path = r"C:\ML Projects\Project-Data\cleaned_crop_rainfall.csv"
df.to_csv(output_path, index=False)

print("✅ Cleaning completed successfully!")
print(f"💾 Cleaned file saved as: {output_path}")
print("📊 New Data Shape:", df.shape)
print("\n🔍 Sample preview:")
print(df.head(10))
