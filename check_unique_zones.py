import pandas as pd

# Load the files
crop_df = pd.read_csv(r"C:\ML Projects\Project-Data\crop.csv")
rain_df = pd.read_csv(r"C:\ML Projects\Project-Data\rainfall.csv")

# Show unique zone names
print("Crop Zones (Recommended Zone):")
print(crop_df["Recommended Zone"].unique())
print("\nRainfall Zones (SUBDIVISION):")
print(rain_df["SUBDIVISION"].unique())
