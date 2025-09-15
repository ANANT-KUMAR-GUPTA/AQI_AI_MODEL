import pandas as pd

# Conversion function for CO (ppm → mg/m³)
def ppm_to_mg_per_m3_CO(ppm):
    # 1 ppm CO = 1.145 mg/m³ at 25°C and 1 atm
    return ppm * 1.145

# Function to calculate sub-index
def calculate_sub_index(value, breakpoints):
    for (bp_low, bp_high, index_low, index_high) in breakpoints:
        if bp_low <= value <= bp_high:
            return ((index_high - index_low) / (bp_high - bp_low)) * (value - bp_low) + index_low
    return None

# CPCB breakpoints
breakpoints = {
    "PM2.5": [(0, 30, 0, 50), (31, 60, 51, 100), (61, 90, 101, 200),
              (91, 120, 201, 300), (121, 250, 301, 400), (251, 500, 401, 500)],
    "PM10": [(0, 50, 0, 50), (51, 100, 51, 100), (101, 250, 101, 200),
             (251, 350, 201, 300), (351, 430, 301, 400), (431, 600, 401, 500)],
    "NO2": [(0, 40, 0, 50), (41, 80, 51, 100), (81, 180, 101, 200),
            (181, 280, 201, 300), (281, 400, 301, 400), (401, 600, 401, 500)],
    "SO2": [(0, 40, 0, 50), (41, 80, 51, 100), (81, 380, 101, 200),
            (381, 800, 201, 300), (801, 1600, 301, 400), (1601, 2400, 401, 500)],
    "O3": [(0, 50, 0, 50), (51, 100, 51, 100), (101, 168, 101, 200),
           (169, 208, 201, 300), (209, 748, 301, 400), (749, 1000, 401, 500)],
    "CO_mg_m3": [(0, 1, 0, 50), (1.1, 2, 51, 100), (2.1, 10, 101, 200),
                 (10.1, 17, 201, 300), (17.1, 34, 301, 400), (34.1, 50, 401, 500)]
}

def compute_aqi_cpcb_with_CO_ppm(input_csv, output_csv):
    # Load data
    df = pd.read_csv(input_csv)

    # Convert CO from ppm → mg/m³
    df['CO_mg_m3'] = df['CO'].apply(ppm_to_mg_per_m3_CO)

    # Calculate sub-indices
    for pollutant in ['PM2.5', 'PM10', 'NO2', 'SO2', 'O3', 'CO_mg_m3']:
        df[f'{pollutant}_sub_index'] = df[pollutant].apply(lambda x: calculate_sub_index(x, breakpoints[pollutant]))

    # Final AQI = max of all sub-indices
    sub_index_cols = [f'{p}_sub_index' for p in ['PM2.5', 'PM10', 'NO2', 'SO2', 'O3', 'CO_mg_m3']]
    df['Final_AQI'] = df[sub_index_cols].max(axis=1)

    # Save to file
    df.to_csv(output_csv, index=False)
    print(f"✅ Saved file with sub-AQI and Final AQI to: {output_csv}")

if __name__ == "__main__":
    input_path = r"C:\Users\anant\Desktop\COLLEGE\2nd_year\AI\synthetic_air_data_no_outliers.csv"
    output_path = r"C:\Users\anant\Desktop\COLLEGE\2nd_year\AI\synthetic_air_data_with_CPCB_AQI.csv"
    compute_aqi_cpcb_with_CO_ppm(input_path, output_path)
