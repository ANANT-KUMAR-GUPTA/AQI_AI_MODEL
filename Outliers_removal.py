import pandas as pd

def remove_outliers_iqr(input_csv_path, output_csv_path, feature_columns):
    # Load data
    df = pd.read_csv(input_csv_path)

    # Copy original size
    original_size = len(df)

    # Work on a copy
    df_cleaned = df.copy()

    # Dictionary to store outlier counts
    outlier_summary = {}

    for col in feature_columns:
        Q1 = df_cleaned[col].quantile(0.25)
        Q3 = df_cleaned[col].quantile(0.75)
        IQR = Q3 - Q1

        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        # Count outliers for this column
        outliers = df_cleaned[(df_cleaned[col] < lower_bound) | (df_cleaned[col] > upper_bound)]
        outlier_summary[col] = len(outliers)

        # Keep only rows within bounds
        df_cleaned = df_cleaned[(df_cleaned[col] >= lower_bound) & (df_cleaned[col] <= upper_bound)]

    # Save the cleaned dataset
    df_cleaned.to_csv(output_csv_path, index=False)

    # Print summary
    print(f"✅ Outliers removed using IQR. Cleaned file saved at: {output_csv_path}")
    print("\n📊 Outlier Removal Summary:")
    for col, count in outlier_summary.items():
        print(f"  {col}: {count} outliers removed")
    print(f"\nOriginal rows: {original_size}")
    print(f"Remaining rows after outlier removal: {len(df_cleaned)}")


if __name__ == "__main__":
    # Example usage
    input_path = r"C:\Users\anant\Desktop\COLLEGE\2nd_year\AI\synthetic_air_data_filled.csv"
    output_path = r"C:\Users\anant\Desktop\COLLEGE\2nd_year\AI\synthetic_air_data_no_outliers.csv"

    feature_columns = ['NO2', 'O3', 'PM10', 'PM2.5', 'CO', 'SO2', 'temperature', 'humidity']

    remove_outliers_iqr(input_path, output_path, feature_columns)
