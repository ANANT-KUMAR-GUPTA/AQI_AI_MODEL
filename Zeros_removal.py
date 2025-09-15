import pandas as pd
import numpy as np
from sklearn.impute import KNNImputer

def fill_zeros_with_knn(input_csv_path, output_csv_path, 
                        features=None,  # list of columns to impute; if None, all numeric except timestamp
                        n_neighbors=5):
    """
    Loads the CSV, treats 0 values in selected features as missing, 
    applies KNN imputation to fill zeros, and writes out a new CSV.
    
    Args:
        input_csv_path (str): Path of the generated CSV file.
        output_csv_path (str): Where to save the filled CSV.
        features (list of str or None): Columns in which zeros are to be replaced. 
            If None, will apply to all numeric columns except timestamp.
        n_neighbors (int): Number of neighbors for KNN imputer.
    """
    # Load data
    df = pd.read_csv(input_csv_path)
    
    # Identify feature columns to impute
    if features is None:
        # exclude non-numeric columns
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        # optionally drop timestamp if it's numeric but not meant to be imputed
        if 'timestamp' in df.columns:
            # timestamp usually isn’t numeric, but if converted, drop it
            try:
                num_cols.remove('timestamp')
            except ValueError:
                pass
        features = num_cols
    
    # Copy the data to avoid modifying original
    df_impute = df.copy()
    
    # Replace zeros with NaN in specified feature columns
    for col in features:
        df_impute[col] = df_impute[col].replace(0, np.nan)
    
    # Setup KNN imputer
    imputer = KNNImputer(n_neighbors=n_neighbors, weights="uniform", metric="nan_euclidean")
    
    # Apply imputation only on the feature columns
    # Keep other columns unchanged
    feature_data = df_impute[features]
    imputed_array = imputer.fit_transform(feature_data)
    df_impute[features] = imputed_array
    
    # Write out CSV
    df_impute.to_csv(output_csv_path, index=False)
    print(f"Saved imputed data to {output_csv_path}")

if __name__ == "__main__":
    # Example usage
    input_path = r"C:\Users\anant\Desktop\COLLEGE\2nd_year\AI\URBAN_dataset.csv"
    output_path = r"C:\Users\anant\Desktop\COLLEGE\2nd_year\AI\URBAN_dataset_no_zeros.csv"
    # Specify which columns to impute (adjust to your CSV’s column names)
    feature_columns = ['NO2','O3','PM10','PM2.5','CO','SO2','temperature','humidity']
    fill_zeros_with_knn(input_path, output_path, features=feature_columns, n_neighbors=5)
