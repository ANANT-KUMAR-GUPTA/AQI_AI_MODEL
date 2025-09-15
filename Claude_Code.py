import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVR
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Load the dataset
dataset_path = r'c:\Users\anant\Desktop\COLLEGE\2nd_year\AI\synthetic_air_data_with_CPCB_AQI.csv'
df = pd.read_csv(dataset_path)

print("Dataset loaded successfully!")
print(f"Dataset shape: {df.shape}")
print("\nDataset info:")
print(df.info())
print("\nFirst few rows:")
print(df.head())

# Data preprocessing
print("\n" + "="*50)
print("DATA PREPROCESSING")
print("="*50)

# Check for missing values
print("\nMissing values:")
print(df.isnull().sum())

# Handle missing values if any
if df.isnull().sum().sum() > 0:
    print("Handling missing values...")
    # Fill numerical columns with median
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    df[numerical_cols] = df[numerical_cols].fillna(df[numerical_cols].median())
    
    # Fill categorical columns with mode
    categorical_cols = df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

# Encode categorical variables if any
le_dict = {}
for col in df.select_dtypes(include=['object']).columns:
    if col not in ['AQI_Category']:  # Assuming AQI_Category might be target
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        le_dict[col] = le

# Identify features and target
# Assuming the target variable is AQI or similar (adjust based on your dataset)
possible_targets = ['AQI', 'AQI_Value', 'Air_Quality_Index', 'CPCB_AQI']
target_col = None

for col in possible_targets:
    if col in df.columns:
        target_col = col
        break

if target_col is None:
    # If no standard AQI column found, use the last numerical column
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    target_col = numerical_cols[-1]

print(f"\nTarget variable: {target_col}")

X = df.drop(columns=[target_col])
y = df[target_col]

# Remove any remaining non-numeric columns from features
X = X.select_dtypes(include=[np.number])

print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\nTraining set size: {X_train.shape[0]} samples")
print(f"Test set size: {X_test.shape[0]} samples")

# Initialize models
models = {
    'Linear Regression': LinearRegression(),
    'SVM': SVR(kernel='rbf', C=100, gamma=0.1, epsilon=0.1),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
    'Decision Tree': DecisionTreeRegressor(random_state=42),
    'K-NN': KNeighborsRegressor(n_neighbors=5)
}

# Train models and collect results
results = {}
predictions = {}

print("\n" + "="*50)
print("MODEL TRAINING AND EVALUATION")
print("="*50)

for name, model in models.items():
    print(f"\nTraining {name}...")
    
    # Use scaled data for SVM and K-NN, original for tree-based models
    if name in ['SVM', 'K-NN']:
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
    
    # Calculate metrics
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    
    results[name] = {
        'MAE': mae,
        'MSE': mse,
        'RMSE': rmse,
        'R²': r2
    }
    
    predictions[name] = y_pred
    
    print(f"{name} Results:")
    print(f"  MAE: {mae:.4f}")
    print(f"  MSE: {mse:.4f}")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  R²: {r2:.4f}")
    
    # Save model
    model_filename = f"{name.replace(' ', '_').lower()}_model.joblib"
    model_path = r'c:\Users\anant\Desktop\COLLEGE\2nd_year\AI\{}'.format(model_filename)
    joblib.dump(model, model_path)
    print(f"  Model saved as: {model_filename}")

# Save scaler
scaler_path = r'c:\Users\anant\Desktop\COLLEGE\2nd_year\AI\scaler.joblib'
joblib.dump(scaler, scaler_path)
print(f"\nScaler saved as: scaler.joblib")

# Create results DataFrame for easy comparison
results_df = pd.DataFrame(results).T
print(f"\n{results_df}")

# VISUALIZATION
print("\n" + "="*50)
print("GENERATING VISUALIZATIONS")
print("="*50)

# Set up the plotting
fig = plt.figure(figsize=(20, 25))

# 1. Model Performance Comparison Bar Plot
plt.subplot(5, 3, 1)
metrics = ['MAE', 'MSE', 'RMSE', 'R²']
x = np.arange(len(models))
width = 0.2

for i, metric in enumerate(metrics):
    values = [results[model][metric] for model in models.keys()]
    plt.bar(x + i*width, values, width, label=metric, alpha=0.8)

plt.xlabel('Models')
plt.ylabel('Scores')
plt.title('Model Performance Comparison')
plt.xticks(x + width*1.5, models.keys(), rotation=45)
plt.legend()
plt.grid(True, alpha=0.3)

# 2. R² Score Comparison
plt.subplot(5, 3, 2)
r2_scores = [results[model]['R²'] for model in models.keys()]
colors = plt.cm.viridis(np.linspace(0, 1, len(models)))
bars = plt.bar(models.keys(), r2_scores, color=colors, alpha=0.8)
plt.ylabel('R² Score')
plt.title('R² Score Comparison')
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)

# Add value labels on bars
for bar, score in zip(bars, r2_scores):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
             f'{score:.3f}', ha='center', va='bottom')

# 3. MAE Comparison
plt.subplot(5, 3, 3)
mae_scores = [results[model]['MAE'] for model in models.keys()]
plt.bar(models.keys(), mae_scores, color='coral', alpha=0.8)
plt.ylabel('Mean Absolute Error')
plt.title('MAE Comparison')
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)

# 4-8. Individual Model Performance (Actual vs Predicted)
for i, (name, y_pred) in enumerate(predictions.items(), 4):
    plt.subplot(5, 3, i)
    plt.scatter(y_test, y_pred, alpha=0.6, s=30)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel('Actual Values')
    plt.ylabel('Predicted Values')
    plt.title(f'{name}: Actual vs Predicted\nR² = {results[name]["R²"]:.3f}')
    plt.grid(True, alpha=0.3)

# 9. Residual Plot for Best Model
best_model = max(results.keys(), key=lambda k: results[k]['R²'])
plt.subplot(5, 3, 9)
residuals = y_test - predictions[best_model]
plt.scatter(predictions[best_model], residuals, alpha=0.6, s=30)
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel('Predicted Values')
plt.ylabel('Residuals')
plt.title(f'{best_model}: Residual Plot')
plt.grid(True, alpha=0.3)

# 10. Error Distribution
plt.subplot(5, 3, 10)
errors = []
model_names = []
for name, y_pred in predictions.items():
    error = abs(y_test - y_pred)
    errors.extend(error)
    model_names.extend([name] * len(error))

error_df = pd.DataFrame({'Error': errors, 'Model': model_names})
sns.boxplot(data=error_df, x='Model', y='Error')
plt.xticks(rotation=45)
plt.title('Error Distribution by Model')

# 11. Feature Importance for Random Forest
plt.subplot(5, 3, 11)
rf_model = models['Random Forest']
if hasattr(rf_model, 'feature_importances_'):
    importance = rf_model.feature_importances_
    feature_names = X.columns
    indices = np.argsort(importance)[::-1][:10]  # Top 10 features
    
    plt.bar(range(len(indices)), importance[indices])
    plt.xlabel('Features')
    plt.ylabel('Importance')
    plt.title('Top 10 Feature Importance (Random Forest)')
    plt.xticks(range(len(indices)), [feature_names[i] for i in indices], rotation=45)

# 12. Learning Curve for Random Forest
plt.subplot(5, 3, 12)
train_sizes = np.linspace(0.1, 1.0, 10)
train_scores = []
test_scores = []

for size in train_sizes:
    n_samples = int(size * len(X_train))
    rf_temp = RandomForestRegressor(n_estimators=50, random_state=42)
    rf_temp.fit(X_train[:n_samples], y_train[:n_samples])
    
    train_pred = rf_temp.predict(X_train[:n_samples])
    test_pred = rf_temp.predict(X_test)
    
    train_scores.append(r2_score(y_train[:n_samples], train_pred))
    test_scores.append(r2_score(y_test, test_pred))

plt.plot(train_sizes, train_scores, 'o-', label='Training Score')
plt.plot(train_sizes, test_scores, 'o-', label='Validation Score')
plt.xlabel('Training Set Size')
plt.ylabel('R² Score')
plt.title('Learning Curve (Random Forest)')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(r'c:\Users\anant\Desktop\COLLEGE\2nd_year\AI\model_comparison_plots.png', 
            dpi=300, bbox_inches='tight')
plt.show()

# Additional detailed plots
fig, axes = plt.subplots(2, 3, figsize=(18, 12))

# Heatmap of model performance
ax = axes[0, 0]
sns.heatmap(results_df, annot=True, fmt='.4f', cmap='viridis', ax=ax)
ax.set_title('Model Performance Heatmap')

# Radar chart of normalized metrics
ax = axes[0, 1]
from math import pi
categories = ['MAE', 'MSE', 'RMSE', 'R²']
N = len(categories)

# Normalize metrics (invert MAE, MSE, RMSE for radar chart)
normalized_results = {}
for model in models.keys():
    normalized_results[model] = []
    normalized_results[model].append(1 / (1 + results[model]['MAE']))  # Invert MAE
    normalized_results[model].append(1 / (1 + results[model]['MSE']))  # Invert MSE
    normalized_results[model].append(1 / (1 + results[model]['RMSE'])) # Invert RMSE
    normalized_results[model].append(results[model]['R²'] if results[model]['R²'] > 0 else 0)

angles = [n / float(N) * 2 * pi for n in range(N)]
angles += angles[:1]

for model in list(models.keys())[:3]:  # Show top 3 models
    values = normalized_results[model]
    values += values[:1]
    ax.plot(angles, values, 'o-', linewidth=2, label=model)
    ax.fill(angles, values, alpha=0.25)

ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories)
ax.set_title('Model Performance Radar Chart')
ax.legend()

# Model ranking
ax = axes[0, 2]
ranking = sorted(models.keys(), key=lambda k: results[k]['R²'], reverse=True)
r2_values = [results[model]['R²'] for model in ranking]
colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(ranking)))

bars = ax.barh(ranking, r2_values, color=colors)
ax.set_xlabel('R² Score')
ax.set_title('Model Ranking by R² Score')

for i, (bar, value) in enumerate(zip(bars, r2_values)):
    ax.text(value + 0.01, bar.get_y() + bar.get_height()/2, 
            f'{value:.3f}', va='center', fontweight='bold')

# Error comparison
ax = axes[1, 0]
error_metrics = ['MAE', 'MSE', 'RMSE']
model_names = list(models.keys())

for i, metric in enumerate(error_metrics):
    values = [results[model][metric] for model in model_names]
    ax.bar(np.arange(len(model_names)) + i*0.25, values, 0.25, label=metric, alpha=0.8)

ax.set_xlabel('Models')
ax.set_ylabel('Error Values')
ax.set_title('Error Metrics Comparison')
ax.set_xticks(np.arange(len(model_names)) + 0.25)
ax.set_xticklabels(model_names, rotation=45)
ax.legend()

# Prediction scatter for all models
ax = axes[1, 1]
for i, (name, y_pred) in enumerate(predictions.items()):
    ax.scatter(y_test, y_pred, alpha=0.6, s=20, label=name)

ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
ax.set_xlabel('Actual Values')
ax.set_ylabel('Predicted Values')
ax.set_title('All Models: Actual vs Predicted')
ax.legend()
ax.grid(True, alpha=0.3)

# Model complexity vs performance
ax = axes[1, 2]
complexity = [1, 3, 2, 4, 1]  # Rough complexity ranking
performance = [results[model]['R²'] for model in models.keys()]
sizes = [results[model]['MAE']*100 for model in models.keys()]

scatter = ax.scatter(complexity, performance, s=sizes, alpha=0.6, c=range(len(models)), cmap='viridis')
for i, model in enumerate(models.keys()):
    ax.annotate(model, (complexity[i], performance[i]), xytext=(5, 5), textcoords='offset points')

ax.set_xlabel('Model Complexity (1=Simple, 4=Complex)')
ax.set_ylabel('R² Score')
ax.set_title('Model Complexity vs Performance')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(r'c:\Users\anant\Desktop\COLLEGE\2nd_year\AI\detailed_analysis_plots.png', 
            dpi=300, bbox_inches='tight')
plt.show()

# Print summary
print("\n" + "="*50)
print("SUMMARY")
print("="*50)
print(f"\nDataset Information:")
print(f"Input Features: {input_columns}")
print(f"Output Target: {output_column}")
print(f"Training samples: {len(X_train)}")
print(f"Test samples: {len(X_test)}")

print(f"\nBest performing model: {best_model}")
print(f"Best R² Score: {results[best_model]['R²']:.4f}")
print(f"Best MAE: {results[best_model]['MAE']:.4f}")
print(f"Best SSE: {results[best_model]['SSE']:.4f}")

print(f"\nAll models performance summary:")
for model_name in models.keys():
    r2 = results[model_name]['R²']
    mae = results[model_name]['MAE']
    sse = results[model_name]['SSE']
    print(f"  {model_name}: R²={r2:.4f}, MAE={mae:.4f}, SSE={sse:.2f}")

print(f"\nAll models saved in: c:\\Users\\anant\\Desktop\\COLLEGE\\2nd_year\\AI\\")
print("Files saved:")
for model_name in models.keys():
    filename = f"{model_name.replace(' ', '_').lower()}_model.joblib"
    print(f"  - {filename}")
print("  - scaler.joblib")
print("  - model_comparison_plots.png")
print("  - detailed_analysis_plots.png")

print("\nTraining completed successfully!")