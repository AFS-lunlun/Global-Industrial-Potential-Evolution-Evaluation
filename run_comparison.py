import pandas as pd
import numpy as np
import os
import time
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from xgboost import XGBRegressor
from sklearn.model_selection import TimeSeriesSplit, train_test_split
from scipy import stats

from models import PyTorchDNNRegressor
import plot_utils

# ================= Configuration =================
# Get the current script directory
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_PROJECT_DIR = os.path.dirname(os.path.dirname(CURRENT_DIR))  # Go up one level from experiment/Figure1
DATA_DIR = os.path.join(BASE_PROJECT_DIR, "data", "build_train_and_predicate_dataset")
OUTPUT_DIR = os.path.join(CURRENT_DIR, "results")
FIGURE_DIR = CURRENT_DIR

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# ================= Data Loading =================
def load_and_preprocess():
    print("Loading datasets...")
    train_df_orig = pd.read_csv(os.path.join(DATA_DIR, "train_dataset.csv"))
    val_df_orig = pd.read_csv(os.path.join(DATA_DIR, "val_dataset.csv")) 
    
    # Merge datasets for Random Split Strategy
    full_df = pd.concat([train_df_orig, val_df_orig], ignore_index=True)
    
    # Define features and target
    exclude_cols = ['Country_Code', 'Country_Name', 'Year', 'IP_Index']
    feature_cols = [c for c in full_df.columns if c not in exclude_cols]
    
    print(f"Features ({len(feature_cols)}): {feature_cols}")
    
    # Perform Random Split (80/20)
    print("Performing Global Random Split (80% Train, 20% Test)...")
    train_df, val_df = train_test_split(full_df, test_size=0.2, random_state=42, shuffle=True)
    
    # Save Backup for Random Split Data (As requested)
    backup_train_path = os.path.join(FIGURE_DIR, "dataset_random_split_train.csv")
    backup_test_path = os.path.join(FIGURE_DIR, "dataset_random_split_test.csv")
    train_df.to_csv(backup_train_path, index=False)
    val_df.to_csv(backup_test_path, index=False)
    print(f"Backup datasets saved to:\n  - {backup_train_path}\n  - {backup_test_path}")
    
    X_train = train_df[feature_cols].values
    y_train = train_df['IP_Index'].values
    
    X_test = val_df[feature_cols].values
    y_test = val_df['IP_Index'].values
    
    # Scaling Features
    print("Scaling features...")
    scaler_X = StandardScaler()
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_test_scaled = scaler_X.transform(X_test)
    
    # Scaling Target (Crucial for DNN/SVR)
    print("Scaling target...")
    scaler_y = StandardScaler()
    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
    # We don't scale y_test here, we will inverse_transform predictions to match y_test
    
    # Save test metadata for plotting later (Country, Year)
    test_meta = val_df[['Country_Code', 'Year']].reset_index(drop=True)
    
    return X_train_scaled, y_train_scaled, X_test_scaled, y_test, feature_cols, test_meta, scaler_y

# ================= Diebold-Mariano Test =================
def dm_test(actual, pred1, pred2, h=1, critic_val=1.96, power=2):
    """
    Diebold-Mariano test for predictive accuracy.
    pred1: Prediction of model 1
    pred2: Prediction of model 2
    actual: Actual values
    """
    d = np.abs(actual - pred1)**power - np.abs(actual - pred2)**power
    
    T = len(d)
    d_bar = np.mean(d)
    gamma0 = np.var(d)
    
    # For h > 1, we need to account for autocorrelation, here assuming h=1 for simplicity in IID residuals approximation
    # or simple variance. A robust implementation would use HAC covariance.
    # Given the prompt, we'll stick to a basic DM test statistic.
    
    dm_stat = d_bar / np.sqrt(gamma0 / T)
    p_value = 2 * (1 - stats.norm.cdf(np.abs(dm_stat)))
    
    return dm_stat, p_value

# ================= Main Experiment Loop =================
def run_experiment():
    X_train, y_train_scaled, X_test, y_test_original, features, test_meta, scaler_y = load_and_preprocess()
    
    models = {
        'OLS': LinearRegression(),
        'SVR': SVR(kernel='rbf', C=1.0, epsilon=0.1),
        'XGBoost': XGBRegressor(n_estimators=50, learning_rate=0.05, early_stopping_rounds=10),
        'DNN': PyTorchDNNRegressor(input_dim=X_train.shape[1], device='cpu')  # Force CPU usage to avoid GPU indexing issues
    }
    
    results = {}
    predictions = {}
    
    print("\nStarting Model Training and Evaluation...")
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        start_time = time.time()
        
        # Use scaled target for ALL models to ensure consistency and convergence
        y_train_current = y_train_scaled
        
        # Special handling for models supporting validation sets
        if name == 'DNN':
            # Create internal validation split for Early Stopping
            split_idx = int(0.8 * len(X_train))
            X_tr_int, y_tr_int = X_train[:split_idx], y_train_current[:split_idx]
            X_val_int, y_val_int = X_train[split_idx:], y_train_current[split_idx:]
            model.fit(X_tr_int, y_tr_int, X_val=X_val_int, y_val=y_val_int)
        elif name == 'XGBoost':
            split_idx = int(0.8 * len(X_train))
            X_tr_int, y_tr_int = X_train[:split_idx], y_train_current[:split_idx]
            X_val_int, y_val_int = X_train[split_idx:], y_train_current[split_idx:]
            model.fit(X_tr_int, y_tr_int, eval_set=[(X_val_int, y_val_int)], verbose=False)
        else:
            model.fit(X_train, y_train_current)
            
        train_time = time.time() - start_time
        
        # Inference (Result is scaled)
        y_pred_scaled = model.predict(X_test)
        
        # Inverse transform to get original IP Index scale
        y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
        predictions[name] = y_pred
        
        # Metrics (on original scale)
        r2 = r2_score(y_test_original, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test_original, y_pred))
        mae = mean_absolute_error(y_test_original, y_pred)
        
        results[name] = {
            'R2': r2,
            'RMSE': rmse,
            'MAE': mae,
            'Time': train_time
        }
        
        print(f"{name} Results: R2={r2:.3f}, RMSE={rmse:.3f}, MAE={mae:.3f}, Time={train_time:.2f}s")
        
    # ================= DM Tests =================
    print("\nPerforming Diebold-Mariano Tests (Benchmark: DNN)...")
    dm_results = {}
    dnn_pred = predictions['DNN']
    
    for name in ['XGBoost', 'SVR', 'OLS']:
        stat, p_val = dm_test(y_test_original, dnn_pred, predictions[name])
        dm_results[name] = {'stat': stat, 'p_value': p_val}
        sig = "**" if p_val < 0.01 else "*" if p_val < 0.05 else "ns"
        print(f"DNN vs {name}: p-value={p_val:.4f} ({sig})")

    # ================= Save Best DNN Model =================
    print("\nSaving best DNN model...")
    dnn_model = models.get('DNN')
    if dnn_model:
        model_save_path = os.path.join(OUTPUT_DIR, "best_dnn_model.pth")
        dnn_model.save_model(model_save_path)
    
    # ================= Save Results =================
    print("\nSaving results...")
    
    # Save metrics
    metrics_df = pd.DataFrame(results).T
    metrics_df.to_csv(os.path.join(OUTPUT_DIR, "metrics.csv"))
    
    # Save predictions
    pred_df = pd.DataFrame(predictions)
    pred_df['Actual'] = y_test_original
    pred_df = pd.concat([test_meta, pred_df], axis=1)
    pred_df.to_csv(os.path.join(OUTPUT_DIR, "predictions_test.csv"), index=False)
    
    # Save DM results
    with open(os.path.join(OUTPUT_DIR, "dm_results.pkl"), "wb") as f:
        pickle.dump(dm_results, f)
        
    # ================= Generate Figures =================
    print("\nGenerating Figures...")
    
    # Figure 1a: Bar Chart
    plot_utils.plot_metrics_bar(results, dm_results, os.path.join(FIGURE_DIR, "figure1_grouped_bar_metrics.png"))
    
    # Figure 1b: Scatter Plot (DNN vs Actual)
    plot_utils.plot_scatter(y_test_original, predictions['DNN'], os.path.join(FIGURE_DIR, "figure1_scatter_pred_vs_obs.png"))
    
    # Figure 1c: KDE Plot
    plot_utils.plot_kde_residuals(y_test_original, predictions, os.path.join(FIGURE_DIR, "figure1_kde_residuals.png"))

    
    print("\nExperiment Completed Successfully!")

if __name__ == "__main__":
    run_experiment()
