import pandas as pd
import numpy as np
import os
import warnings
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns
from models import PyTorchDNNRegressor
from plot_forecast import plot_forecast_with_ci
from plot_waterfall import plot_waterfall

warnings.filterwarnings('ignore', category=FutureWarning)

# ================= Configuration =================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_PROJECT_DIR = os.path.dirname(os.path.dirname(CURRENT_DIR))
DATA_DIR = os.path.join(BASE_PROJECT_DIR, "data", "build_train_and_predicate_dataset")
FIGURE1_DIR = os.path.join(BASE_PROJECT_DIR, "experiment", "Figure1")
OUTPUT_DIR = os.path.join(CURRENT_DIR, "results")
FIGURE_DIR = CURRENT_DIR

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# Configure Font (Academic standard: Arial, fallback to DejaVu Sans)
import matplotlib.font_manager as fm
_preferred_fonts = ['Arial', 'Helvetica', 'DejaVu Sans']
_available_fonts = set(f.name for f in fm.fontManager.ttflist)
_font_family = 'DejaVu Sans'
for _f in _preferred_fonts:
    if _f in _available_fonts:
        _font_family = _f
        break
plt.rcParams['font.sans-serif'] = [_font_family]
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

# MC Dropout Configuration
MC_DROPOUT_SAMPLES = 200  # Number of stochastic forward passes
LSTM_HIDDEN_DIM = 128
LSTM_NUM_LAYERS = 2
LSTM_DROPOUT = 0.2
LSTM_EPOCHS = 300
LSTM_LR = 0.001
WINDOW_SIZE = 3
FORECAST_YEARS = 5

# ================= Data Loading =================
def load_data():
    print("Loading datasets...")
    train_df_orig = pd.read_csv(os.path.join(DATA_DIR, "train_dataset.csv"))
    val_df_orig = pd.read_csv(os.path.join(DATA_DIR, "val_dataset.csv"))
    
    full_df = pd.concat([train_df_orig, val_df_orig], ignore_index=True)
    
    exclude_cols = ['Country_Code', 'Country_Name', 'Year', 'IP_Index']
    feature_cols = [c for c in full_df.columns if c not in exclude_cols]
    
    print(f"Features ({len(feature_cols)}): {feature_cols}")
    print(f"Total data points: {len(full_df)}")
    print(f"Years: {full_df['Year'].min()} to {full_df['Year'].max()}")
    
    return full_df, feature_cols

# ================= Load Pre-trained DNN Model =================
def load_pretrained_model():
    """Load pre-trained DNN model from Figure 1"""
    model_path = os.path.join(FIGURE1_DIR, "results", "best_dnn_model.pth")
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Pre-trained model not found at: {model_path}")
    
    print(f"Loading pre-trained model from: {model_path}")
    model = PyTorchDNNRegressor.load_model(model_path, device='cpu')
    print("Pre-trained model loaded successfully!")
    
    return model

# ================= LSTM Time Series Model (MC Dropout) =================
class LSTMTimeSeriesModel(nn.Module):
    """
    LSTM model with Monte Carlo Dropout for time series prediction.
    
    Dropout layers remain active during inference (`model.train()` mode)
    to enable stochastic forward passes for uncertainty estimation.
    (Gal & Ghahramani, 2016 — Dropout as a Bayesian Approximation)
    """
    def __init__(self, input_dim, hidden_dim=LSTM_HIDDEN_DIM,
                 num_layers=LSTM_NUM_LAYERS, output_dim=1,
                 dropout_rate=LSTM_DROPOUT):
        super(LSTMTimeSeriesModel, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # LSTM with built-in inter-layer dropout
        self.lstm = nn.LSTM(
            input_dim, hidden_dim, num_layers,
            batch_first=True,
            dropout=dropout_rate if num_layers > 1 else 0.0,
        )

        # Post-LSTM MC Dropout (always active via manual control)
        self.mc_dropout = nn.Dropout(p=dropout_rate)

        # Projection head
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(hidden_dim // 2, output_dim),
        )

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim)
        out, _ = self.lstm(x, (h0, c0))
        out = self.mc_dropout(out[:, -1, :])
        out = self.fc(out)
        return out


# ================= Sliding Window Utility =================
def _create_sliding_window(features_scaled, target_scaled, window_size):
    """Create sliding-window samples for time-series LSTM training."""
    combined = np.hstack((features_scaled, target_scaled.reshape(-1, 1)))
    X, y = [], []
    for i in range(len(combined) - window_size):
        X.append(combined[i:i + window_size])
        y.append(target_scaled[i + window_size])
    return np.array(X), np.array(y)


# ================= Time Series Forecasting =================
def train_time_series_model(country_data, feature_cols, target_col='IP_Index'):
    """
    Train LSTM model with MC Dropout for time series forecasting.
    Uses CosineAnnealing LR schedule and early stopping.
    """
    print("\n=== Training LSTM Time Series Model (MC Dropout) ===")

    # Prepare data chronologically
    country_data = country_data.sort_values('Year').reset_index(drop=True)
    X = country_data[feature_cols].values
    y = country_data[target_col].values

    # Scale features and target separately
    scaler_X = StandardScaler()
    X_scaled = scaler_X.fit_transform(X)

    scaler_y = StandardScaler()
    y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).flatten()

    # Create sliding-window samples
    X_window, y_window = _create_sliding_window(X_scaled, y_scaled, WINDOW_SIZE)

    # Convert to tensors
    X_tensor = torch.tensor(X_window, dtype=torch.float32)
    y_tensor = torch.tensor(y_window, dtype=torch.float32)

    # Chronological train/test split (80/20)
    train_size = int(len(X_tensor) * 0.8)
    X_train, X_test = X_tensor[:train_size], X_tensor[train_size:]
    y_train, y_test = y_tensor[:train_size], y_tensor[train_size:]

    print(f"  Window size: {WINDOW_SIZE}")
    print(f"  Training samples: {len(X_train)}, Test samples: {len(X_test)}")

    # Initialize model
    input_dim = X_window.shape[2]
    model = LSTMTimeSeriesModel(
        input_dim=input_dim,
        hidden_dim=LSTM_HIDDEN_DIM,
        num_layers=LSTM_NUM_LAYERS,
        output_dim=1,
        dropout_rate=LSTM_DROPOUT,
    )

    # Optimizer + LR scheduler
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LSTM_LR, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=LSTM_EPOCHS, eta_min=1e-6)

    # Training loop with early stopping
    best_loss = float('inf')
    best_state = None
    patience = 50
    patience_counter = 0

    for epoch in range(LSTM_EPOCHS):
        model.train()
        optimizer.zero_grad()
        outputs = model(X_train)
        loss = criterion(outputs.squeeze(), y_train)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        # Validation loss (deterministic mode)
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_test)
            val_loss = criterion(val_outputs.squeeze(), y_test).item()

        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if (epoch + 1) % 50 == 0:
            lr_now = scheduler.get_last_lr()[0]
            print(f'  Epoch {epoch+1:3d}/{LSTM_EPOCHS}  '
                  f'train_loss={loss.item():.5f}  val_loss={val_loss:.5f}  '
                  f'lr={lr_now:.2e}')

        if patience_counter >= patience:
            print(f"  Early stopping at epoch {epoch+1}")
            break

    # Restore best weights
    if best_state is not None:
        model.load_state_dict(best_state)

    # Final evaluation (deterministic)
    model.eval()
    with torch.no_grad():
        train_pred = model(X_train).numpy()
        test_pred = model(X_test).numpy()

    train_pred_orig = scaler_y.inverse_transform(train_pred)
    test_pred_orig  = scaler_y.inverse_transform(test_pred)
    y_train_orig = scaler_y.inverse_transform(y_train.numpy().reshape(-1, 1))
    y_test_orig  = scaler_y.inverse_transform(y_test.numpy().reshape(-1, 1))

    train_rmse = np.sqrt(mean_squared_error(y_train_orig, train_pred_orig))
    test_rmse  = np.sqrt(mean_squared_error(y_test_orig,  test_pred_orig))
    train_mae  = mean_absolute_error(y_train_orig, train_pred_orig)
    test_mae   = mean_absolute_error(y_test_orig,  test_pred_orig)

    print(f"\n  ┌── Final Metrics ──┐")
    print(f"  │ Train RMSE: {train_rmse:7.3f} │")
    print(f"  │ Test  RMSE: {test_rmse:7.3f} │")
    print(f"  │ Train MAE:  {train_mae:7.3f} │")
    print(f"  │ Test  MAE:  {test_mae:7.3f} │")
    print(f"  └────────────────────┘")

    return model, scaler_X, scaler_y, WINDOW_SIZE, train_rmse, test_rmse


# ================= Monte Carlo Dropout Forecast =================
def mc_dropout_forecast(country_data, model, scaler_X, scaler_y,
                        window_size, feature_cols,
                        years_ahead=FORECAST_YEARS,
                        n_samples=MC_DROPOUT_SAMPLES):
    """
    Forecast future values using Monte Carlo Dropout.

    Performs `n_samples` stochastic forward passes (with dropout active)
    at each forecast step for robust uncertainty quantification.

    Returns
    -------
    future_years : list[int]
    forecast_mean : np.ndarray  — mean prediction at each future year
    forecast_std  : np.ndarray  — std  prediction at each future year
    all_trajectories : np.ndarray  — shape (n_samples, years_ahead)
    """
    print(f"\n=== MC Dropout Forecast: {years_ahead} years, "
          f"{n_samples} stochastic samples ===")

    country_data = country_data.sort_values('Year').reset_index(drop=True)
    last_year = int(country_data['Year'].max())
    future_years = list(range(last_year + 1, last_year + years_ahead + 1))

    # Prepare the initial window from historical data
    X_hist = country_data[feature_cols].values
    y_hist = country_data['IP_Index'].values
    X_hist_scaled = scaler_X.transform(X_hist)
    y_hist_scaled = scaler_y.transform(y_hist.reshape(-1, 1)).flatten()
    combined_hist = np.hstack((X_hist_scaled, y_hist_scaled.reshape(-1, 1)))
    base_window = combined_hist[-window_size:]  # shape (ws, n_feat+1)

    # --- MC sampling ---
    all_trajectories = np.zeros((n_samples, years_ahead))

    # Keep dropout active during inference
    model.train()  # <-- KEY: enables dropout for MC sampling

    for s in range(n_samples):
        current_window = base_window.copy()  # independent copy per sample

        for t in range(years_ahead):
            x_input = torch.tensor(
                current_window.reshape(1, window_size, -1),
                dtype=torch.float32,
            )
            with torch.no_grad():
                pred_scaled = model(x_input).item()

            pred_orig = scaler_y.inverse_transform(
                np.array([[pred_scaled]])
            )[0, 0]
            all_trajectories[s, t] = pred_orig

            # Shift window forward: drop oldest row, append a new row
            new_row = current_window[-1].copy()
            new_row[-1] = pred_scaled  # update target with prediction
            current_window = np.vstack([current_window[1:], new_row])

    # Restore eval mode
    model.eval()

    # Aggregate statistics
    forecast_mean = np.mean(all_trajectories, axis=0)
    forecast_std  = np.std(all_trajectories, axis=0)

    print(f"  Forecast mean: {np.round(forecast_mean, 2)}")
    print(f"  Forecast std:  {np.round(forecast_std, 2)}")
    print(f"  CI width grows: {forecast_std[0]:.3f} → {forecast_std[-1]:.3f}")

    return future_years, forecast_mean, forecast_std, all_trajectories


# ================= Legacy wrapper (backward compat) =================
def forecast_future(country_data, model, scaler_X, scaler_y,
                    window_size, feature_cols, years_ahead=5):
    """Thin wrapper that calls mc_dropout_forecast for backward compat."""
    future_years, forecast_mean, _, _ = mc_dropout_forecast(
        country_data, model, scaler_X, scaler_y,
        window_size, feature_cols, years_ahead=years_ahead,
    )
    return future_years, forecast_mean.tolist()

# ================= Policy Intervention Analysis =================
def policy_intervention_analysis(country_data, feature_cols, pretrained_model,
                                 target_country='South Africa'):
    """
    Analyse policy interventions for a target country.

    Each intervention is evaluated **independently** against the baseline
    (i.e. only one variable group is changed at a time, while everything
    else stays at the current level).  This isolates the marginal
    contribution of each policy lever.

    Returns
    -------
    list[dict] with keys: label, detail, delta, value, changes
    """
    print(f"\n=== Policy Intervention Analysis for {target_country} ===")

    # Get country data
    country_df = country_data[country_data['Country_Name'] == target_country]
    if country_df.empty:
        raise ValueError(f"Country {target_country} not found in data")

    # Get latest-year row as the baseline
    latest_year = country_df['Year'].max()
    base_case = country_df[country_df['Year'] == latest_year].iloc[0].copy()

    # ── Define individual policy scenarios ──
    # Each scenario modifies only its own variable(s), all else = baseline
    scenario_defs = [
        {
            'label': 'Current\nBaseline',
            'detail': f'Current Status ({int(latest_year)})',
            'modify': {},  # no changes
        },
        {
            'label': 'Secondary\nEducation +10%',
            'detail': 'Increase secondary school enrollment by 10%',
            'modify': {
                'School_enrollment_secondary_%_gross': 1.10,
            },
        },
        {
            'label': 'Tertiary\nEducation +15%',
            'detail': 'Increase tertiary school enrollment by 15%',
            'modify': {
                'School_enrollment_tertiary_%_gross': 1.15,
            },
        },
        {
            'label': 'GDP per\ncapita +15%',
            'detail': 'Improve GDP per capita by 15% (infrastructure proxy)',
            'modify': {
                'GDP_per_capita_current_US$': 1.15,
            },
        },
        {
            'label': 'Research\nOutput +20%',
            'detail': 'Boost CELL & Engineering publications by 20%',
            'modify': {
                'CELL': 1.20,
                'Engineering': 1.20,
            },
        },
        {
            'label': 'Renewable\nEnergy +25%',
            'detail': 'Increase Wind & Solar generation by 25%',
            'modify': {
                'Wind_EG': 1.25,
                'Solar_EG': 1.25,
            },
        },
    ]

    # ── Fit scalers on full dataset ──
    scaler_X = StandardScaler()
    scaler_X.fit(country_data[feature_cols].values)

    scaler_y = StandardScaler()
    scaler_y.fit(country_data['IP_Index'].values.reshape(-1, 1))

    # ── Helper: predict a single scenario row ──
    def _predict(row):
        X = row[feature_cols].values.reshape(1, -1)
        X_scaled = scaler_X.transform(X)
        pred_scaled = pretrained_model.predict(X_scaled)
        return scaler_y.inverse_transform(pred_scaled.reshape(-1, 1))[0, 0]

    # Baseline prediction
    baseline_pred = _predict(base_case)
    print(f"  Baseline IP Index ({int(latest_year)}): {baseline_pred:.3f}")

    # ── Evaluate every scenario independently ──
    results = []
    for sdef in scenario_defs:
        scenario_row = base_case.copy()
        for col, factor in sdef['modify'].items():
            if col in scenario_row.index:
                scenario_row[col] *= factor

        pred = _predict(scenario_row)
        delta = pred - baseline_pred

        changes_list = [
            f"{col} x{factor}" for col, factor in sdef['modify'].items()
        ]

        results.append({
            'label':  sdef['label'],
            'detail': sdef['detail'],
            'delta':  round(delta, 4),
            'value':  round(pred, 4),
            'changes': changes_list,
            # backward-compat keys
            'scenario':   sdef['detail'],
            'prediction': round(pred, 4),
        })

        sign = '+' if delta >= 0 else ''
        print(f"  {sdef['detail']:50s}  IP={pred:8.3f}  "
              f"Δ={sign}{delta:.3f}")

    return results


# ================= Waterfall Chart =================
def plot_waterfall_chart(predictions, target_country='South Africa'):
    """
    Create academic-quality waterfall chart.
    Delegates rendering to plot_waterfall.py.
    """
    print("\n=== Generating Waterfall Chart ===")

    save_path = os.path.join(
        FIGURE_DIR,
        f"figure6_waterfall_{target_country.replace(' ', '_')}.png",
    )

    info = plot_waterfall(
        interventions=predictions,
        save_path=save_path,
        target_country=target_country,
    )

    return info

# ================= Counterfactual Analysis =================
def counterfactual_analysis(country_data, feature_cols, pretrained_model, target_country='South Africa'):
    """Perform counterfactual analysis"""
    print(f"\n=== Counterfactual Analysis for {target_country} ===")
    
    # Get country data
    country_df = country_data[country_data['Country_Name'] == target_country]
    
    # Get latest year data
    latest_year = country_df['Year'].max()
    base_case = country_df[country_df['Year'] == latest_year].iloc[0].copy()
    
    # Create ideal scenario (multiple interventions)
    ideal_scenario = base_case.copy()
    ideal_scenario['School_enrollment_secondary_%_gross'] *= 1.2  # +20%
    ideal_scenario['GDP_per_capita_current_US$'] *= 1.3          # +30%
    ideal_scenario['CELL'] *= 1.4                                 # +40%
    ideal_scenario['Engineering'] *= 1.4                          # +40%
    ideal_scenario['Wind_EG'] *= 1.5                              # +50%
    ideal_scenario['Solar_EG'] *= 1.5                             # +50%
    
    # Prepare for prediction
    scenarios = {
        'Current Scenario': base_case,
        'Ideal Intervention Scenario': ideal_scenario
    }
    
    # Scale features
    all_features = country_data[feature_cols].values
    scaler_X = StandardScaler()
    scaler_X.fit(all_features)
    
    # Scale target for inverse transform
    scaler_y = StandardScaler()
    scaler_y.fit(country_data['IP_Index'].values.reshape(-1, 1))
    
    # Get predictions
    predictions = {}
    for name, scenario in scenarios.items():
        X_scenario = scenario[feature_cols].values.reshape(1, -1)
        X_scaled = scaler_X.transform(X_scenario)
        pred_scaled = pretrained_model.predict(X_scaled)
        pred_orig = scaler_y.inverse_transform(pred_scaled.reshape(-1, 1))[0, 0]
        predictions[name] = pred_orig
    
    print(f"Counterfactual predictions: {predictions}")
    
    return predictions

# ================= Counterfactual Bar Chart =================
def plot_counterfactual_chart(predictions, target_country='South Africa'):
    """Create counterfactual comparison bar chart"""
    print("\n=== Generating Counterfactual Bar Chart ===")
    
    # Prepare data for plotting
    scenarios = list(predictions.keys())
    values = list(predictions.values())
    
    # Calculate improvement
    improvement = values[1] - values[0]
    improvement_pct = (improvement / values[0]) * 100
    
    # Plot bar chart
    plt.figure(figsize=(10, 6))
    bars = plt.bar(scenarios, values, color=['skyblue', 'green'])
    
    # Add value labels
    for bar, value in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width()/2, value + 1, f"{value:.1f}", ha='center', va='bottom')
    
    # Add improvement annotation
    plt.text(0.5, max(values) * 1.1, f"Improvement: +{improvement:.1f} ({improvement_pct:.1f}%)", 
             ha='center', fontsize=12, color='green', fontweight='bold')
    
    # Customize plot
    plt.xlabel('Scenario')
    plt.ylabel('Predicted Industrial Potential (2030)')
    plt.title(f'Counterfactual Analysis for {target_country}')
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    
    # Save plot
    save_path = os.path.join(FIGURE_DIR, f"figure6_counterfactual_{target_country.replace(' ', '_')}.png")
    plt.savefig(save_path)
    plt.savefig(save_path.replace('.png', '.pdf'))
    plt.close()
    
    print(f"Counterfactual chart saved: {save_path}")

# ================= Time Series Forecast Plot =================
def plot_time_series_forecast(country_data, future_years, forecast_mean,
                              forecast_std, target_country='South Africa',
                              train_rmse=None, test_rmse=None):
    """
    Create academic-quality time series forecast plot.
    Delegates to plot_forecast.py for publication-grade rendering.
    """
    print("\n=== Generating Time Series Forecast Plot ===")

    # Get historical data
    country_df = country_data[country_data['Country_Name'] == target_country].sort_values('Year')
    historical_years = country_df['Year'].values
    historical_values = country_df['IP_Index'].values

    save_path = os.path.join(
        FIGURE_DIR,
        f"figure6_forecast_{target_country.replace(' ', '_')}.png",
    )

    ci_info = plot_forecast_with_ci(
        historical_years=historical_years,
        historical_values=historical_values,
        forecast_years=future_years,
        forecast_mean=forecast_mean,
        forecast_std=forecast_std,
        save_path=save_path,
        target_country=target_country,
        train_rmse=train_rmse,
        test_rmse=test_rmse,
        n_mc_samples=MC_DROPOUT_SAMPLES,
    )

    return ci_info

# ================= Main Experiment =================
def run_experiment():
    print("=" * 70)
    print("  Figure 6: Policy Intervention Simulation and Future Prediction")
    print("  Using LSTM + Monte Carlo Dropout for Uncertainty Quantification")
    print("=" * 70)

    # Load data
    full_df, feature_cols = load_data()

    # Load pre-trained model
    pretrained_model = load_pretrained_model()

    # Target country for analysis
    target_country = 'South Africa'

    # ─── Part 1: Time Series Forecasting (MC Dropout) ───
    country_data = full_df[full_df['Country_Name'] == target_country]
    if not country_data.empty:
        # Train LSTM model (returns 6 values now)
        model, scaler_X, scaler_y, window_size, train_rmse, test_rmse = \
            train_time_series_model(country_data, feature_cols)

        # MC Dropout forecast
        future_years, forecast_mean, forecast_std, all_trajectories = \
            mc_dropout_forecast(
                country_data, model, scaler_X, scaler_y,
                window_size, feature_cols,
            )

        # Plot academic-quality forecast
        ci_info = plot_time_series_forecast(
            full_df, future_years, forecast_mean, forecast_std,
            target_country=target_country,
            train_rmse=train_rmse,
            test_rmse=test_rmse,
        )

    # ─── Part 2: Policy Intervention Analysis ───
    predictions = policy_intervention_analysis(
        full_df, feature_cols, pretrained_model, target_country
    )
    plot_waterfall_chart(predictions, target_country)

    # ─── Part 3: Counterfactual Analysis ───
    counterfactual_preds = counterfactual_analysis(
        full_df, feature_cols, pretrained_model, target_country
    )
    plot_counterfactual_chart(counterfactual_preds, target_country)

    # ─── Save results ───
    print("\nSaving results...")

    # Policy analysis results
    policy_results_df = pd.DataFrame(predictions)
    policy_results_df.to_csv(
        os.path.join(OUTPUT_DIR, f"policy_intervention_results_{target_country.replace(' ', '_')}.csv"),
        index=False,
    )

    # Counterfactual results
    counterfactual_df = pd.DataFrame(
        list(counterfactual_preds.items()),
        columns=['Scenario', 'Predicted_IP_Index'],
    )
    counterfactual_df.to_csv(
        os.path.join(OUTPUT_DIR, f"counterfactual_results_{target_country.replace(' ', '_')}.csv"),
        index=False,
    )

    # Forecast results (with MC Dropout statistics)
    if 'future_years' in locals() and 'forecast_mean' in locals():
        forecast_df = pd.DataFrame({
            'Year': future_years,
            'Predicted_IP_Index_Mean': np.round(forecast_mean, 4),
            'Predicted_IP_Index_Std': np.round(forecast_std, 4),
            'CI_95_Lower': np.round(forecast_mean - 1.96 * forecast_std, 4),
            'CI_95_Upper': np.round(forecast_mean + 1.96 * forecast_std, 4),
            'CI_80_Lower': np.round(forecast_mean - 1.28 * forecast_std, 4),
            'CI_80_Upper': np.round(forecast_mean + 1.28 * forecast_std, 4),
        })
        forecast_df.to_csv(
            os.path.join(OUTPUT_DIR, f"future_forecast_{target_country.replace(' ', '_')}.csv"),
            index=False,
        )

        # Save all MC trajectories for reproducibility
        traj_df = pd.DataFrame(
            all_trajectories,
            columns=[f"Year_{y}" for y in future_years],
        )
        traj_df.to_csv(
            os.path.join(OUTPUT_DIR, f"mc_trajectories_{target_country.replace(' ', '_')}.csv"),
            index=False,
        )

    print(f"\n{'=' * 70}")
    print(f"  Experiment Completed Successfully!")
    print(f"  Country: {target_country}")
    print(f"  Results: {OUTPUT_DIR}")
    print(f"{'=' * 70}")

if __name__ == "__main__":
    run_experiment()