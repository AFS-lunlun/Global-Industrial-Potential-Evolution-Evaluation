"""
Figure 5: Global Industrial Potential Spatial-Temporal Analysis

Outputs:
1) Choropleth maps for selected years (default: 2010, 2020, 2030)
2) Gravity-center movement trajectory across years
3) Prepared country-year panel CSV

Notes:
- 2030 is generated as a scenario forecast by default:
  country-level feature linear extrapolation to 2030, then DNN prediction.
- If you already have a 2030 feature table, replace the extrapolation step as needed.
"""
import os
import sys
import warnings
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch


# -------------------- Paths --------------------
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
EXPERIMENT_DIR = os.path.dirname(CURRENT_DIR)
PROJECT_DIR = os.path.dirname(EXPERIMENT_DIR)
FIGURE1_DIR = os.path.join(EXPERIMENT_DIR, "Figure1")
DATA_DIR = os.path.join(PROJECT_DIR, "data", "build_train_and_predicate_dataset")
RESULT_DIR = os.path.join(CURRENT_DIR, "results")
DATA_OUT_DIR = os.path.join(CURRENT_DIR, "data")

MODEL_PATH = os.path.join(FIGURE1_DIR, "results", "best_dnn_model.pth")
RANDOM_TRAIN_PATH = os.path.join(FIGURE1_DIR, "dataset_random_split_train.csv")

TRAIN_DATASET_PATH = os.path.join(DATA_DIR, "train_dataset.csv")
VAL_DATASET_PATH = os.path.join(DATA_DIR, "val_dataset.csv")
PRED_INPUT_PATH = os.path.join(DATA_DIR, "prediction_dataset.csv")

PANEL_OUT_PATH = os.path.join(RESULT_DIR, "figure5_country_year_ip.csv")
GRAVITY_OUT_PATH = os.path.join(RESULT_DIR, "gravity_center_by_year.csv")
CENTROID_CACHE_PATH = os.path.join(DATA_OUT_DIR, "country_centroids_iso3.csv")
NATURAL_EARTH_LOCAL_ZIP = os.path.join(DATA_OUT_DIR, "ne_110m_admin_0_countries.zip")
NATURAL_EARTH_URL = "https://naturalearth.s3.amazonaws.com/110m_cultural/ne_110m_admin_0_countries.zip"

sys.path.insert(0, FIGURE1_DIR)
from models import PyTorchDNNRegressor


# -------------------- Config --------------------
EXCLUDE_COLS = ["Country_Code", "Country_Name", "Year", "IP_Index"]
SNAPSHOT_YEARS = [2010, 2020, 2030]
PLOT_YEARS_FOR_GRAVITY = list(range(2000, 2031))
PRED_2030_EXTERNAL_PATH = os.path.join(RESULT_DIR, "prediction_2030_by_country.csv")

BUILD_2030_SCENARIO = True
TARGET_YEAR_SCENARIO = 2030
EXTRAPOLATION_WINDOW = 5
MIN_POINTS_FOR_TREND = 2
USE_EXTERNAL_2030_IF_AVAILABLE = True

# If requested year has no data, use nearest available year.
ALLOW_NEAREST_YEAR_FALLBACK = True

# Figure style (persistent standard): Arial, size 12, export PNG + editable PDF.
FONT_FAMILY = "Arial"
FONT_SIZE = 12


def ensure_dirs():
    os.makedirs(RESULT_DIR, exist_ok=True)
    os.makedirs(DATA_OUT_DIR, exist_ok=True)


def require_plotly():
    try:
        import plotly.express as px  # noqa: F401
        import plotly.graph_objects as go  # noqa: F401
    except Exception as exc:
        raise ImportError(
            "This script requires plotly. Install with: pip install plotly kaleido"
        ) from exc


def apply_plot_style(fig):
    fig.update_layout(
        font=dict(family=FONT_FAMILY, size=FONT_SIZE),
        title=dict(font=dict(family=FONT_FAMILY, size=FONT_SIZE + 1)),
    )


def load_core_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df = pd.read_csv(TRAIN_DATASET_PATH)
    val_df = pd.read_csv(VAL_DATASET_PATH)
    pred_input_df = pd.read_csv(PRED_INPUT_PATH)
    return train_df, val_df, pred_input_df


def get_feature_columns(df_for_schema: pd.DataFrame) -> List[str]:
    return [c for c in df_for_schema.columns if c not in EXCLUDE_COLS]


def load_scalers_from_random_train(feature_cols: List[str]) -> Tuple[StandardScaler, StandardScaler]:
    if not os.path.exists(RANDOM_TRAIN_PATH):
        raise FileNotFoundError(
            f"Missing random-train file for scaler rebuild: {RANDOM_TRAIN_PATH}"
        )
    random_train_df = pd.read_csv(RANDOM_TRAIN_PATH)
    if not set(feature_cols).issubset(random_train_df.columns):
        missing = sorted(list(set(feature_cols) - set(random_train_df.columns)))
        raise ValueError(f"Feature mismatch between random-train and input data: {missing}")

    scaler_x = StandardScaler()
    scaler_y = StandardScaler()
    scaler_x.fit(random_train_df[feature_cols].values.astype(np.float32))
    scaler_y.fit(random_train_df["IP_Index"].values.reshape(-1, 1).astype(np.float32))
    return scaler_x, scaler_y


def load_dnn():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Missing trained DNN model: {MODEL_PATH}")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    return PyTorchDNNRegressor.load_model(MODEL_PATH, device=device)


def predict_ip(
    model: PyTorchDNNRegressor,
    scaler_x: StandardScaler,
    scaler_y: StandardScaler,
    df: pd.DataFrame,
    feature_cols: List[str],
) -> np.ndarray:
    x_raw = df[feature_cols].values.astype(np.float32)
    x_scaled = scaler_x.transform(x_raw)
    y_pred_scaled = model.predict(x_scaled)
    y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
    return y_pred


def extrapolate_to_target_year(
    pred_input_df: pd.DataFrame,
    feature_cols: List[str],
    target_year: int = TARGET_YEAR_SCENARIO,
    window: int = EXTRAPOLATION_WINDOW,
    min_points: int = MIN_POINTS_FOR_TREND,
) -> pd.DataFrame:
    rows = []
    grouped = pred_input_df.groupby("Country_Code", dropna=False)

    for country_code, g in grouped:
        g = g.sort_values("Year")
        if g.empty:
            continue

        # If target year already exists, skip extrapolation for this country.
        if int(target_year) in set(g["Year"].astype(int).tolist()):
            continue

        latest_row = g.iloc[-1]
        out = {
            "Country_Code": country_code,
            "Country_Name": latest_row.get("Country_Name", np.nan),
            "Year": int(target_year),
        }

        g_tail = g.tail(window)
        years_all = g_tail["Year"].astype(float).values

        valid_country = True
        for feat in feature_cols:
            y_vals = g_tail[feat].astype(float).values
            valid_mask = np.isfinite(years_all) & np.isfinite(y_vals)
            years = years_all[valid_mask]
            values = y_vals[valid_mask]

            if len(values) == 0:
                valid_country = False
                break
            if len(values) < min_points:
                pred_feat = float(values[-1])
            else:
                slope, intercept = np.polyfit(years, values, 1)
                pred_feat = float(slope * target_year + intercept)
            # Keep non-negative by default for this feature family.
            out[feat] = max(pred_feat, 0.0)

        if valid_country:
            rows.append(out)

    if not rows:
        return pd.DataFrame(columns=["Country_Code", "Country_Name", "Year"] + feature_cols)
    return pd.DataFrame(rows)


def build_country_year_panel() -> pd.DataFrame:
    print("Loading core datasets...")
    train_df, val_df, pred_input_df = load_core_data()
    labeled_df = pd.concat([train_df, val_df], ignore_index=True)

    feature_cols = get_feature_columns(train_df)
    if not set(feature_cols).issubset(pred_input_df.columns):
        missing = sorted(list(set(feature_cols) - set(pred_input_df.columns)))
        raise ValueError(f"Prediction input lacks required feature columns: {missing}")

    print("Rebuilding scalers from Figure1 random train split...")
    scaler_x, scaler_y = load_scalers_from_random_train(feature_cols)

    print("Loading trained DNN model...")
    dnn = load_dnn()

    print("Predicting industrial potential on prediction_dataset...")
    pred_values = predict_ip(dnn, scaler_x, scaler_y, pred_input_df, feature_cols)
    pred_panel = pred_input_df[["Country_Code", "Country_Name", "Year"]].copy()
    pred_panel["Industrial_Potential"] = pred_values
    pred_panel["Value_Source"] = "predicted_model"

    # Optional 2030 panel from external script output or internal scenario fallback.
    scenario_panel = pd.DataFrame()
    if USE_EXTERNAL_2030_IF_AVAILABLE and os.path.exists(PRED_2030_EXTERNAL_PATH):
        print(f"Loading external 2030 predictions: {PRED_2030_EXTERNAL_PATH}")
        ext_df = pd.read_csv(PRED_2030_EXTERNAL_PATH)
        required_cols = {"Country_Code", "Predicted_IP_2030"}
        if not required_cols.issubset(ext_df.columns):
            missing = sorted(list(required_cols - set(ext_df.columns)))
            raise ValueError(f"External 2030 file missing required columns: {missing}")
        scenario_panel = ext_df.copy()
        if "Country_Name" not in scenario_panel.columns:
            scenario_panel["Country_Name"] = np.nan
        if "Year" not in scenario_panel.columns:
            scenario_panel["Year"] = TARGET_YEAR_SCENARIO
        scenario_panel["Year"] = scenario_panel["Year"].fillna(TARGET_YEAR_SCENARIO).astype(int)
        scenario_panel = scenario_panel.rename(columns={"Predicted_IP_2030": "Industrial_Potential"})
        scenario_panel = scenario_panel[["Country_Code", "Country_Name", "Year", "Industrial_Potential"]]
        scenario_panel["Value_Source"] = "predicted_2030_external"
    elif BUILD_2030_SCENARIO:
        print("Building 2030 scenario features via country-level linear extrapolation...")
        scenario_features = extrapolate_to_target_year(
            pred_input_df,
            feature_cols=feature_cols,
            target_year=TARGET_YEAR_SCENARIO,
            window=EXTRAPOLATION_WINDOW,
            min_points=MIN_POINTS_FOR_TREND,
        )
        if len(scenario_features) > 0:
            print(f"Predicting {TARGET_YEAR_SCENARIO} scenario values for {len(scenario_features)} countries...")
            scenario_values = predict_ip(dnn, scaler_x, scaler_y, scenario_features, feature_cols)
            scenario_panel = scenario_features[["Country_Code", "Country_Name", "Year"]].copy()
            scenario_panel["Industrial_Potential"] = scenario_values
            scenario_panel["Value_Source"] = "predicted_extrapolated_2030"
        else:
            print("No 2030 scenario rows generated.")

    actual_panel = labeled_df[["Country_Code", "Country_Name", "Year", "IP_Index"]].copy()
    actual_panel = actual_panel.rename(columns={"IP_Index": "Industrial_Potential"})
    actual_panel["Value_Source"] = "actual"

    panel = pd.concat([actual_panel, pred_panel, scenario_panel], ignore_index=True)
    panel["Year"] = panel["Year"].astype(int)

    # De-duplicate by preferring actual > predicted_model > external_2030 > extrapolated_2030.
    source_rank = {
        "actual": 0,
        "predicted_model": 1,
        "predicted_2030_external": 2,
        "predicted_extrapolated_2030": 3,
    }
    panel["source_rank"] = panel["Value_Source"].map(source_rank).fillna(99).astype(int)
    panel = panel.sort_values(["Country_Code", "Year", "source_rank"])
    panel = panel.drop_duplicates(subset=["Country_Code", "Year"], keep="first").drop(columns=["source_rank"])

    # Clean potential invalid records.
    panel = panel[np.isfinite(panel["Industrial_Potential"].values)].copy()
    panel = panel.dropna(subset=["Country_Code", "Year", "Industrial_Potential"])
    panel.to_csv(PANEL_OUT_PATH, index=False)
    print(f"Panel saved: {PANEL_OUT_PATH} (rows={len(panel)})")
    return panel


def maybe_export_static_images(fig, out_png_path: str, out_pdf_path: str):
    try:
        fig.write_image(out_png_path, scale=2)
        fig.write_image(out_pdf_path)
    except Exception as exc:
        warnings.warn(
            f"Static export failed ({out_png_path}, {out_pdf_path}). "
            "Install kaleido for PNG/PDF export. Error: " + str(exc)
        )


def pick_year_or_nearest(panel: pd.DataFrame, year: int) -> int:
    years = sorted(panel["Year"].unique().tolist())
    if year in years:
        return year
    if not ALLOW_NEAREST_YEAR_FALLBACK:
        return year
    return int(min(years, key=lambda y: abs(y - year)))


def plot_choropleths(panel: pd.DataFrame, snapshot_years: List[int]):
    require_plotly()
    import plotly.express as px

    # Keep consistent color range across snapshot years.
    panel_for_range = panel[np.isfinite(panel["Industrial_Potential"])].copy()
    cmin = float(panel_for_range["Industrial_Potential"].quantile(0.02))
    cmax = float(panel_for_range["Industrial_Potential"].quantile(0.98))
    if cmin >= cmax:
        cmin = float(panel_for_range["Industrial_Potential"].min())
        cmax = float(panel_for_range["Industrial_Potential"].max())

    for requested_year in snapshot_years:
        used_year = pick_year_or_nearest(panel, requested_year)
        df_y = panel[panel["Year"] == used_year].copy()
        if len(df_y) == 0:
            print(f"Skip choropleth for {requested_year}: no data.")
            continue

        title = f"Global Industrial Potential - {requested_year}"
        if used_year != requested_year:
            title += f" (fallback to {used_year})"

        fig = px.choropleth(
            df_y,
            locations="Country_Code",
            locationmode="ISO-3",
            color="Industrial_Potential",
            hover_name="Country_Name",
            hover_data={
                "Year": True,
                "Industrial_Potential": ":.3f",
                "Value_Source": True,
                "Country_Code": True,
            },
            color_continuous_scale="RdYlBu_r",
            range_color=(cmin, cmax),
            title=title,
        )
        fig.update_layout(
            margin=dict(l=10, r=10, t=60, b=10),
            coloraxis_colorbar=dict(title="Industrial Potential"),
        )
        apply_plot_style(fig)

        stem = f"choropleth_{requested_year}"
        html_path = os.path.join(RESULT_DIR, f"{stem}.html")
        png_path = os.path.join(RESULT_DIR, f"{stem}.png")
        pdf_path = os.path.join(RESULT_DIR, f"{stem}.pdf")
        fig.write_html(html_path)
        maybe_export_static_images(fig, png_path, pdf_path)
        print(f"Saved choropleth: {html_path}, {png_path}, {pdf_path}")


def load_country_centroids() -> pd.DataFrame:
    # Priority 1: local cache
    if os.path.exists(CENTROID_CACHE_PATH):
        cdf = pd.read_csv(CENTROID_CACHE_PATH)
        required = {"Country_Code", "Longitude", "Latitude"}
        if required.issubset(cdf.columns):
            return cdf[list(required)].copy()

    # Priority 2: derive from geopandas natural earth.
    try:
        import geopandas as gpd
    except Exception as exc:
        raise ImportError(
            "Gravity-center plotting needs country centroids. "
            "Provide `Figure 5/data/country_centroids_iso3.csv` with columns "
            "[Country_Code, Longitude, Latitude], or install geopandas."
        ) from exc

    world = load_world_boundaries(gpd)
    iso_col = infer_iso3_column(world)
    world = world[world[iso_col].notna()].copy()
    world = world[world[iso_col].astype(str) != "-99"].copy()
    world = world.to_crs(epsg=4326)
    world["centroid"] = world.geometry.centroid
    cdf = pd.DataFrame(
        {
            "Country_Code": world[iso_col].astype(str).values,
            "Longitude": world["centroid"].x.values.astype(float),
            "Latitude": world["centroid"].y.values.astype(float),
        }
    ).drop_duplicates(subset=["Country_Code"])
    cdf.to_csv(CENTROID_CACHE_PATH, index=False)
    print(f"Cached country centroids: {CENTROID_CACHE_PATH}")
    return cdf


def load_world_boundaries(gpd):
    # 1) geopandas < 1.0 built-in dataset
    try:
        if hasattr(gpd, "datasets"):
            legacy_path = gpd.datasets.get_path("naturalearth_lowres")
            if legacy_path:
                return gpd.read_file(legacy_path)
    except Exception:
        pass

    # 2) local Natural Earth zip if provided
    if os.path.exists(NATURAL_EARTH_LOCAL_ZIP):
        return gpd.read_file(NATURAL_EARTH_LOCAL_ZIP)

    # 3) remote Natural Earth zip (geopandas >= 1.0 path)
    try:
        return gpd.read_file(NATURAL_EARTH_URL)
    except Exception as exc:
        raise RuntimeError(
            "Failed to load world boundaries. "
            "Please download Natural Earth countries zip to "
            f"`{NATURAL_EARTH_LOCAL_ZIP}` or ensure network access.\n"
            f"Remote source: {NATURAL_EARTH_URL}"
        ) from exc


def infer_iso3_column(world: pd.DataFrame) -> str:
    candidates = ["iso_a3", "ISO_A3", "ADM0_A3", "adm0_a3"]
    for col in candidates:
        if col in world.columns:
            return col
    raise ValueError(
        "Cannot find ISO3 column in world boundaries. "
        f"Available columns sample: {list(world.columns)[:20]}"
    )


def spherical_weighted_center(lon_deg: np.ndarray, lat_deg: np.ndarray, w: np.ndarray) -> Tuple[float, float]:
    lon = np.radians(lon_deg)
    lat = np.radians(lat_deg)
    x = np.cos(lat) * np.cos(lon)
    y = np.cos(lat) * np.sin(lon)
    z = np.sin(lat)
    ws = np.sum(w)
    if ws <= 0:
        raise ValueError("Weight sum must be positive.")
    xw = np.sum(w * x) / ws
    yw = np.sum(w * y) / ws
    zw = np.sum(w * z) / ws

    lon_c = np.degrees(np.arctan2(yw, xw))
    hyp = np.sqrt(xw * xw + yw * yw)
    lat_c = np.degrees(np.arctan2(zw, hyp))
    return float(lon_c), float(lat_c)


def compute_gravity_centers(panel: pd.DataFrame) -> pd.DataFrame:
    cdf = load_country_centroids()
    merged = panel.merge(cdf, on="Country_Code", how="left")
    merged = merged.dropna(subset=["Longitude", "Latitude", "Industrial_Potential"]).copy()

    out_rows = []
    years = sorted(set(merged["Year"].astype(int).tolist()))
    years = [y for y in years if y in PLOT_YEARS_FOR_GRAVITY]

    for year in years:
        g = merged[merged["Year"] == year].copy()
        if len(g) < 3:
            continue

        weights = g["Industrial_Potential"].astype(float).values
        # Avoid negative weights in center calculation.
        weights = np.clip(weights, a_min=0.0, a_max=None)
        mask = np.isfinite(weights) & (weights > 0)
        if int(mask.sum()) < 3:
            continue

        lon_vals = g.loc[mask, "Longitude"].astype(float).values
        lat_vals = g.loc[mask, "Latitude"].astype(float).values
        w_vals = weights[mask]

        lon_c, lat_c = spherical_weighted_center(lon_vals, lat_vals, w_vals)
        out_rows.append(
            {
                "Year": int(year),
                "Center_Longitude": lon_c,
                "Center_Latitude": lat_c,
                "Countries_Used": int(mask.sum()),
                "Weight_Sum": float(w_vals.sum()),
            }
        )

    gravity_df = pd.DataFrame(out_rows).sort_values("Year")
    gravity_df.to_csv(GRAVITY_OUT_PATH, index=False)
    print(f"Gravity centers saved: {GRAVITY_OUT_PATH} (rows={len(gravity_df)})")
    return gravity_df


def plot_gravity_movement(gravity_df: pd.DataFrame):
    require_plotly()
    import plotly.graph_objects as go

    if gravity_df.empty:
        print("Skip gravity plot: no gravity-center rows.")
        return

    fig = go.Figure()
    fig.add_trace(
        go.Scattergeo(
            lon=gravity_df["Center_Longitude"],
            lat=gravity_df["Center_Latitude"],
            mode="lines+markers+text",
            text=gravity_df["Year"].astype(str),
            textposition="top center",
            line=dict(width=2.5, color="#d62728"),
            marker=dict(size=7, color="#1f77b4"),
            name="Gravity Center Path",
            hovertemplate=(
                "Year=%{text}<br>"
                "Lon=%{lon:.2f}<br>"
                "Lat=%{lat:.2f}<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        title="Global Industrial Potential Gravity Center Movement",
        geo=dict(
            showland=True,
            landcolor="rgb(242,242,242)",
            showcountries=True,
            countrycolor="rgb(204,204,204)",
            showocean=True,
            oceancolor="rgb(230,245,255)",
            projection_type="natural earth",
        ),
        margin=dict(l=10, r=10, t=60, b=10),
    )
    apply_plot_style(fig)

    html_path = os.path.join(RESULT_DIR, "gravity_center_movement.html")
    png_path = os.path.join(RESULT_DIR, "gravity_center_movement.png")
    pdf_path = os.path.join(RESULT_DIR, "gravity_center_movement.pdf")
    fig.write_html(html_path)
    maybe_export_static_images(fig, png_path, pdf_path)
    print(f"Saved gravity movement figure: {html_path}, {png_path}, {pdf_path}")


def print_data_coverage(panel: pd.DataFrame):
    years = sorted(panel["Year"].unique().tolist())
    print(f"Panel year range: {years[0]} - {years[-1]}")
    for y in SNAPSHOT_YEARS:
        count = int((panel["Year"] == y).sum())
        print(f"Year {y}: {count} rows")


def main():
    ensure_dirs()

    panel = build_country_year_panel()
    print_data_coverage(panel)

    print("Plotting choropleths...")
    plot_choropleths(panel, SNAPSHOT_YEARS)

    print("Computing and plotting gravity-center movement...")
    gravity_df = compute_gravity_centers(panel)
    plot_gravity_movement(gravity_df)

    print("Done. Figure 5 outputs are under:", RESULT_DIR)


if __name__ == "__main__":
    main()
