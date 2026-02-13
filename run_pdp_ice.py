"""
Figure 4：PDP/ICE 可解释性分析（基于 Figure3 SHAP 识别的经济与人口类特征）
=============================================================================

对 Figure3 SHAP 分析中重要性较高的经济、人口类特征，计算偏依赖图(PDP)与个体条件期望(ICE)，
以深化 DNN 模型「特征 → IP Index」的可解释性。

特征来源：Figure3/results/shap_feature_importance_table.csv（按 mean_abs_shap 排序，
取经济与人口类：GNI、GDP、Population_density、Surface_area 等）

前置：Figure1 的 best_dnn_model.pth；Figure1 的 dataset_random_split_train/test.csv
运行：python run_pdp_ice.py
"""

import os
import re
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=FutureWarning)

# 添加 Figure1 路径以导入 DNN 模型
FIGURE1_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Figure1")
FIGURE3_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Figure3")
sys.path.insert(0, FIGURE1_DIR)
from models import PyTorchDNNRegressor
from sklearn.preprocessing import StandardScaler

# ================= 配置 =================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(CURRENT_DIR, "results")
PDP_ICE_DIR = os.path.join(OUTPUT_DIR, "pdp_ice")
TABLES_DIR = os.path.join(PDP_ICE_DIR, "tables")
PDP_PLOTS_DIR = os.path.join(PDP_ICE_DIR, "pdp_plots")
ICE_PLOTS_DIR = os.path.join(PDP_ICE_DIR, "ice_plots")
EXCLUDE_COLS = ["Country_Code", "Country_Name", "Year", "IP_Index"]

# 经济与人口类特征（来自 Figure3 SHAP 重要性排序，Top 经济/人口）
# 若 Figure3 的 shap_feature_importance_table 存在，可从中读取；否则使用默认列表
FEATURES_FROM_SHAP = [
    "GNI_per_capita_PPP_current_international_$",
    "GNI_per_capita_Atlas_method_current_US$",
    "Population_density_people_per_sq._km_of_land_area",
    "GDP_current_US$",
    "Surface_area_sq._km",
    "GDP_per_capita_current_US$",
]

GRID_RESOLUTION = 30
ICE_SAMPLES = 60
RANDOM_STATE = 42

# 绘图风格：Arial 12pt，PDF Type 42（Illustrator 可编辑）
_preferred_fonts = ["Arial", "Helvetica", "DejaVu Sans"]
_available_fonts = set(f.name for f in fm.fontManager.ttflist)
_font_family = "DejaVu Sans"
for _f in _preferred_fonts:
    if _f in _available_fonts:
        _font_family = _f
        break

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": [_font_family],
    "font.size": 12,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": False,
})


def _safe_filename(feature_name):
    """特征名 → 文件名安全字符串（与既有 Figure4 命名一致）"""
    s = feature_name.replace("US$", "USusd").replace("$", "usd")
    s = re.sub(r"[^\w.]", "_", s)
    return s


# 输出尺度：False=原始 IP Index（更易解读）；True=标准化（与既有 Figure4 结果一致）
USE_SCALED_OUTPUT = True


class DNNPredictorWrapper:
    """封装 DNN + scalers；输入原始特征，输出原始或标准化 IP"""

    def __init__(self, model, scaler_X, scaler_y, feature_cols, use_scaled=False):
        self.model = model
        self.scaler_X = scaler_X
        self.scaler_y = scaler_y
        self.feature_cols = feature_cols
        self.use_scaled = use_scaled

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        X_scaled = self.scaler_X.transform(X)
        pred_scaled = self.model.predict(X_scaled).flatten()
        if self.use_scaled:
            return pred_scaled
        return self.scaler_y.inverse_transform(pred_scaled.reshape(-1, 1)).flatten()


def load_data_and_model():
    """加载 Figure1 数据与 DNN 模型（与 Figure3 一致）"""
    train_path = os.path.join(FIGURE1_DIR, "dataset_random_split_train.csv")
    test_path = os.path.join(FIGURE1_DIR, "dataset_random_split_test.csv")
    if not os.path.exists(train_path):
        raise FileNotFoundError(
            f"Dataset not found: {train_path}. Run Figure1/run_comparison.py first."
        )

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    full_df = pd.concat([train_df, test_df], ignore_index=True)

    feature_cols = [c for c in full_df.columns if c not in EXCLUDE_COLS]
    X_full = full_df[feature_cols].values.astype(np.float64)
    X_train = train_df[feature_cols].values.astype(np.float64)
    y_train = train_df["IP_Index"].values

    scaler_X = StandardScaler()
    scaler_X.fit(X_train)
    scaler_y = StandardScaler()
    scaler_y.fit(y_train.reshape(-1, 1))

    model_path = os.path.join(FIGURE1_DIR, "results", "best_dnn_model.pth")
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"DNN model not found: {model_path}. Run Figure1/run_comparison.py first."
        )
    model = PyTorchDNNRegressor.load_model(model_path, device="cpu")

    return X_full, feature_cols, scaler_X, scaler_y, model


def get_target_features(feature_cols):
    """从 Figure3 SHAP 表或默认列表确定要分析的特征"""
    shap_path = os.path.join(FIGURE3_DIR, "results", "shap_feature_importance_table.csv")
    if os.path.exists(shap_path):
        imp = pd.read_csv(shap_path)
        # 经济与人口类：包含 GDP、GNI、Population、Surface、Rural、Urban
        econ_demo = [
            "GDP", "GNI", "Population", "Surface", "Rural", "Urban",
            "density", "capita", "area"
        ]
        available = [f for f in imp["feature"].values if f in feature_cols]
        target = [
            f for f in available
            if any(kw in f for kw in econ_demo)
        ]
        # 取 Top 6（按 SHAP 表顺序已按 mean_abs_shap 排序）
        target = target[:6]
    else:
        target = [f for f in FEATURES_FROM_SHAP if f in feature_cols]

    if not target:
        target = [f for f in FEATURES_FROM_SHAP if f in feature_cols]
    return target


def compute_pdp_ice(wrapper, X, feature_cols, target_feature):
    """计算 PDP 与 ICE"""
    idx = feature_cols.index(target_feature)
    feat_vals = X[:, idx]
    percentiles = np.linspace(2, 98, GRID_RESOLUTION)
    grid = np.percentile(feat_vals, percentiles)
    grid = np.unique(grid)
    if len(grid) < 2:
        grid = np.linspace(feat_vals.min(), feat_vals.max(), GRID_RESOLUTION)

    rng = np.random.RandomState(RANDOM_STATE)
    n_samples = min(ICE_SAMPLES, len(X))
    sample_idx = (
        rng.choice(len(X), n_samples, replace=False)
        if len(X) > n_samples
        else np.arange(len(X))
    )
    X_sub = X[sample_idx]

    ice = np.zeros((len(sample_idx), len(grid)))
    for i in range(len(sample_idx)):
        row = np.array(X_sub[i], copy=True, dtype=np.float64)
        for j, gv in enumerate(grid):
            row[idx] = gv
            pred = wrapper.predict(row.reshape(1, -1))
            ice[i, j] = float(pred[0])
    pdp = ice.mean(axis=0)
    return grid, pdp, ice


def plot_pdp(grid, pdp, target_feature, save_path, use_scaled=False):
    """绘制 PDP 图"""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(grid, pdp, color="#2980B9", linewidth=2.5, label="PDP")
    ax.set_xlabel(target_feature, fontsize=12)
    ax.set_ylabel("Predicted IP Index (scaled)" if use_scaled else "Predicted IP Index", fontsize=12)
    ax.set_title(f"Partial Dependence Plot: {target_feature}", fontsize=12, fontweight="bold")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(save_path.replace(".png", ".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_ice(grid, ice, target_feature, save_path, use_scaled=False):
    """绘制 ICE 图"""
    fig, ax = plt.subplots(figsize=(8, 5))
    for i in range(min(50, ice.shape[0])):
        ax.plot(grid, ice[i], color="#95A5A6", alpha=0.15, linewidth=0.8)
    pdp = ice.mean(axis=0)
    ax.plot(grid, pdp, color="#2980B9", linewidth=2.5, label="PDP (mean)")
    ax.set_xlabel(target_feature, fontsize=12)
    ylabel = "Predicted IP Index (scaled)" if use_scaled else "Predicted IP Index"
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(f"Individual Conditional Expectation: {target_feature}", fontsize=12, fontweight="bold")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(save_path.replace(".png", ".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    print("=" * 60)
    print("  Figure 4: PDP/ICE Analysis (Economic & Demographic Features)")
    print("  基于 Figure3 SHAP 识别的经济与人口类特征")
    print("=" * 60)

    for d in [TABLES_DIR, PDP_PLOTS_DIR, ICE_PLOTS_DIR]:
        os.makedirs(d, exist_ok=True)

    print("Loading data and model...")
    X, feature_cols, scaler_X, scaler_y, model = load_data_and_model()
    wrapper = DNNPredictorWrapper(
        model, scaler_X, scaler_y, feature_cols, use_scaled=USE_SCALED_OUTPUT
    )

    target_features = get_target_features(feature_cols)
    print(f"Target features ({len(target_features)}): {target_features}")

    run_log_rows = []
    for feat in target_features:
        print(f"  Computing PDP/ICE: {feat}...")
        grid, pdp, ice = compute_pdp_ice(wrapper, X, feature_cols, feat)

        # 保存 pdp_curve CSV（与既有格式一致）
        safe_name = _safe_filename(feat)
        curve_path = os.path.join(TABLES_DIR, f"pdp_curve_{safe_name}.csv")
        pd.DataFrame({feat: grid, "pdp_prediction": pdp}).to_csv(
            curve_path, index=False, encoding="utf-8-sig"
        )

        run_log_rows.append({
            "feature": feat,
            "grid_min": float(grid.min()),
            "grid_max": float(grid.max()),
            "pdp_min": float(pdp.min()),
            "pdp_max": float(pdp.max()),
        })

        # 保存 PDP 图
        pdp_path = os.path.join(PDP_PLOTS_DIR, f"pdp_{safe_name}.png")
        plot_pdp(grid, pdp, feat, pdp_path, use_scaled=USE_SCALED_OUTPUT)

        # 保存 ICE 图
        ice_path = os.path.join(ICE_PLOTS_DIR, f"ice_{safe_name}.png")
        plot_ice(grid, ice, feat, ice_path, use_scaled=USE_SCALED_OUTPUT)

    pd.DataFrame(run_log_rows).to_csv(
        os.path.join(TABLES_DIR, "pdp_ice_run_log.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    print(f"\n[Figure 4] 完成。输出目录: {PDP_ICE_DIR}")
    print(f"  - tables/: pdp_curve_*.csv, pdp_ice_run_log.csv")
    print(f"  - pdp_plots/: pdp_*.png, pdp_*.pdf")
    print(f"  - ice_plots/: ice_*.png, ice_*.pdf")


if __name__ == "__main__":
    main()
