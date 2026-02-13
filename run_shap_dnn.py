"""
SHAP 可解释性分析脚本：基于 Figure1 的 DNN 模型。
使用 dataset_random_split_test.csv 作为解释数据，需同时加载 train 以保持与训练时一致的标准化。
输出：特征重要性 bar、beeswarm、dependence、interaction matrix、waterfall。
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import torch
import shap

# 将 Figure1 加入路径以导入 DNN 模型
FIGURE1_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Figure1")
sys.path.insert(0, FIGURE1_DIR)
from models import PyTorchDNNRegressor

# ================= 配置 =================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(CURRENT_DIR, "results")
FIGURE_DIR = CURRENT_DIR
DATA_DIR = FIGURE1_DIR
EXCLUDE_COLS = ['Country_Code', 'Country_Name', 'Year', 'IP_Index']
BACKGROUND_SAMPLES = 100   # SHAP 背景样本数
MAX_DISPLAY_FEATURES = 24  # 汇总图最多显示特征数
TOP_N_DEPENDENCE = 6       # 画 dependence 图的前 N 个特征
WATERFALL_SAMPLES = 3      # 画 waterfall 的样本数（如 0, -1, 中间一个）
FONT_FAMILY = "Arial"
FONT_SIZE = 12
PNG_DPI = 300

os.makedirs(OUTPUT_DIR, exist_ok=True)

# 统一绘图风格：Arial 12号；PDF 使用 TrueType 字体，便于 Illustrator 编辑文本
matplotlib.rcParams["font.family"] = FONT_FAMILY
matplotlib.rcParams["font.size"] = FONT_SIZE
matplotlib.rcParams["axes.titlesize"] = FONT_SIZE
matplotlib.rcParams["axes.labelsize"] = FONT_SIZE
matplotlib.rcParams["xtick.labelsize"] = FONT_SIZE
matplotlib.rcParams["ytick.labelsize"] = FONT_SIZE
matplotlib.rcParams["legend.fontsize"] = FONT_SIZE
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42


def save_current_figure(output_dir, file_stem, dpi=PNG_DPI):
    """同名导出 PNG + 可编辑 PDF。"""
    png_path = os.path.join(output_dir, f"{file_stem}.png")
    pdf_path = os.path.join(output_dir, f"{file_stem}.pdf")
    plt.savefig(png_path, dpi=dpi, bbox_inches='tight')
    plt.savefig(pdf_path, bbox_inches='tight')


def load_and_scale():
    """加载 train/test，按 train 拟合 scaler 并变换，得到特征名与缩放后的 X/y。"""
    train_path = os.path.join(DATA_DIR, "dataset_random_split_train.csv")
    test_path = os.path.join(DATA_DIR, "dataset_random_split_test.csv")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    feature_cols = [c for c in train_df.columns if c not in EXCLUDE_COLS]
    X_train = train_df[feature_cols].values.astype(np.float32)
    y_train = train_df['IP_Index'].values
    X_test = test_df[feature_cols].values.astype(np.float32)
    y_test = test_df['IP_Index'].values

    scaler_X = StandardScaler()
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_test_scaled = scaler_X.transform(X_test)

    return (X_train_scaled, y_train, X_test_scaled, y_test,
            feature_cols, test_df[['Country_Code', 'Year']].reset_index(drop=True))


def get_trained_dnn():
    """从 Figure1/results 加载已训练 DNN。"""
    model_path = os.path.join(DATA_DIR, "results", "best_dnn_model.pth")
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    regressor = PyTorchDNNRegressor.load_model(model_path, device=device)
    return regressor


def main():
    print("Loading and scaling data...")
    (X_train, y_train, X_test, y_test,
     feature_cols, test_meta) = load_and_scale()
    n_features = len(feature_cols)

    print("Loading DNN model...")
    regressor = get_trained_dnn()
    net = regressor.model
    device = next(net.parameters()).device

    # 背景数据：从训练集抽样，用于 SHAP（GradientExplainer 用 Expected Gradients，避免 BatchNorm 批大小问题）
    net.eval()
    rng = np.random.RandomState(42)
    n_bg = min(BACKGROUND_SAMPLES, len(X_train))
    bg_idx = rng.choice(len(X_train), n_bg, replace=False)
    X_background = torch.from_numpy(X_train[bg_idx].astype(np.float32)).to(device)

    print("Building SHAP GradientExplainer (avoids BatchNorm batch-size issues)...")
    explainer = shap.GradientExplainer(net, X_background)

    print("Computing SHAP values for test set...")
    X_test_tensor = torch.from_numpy(X_test.astype(np.float32)).to(device)
    shap_values = explainer.shap_values(X_test_tensor)
    # 返回 list 时取第一个（回归单输出）
    if isinstance(shap_values, list):
        shap_values = shap_values[0]
    if isinstance(shap_values, torch.Tensor):
        shap_values = shap_values.detach().cpu().numpy()
    shap_values = np.asarray(shap_values)
    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 0]

    X_test_np = X_test if isinstance(X_test, np.ndarray) else X_test_tensor.cpu().numpy()

    # 用于 summary_plot 的 DataFrame（便于显示特征名）
    X_test_df = pd.DataFrame(X_test_np, columns=feature_cols)
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    mean_shap = shap_values.mean(axis=0)

    # ---------- 0. 输出 SHAP 表格 ----------
    print("Saving SHAP tables...")
    shap_table = pd.concat(
        [
            test_meta.reset_index(drop=True),
            pd.Series(y_test, name="Actual_IP_Index"),
            pd.DataFrame(shap_values, columns=[f"SHAP_{c}" for c in feature_cols]),
        ],
        axis=1,
    )
    shap_table.to_csv(os.path.join(OUTPUT_DIR, "shap_values_by_sample.csv"), index=False)

    importance_table = pd.DataFrame(
        {
            "feature": feature_cols,
            "mean_abs_shap": mean_abs_shap,
            "mean_shap": mean_shap,
        }
    ).sort_values("mean_abs_shap", ascending=False)
    importance_table.to_csv(os.path.join(OUTPUT_DIR, "shap_feature_importance_table.csv"), index=False)

    # ---------- 1. 特征重要性 Bar Plot ----------
    print("Saving SHAP bar plot (feature importance)...")
    plt.figure(figsize=(10, max(6, n_features * 0.25)))
    shap.summary_plot(shap_values, X_test_df, feature_names=feature_cols,
                     plot_type="bar", max_display=MAX_DISPLAY_FEATURES, show=False)
    plt.tight_layout()
    save_current_figure(OUTPUT_DIR, "shap_feature_importance_bar")
    plt.close()

    # ---------- 2. Beeswarm Plot ----------
    print("Saving SHAP beeswarm plot...")
    plt.figure(figsize=(10, max(6, n_features * 0.3)))
    shap.summary_plot(shap_values, X_test_df, feature_names=feature_cols,
                     max_display=MAX_DISPLAY_FEATURES, show=False)
    plt.tight_layout()
    save_current_figure(OUTPUT_DIR, "shap_beeswarm")
    plt.close()

    # ---------- 3. Dependence Plots（按 mean |SHAP| 取前 TOP_N）----------
    top_indices = np.argsort(mean_abs_shap)[::-1][:TOP_N_DEPENDENCE]
    dep_dir = os.path.join(OUTPUT_DIR, "dependence_plots")
    os.makedirs(dep_dir, exist_ok=True)
    for idx in top_indices:
        name = feature_cols[idx]
        print(f"  Dependence plot: {name}...")
        plt.figure(figsize=(8, 5))
        shap.dependence_plot(idx, shap_values, X_test_np, feature_names=feature_cols,
                             interaction_index='auto', show=False)
        plt.title(f"SHAP Dependence: {name}")
        plt.tight_layout()
        safe_name = name.replace("/", "_").replace(" ", "_")[:50]
        save_current_figure(dep_dir, f"dependence_{safe_name}")
        plt.close()

    # ---------- 4. Interaction Matrix（SHAP 值特征间相关矩阵）----------
    print("Saving SHAP interaction (correlation) matrix...")
    # 用 SHAP 值在不同特征上的相关性近似“交互”结构
    shap_corr = np.corrcoef(shap_values.T)
    np.fill_diagonal(shap_corr, 0)
    # 全特征矩阵
    n_show = min(n_features, MAX_DISPLAY_FEATURES)
    top_for_matrix = np.argsort(mean_abs_shap)[::-1][:n_show]
    corr_sub = shap_corr[np.ix_(top_for_matrix, top_for_matrix)]
    names_sub = [feature_cols[i] for i in top_for_matrix]
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(corr_sub, cmap='RdBu_r', vmin=-0.5, vmax=0.5, aspect='auto')
    ax.set_xticks(np.arange(n_show))
    ax.set_yticks(np.arange(n_show))
    ax.set_xticklabels(names_sub, rotation=45, ha='right', fontsize=8)
    ax.set_yticklabels(names_sub, fontsize=8)
    plt.colorbar(im, ax=ax, label='Correlation of SHAP values')
    ax.set_title('SHAP Interaction Matrix (top features by importance)')
    plt.tight_layout()
    save_current_figure(OUTPUT_DIR, "shap_interaction_matrix")
    plt.close()

    # ---------- 5. Waterfall Plots ----------
    print("Saving SHAP waterfall plots...")
    base_value = explainer.expected_value if hasattr(explainer, 'expected_value') else shap_values.mean()
    if hasattr(base_value, 'cpu'):
        base_value = float(base_value.cpu().numpy().flat[0])
    elif isinstance(base_value, (list, np.ndarray)):
        base_value = float(np.asarray(base_value).flat[0])
    else:
        base_value = float(base_value)
    waterfall_dir = os.path.join(OUTPUT_DIR, "waterfall_plots")
    os.makedirs(waterfall_dir, exist_ok=True)
    indices = [0, len(X_test_np) // 2, len(X_test_np) - 1][:WATERFALL_SAMPLES]
    for k, sample_idx in enumerate(indices):
        sv = shap_values[sample_idx]
        expl = shap.Explanation(
            values=sv,
            base_values=base_value,
            data=X_test_np[sample_idx],
            feature_names=feature_cols
        )
        plt.figure(figsize=(10, 8))
        shap.plots.waterfall(expl, max_display=MAX_DISPLAY_FEATURES, show=False)
        plt.tight_layout()
        country_year = ""
        if not test_meta.empty and sample_idx < len(test_meta):
            row = test_meta.iloc[sample_idx]
            country_year = f"_Country{row['Country_Code']}_Year{row['Year']}"
        save_current_figure(waterfall_dir, f"waterfall_sample{sample_idx}{country_year}")
        plt.close()

    print("Done. All SHAP outputs saved under:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
