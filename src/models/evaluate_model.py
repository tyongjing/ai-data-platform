"""
模型评估模块
使用 SHAP 进行模型解释和可视化
"""
import sys
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix, roc_curve, precision_recall_curve,
    ConfusionMatrixDisplay, RocCurveDisplay
)
import shap
import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.config import MODEL_DIR, REPORT_DIR, RANDOM_SEED


def evaluate_shap(model, X_test: pd.DataFrame, y_test: pd.Series, 
                  save_dir: str = None):
    """
    SHAP 模型解释
    
    面试知识点: 
    - SHAP 的数学原理（Shapley Value）
    - 特征重要性 vs SHAP 值的区别
    - 模型可解释性的业务价值
    """
    print("\n📊 SHAP 模型解释...")
    
    # 创建 SHAP explainer
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    
    # 1. 特征重要性总体图
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_test, show=False)
    plt.title("SHAP 特征重要性 (所有样本)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    
    if save_dir:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        plt.savefig(f"{save_dir}/shap_summary.png", dpi=150, bbox_inches="tight")
        print(f"  💾 保存: {save_dir}/shap_summary.png")
    plt.close()
    
    # 2. 蜂群图
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_test, plot_type="dot", show=False)
    plt.title("SHAP 蜂群图", fontsize=14, fontweight="bold")
    plt.tight_layout()
    
    if save_dir:
        plt.savefig(f"{save_dir}/shap_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close()
    
    # 3. Top 特征依赖图
    feature_importance = np.abs(shap_values).mean(axis=0)
    top_features = np.argsort(feature_importance)[-5:]
    
    for idx in top_features:
        feature_name = X_test.columns[idx]
        plt.figure(figsize=(8, 5))
        shap.dependence_plot(idx, shap_values, X_test, show=False)
        plt.title(f"SHAP 依赖图: {feature_name}", fontsize=13, fontweight="bold")
        plt.tight_layout()
        
        if save_dir:
            plt.savefig(f"{save_dir}/shap_dependence_{feature_name}.png", 
                       dpi=150, bbox_inches="tight")
        plt.close()
    
    # 输出 Top 特征
    feature_names = X_test.columns
    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": feature_importance
    }).sort_values("importance", ascending=False)
    
    print("\n  Top 10 重要特征:")
    print(importance_df.head(10).to_string(index=False))
    
    return importance_df, shap_values


def evaluate_model_performance(model, X_test, y_test, save_dir: str = None):
    """评估模型性能并生成可视化"""
    print("\n📊 模型性能评估...")
    
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    # 1. 混淆矩阵
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, ax=ax,
        cmap="Blues",
        display_labels=["留存", "流失"],
    )
    ax.set_title("混淆矩阵", fontsize=14, fontweight="bold")
    plt.tight_layout()
    
    if save_dir:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        plt.savefig(f"{save_dir}/confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()
    
    # 2. ROC 曲线
    fig, ax = plt.subplots(figsize=(8, 6))
    RocCurveDisplay.from_predictions(y_test, y_proba, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.3)
    ax.set_title("ROC 曲线", fontsize=14, fontweight="bold")
    plt.tight_layout()
    
    if save_dir:
        plt.savefig(f"{save_dir}/roc_curve.png", dpi=150, bbox_inches="tight")
    plt.close()
    
    # 3. 概率分布
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    for label, color in [(0, "green"), (1, "red")]:
        mask = y_test == label
        ax1.hist(y_proba[mask], bins=30, alpha=0.5, color=color, 
                 label=f"{'留存' if label==0 else '流失'} (n={mask.sum()})",
                 density=True)
    ax1.set_xlabel("预测概率", fontsize=12)
    ax1.set_ylabel("密度", fontsize=12)
    ax1.set_title("预测概率分布", fontsize=13, fontweight="bold")
    ax1.legend()
    
    # 4. 累积增益图
    sorted_idx = np.argsort(y_proba)[::-1]
    y_sorted = y_test.iloc[sorted_idx].values if hasattr(y_test, 'iloc') else y_test[sorted_idx]
    
    gain = np.cumsum(y_sorted) / np.sum(y_sorted)
    ax2.plot(np.linspace(0, 1, len(gain)), gain, color="blue", linewidth=2)
    ax2.plot([0, 1], [0, 1], "k--", alpha=0.3, label="随机模型")
    ax2.set_xlabel("样本比例", fontsize=12)
    ax2.set_ylabel("捕获流失客户比例", fontsize=12)
    ax2.set_title("累积增益图", fontsize=13, fontweight="bold")
    ax2.legend()
    
    plt.tight_layout()
    
    if save_dir:
        plt.savefig(f"{save_dir}/performance_diagnostics.png", dpi=150, bbox_inches="tight")
    plt.close()
    
    print("  ✅ 评估图表已生成")


def run_evaluation():
    """运行完整评估流程"""
    print("=" * 60)
    print("📋 模型评估与解释")
    print("=" * 60)
    
    # 1. 加载模型和特征
    print("\n📌 Step 1/3: 加载模型和数据")
    model = joblib.load(MODEL_DIR / "churn_xgboost.pkl")
    feature_names = joblib.load(MODEL_DIR / "feature_names.pkl")
    
    # 加载测试数据
    from src.models.build_features import prepare_churn_data
    from src.config import PROCESSED_DATA_DIR
    
    order_features = pd.read_parquet(PROCESSED_DATA_DIR / "order_features.parquet")
    rfm = pd.read_parquet(PROCESSED_DATA_DIR / "rfm_features.parquet")
    data = prepare_churn_data(order_features, rfm)
    
    feature_cols = [c for c in data.columns if c != "churn_label"]
    X = data[feature_cols].fillna(data[feature_cols].median())
    y = data["churn_label"]
    
    from sklearn.model_selection import train_test_split
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )
    
    # 2. 评估性能
    print("\n📌 Step 2/3: 性能评估")
    report_dir = str(REPORT_DIR)
    evaluate_model_performance(model, X_test, y_test, report_dir)
    
    # 3. SHAP 解释
    print("\n📌 Step 3/3: SHAP 特征解释")
    importance, shap_vals = evaluate_shap(model, X_test, y_test, report_dir)
    
    # 4. 保存评估报告
    print(f"\n💾 所有评估图表已保存至: {report_dir}/")
    
    return importance


if __name__ == "__main__":
    importance = run_evaluation()
    print("\n✅ 评估完成！")
