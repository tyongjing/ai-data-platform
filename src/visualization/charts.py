"""
可复用的可视化图表函数
使用 Matplotlib + Seaborn + Plotly 生成专业图表
"""
import sys
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # 非交互模式
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

# 中文字体配置 - 使用系统现有字体
plt.rcParams["font.family"] = ["Arial", "Helvetica", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

# 品牌色系
COLORS = {
    "primary": "#534AB7",     # 主色 - 紫色
    "secondary": "#378ADD",   # 辅色 - 蓝色
    "accent": "#1D9E75",      # 强调色 - 绿色
    "warning": "#BA7517",     # 警告 - 琥珀色
    "danger": "#E24B4A",      # 危险 - 红色
    "pink": "#D4537E",        # 粉色
    "gray": "#888780",        # 灰色
}

PALETTE = ["#534AB7", "#378ADD", "#1D9E75", "#BA7517", "#D4537E", "#E24B4A", "#888780"]


def set_style():
    """设置统一图表风格"""
    sns.set_theme(
        style="whitegrid",
        palette=PALETTE,
        font="sans-serif",
        rc={
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def plot_sales_trend(df: pd.DataFrame, save_path: str = None):
    """
    销售额趋势图（按月份）
    
    面试知识点: 时间序列分析、季节性、趋势判断
    """
    set_style()
    
    # 按月份聚合
    df["order_purchase_timestamp"] = pd.to_datetime(df["order_purchase_timestamp"])
    df["year_month"] = df["order_purchase_timestamp"].dt.to_period("M").astype(str)
    
    monthly = df.groupby("year_month").agg(
        sales=("total_order_value", "sum"),
        orders=("order_id", "nunique"),
    ).reset_index()
    
    monthly = monthly.sort_values("year_month")
    
    fig, ax1 = plt.subplots(figsize=(14, 5))
    
    color1 = COLORS["primary"]
    color2 = COLORS["secondary"]
    
    ax1.plot(monthly["year_month"], monthly["sales"], color=color1, 
             marker="o", linewidth=2, markersize=4, label="销售额 (R$)")
    ax1.set_ylabel("销售额", color=color1, fontsize=12)
    ax1.tick_params(axis="y", labelcolor=color1)
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"R${x/1000:.0f}K"))
    
    # 第二个y轴 - 订单数
    ax2 = ax1.twinx()
    ax2.bar(monthly["year_month"], monthly["orders"], color=color2, 
            alpha=0.3, width=0.6, label="订单数")
    ax2.set_ylabel("订单数", color=color2, fontsize=12)
    ax2.tick_params(axis="y", labelcolor=color2)
    
    plt.title("月度销售额与订单量趋势", fontsize=14, fontweight="bold", pad=15)
    
    # 旋转x轴标签
    for label in ax1.get_xticklabels():
        label.set_rotation(45)
        label.set_ha("right")
    
    fig.legend(loc="upper left", bbox_to_anchor=(0.1, 0.95))
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  💾 图表已保存: {save_path}")
    
    plt.close()
    return fig


def plot_review_distribution(df: pd.DataFrame, save_path: str = None):
    """
    评价分数分布
    
    面试知识点: 分布分析、偏度、业务洞察
    """
    set_style()
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # 左图: 评价分数分布（柱状图）
    score_counts = df["review_score"].value_counts().sort_index()
    colors = [COLORS["danger"], COLORS["warning"], COLORS["gray"], 
              COLORS["accent"], COLORS["primary"]]
    
    axes[0].bar(score_counts.index, score_counts.values, color=colors, 
                edgecolor="white", linewidth=0.5)
    axes[0].set_xlabel("评分", fontsize=12)
    axes[0].set_ylabel("数量", fontsize=12)
    axes[0].set_title("评价分数分布", fontsize=13, fontweight="bold")
    
    # 在柱子上标数值
    for i, v in enumerate(score_counts.values):
        axes[0].text(score_counts.index[i], v + 10, str(v), 
                     ha="center", fontsize=11, fontweight="bold")
    
    # 右图: 评分饼图
    pie_data = score_counts
    axes[1].pie(pie_data.values, labels=[f"{s}星" for s in pie_data.index],
                colors=colors, autopct="%1.1f%%", startangle=90,
                textprops={"fontsize": 11})
    axes[1].set_title("评分占比", fontsize=13, fontweight="bold")
    
    plt.suptitle("用户评价分析", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  💾 图表已保存: {save_path}")
    
    plt.close()
    return fig


def plot_category_sales(df: pd.DataFrame, top_n: int = 15, save_path: str = None):
    """
    商品类别销售额排行
    
    面试知识点: 帕累托分析、品类管理
    """
    set_style()
    
    # 按类别聚合
    cat_sales = df.groupby("product_category_name").agg(
        sales=("total_order_value", "sum"),
        orders=("order_id", "nunique"),
    ).reset_index()
    
    cat_sales = cat_sales.sort_values("sales", ascending=False).head(top_n)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    bars = ax.barh(range(len(cat_sales)), cat_sales["sales"], 
                   color=PALETTE[:len(cat_sales)], edgecolor="white")
    
    ax.set_yticks(range(len(cat_sales)))
    ax.set_yticklabels(cat_sales["product_category_name"], fontsize=10)
    ax.set_xlabel("销售额 (R$)", fontsize=12)
    ax.set_title(f"Top {top_n} 商品类别销售额", fontsize=14, fontweight="bold")
    ax.invert_yaxis()
    
    # 在柱子上标数值
    for i, (v, o) in enumerate(zip(cat_sales["sales"], cat_sales["orders"])):
        ax.text(v + 10, i, f"R${v/1000:.0f}K | {o}单", 
                va="center", fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  💾 图表已保存: {save_path}")
    
    plt.close()
    return fig


def plot_geographic_distribution(df: pd.DataFrame, save_path: str = None):
    """地域分布分析（州级别）"""
    set_style()
    
    state_sales = df.groupby("customer_state").agg(
        sales=("total_order_value", "sum"),
        customers=("customer_unique_id", "nunique"),
    ).reset_index().sort_values("sales", ascending=False)
    
    fig, ax = plt.subplots(figsize=(12, 5))
    
    colors = [COLORS["primary"]] * len(state_sales)
    # 前3名高亮
    for i in range(min(3, len(colors))):
        colors[i] = COLORS["accent"]
    
    bars = ax.bar(state_sales["customer_state"], state_sales["sales"], 
                  color=colors, edgecolor="white")
    ax.set_xlabel("州", fontsize=12)
    ax.set_ylabel("销售额", fontsize=12)
    ax.set_title("各州销售额分布", fontsize=14, fontweight="bold")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"R${x/1000:.0f}K"))
    
    for bar, val in zip(bars, state_sales["sales"]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 100,
                f"R${val/1000:.0f}K", ha="center", fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    
    plt.close()
    return fig


def plot_correlation_heatmap(df: pd.DataFrame, cols: list = None, save_path: str = None):
    """特征相关性热力图"""
    set_style()
    
    if cols is None:
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        # 选择关键数值列
        key_cols = [
            "total_order_value", "total_items", "total_price", "total_freight",
            "review_score", "delivery_time_days", "price", "freight_value",
        ]
        cols = [c for c in key_cols if c in df.columns]
    
    corr = df[cols].corr()
    
    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, square=True, linewidths=0.5,
                cbar_kws={"shrink": 0.8})
    
    ax.set_title("特征相关性热力图", fontsize=14, fontweight="bold", pad=15)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    
    plt.close()
    return fig


def plot_delivery_analysis(df: pd.DataFrame, save_path: str = None):
    """
    配送分析（配送时长分布 + 准时率）
    
    面试知识点: 物流分析、运营效率
    """
    set_style()
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # 左图: 配送时长分布
    delivery_data = df["delivery_time_days"].dropna()
    axes[0].hist(delivery_data, bins=30, color=COLORS["primary"], 
                 edgecolor="white", alpha=0.7)
    axes[0].axvline(delivery_data.median(), color=COLORS["danger"], 
                    linestyle="--", linewidth=2, label=f"中位数: {delivery_data.median():.0f}天")
    axes[0].set_xlabel("配送天数", fontsize=12)
    axes[0].set_ylabel("订单数", fontsize=12)
    axes[0].set_title("配送时长分布", fontsize=13, fontweight="bold")
    axes[0].legend()
    
    # 右图: 准时率
    late_ratio = df["is_late_delivery"].mean() * 100
    on_time_ratio = 100 - late_ratio
    
    axes[1].pie([on_time_ratio, late_ratio], 
                labels=[f"准时 ({on_time_ratio:.1f}%)", f"延迟 ({late_ratio:.1f}%)"],
                colors=[COLORS["accent"], COLORS["danger"]],
                autopct="", startangle=90,
                textprops={"fontsize": 11})
    axes[1].set_title("配送准时率", fontsize=13, fontweight="bold")
    
    plt.suptitle("配送效率分析", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    
    plt.close()
    return fig


def plot_customer_segments(rfm_df: pd.DataFrame, save_path: str = None):
    """客户分层可视化"""
    set_style()
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # 左图: 客户分层占比
    seg_counts = rfm_df["customer_segment"].value_counts()
    colors = [COLORS["primary"], COLORS["secondary"], 
              COLORS["accent"], COLORS["warning"]]
    
    axes[0].pie(seg_counts.values, labels=seg_counts.index, colors=colors,
                autopct="%1.1f%%", startangle=90,
                textprops={"fontsize": 11})
    axes[0].set_title("客户分层分布", fontsize=13, fontweight="bold")
    
    # 右图: RFM 散点图（取前2000个客户以免太密）
    sample = rfm_df.sample(min(2000, len(rfm_df)), random_state=42)
    scatter = axes[1].scatter(
        sample["recency"], sample["monetary"] / 100,
        c=sample["frequency"], cmap="viridis", alpha=0.5, s=20
    )
    axes[1].set_xlabel("最近购买天数", fontsize=12)
    axes[1].set_ylabel("消费金额 (R$00)", fontsize=12)
    axes[1].set_title("R-M 分布 (颜色=购买频次)", fontsize=13, fontweight="bold")
    plt.colorbar(scatter, ax=axes[1], label="购买频次")
    
    plt.suptitle("客户价值分析 (RFM)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    
    plt.close()
    return fig


if __name__ == "__main__":
    # 测试：加载数据并生成所有图表
    from src.etl.pipeline import run_full_etl
    
    master_df, order_features, rfm, cust_features = run_full_etl()
    report_dir = Path(__file__).resolve().parent.parent.parent / "reports"
    report_dir.mkdir(exist_ok=True)
    
    print("\n📊 生成可视化报告...")
    plot_sales_trend(master_df, str(report_dir / "01_sales_trend.png"))
    plot_review_distribution(master_df, str(report_dir / "02_review_dist.png"))
    plot_category_sales(master_df, save_path=str(report_dir / "03_category_sales.png"))
    plot_geographic_distribution(master_df, str(report_dir / "04_geo_dist.png"))
    plot_delivery_analysis(master_df, str(report_dir / "05_delivery.png"))
    plot_customer_segments(rfm, str(report_dir / "06_customer_segments.png"))
    
    print("\n✅ 所有图表生成完成！")
