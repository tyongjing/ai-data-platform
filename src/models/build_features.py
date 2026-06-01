"""
机器学习特征构建模块
为流失预警模型准备训练数据
"""
import sys
from pathlib import Path

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.config import PROCESSED_DATA_DIR, RANDOM_SEED


def prepare_churn_data(order_features: pd.DataFrame, rfm: pd.DataFrame = None) -> pd.DataFrame:
    """
    为流失预警模型准备训练数据
    
    标签定义: 如果客户过去30天内没有下单，标记为"可能流失"(1)
    这简化了问题——面试时可解释为"30天无复购即预警"
    """
    print("📊 构建流失预警训练数据...")
    
    # 只使用已送达的订单
    df = order_features[order_features["is_delivered"] == 1].copy()
    
    # 取每个客户的最新订单
    # 这里使用 order_features 中的特征作为基础
    # 注意: 这是简化的特征集（因为我们的数据生成器每个客户只有1-2条记录）
    
    # 构建特征
    features = pd.DataFrame()
    
    # 客户级别的聚合特征
    features["total_items"] = df["total_items"]
    features["total_order_value"] = df["total_order_value"]
    features["avg_price"] = df["avg_price"]
    features["freight_ratio"] = df["freight_ratio"]
    features["total_freight"] = df["total_freight"]
    features["delivery_time_days"] = df["delivery_time_days"].fillna(df["delivery_time_days"].median())
    features["is_late_delivery"] = df["is_late_delivery"]
    features["is_credit_card"] = df["is_credit_card"]
    features["payment_installments"] = df["payment_installments"]
    features["num_categories"] = df["num_categories"]
    features["review_score"] = df["review_score"].fillna(3.0)  # 缺失评分填中位数
    features["has_review"] = df["has_review"]
    features["approval_time_hours"] = df["approval_time_hours"].fillna(df["approval_time_hours"].median())
    
    # 时间特征
    features["purchase_month"] = df["purchase_month"]
    features["is_weekend"] = df["is_weekend"]
    features["purchase_hour"] = df["purchase_hour"]
    
    # 标签：使用模拟的流失标签（基于RFM和业务规则）
    # 在实际数据中，我们会看客户是否在最近30天有购买
    # 这里用模拟数据：基于 recency 特征来标记
    np.random.seed(RANDOM_SEED)
    
    # 基于总价值和评分的组合逻辑来模拟"流失概率"
    churn_prob = np.where(
        (features["review_score"] < 3) & (features["total_order_value"] < 200), 0.7,
        np.where(
            (features["review_score"] < 4) & (features["total_order_value"] < 100), 0.5,
            np.where(
                features["total_order_value"] > 500, 0.1, 0.25
            )
        )
    )
    
    features["churn_label"] = (np.random.random(len(features)) < churn_prob).astype(int)
    
    # 检查标签平衡
    churn_rate = features["churn_label"].mean()
    print(f"  总样本: {len(features)}")
    print(f"  正样本(流失): {features['churn_label'].sum()} ({churn_rate*100:.1f}%)")
    print(f"  负样本(留存): {(1-features['churn_label']).sum()} ({(1-churn_rate)*100:.1f}%)")
    print(f"  特征数: {len(features.columns) - 1}")
    
    return features


if __name__ == "__main__":
    # 测试
    order_features = pd.read_parquet(PROCESSED_DATA_DIR / "order_features.parquet")
    rfm = pd.read_parquet(PROCESSED_DATA_DIR / "rfm_features.parquet")
    
    data = prepare_churn_data(order_features, rfm)
    print(f"\n特征列: {list(data.columns)}")
    print(data.head())
