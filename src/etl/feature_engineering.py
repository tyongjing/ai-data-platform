"""
特征工程模块
构建机器学习特征，包括 RFM 特征、时间特征、行为特征等
"""
import sys
from pathlib import Path

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.config import PROCESSED_DATA_DIR


def build_rfm_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    构建 RFM 特征 (Recency, Frequency, Monetary)
    
    - Recency: 最近一次购买距今的天数
    - Frequency: 购买次数
    - Monetary: 消费总额
    """
    print("\n📊 构建 RFM 特征...")
    
    # 计算每个客户的 RFM
    rfm = df.groupby("customer_unique_id").agg(
        recency=("order_purchase_timestamp", lambda x: (pd.Timestamp.now() - x.max()).days),
        frequency=("order_id", "nunique"),
        monetary=("total_order_value", "sum"),
    ).reset_index()

    # RFM 评分（分箱）
    rfm["r_rank"] = pd.qcut(rfm["recency"], 4, labels=[4, 3, 2, 1], duplicates="drop")
    rfm["f_rank"] = pd.qcut(rfm["frequency"].rank(method="first"), 4, labels=[1, 2, 3, 4], duplicates="drop")
    rfm["m_rank"] = pd.qcut(rfm["monetary"].rank(method="first"), 4, labels=[1, 2, 3, 4], duplicates="drop")
    
    rfm["rfm_score"] = (
        rfm["r_rank"].astype(int) 
        + rfm["f_rank"].astype(int) 
        + rfm["m_rank"].astype(int)
    )
    
    # 客户分层
    def segment_customer(row):
        if row["rfm_score"] >= 10:
            return "高价值客户"
        elif row["rfm_score"] >= 7:
            return "中价值客户"
        elif row["rfm_score"] >= 4:
            return "低价值客户"
        else:
            return "流失风险客户"
    
    rfm["customer_segment"] = rfm.apply(segment_customer, axis=1)
    
    print(f"  RFM 特征构建完成，包含 {len(rfm)} 个客户")
    print(f"  客户分层分布:")
    print(f"    {rfm['customer_segment'].value_counts().to_dict()}")
    
    return rfm


def build_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """构建时间特征"""
    print("\n⏰ 构建时间特征...")
    
    # 确保时间列是 datetime
    df["order_purchase_timestamp"] = pd.to_datetime(df["order_purchase_timestamp"])
    
    features = pd.DataFrame(index=df.index)
    features["order_id"] = df["order_id"]
    features["purchase_hour"] = df["order_purchase_timestamp"].dt.hour
    features["purchase_day"] = df["order_purchase_timestamp"].dt.day
    features["purchase_month"] = df["order_purchase_timestamp"].dt.month
    features["purchase_year"] = df["order_purchase_timestamp"].dt.year
    features["purchase_dayofweek"] = df["order_purchase_timestamp"].dt.dayofweek
    features["purchase_quarter"] = df["order_purchase_timestamp"].dt.quarter
    
    # 是否周末
    features["is_weekend"] = features["purchase_dayofweek"].isin([5, 6]).astype(int)
    
    # 时间段分类
    def hour_to_period(h):
        if 6 <= h < 12: return "morning"
        elif 12 <= h < 18: return "afternoon"
        elif 18 <= h < 24: return "evening"
        else: return "night"
    
    features["purchase_period"] = features["purchase_hour"].apply(hour_to_period)
    
    print(f"  时间特征: hour, day, month, year, dayofweek, is_weekend, period")
    return features


def build_customer_features(df: pd.DataFrame, rfm: pd.DataFrame) -> pd.DataFrame:
    """构建客户行为特征（订单级别）"""
    print("\n👤 构建客户行为特征...")
    
    # 客户级别的聚合特征
    cust_features = df.groupby("customer_id").agg(
        customer_orders=("order_id", "nunique"),
        customer_avg_order_value=("total_order_value", "mean"),
        customer_total_spent=("total_order_value", "sum"),
        customer_avg_items=("total_items", "mean"),
        customer_avg_freight=("total_freight", "mean"),
        customer_cancelled_orders=("order_status", lambda x: (x == "canceled").sum()),
        customer_delivered_orders=("order_status", lambda x: (x == "delivered").sum()),
    ).reset_index()
    
    # 取消比例
    cust_features["cancel_ratio"] = (
        cust_features["customer_cancelled_orders"] 
        / (cust_features["customer_orders"] + 1)
    )
    
    print(f"  客户行为特征构建完成，共 {len(cust_features)} 个客户")
    return cust_features


def build_order_features(df: pd.DataFrame) -> pd.DataFrame:
    """构建订单层面特征"""
    print("\n📦 构建订单特征...")
    
    features = pd.DataFrame()
    features["order_id"] = df["order_id"]
    
    # 商品多样性
    features["num_categories"] = df["product_categories"].apply(
        lambda x: len(x) if isinstance(x, list) else 1
    )
    
    # 支付特征
    features["payment_type_count"] = df["payment_type_list"].apply(
        lambda x: len(x) if isinstance(x, list) else 1
    )
    features["is_credit_card"] = (df["main_payment_type"] == "credit_card").astype(int)
    features["payment_installments"] = df["payment_installments"].fillna(1)
    
    # 配送特征
    features["delivery_time_days"] = df["delivery_time_days"]
    features["is_late_delivery"] = df["is_late_delivery"].fillna(0).astype(int)
    features["approval_time_hours"] = df["approval_time_hours"]
    
    # 商品特征
    features["total_items"] = df["total_items"]
    features["total_price"] = df["total_price"]
    features["total_freight"] = df["total_freight"]
    features["total_order_value"] = df["total_order_value"]
    features["avg_price"] = df["avg_price"]
    features["freight_ratio"] = df["total_freight"] / (df["total_order_value"] + 1)
    
    # 评分
    features["review_score"] = df["review_score"]
    features["has_review"] = df["has_review"]
    
    # 订单状态
    features["order_status"] = df["order_status"]
    features["is_delivered"] = (df["order_status"] == "delivered").astype(int)
    features["is_canceled"] = (df["order_status"] == "canceled").astype(int)
    
    return features


def build_features_pipeline(master_df: pd.DataFrame = None):
    """完整的特征工程流程"""
    from src.etl.clean_data import clean_pipeline
    
    print("=" * 50)
    print("🚀 开始特征工程")
    print("=" * 50)
    
    # 1. 加载或生成主表
    if master_df is None:
        if (PROCESSED_DATA_DIR / "master_data.parquet").exists():
            master_df = pd.read_parquet(PROCESSED_DATA_DIR / "master_data.parquet")
            print("📂 从缓存加载主数据")
        else:
            print("🔄 运行清洗流程生成主数据...")
            master_df = clean_pipeline()
    
    # 2. RFM 特征
    rfm = build_rfm_features(master_df)
    
    # 3. 时间特征
    time_features = build_time_features(master_df)
    
    # 4. 客户特征
    cust_features = build_customer_features(master_df, rfm)
    
    # 5. 订单特征
    order_features = build_order_features(master_df)
    
    # 6. 合并所有特征（订单级别）
    all_features = order_features.copy()
    all_features = all_features.merge(
        time_features[["order_id", "purchase_hour", "purchase_dayofweek", 
                        "purchase_month", "is_weekend", "purchase_period"]],
        on="order_id", how="left"
    )
    
    # 7. 保存特征
    all_features.to_parquet(PROCESSED_DATA_DIR / "order_features.parquet")
    rfm.to_parquet(PROCESSED_DATA_DIR / "rfm_features.parquet")
    cust_features.to_parquet(PROCESSED_DATA_DIR / "customer_features.parquet")
    
    print(f"\n💾 特征已保存到: {PROCESSED_DATA_DIR}/")
    print(f"  - order_features.parquet: {len(all_features)} 行")
    print(f"  - rfm_features.parquet: {len(rfm)} 行")
    print(f"  - customer_features.parquet: {len(cust_features)} 行")
    
    return all_features, rfm, cust_features


if __name__ == "__main__":
    order_features, rfm, cust_features = build_features_pipeline()
    print("\n✅ 特征工程完成！")
    print(f"订单特征列: {list(order_features.columns)}")
