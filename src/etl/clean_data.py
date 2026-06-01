"""
数据清洗模块
处理缺失值、异常值、数据类型转换等
"""
import sys
from pathlib import Path

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.config import RAW_DATA_DIR, PROCESSED_DATA_DIR


def load_raw_data():
    """加载原始数据"""
    print("📂 加载原始数据...")
    customers = pd.read_csv(RAW_DATA_DIR / "olist_customers_dataset.csv")
    orders = pd.read_csv(RAW_DATA_DIR / "olist_orders_dataset.csv")
    items = pd.read_csv(RAW_DATA_DIR / "olist_order_items_dataset.csv")
    products = pd.read_csv(RAW_DATA_DIR / "olist_products_dataset.csv")
    payments = pd.read_csv(RAW_DATA_DIR / "olist_order_payments_dataset.csv")
    reviews = pd.read_csv(RAW_DATA_DIR / "olist_order_reviews_dataset.csv")
    sellers = pd.read_csv(RAW_DATA_DIR / "olist_sellers_dataset.csv")

    print(f"  customers: {len(customers)} 行, {len(customers.columns)} 列")
    print(f"  orders:    {len(orders)} 行, {len(orders.columns)} 列")
    print(f"  items:     {len(items)} 行, {len(items.columns)} 列")
    print(f"  products:  {len(products)} 行, {len(products.columns)} 列")
    print(f"  payments:  {len(payments)} 行, {len(payments.columns)} 列")
    print(f"  reviews:   {len(reviews)} 行, {len(reviews.columns)} 列")
    print(f"  sellers:   {len(sellers)} 行, {len(sellers.columns)} 列")

    return {
        "customers": customers,
        "orders": orders,
        "items": items,
        "products": products,
        "payments": payments,
        "reviews": reviews,
        "sellers": sellers,
    }


def clean_orders(orders: pd.DataFrame) -> pd.DataFrame:
    """清洗订单数据"""
    print("\n🔧 清洗订单数据...")
    df = orders.copy()

    # 1. 处理缺失值
    missing_before = df.isnull().sum()
    print(f"  清洗前缺失值:\n{missing_before[missing_before > 0]}")

    # 日期列处理：空字符串转为 NaT
    date_cols = [
        "order_approved_at", "order_delivered_carrier_date",
        "order_delivered_customer_date"
    ]
    for col in date_cols:
        df[col] = pd.to_datetime(df[col].replace("", pd.NA), errors="coerce")

    df["order_purchase_timestamp"] = pd.to_datetime(df["order_purchase_timestamp"])
    df["order_estimated_delivery_date"] = pd.to_datetime(df["order_estimated_delivery_date"])

    # 2. 计算配送时长特征
    df["delivery_time_days"] = (
        df["order_delivered_customer_date"] - df["order_purchase_timestamp"]
    ).dt.days

    df["approval_time_hours"] = (
        df["order_approved_at"] - df["order_purchase_timestamp"]
    ).dt.total_seconds() / 3600

    df["delivery_vs_estimated"] = (
        df["order_estimated_delivery_date"] - df["order_delivered_customer_date"]
    ).dt.days

    # 3. 标记延迟订单（late: 实际送达晚于预计）
    df["is_late_delivery"] = (df["delivery_vs_estimated"] < 0).astype(int)

    print(f"  清洗后订单数: {len(df)}")
    print(f"  新增特征: delivery_time_days, approval_time_hours, delivery_vs_estimated, is_late_delivery")
    return df


def clean_items(items: pd.DataFrame) -> pd.DataFrame:
    """清洗订单商品明细"""
    print("\n🔧 清洗订单商品数据...")
    df = items.copy()

    # 价格和运费不能为负
    df = df[df["price"] >= 0].copy()
    df = df[df["freight_value"] >= 0].copy()

    # 异常值检测：IQR 方法
    for col in ["price", "freight_value"]:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        outliers = df[(df[col] < lower) | (df[col] > upper)]
        print(f"  {col}: IQR 检测到 {len(outliers)} 个异常值")
        # 标注但不删除

    # 计算每单总金额
    df["total_item_value"] = df["price"] + df["freight_value"]

    print(f"  清洗后商品明细数: {len(df)}")
    return df


def clean_reviews(reviews: pd.DataFrame) -> pd.DataFrame:
    """清洗评价数据"""
    print("\n🔧 清洗评价数据...")
    df = reviews.copy()

    # 空评论处理
    empty_comments = df["review_comment_message"].isna().sum()
    print(f"  无文本评论: {empty_comments} 条 (已保留，仅评分有效)")

    # 时间列处理
    df["review_creation_date"] = pd.to_datetime(df["review_creation_date"])
    df["review_answer_timestamp"] = pd.to_datetime(df["review_answer_timestamp"])

    return df


def handle_missing_values(data_dict: dict) -> dict:
    """统一处理所有表的缺失值"""
    print("\n🔧 处理缺失值...")
    
    # orders: 已送达的订单应该有所有日期，如果缺失说明数据问题
    orders = data_dict["orders"]
    
    # 对于没有送达日期的订单，根据状态决定处理方式
    delivered_mask = orders["order_status"] == "delivered"
    missing_delivery = orders[delivered_mask & orders["order_delivered_customer_date"].isna()]
    print(f"  已送达但缺失送达日期的订单: {len(missing_delivery)} 条")
    
    return data_dict


def merge_datasets(data_dict: dict) -> pd.DataFrame:
    """合并多表数据为主分析表"""
    print("\n🔗 合并数据集...")
    
    orders = data_dict["orders"]
    items = data_dict["items"]
    payments = data_dict["payments"]
    reviews = data_dict["reviews"]
    customers = data_dict["customers"]
    products = data_dict["products"]

    # 订单 + 客户
    df = orders.merge(customers, on="customer_id", how="left")
    
    # 订单 + 商品明细（一个订单可能多件商品，所以先聚合）
    item_agg = items.groupby("order_id").agg(
        total_items=("order_item_id", "count"),
        total_price=("price", "sum"),
        total_freight=("freight_value", "sum"),
        total_order_value=("total_item_value", "sum"),
        avg_price=("price", "mean"),
    ).reset_index()
    
    df = df.merge(item_agg, on="order_id", how="left")
    
    # 订单 + 商品类别（取第一个商品类别）
    items_with_product = items.merge(
        products[["product_id", "product_category_name"]],
        on="product_id", how="left"
    )
    cat_agg = items_with_product.groupby("order_id").agg(
        product_categories=("product_category_name", lambda x: list(x.unique())),
        main_category=("product_category_name", lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else "unknown"),
    ).reset_index()
    df = df.merge(cat_agg, on="order_id", how="left")
    
    # 订单 + 支付
    pay_agg = payments.groupby("order_id").agg(
        payment_type_list=("payment_type", lambda x: list(x.unique())),
        total_payment=("payment_value", "sum"),
        payment_installments=("payment_installments", "max"),
        main_payment_type=("payment_type", lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else "unknown"),
    ).reset_index()
    df = df.merge(pay_agg, on="order_id", how="left")
    
    # 订单 + 评价
    review_agg = reviews.groupby("order_id").agg(
        review_score=("review_score", "mean"),
        has_review=("review_id", "count"),
    ).reset_index()
    df = df.merge(review_agg, on="order_id", how="left")
    
    df["has_review"] = df["has_review"].fillna(0).astype(int)
    df["review_score"] = df["review_score"].fillna(np.nan)

    print(f"  合并后数据集: {len(df)} 行, {len(df.columns)} 列")
    print(f"  列名: {list(df.columns)}")
    return df


def clean_pipeline():
    """完整的清洗流程"""
    print("=" * 50)
    print("🚀 开始数据清洗流程")
    print("=" * 50)

    # 1. 加载数据
    data = load_raw_data()

    # 2. 逐表清洗
    data["orders"] = clean_orders(data["orders"])
    data["items"] = clean_items(data["items"])
    data["reviews"] = clean_reviews(data["reviews"])

    # 3. 缺失值处理
    data = handle_missing_values(data)

    # 4. 合并数据集
    master_df = merge_datasets(data)

    # 5. 保存清洗后数据
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    master_df.to_parquet(PROCESSED_DATA_DIR / "master_data.parquet")
    master_df.to_csv(PROCESSED_DATA_DIR / "master_data.csv", index=False)
    print(f"\n💾 清洗后数据已保存至: {PROCESSED_DATA_DIR}/")

    print("\n✅ 数据清洗完成！")
    return master_df


if __name__ == "__main__":
    df = clean_pipeline()
    print(f"\n最终数据集概览:")
    print(df.info())
    print(f"\n前5行:")
    print(df.head())
