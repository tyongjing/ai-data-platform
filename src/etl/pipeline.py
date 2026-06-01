"""
ETL 主流水线：整合清洗和特征工程为一个完整的流程
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.etl.clean_data import clean_pipeline
from src.etl.feature_engineering import build_features_pipeline


def run_full_etl():
    """
    运行完整的 ETL 流程：
    1. 加载原始数据
    2. 数据清洗
    3. 特征工程
    4. 输出清洗报告
    """
    print("=" * 60)
    print("🏭 ETL 完整流水线")
    print("=" * 60)
    
    # Step 1: 数据清洗
    print("\n📌 Step 1/2: 数据清洗")
    master_df = clean_pipeline()
    
    # Step 2: 特征工程
    print("\n📌 Step 2/2: 特征工程")
    order_features, rfm, cust_features = build_features_pipeline(master_df)
    
    # 生成清洗报告摘要
    print("\n" + "=" * 60)
    print("📋 ETL 流程完成报告")
    print("=" * 60)
    print(f"""
📊 数据规模:
  - 原始订单数: {len(master_df)}
  - 处理后特征数: {len(order_features.columns)} 个特征
  - 客户数: {len(cust_features)}
  - RFM 分群: {rfm['customer_segment'].value_counts().to_dict()}

📁 输出文件:
  - data/processed/master_data.csv       ← 主分析表
  - data/processed/order_features.parquet  ← 订单级别特征
  - data/processed/rfm_features.parquet    ← RFM 特征
  - data/processed/customer_features.parquet ← 客户特征
""")
    
    return master_df, order_features, rfm, cust_features


if __name__ == "__main__":
    run_full_etl()
