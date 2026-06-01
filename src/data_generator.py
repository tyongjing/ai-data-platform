"""
模拟 Olist 电商数据集生成器
生成包含8张关联表的模拟电商数据，无需从 Kaggle 下载即可运行整个项目。

用法：
    python src/data_generator.py

生成的数据文件：
    data/raw/
    ├── olist_customers.csv        # 客户信息
    ├── olist_orders.csv           # 订单信息
    ├── olist_order_items.csv      # 订单商品明细
    ├── olist_products.csv         # 商品信息
    ├── olist_order_payments.csv   # 支付信息
    ├── olist_order_reviews.csv    # 评价信息
    ├── olist_sellers.csv          # 卖家信息
    └── olist_geolocation.csv      # 地理位置
"""
import os
import sys
import random
import csv
import uuid
import math
from datetime import datetime, timedelta
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import RAW_DATA_DIR, RANDOM_SEED

random.seed(RANDOM_SEED)
# 用 Python 内置 random 替代 numpy.random

# ==================== 常量数据 ====================

# 巴西各州
BRAZIL_STATES = [
    "SP", "RJ", "MG", "RS", "PR", "SC", "BA", "PE", "CE",
    "PA", "MA", "GO", "ES", "DF", "AM", "MT", "MS", "RN",
    "PB", "AL", "PI", "RO", "SE", "TO", "AC", "AP", "RR",
]

# 巴西主要城市
CITIES = {
    "SP": ["sao paulo", "campinas", "guarulhos", "sao bernardo do campo", "santo andre"],
    "RJ": ["rio de janeiro", "niteroi", "duque de caxias", "nova iquacu", "campos dos goytacazes"],
    "MG": ["belo horizonte", "uberlandia", "contagem", "juiz de fora", "montes claros"],
    "RS": ["porto alegre", "caxias do sul", "pelotas", "canoas", "santa maria"],
    "PR": ["curitiba", "londrina", "maringa", "pontagrossa", "cascavel"],
    "SC": ["florianopolis", "joinville", "blumenau", "sao jose", "criciuma"],
    "BA": ["salvador", "feira de santana", "vitoria da conquista", "ilheus", "itabuna"],
}

# 商品类别（葡萄牙语 + 中文对照）
PRODUCT_CATEGORIES = [
    ("beleza_saude", "美容健康", 3, 200),
    ("eletronicos", "电子产品", 50, 5000),
    ("moveis_decoracao", "家具装饰", 30, 3000),
    ("moda_roupa", "服装时尚", 15, 500),
    ("cama_mesa_banho", "床品卫浴", 20, 400),
    ("esporte_lazer", "运动休闲", 20, 800),
    ("alimentos_bebidas", "食品饮料", 5, 200),
    ("brinquedos", "玩具", 10, 300),
    ("livros_educacao", "图书教育", 10, 200),
    ("informatica_acessorios", "电脑配件", 20, 2000),
    ("casa_conforto", "家居舒适", 15, 1000),
    ("telefonia", "手机通讯", 100, 5000),
    ("ferramentas_jardim", "工具园艺", 10, 500),
    ("automotivo", "汽车用品", 15, 1000),
    ("bebes", "母婴用品", 10, 500),
    ("pet_shop", "宠物用品", 10, 300),
    ("papelaria", "文具办公", 5, 200),
    ("malas_acessorios", "箱包配件", 20, 800),
    ("consoles_games", "游戏设备", 100, 4000),
    ("musica_instrumentos", "乐器", 50, 5000),
]

# 支付方式与频率
PAYMENT_TYPES = {
    "credit_card": 0.60,
    "boleto": 0.18,
    "voucher": 0.12,
    "debit_card": 0.10,
}

# 评价分数分布（稍微偏正面）
REVIEW_SCORE_PROBS = [0.05, 0.03, 0.07, 0.25, 0.60]

# 订单状态
ORDER_STATUSES = [
    ("delivered", 0.92),
    ("shipped", 0.03),
    ("processing", 0.02),
    ("canceled", 0.02),
    ("unavailable", 0.01),
]


def generate_customers(n=1000):
    """生成客户数据"""
    customers = []
    for i in range(n):
        customer_id = str(uuid.uuid4())
        customer_unique_id = str(uuid.uuid4())
        state = random.choice(BRAZIL_STATES)
        city = random.choice(CITIES.get(state, ["unknown"]))
        zip_code = f"{random.randint(10000, 99999)}{random.randint(100, 999)}"

        customers.append({
            "customer_id": customer_id,
            "customer_unique_id": customer_unique_id,
            "customer_zip_code_prefix": zip_code[:5],
            "customer_city": city,
            "customer_state": state,
        })
    return customers


def generate_sellers(n=300):
    """生成卖家数据"""
    sellers = []
    for i in range(n):
        seller_id = str(uuid.uuid4())
        state = random.choice(BRAZIL_STATES)
        city = random.choice(CITIES.get(state, ["unknown"]))
        zip_code = f"{random.randint(10000, 99999)}{random.randint(100, 999)}"

        sellers.append({
            "seller_id": seller_id,
            "seller_zip_code_prefix": zip_code[:5],
            "seller_city": city,
            "seller_state": state,
        })
    return sellers


def generate_products(n=3000):
    """生成商品数据"""
    products = []
    for i in range(n):
        product_id = str(uuid.uuid4())
        cat_name, cat_name_en, min_price, max_price = random.choice(PRODUCT_CATEGORIES)
        weight_g = random.randint(100, 5000)
        length_cm = random.randint(10, 100)
        height_cm = random.randint(5, 50)
        width_cm = random.randint(10, 80)

        products.append({
            "product_id": product_id,
            "product_category_name": cat_name,
            "product_name_en": cat_name_en,
            "product_weight_g": weight_g,
            "product_length_cm": length_cm,
            "product_height_cm": height_cm,
            "product_width_cm": width_cm,
        })
    return products


def generate_orders(customers, n=10000):
    """生成订单数据"""
    start_date = datetime(2018, 1, 1)
    end_date = datetime(2020, 12, 31)

    orders = []
    for i in range(n):
        order_id = str(uuid.uuid4())
        customer = random.choice(customers)

        # 随机时间（偏向周末和节假日多些订单）
        purchase_ts = start_date + timedelta(
            seconds=random.randint(0, int((end_date - start_date).total_seconds()))
        )

        # 订单状态
        status = random.choices(
            [s[0] for s in ORDER_STATUSES],
            weights=[s[1] for s in ORDER_STATUSES],
            k=1
        )[0]

        # 根据状态计算时间
        approved_ts = purchase_ts + timedelta(hours=random.randint(1, 48)) if status != "canceled" else None
        carrier_ts = approved_ts + timedelta(days=random.randint(1, 3)) if approved_ts and random.random() > 0.1 else None
        delivered_ts = carrier_ts + timedelta(days=random.randint(1, 15)) if carrier_ts and status == "delivered" else None
        estimated_ts = purchase_ts + timedelta(days=random.randint(7, 30))

        orders.append({
            "order_id": order_id,
            "customer_id": customer["customer_id"],
            "order_status": status,
            "order_purchase_timestamp": purchase_ts.strftime("%Y-%m-%d %H:%M:%S"),
            "order_approved_at": approved_ts.strftime("%Y-%m-%d %H:%M:%S") if approved_ts else "",
            "order_delivered_carrier_date": carrier_ts.strftime("%Y-%m-%d %H:%M:%S") if carrier_ts else "",
            "order_delivered_customer_date": delivered_ts.strftime("%Y-%m-%d %H:%M:%S") if delivered_ts else "",
            "order_estimated_delivery_date": estimated_ts.strftime("%Y-%m-%d %H:%M:%S"),
        })
    return orders


def generate_order_items(orders, products, sellers):
    """生成订单商品明细（每单1-8件商品）"""
    items = []
    for order in orders:
        # 泊松分布模拟: 大部分1-2件
        n_items = max(1, min(8, int(random.gauss(1.5, 1.0)) + 1))
        n_items = min(n_items, 8)

        for _ in range(n_items):
            product = random.choice(products)
            seller = random.choice(sellers)

            # 商品价格 与 类别相关
            cat_prices = {
                p[0]: (p[2], p[3]) for p in PRODUCT_CATEGORIES
            }
            min_p, max_p = cat_prices.get(product["product_category_name"], (10, 500))
            price = round(random.uniform(min_p, max_p), 2)

            freight = round(random.uniform(5, price * 0.2), 2)
            freight = max(freight, 5.0)

            items.append({
                "order_id": order["order_id"],
                "order_item_id": _ + 1,
                "product_id": product["product_id"],
                "seller_id": seller["seller_id"],
                "price": price,
                "freight_value": freight,
            })
    return items


def generate_payments(orders):
    """生成支付信息（每单可能有多笔支付）"""
    payments = []
    for order in orders:
        # 大部分一单一次支付，偶尔分期
        n_payments = 1 if random.random() > 0.15 else random.randint(2, 3)

        # 订单总金额 - 需要从order_items计算，这里用随机值
        # 改为从order_items中汇总
        total = 0
        for _ in range(n_payments):
            pay_type = random.choices(
                list(PAYMENT_TYPES.keys()),
                weights=list(PAYMENT_TYPES.values()),
                k=1
            )[0]

            if pay_type == "credit_card":
                installments = random.choices([1, 2, 3, 4, 5, 6, 8, 10, 12], weights=[0.3,0.15,0.15,0.1,0.1,0.05,0.05,0.05,0.05], k=1)[0]
            else:
                installments = 1

            payments.append({
                "order_id": order["order_id"],
                "payment_sequential": _ + 1,
                "payment_type": pay_type,
                "payment_installments": installments,
                "payment_value": 0,  # 将在后处理中计算
            })
    return payments


def generate_reviews(orders):
    """生成评价数据（约70%的订单有评价）"""
    reviews = []
    for order in orders:
        if random.random() > 0.7:
            continue

        review_id = str(uuid.uuid4())
        score = random.choices([1, 2, 3, 4, 5], weights=REVIEW_SCORE_PROBS, k=1)[0]

        # 评价时间
        if order["order_delivered_customer_date"]:
            base = datetime.strptime(order["order_delivered_customer_date"], "%Y-%m-%d %H:%M:%S")
            review_ts = base + timedelta(days=random.randint(0, 20))
        else:
            review_ts = datetime.strptime(order["order_purchase_timestamp"], "%Y-%m-%d %H:%M:%S") + timedelta(days=random.randint(7, 40))

        # 评论标题和内容（部分为空）
        review_title = ""
        review_comment = ""
        if random.random() > 0.3:
            positive_comments = [
                "Produto excelente!", "Muito bom, recomendo!", "Qualidade muito boa",
                "Entrega rapida", "Produto conforme esperado", "Otimo custo-beneficio",
            ]
            negative_comments = [
                "Veio com defeito", "Nao gostei", "Demorou muito para chegar",
                "Produto diferente do anunciado", "Pessima qualidade",
            ]
            if score >= 4:
                review_comment = random.choice(positive_comments)
            elif score <= 2:
                review_comment = random.choice(negative_comments)
            else:
                review_comment = random.choice(positive_comments + negative_comments)

        reviews.append({
            "review_id": review_id,
            "order_id": order["order_id"],
            "review_score": score,
            "review_comment_title": review_title,
            "review_comment_message": review_comment,
            "review_creation_date": review_ts.strftime("%Y-%m-%d %H:%M:%S"),
            "review_answer_timestamp": (review_ts + timedelta(days=random.randint(1, 5))).strftime("%Y-%m-%d %H:%M:%S"),
        })
    return reviews


def generate_geolocation(n=5000):
    """生成地理位置数据"""
    geo = []
    for i in range(n):
        zip_code = f"{random.randint(10000, 99999)}"
        lat = round(random.uniform(-33.7, -5.0), 6)
        lng = round(random.uniform(-73.9, -34.7), 6)
        city = random.choice(list(CITIES.keys()))

        geo.append({
            "geolocation_zip_code_prefix": zip_code,
            "geolocation_lat": lat,
            "geolocation_lng": lng,
            "geolocation_city": city,
            "geolocation_state": random.choice(BRAZIL_STATES),
        })
    return geo


def save_csv(data, filename):
    """保存数据到CSV"""
    filepath = RAW_DATA_DIR / filename
    if not data:
        print(f"  ⚠️  {filename}: 无数据，跳过")
        return

    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)
    print(f"  ✅ {filename}: {len(data)} 行")


def main():
    print("=" * 50)
    print("📦 模拟 Olist 电商数据生成器")
    print("=" * 50)

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 1. 客户
    print("\n1️⃣ 生成客户数据...")
    customers = generate_customers(1000)
    save_csv(customers, "olist_customers_dataset.csv")

    # 2. 卖家
    print("\n2️⃣ 生成卖家数据...")
    sellers = generate_sellers(300)
    save_csv(sellers, "olist_sellers_dataset.csv")

    # 3. 商品
    print("\n3️⃣ 生成商品数据...")
    products = generate_products(3000)
    save_csv(products, "olist_products_dataset.csv")

    # 4. 订单
    print("\n4️⃣ 生成订单数据...")
    orders = generate_orders(customers, 10000)
    save_csv(orders, "olist_orders_dataset.csv")

    # 5. 订单商品明细
    print("\n5️⃣ 生成订单商品明细...")
    items = generate_order_items(orders, products, sellers)
    save_csv(items, "olist_order_items_dataset.csv")

    # 6. 支付
    print("\n6️⃣ 生成支付信息...")
    payments = generate_payments(orders)
    # 计算每个订单的商品总价
    from collections import defaultdict
    order_totals = defaultdict(float)
    for item in items:
        order_totals[item["order_id"]] += item["price"] + item["freight_value"]

    for p in payments:
        oid = p["order_id"]
        total = order_totals.get(oid, 100)
        # 按比例分配
        same_order = [x for x in payments if x["order_id"] == oid]
        num_same = len(same_order)
        p["payment_value"] = round(total / num_same, 2) if num_same > 0 else round(total, 2)
    save_csv(payments, "olist_order_payments_dataset.csv")

    # 7. 评价
    print("\n7️⃣ 生成评价数据...")
    reviews = generate_reviews(orders)
    save_csv(reviews, "olist_order_reviews_dataset.csv")

    # 8. 地理位置
    print("\n8️⃣ 生成地理位置数据...")
    geo = generate_geolocation(5000)
    save_csv(geo, "olist_geolocation_dataset.csv")

    print("\n" + "=" * 50)
    print("🎉 数据生成完成！")
    print(f"📁 所有文件已保存至: {RAW_DATA_DIR}")
    print("=" * 50)


if __name__ == "__main__":
    main()
