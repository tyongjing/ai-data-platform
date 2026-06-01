-- ========================================
-- Olist 电商数据库 Schema
-- 用于存储清洗后的结构化数据
-- ========================================

-- 客户表
CREATE TABLE IF NOT EXISTS customers (
    customer_id TEXT PRIMARY KEY,
    customer_unique_id TEXT NOT NULL,
    customer_zip_code_prefix TEXT,
    customer_city TEXT,
    customer_state TEXT
);

-- 订单表
CREATE TABLE IF NOT EXISTS orders (
    order_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL,
    order_status TEXT,
    order_purchase_timestamp TIMESTAMP,
    order_approved_at TIMESTAMP,
    order_delivered_carrier_date TIMESTAMP,
    order_delivered_customer_date TIMESTAMP,
    order_estimated_delivery_date TIMESTAMP,
    delivery_time_days INTEGER,
    is_late_delivery INTEGER DEFAULT 0,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
);

-- 订单商品明细表
CREATE TABLE IF NOT EXISTS order_items (
    order_id TEXT NOT NULL,
    order_item_id INTEGER NOT NULL,
    product_id TEXT,
    seller_id TEXT,
    price REAL,
    freight_value REAL,
    PRIMARY KEY (order_id, order_item_id),
    FOREIGN KEY (order_id) REFERENCES orders(order_id)
);

-- 商品表
CREATE TABLE IF NOT EXISTS products (
    product_id TEXT PRIMARY KEY,
    product_category_name TEXT,
    product_name_en TEXT,
    product_weight_g INTEGER,
    product_length_cm INTEGER,
    product_height_cm INTEGER,
    product_width_cm INTEGER
);

-- 支付表
CREATE TABLE IF NOT EXISTS order_payments (
    order_id TEXT NOT NULL,
    payment_sequential INTEGER NOT NULL,
    payment_type TEXT,
    payment_installments INTEGER,
    payment_value REAL,
    PRIMARY KEY (order_id, payment_sequential),
    FOREIGN KEY (order_id) REFERENCES orders(order_id)
);

-- 评价表
CREATE TABLE IF NOT EXISTS order_reviews (
    review_id TEXT PRIMARY KEY,
    order_id TEXT,
    review_score INTEGER,
    review_comment_title TEXT,
    review_comment_message TEXT,
    review_creation_date TIMESTAMP,
    review_answer_timestamp TIMESTAMP,
    FOREIGN KEY (order_id) REFERENCES orders(order_id)
);

-- 卖家表
CREATE TABLE IF NOT EXISTS sellers (
    seller_id TEXT PRIMARY KEY,
    seller_zip_code_prefix TEXT,
    seller_city TEXT,
    seller_state TEXT
);

-- ========================================
-- 常用分析查询
-- ========================================

-- 1. 月度销售额趋势
-- SELECT strftime('%Y-%m', o.order_purchase_timestamp) as year_month,
--        COUNT(DISTINCT o.order_id) as order_count,
--        SUM(oi.price + oi.freight_value) as total_sales
-- FROM orders o
-- JOIN order_items oi ON o.order_id = oi.order_id
-- WHERE o.order_status = 'delivered'
-- GROUP BY year_month
-- ORDER BY year_month;

-- 2. 客户复购分析
-- SELECT c.customer_state,
--        COUNT(DISTINCT c.customer_id) as customer_count,
--        COUNT(o.order_id) as order_count,
--        ROUND(1.0 * COUNT(o.order_id) / COUNT(DISTINCT c.customer_id), 2) as orders_per_customer
-- FROM customers c
-- LEFT JOIN orders o ON c.customer_id = o.customer_id
-- GROUP BY c.customer_state
-- ORDER BY orders_per_customer DESC;

-- 3. 评分最低的品类 Top 10
-- SELECT p.product_category_name,
--        AVG(r.review_score) as avg_score,
--        COUNT(*) as review_count
-- FROM products p
-- JOIN order_items oi ON p.product_id = oi.product_id
-- JOIN order_reviews r ON oi.order_id = r.order_id
-- GROUP BY p.product_category_name
-- HAVING review_count > 10
-- ORDER BY avg_score ASC
-- LIMIT 10;

-- 4. 创建索引提升查询性能
CREATE INDEX IF NOT EXISTS idx_orders_customer ON orders(customer_id);
CREATE INDEX IF NOT EXISTS idx_orders_date ON orders(order_purchase_timestamp);
CREATE INDEX IF NOT EXISTS idx_orders_status ON orders(order_status);
CREATE INDEX IF NOT EXISTS idx_items_order ON order_items(order_id);
CREATE INDEX IF NOT EXISTS idx_items_product ON order_items(product_id);
CREATE INDEX IF NOT EXISTS idx_reviews_order ON order_reviews(order_id);
CREATE INDEX IF NOT EXISTS idx_payments_order ON order_payments(order_id);
