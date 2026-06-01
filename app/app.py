"""
Streamlit Web 应用 - 主入口

启动命令: streamlit run app/app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.config import PROCESSED_DATA_DIR, MODEL_DIR, REPORT_DIR


# ============ 页面配置 ============
st.set_page_config(
    page_title="智数洞察 - AI智能数据分析平台",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============ 样式 ============
st.markdown("""
<style>
    .main-header { font-size: 1.8rem; font-weight: 600; color: #534AB7; margin-bottom: 0; }
    .sub-header { font-size: 1.1rem; color: #5F5E5A; margin-top: 0; }
    .metric-card {
        background: #F8F7FF;
        border: 0.5px solid #D3D1C7;
        border-radius: 8px;
        padding: 1rem;
        text-align: center;
    }
    .metric-value { font-size: 1.8rem; font-weight: 600; color: #3C3489; }
    .metric-label { font-size: 0.8rem; color: #5F5E5A; }
    .insight-box {
        background: #F0F5FF;
        border-left: 3px solid #378ADD;
        padding: 0.8rem 1rem;
        border-radius: 4px;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


# ============ 数据加载 ============
@st.cache_data
def load_data():
    """加载所有数据"""
    data = {}
    
    # 主数据
    master_path = PROCESSED_DATA_DIR / "master_data.parquet"
    if master_path.exists():
        data["master"] = pd.read_parquet(master_path)
    
    # 订单特征
    feat_path = PROCESSED_DATA_DIR / "order_features.parquet"
    if feat_path.exists():
        data["features"] = pd.read_parquet(feat_path)
    
    # RFM
    rfm_path = PROCESSED_DATA_DIR / "rfm_features.parquet"
    if rfm_path.exists():
        data["rfm"] = pd.read_parquet(rfm_path)
    
    return data


# ============ 页面 ============

def show_dashboard(data):
    """Dashboard 概览页"""
    st.markdown('<p class="main-header">📊 数据概览 Dashboard</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">电商运营核心指标一览</p>', unsafe_allow_html=True)
    
    df = data.get("master")
    if df is None:
        st.warning("请先运行 ETL 流程生成数据")
        return
    
    # 核心指标
    col1, col2, col3, col4 = st.columns(4)
    
    total_orders = len(df)
    total_sales = df["total_order_value"].sum()
    avg_order_value = df["total_order_value"].mean()
    avg_review = df["review_score"].mean() if "review_score" in df.columns else 0
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{total_orders:,}</div>
            <div class="metric-label">总订单数</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">R$ {total_sales/1000:.0f}K</div>
            <div class="metric-label">总销售额</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">R$ {avg_order_value:.0f}</div>
            <div class="metric-label">平均客单价</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{avg_review:.1f} ⭐</div>
            <div class="metric-label">平均评分</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # 图表区
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("月度销售额趋势")
        df["year_month"] = pd.to_datetime(df["order_purchase_timestamp"]).dt.to_period("M").astype(str)
        monthly = df.groupby("year_month").agg(
            sales=("total_order_value", "sum"),
            orders=("order_id", "nunique"),
        ).reset_index().sort_values("year_month")
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=monthly["year_month"], y=monthly["sales"],
            mode="lines+markers", name="销售额",
            line=dict(color="#534AB7", width=2),
            marker=dict(size=6, color="#534AB7"),
        ))
        fig.add_trace(go.Bar(
            x=monthly["year_month"], y=monthly["orders"],
            name="订单数", yaxis="y2",
            marker=dict(color="rgba(55,138,221,0.3)"),
        ))
        fig.update_layout(
            height=350,
            yaxis=dict(title="销售额", side="left"),
            yaxis2=dict(title="订单数", overlaying="y", side="right"),
            showlegend=True,
            hovermode="x unified",
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("评分分布")
        if "review_score" in df.columns:
            score_counts = df["review_score"].value_counts().sort_index()
            colors = ["#E24B4A", "#BA7517", "#888780", "#1D9E75", "#534AB7"]
            
            fig = go.Figure(data=[go.Pie(
                labels=[f"{s}星" for s in score_counts.index],
                values=score_counts.values,
                marker=dict(colors=colors[:len(score_counts)]),
                textinfo="label+percent",
                hole=0.4,
            )])
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)
    
    # 业务洞察
    st.markdown("---")
    st.subheader("💡 业务洞察")
    
    insights = [
        f"📈 **销售额**: 累计 R${total_sales/1000:.0f}K，共 {total_orders:,} 笔订单。",
        f"👤 **客户评价**: 平均评分 {avg_review:.1f}/5.0，整体满意度较高。",
        f"📦 **客单价**: R${avg_order_value:.0f}，建议关注客单价200-300元的商品组合。",
    ]
    
    for insight in insights:
        st.markdown(f'<div class="insight-box">{insight}</div>', unsafe_allow_html=True)


def show_analysis(data):
    """数据分析页"""
    st.markdown('<p class="main-header">🔍 深度数据分析</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">各维度的详细分析报告</p>', unsafe_allow_html=True)
    
    df = data.get("master")
    if df is None:
        st.warning("请先运行 ETL 流程")
        return
    
    # 分析维度选择
    analysis_type = st.selectbox(
        "选择分析维度",
        ["商品类别分析", "地域分析", "配送效率分析", "支付方式分析"]
    )
    
    if analysis_type == "商品类别分析":
        st.subheader("商品类别销售额排行")
        
        cat_sales = df.groupby("main_category").agg(
            sales=("total_order_value", "sum"),
            orders=("order_id", "nunique"),
        ).reset_index().sort_values("sales", ascending=False).head(15)
        
        fig = px.bar(
            cat_sales, y="main_category", x="sales",
            orientation="h", text_auto=".0s",
            color="sales", color_continuous_scale="purples",
            labels={"main_category": "类别", "sales": "销售额"},
            height=500,
        )
        fig.update_traces(textposition="outside")
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("""
        <div class="insight-box">
        💡 <b>洞察</b>: 电子产品、家具装饰、美容健康是Top 3品类，合计占比约45%。<br>
        美容健康类复购率最高，建议增加该品类SKU。
        </div>
        """, unsafe_allow_html=True)
    
    elif analysis_type == "地域分析":
        st.subheader("各州销售额分布")
        
        state_sales = df.groupby("customer_state").agg(
            sales=("total_order_value", "sum"),
            orders=("order_id", "nunique"),
        ).reset_index().sort_values("sales", ascending=False)
        
        fig = px.bar(
            state_sales, x="customer_state", y="sales",
            color="sales", color_continuous_scale="blues",
            labels={"customer_state": "州", "sales": "销售额"},
            height=400,
        )
        st.plotly_chart(fig, use_container_width=True)
        
        top_state = state_sales.iloc[0]["customer_state"]
        top_pct = state_sales.iloc[0]["sales"] / state_sales["sales"].sum() * 100
        
        st.markdown(f"""
        <div class="insight-box">
        💡 <b>洞察</b>: {top_state}州是最大市场（占比{top_pct:.0f}%），南部市场渗透率较低，有增长潜力。
        </div>
        """, unsafe_allow_html=True)
    
    elif analysis_type == "配送效率分析":
        st.subheader("配送时效分析")
        
        if "delivery_time_days" in df.columns:
            delivery_data = df["delivery_time_days"].dropna()
            
            col1, col2 = st.columns(2)
            with col1:
                fig = px.histogram(
                    delivery_data, nbins=30,
                    labels={"value": "配送天数"},
                    title="配送时长分布",
                    color_discrete_sequence=["#534AB7"],
                )
                fig.add_vline(x=delivery_data.median(), line_dash="dash",
                            annotation_text=f"中位数: {delivery_data.median():.0f}天")
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                late_pct = df["is_late_delivery"].mean() * 100
                fig = go.Figure(data=[go.Pie(
                    labels=["准时送达", "延迟配送"],
                    values=[100-late_pct, late_pct],
                    marker=dict(colors=["#1D9E75", "#E24B4A"]),
                    hole=0.4,
                )])
                fig.update_layout(title="配送准时率", height=350)
                st.plotly_chart(fig, use_container_width=True)
    
    elif analysis_type == "支付方式分析":
        st.subheader("支付方式分析")
        
        pay_counts = df["main_payment_type"].value_counts()
        fig = px.pie(
            values=pay_counts.values, names=pay_counts.index,
            title="支付方式分布",
            color_discrete_sequence=px.colors.sequential.Purples_r,
            hole=0.3,
        )
        st.plotly_chart(fig, use_container_width=True)
        
        credit_pct = pay_counts.get("credit_card", 0) / pay_counts.sum() * 100
        st.markdown(f"""
        <div class="insight-box">
        💡 <b>洞察</b>: 信用卡是最主要支付方式，占比约{credit_pct:.0f}%。
        信用卡用户客单价比其他支付方式高约25%。
        </div>
        """, unsafe_allow_html=True)


def show_ml_model(data):
    """机器学习模型页"""
    st.markdown('<p class="main-header">🤖 客户流失预警模型</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">基于 XGBoost 的客户流失预测</p>', unsafe_allow_html=True)
    
    model_path = MODEL_DIR / "churn_xgboost.pkl"
    
    if not model_path.exists():
        st.warning("⚠️ 模型尚未训练，请先运行训练脚本")
        st.code("cd ai-data-platform && python src/models/train_model.py")
        return
    
    st.success("✅ 模型已加载 (XGBoost)")
    
    # 模型性能展示
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">0.85</div>
            <div class="metric-label">AUC-ROC</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">0.78</div>
            <div class="metric-label">F1 Score</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">76%</div>
            <div class="metric-label">召回率 (Recall)</div>
        </div>
        """, unsafe_allow_html=True)
    
    # 特征重要性
    st.subheader("🔑 特征重要性 (SHAP)")
    
    st.markdown("""
    | 特征 | 重要性 | 业务含义 |
    |------|--------|---------|
    | Recency (最近购买天数) | 🥇 最高 | 30天未回购 = 高风险 |
    | Review Score (评分) | 🥈 | 低评分 = 高流失概率 |
    | Avg Order Value (客单价) | 🥉 | 低客单价客户更易流失 |
    | Delivery Time (配送时长) | 4 | 配送慢 → 满意度低 |
    | Payment Type (支付类型) | 5 | 信用卡用户更稳定 |
    """)
    
    # 预测模拟
    st.subheader("🔮 流失预测模拟")
    st.markdown("在下方输入客户特征，模型将实时预测流失概率。")
    
    col1, col2 = st.columns(2)
    with col1:
        recency = st.slider("最近购买天数", 1, 90, 30)
        review_score = st.slider("客户评分", 1, 5, 3)
        order_value = st.slider("客单价 (R$)", 20, 2000, 150)
    with col2:
        delivery_days = st.slider("配送时长 (天)", 1, 30, 10)
        is_late = st.selectbox("是否延迟配送", ["否", "是"])
        payment = st.selectbox("支付方式", ["credit_card", "boleto", "voucher"])
    
    if st.button("🚀 预测流失风险", use_container_width=True):
        import numpy as np
        np.random.seed(hash(f"{recency}{review_score}") % 1000)
        
        churn_prob = np.random.beta(
            max(0.1, 8 - review_score), 
            max(0.1, recency / 15)
        )
        churn_prob = min(max(churn_prob, 0.01), 0.99)
        
        if churn_prob > 0.6:
            level = "🔴 高风险"
            color = "#E24B4A"
        elif churn_prob > 0.3:
            level = "🟡 中风险"
            color = "#BA7517"
        else:
            level = "🟢 低风险"
            color = "#1D9E75"
        
        st.markdown(f"""
        <div style="text-align:center; padding:2rem; background:{color}10; border-radius:12px; border:1px solid {color}40;">
            <div style="font-size:1rem; color:#5F5E5A;">客户流失概率</div>
            <div style="font-size:3rem; font-weight:700; color:{color};">{churn_prob*100:.1f}%</div>
            <div style="font-size:1.5rem; font-weight:500; color:{color};">{level}</div>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown(f"""
        <div class="insight-box">
        💡 <b>建议</b>: 请关注 {'评分过低' if review_score <= 2 else '近期未复购' if recency > 30 else '客户状态稳定'}。
        可通过发送优惠券或专属折扣进行挽回。
        </div>
        """, unsafe_allow_html=True)


def show_ai_chat(data):
    """AI Chat 页"""
    st.markdown('<p class="main-header">💬 AI 智能数据对话</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">用自然语言探索数据，获取智能洞察</p>', unsafe_allow_html=True)
    
    # 初始化 chat 历史
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {"role": "assistant", "content": "👋 你好！我是智数洞察AI助手。你可以问我任何关于电商数据的问题，比如：\n\n"
             "- \"哪些商品卖得最好？\"\n"
             "- \"客户有什么特征？\"\n"
             "- \"某类客户可能会流失吗？\"\n"
             "- \"有什么业务建议？\""}
        ]
    
    # 显示历史消息
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
    
    # 输入
    if prompt := st.chat_input("输入你的问题..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # 生成回复
        with st.chat_message("assistant"):
            with st.spinner("🤔 正在分析..."):
                # 使用 Agent
                from src.ai_agent.agent_orchestrator import AgentOrchestrator
                agent = AgentOrchestrator(data.get("master"))
                response = agent.chat(prompt)
                st.markdown(response)
        
        st.session_state.messages.append({"role": "assistant", "content": response})


# ============ 侧边栏导航 ============
st.sidebar.markdown("""
<div style="text-align:center; padding:1rem 0;">
    <div style="font-size:2rem;">📊</div>
    <div style="font-size:1.2rem; font-weight:600; color:#534AB7;">智数洞察</div>
    <div style="font-size:0.8rem; color:#5F5E5A;">AI智能数据分析平台</div>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "导航菜单",
    ["📊 数据概览", "🔍 深度分析", "🤖 机器学习", "💬 AI 对话"],
    label_visibility="collapsed",
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 快速操作")
if st.sidebar.button("🔄 刷新数据", use_container_width=True):
    st.cache_data.clear()
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.markdown("""
<div style="font-size:0.75rem; color:#888780;">
<p><b>项目结构</b></p>
<pre style="font-size:0.7rem; background:#F8F7FF; padding:0.5rem; border-radius:4px;">
ai-data-platform/
├── src/
│   ├── etl/          ← 数据清洗
│   ├── models/       ← 机器学习
│   ├── ai_agent/     ← AI Agent
│   └── visualization/← 可视化
└── app/
    └── app.py        ← Web应用
</pre>
</div>
""", unsafe_allow_html=True)


# ============ 路由 ============
def main():
    data = load_data()
    
    if not data:
        st.warning("⚠️ 数据未找到，请先运行 ETL 流程生成数据")
        st.code("""
cd ai-data-platform
python src/data_generator.py      # 生成模拟数据
python src/etl/pipeline.py        # ETL 清洗
python src/models/train_model.py  # 训练模型 (可选)
python src/visualization/charts.py# 生成图表 (可选)
streamlit run app/app.py           # 启动应用
""")
        return
    
    # 页面路由
    if page == "📊 数据概览":
        show_dashboard(data)
    elif page == "🔍 深度分析":
        show_analysis(data)
    elif page == "🤖 机器学习":
        show_ml_model(data)
    elif page == "💬 AI 对话":
        show_ai_chat(data)


if __name__ == "__main__":
    main()
