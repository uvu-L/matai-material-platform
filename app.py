import io
import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.inspection import permutation_importance
from pathlib import Path

# ---------------------------- 中文绘图字体 ----------------------------
# Streamlit Cloud 默认环境可能没有中文字体，导致 Matplotlib 图表标题/坐标轴显示方框。
# 仓库根目录的 packages.txt 会安装 fonts-noto-cjk；这里自动寻找并注册字体。
def configure_chinese_font():
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    ]
    for font_path in candidates:
        if Path(font_path).exists():
            try:
                fm.fontManager.addfont(font_path)
                font_name = fm.FontProperties(fname=font_path).get_name()
                plt.rcParams["font.family"] = "sans-serif"
                plt.rcParams["font.sans-serif"] = [font_name, "DejaVu Sans"]
                plt.rcParams["axes.unicode_minus"] = False
                return font_name
            except Exception:
                pass
    # 兜底：遍历系统字体目录，兼容不同 Linux 镜像路径。
    for font_path in fm.findSystemFonts():
        if any(key in Path(font_path).name.lower() for key in ("notosanscjk", "wqy", "simhei")):
            try:
                fm.fontManager.addfont(font_path)
                font_name = fm.FontProperties(fname=font_path).get_name()
                plt.rcParams["font.family"] = "sans-serif"
                plt.rcParams["font.sans-serif"] = [font_name, "DejaVu Sans"]
                plt.rcParams["axes.unicode_minus"] = False
                return font_name
            except Exception:
                continue
    plt.rcParams["axes.unicode_minus"] = False
    return None

CHINESE_FONT = configure_chinese_font()

# ---------------------------- 页面基础配置 ----------------------------
st.set_page_config(page_title="MatAI｜材料性能智能预测平台", page_icon="🧪", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
    .stApp {background: linear-gradient(180deg, #f7f9fc 0%, #ffffff 38%);}
    [data-testid="stSidebar"] {background: #101d35;}
    [data-testid="stSidebar"] * {color: #eef4ff !important;}
    .hero {padding: 1.35rem 1.6rem; border-radius: 18px; color: white;
        background: linear-gradient(115deg,#142b4d 0%,#176b87 55%,#26a69a 100%); margin-bottom: 1rem;}
    .hero h1 {color:white; margin:0; font-size:2.1rem;}
    .hero p {color:#e3f5fb; margin:.45rem 0 0 0; font-size:1rem;}
    .small-note {color:#64748b; font-size:.88rem;}
    div[data-testid="stMetric"] {background:#ffffff; border:1px solid #e5eaf1; padding:14px 16px; border-radius:14px; box-shadow:0 2px 10px rgba(15,35,65,.04);}
    div.stButton > button[kind="primary"] {border-radius:10px; font-weight:650;}
</style>
<div class="hero">
  <h1>🧪 MatAI 材料性能智能预测平台</h1>
  <p>让材料配比数据变成可解释的性能预测 · 混凝土抗压强度示范系统</p>
</div>
""", unsafe_allow_html=True)

FEATURES = ["Cement", "Blast Furnace Slag", "Fly Ash", "Water", "Superplasticizer", "Coarse Aggregate", "Fine Aggregate", "Age"]
CN = ["水泥", "矿渣", "粉煤灰", "水", "减水剂", "粗骨料", "细骨料", "养护龄期"]
UNITS = ["kg/m³"] * 7 + ["天"]
MODEL_NAMES = ["线性回归", "随机森林", "梯度提升"]

@st.cache_data(show_spinner="正在读取 UCI 公开实验数据…")
def load_data():
    ds = fetch_ucirepo(id=165)
    X = ds.data.features.copy()
    y = ds.data.targets.copy().iloc[:, 0]
    X.columns = FEATURES
    X = X.apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(y, errors="coerce")
    data = pd.concat([X, y.rename("Strength")], axis=1).dropna()
    return data[FEATURES], data["Strength"]

@st.cache_resource(show_spinner="正在训练模型并计算测试集指标…")
def build_models():
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    models = {
        "线性回归": LinearRegression(),
        "随机森林": RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1),
        "梯度提升": GradientBoostingRegressor(n_estimators=220, learning_rate=0.04, max_depth=2, random_state=42)
    }
    fitted, rows, predictions = {}, [], {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        fitted[name] = model
        predictions[name] = pred
        rows.append({"模型": name, "R²": r2_score(y_test, pred), "MAE (MPa)": mean_absolute_error(y_test, pred),
                     "RMSE (MPa)": mean_squared_error(y_test, pred) ** 0.5})
    scores = pd.DataFrame(rows).sort_values("RMSE (MPa)").reset_index(drop=True)
    return X, y, X_train, X_test, y_train, y_test, fitted, predictions, scores

try:
    X, y, X_train, X_test, y_train, y_test, models, predictions, scores = build_models()
except Exception as e:
    st.error("数据加载或模型训练失败。请确认网络可用，并已安装 requirements.txt 中的依赖。")
    st.exception(e)
    st.stop()

# ---------------------------- 侧边栏 ----------------------------
with st.sidebar:
    st.markdown("## MatAI 导航")
    st.caption("材料数据 · 机器学习 · 性能分析")
    page = st.radio("功能模块", ["平台总览", "智能性能预测", "模型竞技场", "材料数据实验室", "自动分析报告"], label_visibility="collapsed")
    st.divider()
    st.markdown("### 数据集信息")
    st.write(f"样本数量：**{len(X):,}** 条")
    st.write(f"输入特征：**{X.shape[1]}** 项")
    st.write("预测目标：**抗压强度（MPa）**")
    st.markdown("[查看 UCI 原始数据集](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength)")
    st.divider()
    st.caption("课程项目原型｜数据来源：Yeh (1998), UCI ML Repository")

# ---------------------------- 页面一：总览 ----------------------------
if page == "平台总览":
    st.subheader("平台总览 | 从材料配比到性能预测")
    st.write("MatAI 使用公开混凝土实验数据训练机器学习模型，帮助用户快速了解不同材料配比与抗压强度之间的关系。")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("实验样本", f"{len(X):,} 条")
    c2.metric("材料特征", f"{X.shape[1]} 项")
    c3.metric("对比模型", "3 种")
    c4.metric("强度范围", f"{y.min():.1f}–{y.max():.1f} MPa")
    st.markdown("#### 平台工作流程")
    flow = st.columns(4)
    for col, num, title, desc in zip(flow, ["01", "02", "03", "04"], ["数据输入", "模型训练", "性能预测", "结果分析"],
        ["输入水泥、骨料、水等配比", "训练并比较三种算法", "估计混凝土抗压强度", "查看误差、图表与报告"]):
        with col:
            st.markdown(f"<div style='background:white;border:1px solid #e4eaf1;border-radius:14px;padding:16px;min-height:135px'><div style='color:#1595a5;font-size:1.5rem;font-weight:800'>{num}</div><b>{title}</b><p style='color:#64748b;font-size:.88rem'>{desc}</p></div>", unsafe_allow_html=True)
    st.markdown("#### 当前模型表现（独立测试集）")
    st.dataframe(scores.style.format({"R²":"{:.3f}", "MAE (MPa)":"{:.2f}", "RMSE (MPa)":"{:.2f}"}), use_container_width=True, hide_index=True)
    st.info("使用方法：在左侧选择“智能性能预测”，调整材料参数后点击预测；也可以进入“模型竞技场”比较算法表现。")

# ---------------------------- 页面二：预测 ----------------------------
elif page == "智能性能预测":
    st.subheader("智能性能预测")
    st.write("设置混凝土配合比和养护龄期，模型将根据历史实验数据估计抗压强度。")
    med = X.median()
    with st.form("prediction_form"):
        st.markdown("#### ① 输入材料参数")
        cols = st.columns(4)
        vals = []
        for i, (cn, en, unit) in enumerate(zip(CN, FEATURES, UNITS)):
            lo, hi = float(X[en].min()), float(X[en].max())
            step = 1.0 if i == 7 else 0.1
            with cols[i % 4]:
                val = st.number_input(f"{cn}（{unit}）", min_value=lo, max_value=hi, value=float(med[en]), step=step, key=f"input_{i}")
                vals.append(val)
        st.markdown("#### ② 选择算法")
        selected_model = st.selectbox("预测模型", MODEL_NAMES, index=1)
        submitted = st.form_submit_button("🚀 开始预测", type="primary", use_container_width=True)
    if submitted:
        row = pd.DataFrame([vals], columns=FEATURES)
        value = float(models[selected_model].predict(row)[0])
        record = {**dict(zip(CN, vals)), "预测强度 (MPa)": value, "使用模型": selected_model}
        st.session_state.setdefault("history", []).insert(0, record)
        st.session_state["latest_prediction"] = record
    if "latest_prediction" in st.session_state:
        result = st.session_state["latest_prediction"]
        st.markdown("#### ③ 预测结果")
        a, b, c = st.columns([1.2, 1, 1])
        a.metric("预测抗压强度", f"{result['预测强度 (MPa)']:.2f} MPa")
        b.metric("所用模型", result["使用模型"])
        b.metric("模型测试集 R²", f"{scores.loc[scores['模型']==result['使用模型'], 'R²'].iloc[0]:.3f}")
        # Range-based warning; avoid claiming engineering safety.
        out_of_range = any(v < float(X[f].quantile(.01)) or v > float(X[f].quantile(.99)) for v, f in zip(vals, FEATURES))
        if out_of_range:
            st.warning("至少一项输入接近数据分布边缘，预测可靠性可能降低。建议结合实际试验验证。")
        else:
            st.success("本次输入位于数据集主要分布范围内；预测结果仍属于模型估计值。")
        st.dataframe(pd.DataFrame({"材料参数": CN, "输入值": vals, "单位": UNITS}), use_container_width=True, hide_index=True)
        csv = pd.DataFrame([result]).to_csv(index=False).encode("utf-8-sig")
        st.download_button("⬇ 下载本次预测记录 CSV", csv, file_name="MatAI_prediction.csv", mime="text/csv")
    st.caption("说明：预测值不是实验实测值。模型仅适用于课程演示和初步研究，不能替代规范试验、工程设计或质量验收。")

# ---------------------------- 页面三：模型竞技场 ----------------------------
elif page == "模型竞技场":
    st.subheader("模型竞技场 | 三种算法同台比较")
    st.write("所有模型使用相同训练集和测试集，避免因数据划分不同而造成不公平比较。")
    st.dataframe(scores.style.format({"R²":"{:.4f}", "MAE (MPa)":"{:.3f}", "RMSE (MPa)":"{:.3f}"}), use_container_width=True, hide_index=True)
    best = scores.iloc[0]
    st.success(f"在本次固定测试集上，按 RMSE 指标排名第一的是：{best['模型']}（RMSE = {best['RMSE (MPa)']:.2f} MPa）。")
    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(scores["模型"], scores["R²"])
        ax.set_title("R² 模型拟合表现（越高越好）")
        ax.set_ylabel("R²")
        ax.grid(axis="y", alpha=.2)
        st.pyplot(fig, use_container_width=True); plt.close(fig)
    with right:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(scores["模型"], scores["RMSE (MPa)"])
        ax.set_title("RMSE 预测误差（越低越好）")
        ax.set_ylabel("MPa")
        ax.grid(axis="y", alpha=.2)
        st.pyplot(fig, use_container_width=True); plt.close(fig)
    chosen = st.selectbox("查看模型的真实值—预测值关系", MODEL_NAMES, index=1, key="scatter_model")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(y_test, predictions[chosen], alpha=.65)
    lo = min(float(y_test.min()), float(np.min(predictions[chosen])))
    hi = max(float(y_test.max()), float(np.max(predictions[chosen])))
    ax.plot([lo, hi], [lo, hi], linestyle="--")
    ax.set_xlabel("真实抗压强度 (MPa)"); ax.set_ylabel("模型预测值 (MPa)")
    ax.set_title(f"{chosen}：真实值与预测值")
    ax.grid(alpha=.2)
    st.pyplot(fig, use_container_width=True); plt.close(fig)
    st.markdown("**指标解释**：R² 越接近 1，模型对数据变化的解释程度通常越高；MAE 表示平均绝对误差；RMSE 对较大的预测误差惩罚更明显。")
    st.caption("结果来自固定随机种子的单次留出测试集。若要进行科研级结论，还需交叉验证、外部数据验证和更系统的超参数搜索。")

# ---------------------------- 页面四：数据实验室 ----------------------------
elif page == "材料数据实验室":
    st.subheader("材料数据实验室 | 探索配比与强度之间的关系")
    a, b = st.columns(2)
    with a:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(y, bins=28, edgecolor="white")
        ax.set_xlabel("抗压强度 (MPa)"); ax.set_ylabel("样本数量"); ax.set_title("抗压强度分布")
        st.pyplot(fig, use_container_width=True); plt.close(fig)
    with b:
        corr = pd.concat([X, y.rename("抗压强度")], axis=1).corr(numeric_only=True)
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.heatmap(corr, cmap="vlag", center=0, annot=True, fmt=".2f", ax=ax, annot_kws={"size":7})
        ax.set_title("材料特征相关性热力图")
        st.pyplot(fig, use_container_width=True); plt.close(fig)
    st.markdown("#### 特征统计摘要")
    desc = X.describe().T.rename(columns={"mean":"均值", "std":"标准差", "min":"最小值", "25%":"25分位数", "50%":"中位数", "75%":"75分位数", "max":"最大值"})
    st.dataframe(desc.round(2), use_container_width=True)
    st.markdown("#### 数据样本预览")
    st.dataframe(pd.concat([X.head(10).rename(columns=dict(zip(FEATURES, CN))), y.head(10).rename("抗压强度 (MPa)")], axis=1), use_container_width=True)
    st.download_button("下载完整数据集 CSV", pd.concat([X.rename(columns=dict(zip(FEATURES, CN))), y.rename("抗压强度 (MPa)")], axis=1).to_csv(index=False).encode("utf-8-sig"), file_name="MatAI_dataset.csv", mime="text/csv")
    st.caption("相关性只表示变量之间的统计关联，不等同于因果关系。")

# ---------------------------- 页面五：自动报告 ----------------------------
else:
    st.subheader("自动分析报告")
    best = scores.iloc[0]
    st.markdown("#### 一、项目与数据说明")
    st.write(f"本项目以 UCI Concrete Compressive Strength 数据集为研究对象，共使用 {len(X)} 条有效样本、{X.shape[1]} 个材料配比及养护龄期特征，预测目标为混凝土抗压强度（MPa）。")
    st.markdown("#### 二、模型测试结果")
    st.dataframe(scores.style.format({"R²":"{:.4f}", "MAE (MPa)":"{:.3f}", "RMSE (MPa)":"{:.3f}"}), use_container_width=True, hide_index=True)
    st.write(f"在本次固定测试集上，RMSE 最低的模型为 **{best['模型']}**，其 RMSE 为 **{best['RMSE (MPa)']:.3f} MPa**，MAE 为 **{best['MAE (MPa)']:.3f} MPa**，R² 为 **{best['R²']:.4f}**。")
    st.markdown("#### 三、结论与局限")
    st.write("不同机器学习算法对混凝土抗压强度的拟合能力存在差异。树模型能够学习材料配比与强度之间的非线性关系，但模型表现受到数据规模、数据分布和参数设置影响。")
    st.warning("本平台属于教学演示原型。数据集来源、试验条件和样本分布有限；预测结果不能作为施工配比、结构设计或质量验收的直接依据，必须通过规范实验和专业人员复核。")
    report = ["MatAI 材料性能智能预测平台——模型评估报告", "", f"样本数：{len(X)}", f"特征数：{X.shape[1]}", "", scores.to_string(index=False), "", f"测试集最佳 RMSE 模型：{best['模型']}", "", "注意：本报告仅供课程演示与初步研究，不可替代规范试验和工程决策。"]
    st.download_button("⬇ 下载模型分析报告 TXT", "\n".join(report).encode("utf-8-sig"), file_name="MatAI_模型分析报告.txt", mime="text/plain")

# ---------------------------- 全局预测历史 ----------------------------
if "history" in st.session_state and st.session_state["history"]:
    with st.expander(f"🗂 本次会话预测历史（{len(st.session_state['history'])} 条）"):
        hist = pd.DataFrame(st.session_state["history"])
        st.dataframe(hist, use_container_width=True, hide_index=True)
        st.download_button("导出全部预测历史 CSV", hist.to_csv(index=False).encode("utf-8-sig"), file_name="MatAI_prediction_history.csv", mime="text/csv")

st.divider()
st.caption("MatAI 教学演示原型｜数据：Yeh (1998), UCI Machine Learning Repository｜模型估计不等于实验实测")
