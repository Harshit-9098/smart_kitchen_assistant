import os
import tempfile
import altair as alt
import pandas as pd
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent_graph import build_agent
from mcp_tools import add_item, get_inventory, get_shopping_list, init_db
from rag_engine import RecipeRAG

st.set_page_config(
    page_title="Smart Kitchen & Recipe Assistant",
    page_icon="🍳",
    layout="wide",
    initial_sidebar_state="expanded",
)
init_db()

st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', sans-serif;
        }

        .stApp {
            background-color: #f4f6fb;
        }

        .main .block-container {
            padding-top: 1.2rem;
            padding-bottom: 2rem;
            max-width: 1380px;
        }

        /* Dark Navy Sidebar */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #1b1744 0%, #141233 100%);
            color: #ffffff;
        }
        [data-testid="stSidebar"] * {
            color: #e2e8f0;
        }
        [data-testid="stSidebar"] .stButton > button {
            background-color: rgba(255, 255, 255, 0.06);
            color: #f8fafc;
            border: 1px solid rgba(255, 255, 255, 0.12);
            border-radius: 10px;
            text-align: left;
            font-weight: 600;
            transition: all 0.18s ease;
        }
        [data-testid="stSidebar"] .stButton > button:hover {
            background-color: #4f46e5;
            border-color: #6366f1;
            color: #ffffff;
        }

        /* Dark-themed File Uploader matching the Sidebar */
        [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
            background-color: rgba(255, 255, 255, 0.06);
            border: 1.5px dashed rgba(165, 180, 252, 0.45);
            border-radius: 12px;
            padding: 12px;
        }
        [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] * {
            color: #cbd5e1 !important;
        }
        [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button {
            background-color: #4f46e5 !important;
            border: 1px solid #6366f1 !important;
            color: #ffffff !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
        }
        [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button:hover {
            background-color: #4338ca !important;
            border-color: #818cf8 !important;
        }
        [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] svg {
            fill: #ffffff !important;
            stroke: #ffffff !important;
        }

        .brand-box {
            display: flex;
            align-items: center;
            gap: 10px;
            padding: 6px 4px 14px 4px;
            border-bottom: 1px solid rgba(255,255,255,0.1);
            margin-bottom: 14px;
        }
        .brand-title {
            font-size: 1.05rem;
            font-weight: 800;
            color: #ffffff !important;
            line-height: 1.2;
        }
        .brand-sub {
            font-size: 0.75rem;
            color: #a5b4fc !important;
        }

        .sidebar-promo {
            background: linear-gradient(135deg, #2b2566 0%, #1e1b4b 100%);
            border: 1px solid rgba(165, 180, 252, 0.22);
            border-radius: 14px;
            padding: 14px;
            margin-top: 16px;
            text-align: center;
        }
        .sidebar-promo-title {
            font-weight: 700;
            font-size: 0.92rem;
            color: #ffffff !important;
            margin-bottom: 4px;
        }

        /* Top Header */
        .top-greeting {
            font-size: 1.75rem;
            font-weight: 800;
            color: #0f172a;
            margin: 0;
        }
        .top-sub {
            font-size: 0.92rem;
            color: #64748b;
            margin-top: 2px;
        }
        .meta-pill {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 7px 12px;
            font-size: 0.8rem;
            font-weight: 600;
            color: #334155;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }

        /* Pastel KPI Cards */
        .kpi-card {
            border-radius: 14px;
            padding: 15px 16px;
            border: 1px solid rgba(15, 23, 42, 0.06);
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
            display: flex;
            align-items: center;
            gap: 12px;
            height: 100%;
        }
        .kpi-blue { background: #e8f0fe; }
        .kpi-amber { background: #fef3c7; }
        .kpi-green { background: #dcfce7; }
        .kpi-rose { background: #ffe4e6; }

        .kpi-icon {
            width: 44px;
            height: 44px;
            border-radius: 12px;
            background: #ffffff;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.25rem;
            box-shadow: 0 2px 6px rgba(0,0,0,0.06);
            flex-shrink: 0;
        }
        .kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            color: #475569;
        }
        .kpi-num-row {
            display: flex;
            align-items: baseline;
            gap: 6px;
            margin-top: 2px;
        }
        .kpi-value {
            font-size: 1.45rem;
            font-weight: 800;
            color: #0f172a;
        }
        .kpi-delta {
            font-size: 0.76rem;
            font-weight: 700;
        }

        /* Dashboard Panels */
        .dash-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 16px;
            padding: 16px 18px;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.035);
            margin-bottom: 14px;
        }
        .card-header-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 12px;
        }
        .card-title {
            font-size: 1rem;
            font-weight: 750;
            color: #0f172a;
            margin: 0;
        }
        .card-link {
            font-size: 0.8rem;
            font-weight: 600;
            color: #4f46e5;
        }

        /* Inventory Progress Rows */
        .inv-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 10px;
            padding: 7px 0;
            border-bottom: 1px solid #f1f5f9;
        }
        .inv-row:last-child { border-bottom: none; }
        .inv-name {
            width: 82px;
            font-size: 0.86rem;
            font-weight: 650;
            color: #1e293b;
        }
        .bar-track {
            flex: 1;
            height: 8px;
            background: #e2e8f0;
            border-radius: 999px;
            overflow: hidden;
        }
        .bar-fill-good { height: 100%; background: #16a34a; border-radius: 999px; }
        .bar-fill-low { height: 100%; background: #f59e0b; border-radius: 999px; }
        .bar-fill-vlow { height: 100%; background: #60a5fa; border-radius: 999px; }

        .inv-qty {
            font-size: 0.82rem;
            font-weight: 700;
            color: #334155;
            min-width: 58px;
            text-align: right;
        }
        .status-good {
            background: #dcfce7; color: #15803d;
            font-size: 0.72rem; font-weight: 700;
            padding: 2px 8px; border-radius: 999px;
        }
        .status-low {
            background: #fef3c7; color: #b45309;
            font-size: 0.72rem; font-weight: 700;
            padding: 2px 8px; border-radius: 999px;
        }
        .status-vlow {
            background: #fee2e2; color: #b91c1c;
            font-size: 0.72rem; font-weight: 700;
            padding: 2px 8px; border-radius: 999px;
        }

        /* Suggestion & Recipe Cards */
        .suggestion-box {
            background: #f5f3ff;
            border: 1px solid #ddd6fe;
            border-radius: 14px;
            padding: 12px;
        }
        .mini-recipe-card {
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 10px;
            background: #fafbff;
        }
        .mini-recipe-title {
            font-size: 0.88rem;
            font-weight: 750;
            color: #0f172a;
            margin-top: 6px;
        }
        .mini-recipe-meta {
            font-size: 0.75rem;
            color: #64748b;
            margin: 2px 0 8px 0;
        }

        /* Meal Planner & Alerts */
        .meal-item {
            font-size: 0.85rem;
            color: #1e293b;
            padding: 5px 0;
            font-weight: 550;
        }
        .alert-warn {
            background: #fffbeb;
            border: 1px solid #fde68a;
            color: #92400e;
            border-radius: 10px;
            padding: 9px 11px;
            font-size: 0.82rem;
            font-weight: 600;
            margin-bottom: 8px;
        }
        .alert-info {
            background: #eff6ff;
            border: 1px solid #bfdbfe;
            color: #1e40af;
            border-radius: 10px;
            padding: 9px 11px;
            font-size: 0.82rem;
            font-weight: 600;
            margin-bottom: 10px;
        }
        .tool-tag {
            display: inline-block;
            background: #eef2ff;
            border: 1px solid #c7d2fe;
            color: #3730a3;
            font-size: 0.78rem;
            font-weight: 600;
            padding: 0.2rem 0.65rem;
            border-radius: 8px;
            margin-bottom: 0.45rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def _clean_ai_text(content) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(p for p in parts if p).strip()
    return str(content).strip()


def _to_kg(quantity: float, unit: str) -> float:
    u = str(unit or "").strip().lower()
    if u in ("kg", "kilogram", "kilograms", "l", "liter", "liters"):
        return round(min(float(quantity), 5.0), 2)
    if u in ("g", "gm", "gram", "grams", "ml"):
        return round(min(float(quantity) / 1000.0, 5.0), 2)
    return round(min(float(quantity) * 0.1, 5.0), 2)


@st.cache_resource
def get_rag():
    return RecipeRAG()


@st.cache_resource
def get_compiled_agent(_rag):
    return build_agent(_rag)


rag = get_rag()
agent = get_compiled_agent(rag)

inv_items = get_inventory()
shop_items = get_shopping_list()

if "nav_page" not in st.session_state:
    st.session_state.nav_page = "Dashboard"

if "processed_files" not in st.session_state:
    st.session_state.processed_files = set()

if "last_uploaded_file" not in st.session_state:
    st.session_state.last_uploaded_file = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = [
        AIMessage(
            content=(
                "Hello Harshit! I'm your **Smart Kitchen & Recipe Assistant**. "
                "Ask me what you can cook, update your kitchen stock, or ask about any uploaded recipe PDF or screenshot."
            )
        )
    ]

# ---------------- SIDEBAR NAVIGATION ----------------
with st.sidebar:
    st.markdown(
        """
        <div class="brand-box">
            <div style="font-size:1.7rem;">👨‍🍳</div>
            <div>
                <div class="brand-title">Smart Kitchen</div>
                <div class="brand-sub">&amp; Recipe Assistant</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    nav_options = [
        ("🏠", "Dashboard"),
        ("🤖", "AI Assistant & RAG"),
        ("📦", "Inventory & Shopping"),
        ("📅", "Meal Planner"),
    ]
    for icon, label in nav_options:
        active_prefix = "▸ " if st.session_state.nav_page == label else ""
        if st.button(f"{active_prefix}{icon}  {label}", key=f"nav_{label}", use_container_width=True):
            st.session_state.nav_page = label
            st.rerun()

    st.markdown("---")
    st.markdown("#### 📄 Add Recipe (PDF / Image)")
    uploaded_file = st.file_uploader(
        "Upload recipe PDF or screenshot",
        type=["pdf", "png", "jpg", "jpeg"],
        label_visibility="collapsed",
    )

    if uploaded_file is not None:
        file_key = f"{uploaded_file.name}_{uploaded_file.size}"
        ext = os.path.splitext(uploaded_file.name)[1].lower()
        if file_key not in st.session_state.processed_files:
            with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                tmp.write(uploaded_file.getvalue())
                tmp_path = tmp.name
            try:
                with st.spinner("Indexing into RAG..."):
                    if ext == ".pdf":
                        chunks_added = rag.add_pdf(tmp_path)
                    else:
                        chunks_added = rag.add_image(tmp_path)
                st.session_state.processed_files.add(file_key)
                if chunks_added > 0:
                    st.session_state.last_uploaded_file = uploaded_file.name
                    st.success(f"Indexed {chunks_added} chunks from '{uploaded_file.name}'")
                else:
                    st.warning("No readable recipe text found.")
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
        else:
            st.info(f"'{uploaded_file.name}' already indexed.")

    st.markdown(
        """
        <div class="sidebar-promo">
            <div style="font-size:1.3rem; margin-bottom:4px;">✨</div>
            <div class="sidebar-promo-title">Cook Smart, Live Better!</div>
            <div class="brand-sub">RAG + LangGraph + SQLite</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------- TOP HEADER BAR ----------------
h_left, h_right = st.columns([3.2, 1.3])
with h_left:
    st.markdown('<div class="top-greeting">Hello Harshit! 👋</div>', unsafe_allow_html=True)
    st.markdown('<div class="top-sub">Your Smart Kitchen is ready to help you!</div>', unsafe_allow_html=True)
with h_right:
    st.markdown(
        """
        <div style="display:flex; justify-content:flex-end; align-items:center; gap:8px; margin-top:6px;">
            <div class="meta-pill">📅 Thu, 17 Dec 2026 &nbsp;•&nbsp; 11:50 PM</div>
            <div class="meta-pill">👤</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("")

# ---------------- KPI CARDS ROW ----------------
total_items = len(inv_items)
low_stock_count = len(shop_items)
recipes_count = 120 + len(st.session_state.processed_files) * 5
meals_planned_count = 7

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        f"""
        <div class="kpi-card kpi-blue">
            <div class="kpi-icon">🧺</div>
            <div>
                <div class="kpi-label">Total Ingredients</div>
                <div class="kpi-num-row">
                    <span class="kpi-value">{total_items}</span>
                    <span class="kpi-delta" style="color:#16a34a;">↑ +1</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f"""
        <div class="kpi-card kpi-amber">
            <div class="kpi-icon">⚠️</div>
            <div>
                <div class="kpi-label">Low Stock Items</div>
                <div class="kpi-num-row">
                    <span class="kpi-value">{low_stock_count}</span>
                    <span class="kpi-delta" style="color:#dc2626;">↓ -{low_stock_count}</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f"""
        <div class="kpi-card kpi-green">
            <div class="kpi-icon">✅</div>
            <div>
                <div class="kpi-label">Recipes Available</div>
                <div class="kpi-num-row">
                    <span class="kpi-value">{recipes_count}+</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        f"""
        <div class="kpi-card kpi-rose">
            <div class="kpi-icon">👨‍🍳</div>
            <div>
                <div class="kpi-label">Meals Planned</div>
                <div class="kpi-num-row">
                    <span class="kpi-value">{meals_planned_count}</span>
                    <span class="kpi-delta" style="color:#64748b; font-weight:500;">This Week</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("")

# ---------------- PAGE 1: MAIN DASHBOARD ----------------
if st.session_state.nav_page == "Dashboard":
    mid1, mid2, mid3 = st.columns([1.25, 1.25, 1.05])

    # Column 1: Inventory Overview
    with mid1:
        st.markdown(
            """
            <div class="dash-card">
                <div class="card-header-row">
                    <div class="card-title">📦 Inventory Overview</div>
                    <div class="card-link">View All →</div>
                </div>
            """,
            unsafe_allow_html=True,
        )
        if inv_items:
            for item in inv_items[:5]:
                qty = float(item["quantity"])
                th = float(item.get("min_threshold", 1.0))
                if qty <= 0:
                    badge_cls, bar_cls, label_txt = "status-vlow", "bar-fill-vlow", "Very Low"
                    pct = 12
                elif qty <= th:
                    badge_cls, bar_cls, label_txt = "status-low", "bar-fill-low", "Low"
                    pct = 38
                else:
                    badge_cls, bar_cls, label_txt = "status-good", "bar-fill-good", "Good"
                    pct = min(92, max(55, int((qty / max(th * 2.5, 1.0)) * 100)))

                st.markdown(
                    f"""
                    <div class="inv-row">
                        <div class="inv-name">{item['name']}</div>
                        <div class="bar-track"><div class="{bar_cls}" style="width:{pct}%;"></div></div>
                        <div class="inv-qty">{qty:g} {item['unit']}</div>
                        <span class="{badge_cls}">{label_txt}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.info("No items in inventory yet.")
        st.markdown("</div>", unsafe_allow_html=True)

    # Column 2: Ingredient Stock Chart (in kg, max 5 kg)
    with mid2:
        st.markdown(
            """
            <div class="dash-card">
                <div class="card-header-row">
                    <div class="card-title">📊 Ingredient Stock Chart (kg)</div>
                    <div class="card-link">Max: 5 kg</div>
                </div>
            """,
            unsafe_allow_html=True,
        )
        if inv_items:
            chart_df = pd.DataFrame(
                [
                    {
                        "Ingredient": i["name"],
                        "Stock (kg)": _to_kg(i["quantity"], i["unit"]),
                    }
                    for i in inv_items[:6]
                ]
            )
            chart = (
                alt.Chart(chart_df)
                .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, color="#4f46e5")
                .encode(
                    x=alt.X("Ingredient:N", sort=None, axis=alt.Axis(labelAngle=0, title=None)),
                    y=alt.Y(
                        "Stock (kg):Q",
                        scale=alt.Scale(domain=[0, 5]),
                        axis=alt.Axis(values=[0, 1, 2, 3, 4, 5], title="Stock (kg)"),
                    ),
                    tooltip=["Ingredient:N", "Stock (kg):Q"],
                )
                .properties(height=215)
            )
            st.altair_chart(chart, use_container_width=True)
        else:
            st.info("Add stock items to view chart.")
        st.markdown("</div>", unsafe_allow_html=True)

    # Column 3: Today's Suggestion
    with mid3:
        st.markdown(
            """
            <div class="dash-card">
                <div class="card-header-row">
                    <div class="card-title">💡 Today's Suggestion</div>
                </div>
                <div class="suggestion-box">
                    <img src="https://images.unsplash.com/photo-1589302168068-964664d93dc0?auto=format&fit=crop&w=700&q=80"
                         style="width:100%; height:118px; object-fit:cover; border-radius:10px; margin-bottom:8px;" />
                    <div style="font-size:1rem; font-weight:800; color:#1e1b4b;">Paneer Bhurji &amp; Pulao</div>
                    <div style="font-size:0.78rem; color:#475569; margin:3px 0 10px 0;">
                        Using available kitchen ingredients &amp; spices
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("View Recipe →", key="btn_today_recipe", use_container_width=True):
            st.session_state.nav_page = "AI Assistant & RAG"
            st.session_state.chat_history.append(
                HumanMessage(content="Give me the Paneer Bhurji recipe with ingredients and steps.")
            )
            st.rerun()

    # Bottom Row: Recipe Recommendations | Meal Planner | Smart Alerts
    bot1, bot2, bot3 = st.columns([1.45, 1.05, 1.05])

    with bot1:
        st.markdown(
            """
            <div class="dash-card">
                <div class="card-header-row">
                    <div class="card-title">🍽️ Recipe Recommendations</div>
                    <div class="card-link">View All →</div>
                </div>
            """,
            unsafe_allow_html=True,
        )
        rc1, rc2, rc3 = st.columns(3)
        cards_data = [
            (
                "Paneer Bhurji",
                "★ 4.8  •  15 min",
                "https://images.unsplash.com/photo-1565557623262-b51c2513a641?auto=format&fit=crop&w=500&q=75",
            ),
            (
                "Masala Scramble",
                "★ 4.6  •  12 min",
                "https://images.unsplash.com/photo-1546069901-ba9599a7e63c?auto=format&fit=crop&w=500&q=75",
            ),
            (
                "Veg Pulao",
                "★ 4.7  •  20 min",
                "https://images.unsplash.com/photo-1512058564366-18510be2db19?auto=format&fit=crop&w=500&q=75",
            ),
        ]
        for col, (title, meta, img_url) in zip([rc1, rc2, rc3], cards_data):
            with col:
                st.markdown(
                    f"""
                    <div class="mini-recipe-card">
                        <img src="{img_url}" style="width:100%; height:72px; object-fit:cover; border-radius:8px;" />
                        <div class="mini-recipe-title">{title}</div>
                        <div class="mini-recipe-meta">{meta}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button("View Recipe", key=f"rec_{title}", use_container_width=True):
                    st.session_state.nav_page = "AI Assistant & RAG"
                    st.session_state.chat_history.append(
                        HumanMessage(content=f"Show me the recipe for {title} and check if I have ingredients.")
                    )
                    st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    with bot2:
        st.markdown(
            """
            <div class="dash-card">
                <div class="card-header-row">
                    <div class="card-title">📅 Meal Planner</div>
                </div>
                <div class="meal-item"><span style="color:#16a34a;">●</span> Thu: Paneer Bhurji</div>
                <div class="meal-item"><span style="color:#eab308;">●</span> Fri: Masala Scramble</div>
                <div class="meal-item"><span style="color:#3b82f6;">●</span> Sat: Veg Pulao</div>
                <div class="meal-item"><span style="color:#ec4899;">●</span> Sun: Dal Tadka</div>
                <div class="meal-item"><span style="color:#8b5cf6;">●</span> Mon: Mixed Veg Curry</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("📅 Plan More Meals", key="btn_plan_meals", use_container_width=True):
            st.session_state.nav_page = "Meal Planner"
            st.rerun()

    with bot3:
        st.markdown(
            """
            <div class="dash-card">
                <div class="card-header-row">
                    <div class="card-title">🔔 Smart Alerts</div>
                    <span style="background:#ef4444; color:#fff; font-size:0.72rem; font-weight:700; padding:1px 7px; border-radius:999px;">2</span>
                </div>
            """,
            unsafe_allow_html=True,
        )
        if shop_items:
            first_shop = shop_items[0]
            st.markdown(
                f"""<div class="alert-warn">⚠️ <b>{first_shop['name']}</b> is low — need {first_shop['needed_qty']} {first_shop['unit']}</div>""",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """<div class="alert-warn">⚠️ Check low-stock items before cooking</div>""",
                unsafe_allow_html=True,
            )
        st.markdown(
            """<div class="alert-info">ℹ️ Upload a recipe PDF or screenshot in the sidebar to expand RAG.</div>""",
            unsafe_allow_html=True,
        )
        if st.button("🛒 Add to Shopping List", key="btn_add_shop", use_container_width=True):
            add_item("Milk", 1.0, "L", min_threshold=0.5, calories_per_unit=600.0)
            st.toast("Added 1 L Milk to stock/shopping check!")
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

# ---------------- PAGE 2: AI ASSISTANT & RAG CHAT ----------------
elif st.session_state.nav_page == "AI Assistant & RAG":
    st.markdown('<div class="dash-card"><div class="card-title">🤖 Smart Kitchen AI &amp; Multimodal Recipe RAG</div></div>', unsafe_allow_html=True)

    q1, q2, q3 = st.columns(3)
    quick_prompt = None
    with q1:
        if st.button("🥗 What Can I Make?", use_container_width=True):
            quick_prompt = "What ingredients do I currently have in my kitchen, and what recipe can I make?"
    with q2:
        if st.button("🍳 Paneer Bhurji & Update Stock", use_container_width=True):
            quick_prompt = "Give me the Paneer Bhurji recipe and update my inventory for making it."
    with q3:
        if st.button("🛒 Add Groceries", use_container_width=True):
            quick_prompt = "I just bought and added 2 liters of milk and 4 eggs to my kitchen."

    for msg in st.session_state.chat_history:
        if isinstance(msg, HumanMessage):
            with st.chat_message("user"):
                st.markdown(msg.content)
        elif isinstance(msg, AIMessage) and _clean_ai_text(msg.content):
            with st.chat_message("assistant"):
                st.markdown(_clean_ai_text(msg.content))

    typed_input = st.chat_input("Ask about recipes, uploaded screenshots/PDFs, stock, or calories...")
    user_input = quick_prompt or typed_input

    if user_input:
        st.session_state.chat_history.append(HumanMessage(content=user_input))
        with st.chat_message("user"):
            st.markdown(user_input)

        invocation_messages = list(st.session_state.chat_history)
        if st.session_state.last_uploaded_file:
            invocation_messages.append(
                HumanMessage(
                    content=(
                        f"[System context: The user recently uploaded '{st.session_state.last_uploaded_file}' "
                        "and its text has already been extracted and indexed into the recipe RAG knowledge base. "
                        "Use `search_recipe_knowledge` to look up relevant details.]"
                    )
                )
            )

        with st.chat_message("assistant"):
            with st.spinner("Kitchen assistant is thinking..."):
                result = agent.invoke({"messages": invocation_messages})
                new_messages = result["messages"]

                used_tools = [
                    m.name for m in new_messages if isinstance(m, ToolMessage) and getattr(m, "name", None)
                ]
                final_ai = next(
                    (m for m in reversed(new_messages) if isinstance(m, AIMessage) and _clean_ai_text(m.content)),
                    AIMessage(content="Something went wrong. Please try again."),
                )
                clean_reply = _clean_ai_text(final_ai.content)

                if used_tools:
                    st.markdown(
                        f"""<div class="tool-tag">🔧 Tools: {", ".join(dict.fromkeys(used_tools))}</div>""",
                        unsafe_allow_html=True,
                    )
                st.markdown(clean_reply)
                st.session_state.chat_history.append(AIMessage(content=clean_reply))

        st.rerun()

# ---------------- PAGE 3: INVENTORY & SHOPPING ----------------
elif st.session_state.nav_page == "Inventory & Shopping":
    col_a, col_b = st.columns([1.4, 1.0])
    with col_a:
        st.markdown('<div class="dash-card"><div class="card-title">📦 Full Kitchen Inventory</div></div>', unsafe_allow_html=True)
        if inv_items:
            st.dataframe(inv_items, use_container_width=True, hide_index=True)
        else:
            st.info("Inventory is empty.")
    with col_b:
        st.markdown('<div class="dash-card"><div class="card-title">🛒 Shopping List</div></div>', unsafe_allow_html=True)
        if shop_items:
            for s in shop_items:
                st.markdown(
                    f"""<div class="alert-warn">🛍️ <b>{s['name']}</b> — Need {s['needed_qty']} {s['unit']}</div>""",
                    unsafe_allow_html=True,
                )
        else:
            st.success("All ingredients are above threshold!")

# ---------------- PAGE 4: MEAL PLANNER ----------------
else:
    st.markdown('<div class="dash-card"><div class="card-title">📅 Weekly Meal Plan</div></div>', unsafe_allow_html=True)
    plan_df = pd.DataFrame(
        [
            {"Day": "Thursday", "Meal": "Paneer Bhurji", "Prep Time": "15 min", "Status": "Ready"},
            {"Day": "Friday", "Meal": "Masala Scramble", "Prep Time": "12 min", "Status": "Planned"},
            {"Day": "Saturday", "Meal": "Vegetable Pulao", "Prep Time": "20 min", "Status": "Planned"},
            {"Day": "Sunday", "Meal": "Dal Tadka & Rice", "Prep Time": "25 min", "Status": "Planned"},
        ]
    )
    st.dataframe(plan_df, use_container_width=True, hide_index=True)

