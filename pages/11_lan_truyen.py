"""11. Lan truyền ảnh hưởng (Influence Maximization) – mô hình IC & LT trên mạng chiếu cảng–cảng."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core.theme import apply_theme, COLOR_VN_RED, COLOR_PRIMARY_BLUE
from core.bip_data import bip_available, load_bip, load_bip_summary, simulate
from components.hud import render_hud
from components.bip_map import port_map, VIEW_WORLD

apply_theme()
st.title("Lan truyền ảnh hưởng giữa các cảng")
st.caption("Mô hình Independent Cascade (IC) và Linear Threshold (LT) với trọng số Weighted Cascade "
           "p(u→v) = w_uv / s_v trên mạng chiếu cảng–cảng (2.559 cảng). Ví dụ diễn giải: một sự cố, dịch bệnh "
           "hoặc quy định mới xuất phát từ một nhóm cảng lan sang cảng khác qua các tàu dùng chung.")

if not bip_available():
    st.error("Chưa có artifacts/bip/.")
    st.stop()

S = load_bip_summary()
ports = load_bip("ports")
inf = load_bip("influence_ic_lt")
k10 = inf[inf.k == 10]
best_ic = k10[k10.model == "IC"].sort_values("spread", ascending=False).iloc[0]
best_lt = k10[k10.model == "LT"].sort_values("spread", ascending=False).iloc[0]
render_hud([
    {"title": "CẢNG TRONG MẠNG CHIẾU", "value": f"{len(ports):,}", "icon": "port"},
    {"title": "IC · 10 SEED TỐT NHẤT", "value": f"{best_ic.spread_pct:.1f}%", "delta": best_ic.strategy, "icon": "zap"},
    {"title": "LT · 10 SEED TỐT NHẤT", "value": f"{best_lt.spread_pct:.1f}%", "delta": best_lt.strategy, "icon": "zap"},
    {"title": "10 CẢNG VN → CẢNG NƯỚC NGOÀI", "value": f"{S['influence']['vn_expected_reach_foreign']:.0f}", "delta": "kỳ vọng (IC)", "icon": "globe"},
])

t1, t2, t3 = st.tabs(["Mô phỏng trực tiếp", "So sánh chiến lược chọn seed", "Ảnh hưởng từng cảng"])

with t1:
    pl = ports.sort_values("pagerank", ascending=False)
    names = pl.set_index("id").name.to_dict()
    vn_default = pl[pl.is_vn].id.head(3).tolist()
    c1, c2, c3, c4 = st.columns([2.2, 0.8, 0.8, 0.9])
    seeds = c1.multiselect("Cảng khởi phát (seed)", pl.id.tolist(), default=vn_default, format_func=names.get)
    model = c2.radio("Mô hình", ["IC", "LT"], horizontal=True)
    runs = c3.slider("Số lần Monte Carlo", 20, 300, 100, 20)
    scale = c4.slider("Hệ số lây (×p)", 0.2, 3.0, 1.0, 0.1, help="Nhân xác suất/trọng số của mọi cạnh để thử kịch bản lây mạnh/yếu.")
    if seeds:
        with st.spinner("Đang mô phỏng…"):
            res = simulate(seeds, model=model, runs=runs, scale=scale)
        df = ports.merge(res, on="id")
        sizes = np.array(res.attrs["sizes"])
        m1, m2, m3 = st.columns(3)
        m1.metric("Số cảng bị ảnh hưởng (TB)", f"{sizes.mean():,.0f}", f"{sizes.mean() / len(ports) * 100:.1f}% mạng")
        m2.metric("Khoảng 5–95%", f"{np.percentile(sizes, 5):,.0f} – {np.percentile(sizes, 95):,.0f}")
        m3.metric("Cảng nước ngoài bị ảnh hưởng (TB)", f"{df[~df.is_vn].prob.sum():,.0f}")
        cA, cB = st.columns([1.4, 1])
        with cA:
            st.pydeck_chart(port_map(df[df.prob > 0.01], "prob", view=VIEW_WORLD, height=500, label="Xác suất bị ảnh hưởng"))
        with cB:
            cur = res.attrs["curve"]
            st.plotly_chart(px.line(x=list(range(len(cur))), y=cur, markers=True,
                                    labels={"x": "Bước lan truyền", "y": "Số cảng bị ảnh hưởng (tích luỹ, TB)"},
                                    title="Đường cong lan truyền", height=250), width="stretch")
            st.dataframe(df[~df.id.isin(seeds)].sort_values("prob", ascending=False).head(15)[["name", "iso3", "prob", "mean_step"]]
                         .rename(columns={"name": "Cảng", "prob": "Xác suất", "mean_step": "Bước TB"}),
                         hide_index=True, width="stretch", height=250)
    else:
        st.info("Chọn ít nhất một cảng khởi phát.")

with t2:
    c1, c2 = st.columns(2)
    for col, model in zip([c1, c2], ["IC", "LT"]):
        d = inf[inf.model == model]
        fig = px.line(d, x="k", y="spread_pct", color="strategy", markers=True,
                      labels={"k": "Số seed k", "spread_pct": "% cảng bị ảnh hưởng", "strategy": "Chiến lược"},
                      title=f"Mô hình {model}")
        col.plotly_chart(fig, width="stretch")
    st.dataframe(k10[["model", "strategy", "spread", "spread_pct", "seeds"]].rename(columns={"spread": "Số cảng (TB)", "spread_pct": "%"}),
                 hide_index=True, width="stretch")
    st.caption(f"CELF greedy (Leskovec 2007) chọn trên 120 ứng viên có cường độ cao nhất, {S['influence']['R_select']} lần MC khi chọn, "
               f"{S['influence']['R_eval']} lần khi đánh giá. Các heuristic theo bậc/PageRank cho kết quả gần với greedy vì mạng chiếu rất tập trung (hub-and-spoke).")

with t3:
    sg = load_bip("influence_single_port")
    fig = px.scatter(sg, x="IC_spread", y="LT_spread", color=sg.is_vn.map({True: "Việt Nam", False: "Khác"}), hover_name="name",
                     color_discrete_map={"Việt Nam": COLOR_VN_RED, "Khác": COLOR_PRIMARY_BLUE},
                     labels={"IC_spread": "Lan truyền IC (1 seed)", "LT_spread": "Lan truyền LT (1 seed)", "color": ""},
                     title="Ảnh hưởng khi một cảng là seed duy nhất (150 cảng mạnh nhất)", height=480)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(sg.head(30), hide_index=True, width="stretch")
