"""Lớp bản đồ dùng chung cho các trang mạng tàu–cảng."""
from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd
import pydeck as pdk

from components.deck_map import render_deck
from core.theme import COMMUNITY_PALETTE_RGB

VIEW_ASIA = pdk.ViewState(latitude=15, longitude=115, zoom=2.6, pitch=0)
VIEW_WORLD = pdk.ViewState(latitude=20, longitude=60, zoom=1.1, pitch=0)


def _ramp(x: np.ndarray) -> List[List[int]]:
    """0 → xanh nhạt, 1 → đỏ đậm."""
    x = np.clip(np.nan_to_num(x), 0, 1)
    lo, hi = np.array([186, 230, 253]), np.array([185, 28, 28])
    return [[int(v) for v in lo + (hi - lo) * t] + [180] for t in x]


def port_map(df: pd.DataFrame, value_col: str, color: str = "ramp", view: Optional[pdk.ViewState] = None,
             height: int = 520, label: str = "Giá trị", radius_min: float = 10000, radius_max: float = 85000):
    d = df.dropna(subset=["lat", "lon"]).copy()
    if d.empty:
        return render_deck([], view_state=view or VIEW_WORLD, map_style="satellite", height=height, include_sovereignty=False)
    v = d[value_col].astype(float).fillna(0).values
    vn = (v - v.min()) / (v.max() - v.min() + 1e-12)
    d["r"] = radius_min + (radius_max - radius_min) * np.sqrt(vn)
    if color == "ramp":
        d["c"] = _ramp(vn)
    elif color == "community":
        pal = COMMUNITY_PALETTE_RGB
        d["c"] = [list(pal[int(c) % len(pal)][:3]) + [200] for c in d[value_col]]
        d["r"] = radius_min + (radius_max - radius_min) * 0.25
    else:
        d["c"] = [[218, 37, 29, 220] if x else [0, 119, 182, 200] for x in d.get("is_vn", False)]
    d["val"] = [f"{x:,.4g}" if isinstance(x, (float, np.floating)) else str(x) for x in d[value_col]]
    layer = pdk.Layer("ScatterplotLayer", data=d[["lon", "lat", "r", "c", "name", "val"]],
                      get_position=["lon", "lat"], get_radius="r", get_fill_color="c",
                      radius_min_pixels=2, radius_max_pixels=16,
                      pickable=True, stroked=True, get_line_color=[255, 255, 255, 140], line_width_min_pixels=0.5)
    tip = {"html": f"<b>{{name}}</b><br/>{label}: {{val}}",
           "style": {"backgroundColor": "#0F172A", "color": "white", "fontSize": "12px"}}
    return render_deck([layer], view_state=view or VIEW_WORLD, tooltip=tip, map_style="satellite", height=height)


def route_layer(coords: List[List[float]], color=(218, 37, 29)) -> pdk.Layer:
    return pdk.Layer("PathLayer", data=[{"path": coords}], get_path="path", get_color=list(color) + [230],
                     width_min_pixels=3, get_width=4)
