import os
from io import BytesIO
import time
import numpy as np
import pandas as pd
import requests
import streamlit as st
import matplotlib.pyplot as plt

# -----------------------------
# Page config
# -----------------------------
st.set_page_config(
    page_title="AgriRisk – Kuraklıkta Ürün & Sulama Karar Destek",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEFAULT_CSV_PATH = "data/products.csv"

CITY_PRESETS = {
    "Konya": {"lat": 37.87, "lon": 32.48, "default_rain": 320.0, "default_reservoir": 45},
    "Ankara": {"lat": 39.93, "lon": 32.86, "default_rain": 410.0, "default_reservoir": 55},
    "İzmir": {"lat": 38.42, "lon": 27.14, "default_rain": 700.0, "default_reservoir": 55},
    "İstanbul": {"lat": 41.01, "lon": 28.97, "default_rain": 820.0, "default_reservoir": 55},
    "Manuel": {"lat": 37.87, "lon": 32.48, "default_rain": 350.0, "default_reservoir": 45},
}

# -----------------------------
# Helpers
# -----------------------------
def ensure_default_csv(path: str) -> pd.DataFrame:
    """If CSV doesn't exist, create a small default dataset."""
    os.makedirs(os.path.dirname(path), exist_ok=True)

    if not os.path.exists(path):
        df = pd.DataFrame([
            {"crop": "Mısır",    "water_need_mm": 700, "gross_margin_index": 85, "sensitivity": 0.75},
            {"crop": "Ayçiçeği", "water_need_mm": 500, "gross_margin_index": 70, "sensitivity": 0.55},
            {"crop": "Nohut",    "water_need_mm": 350, "gross_margin_index": 60, "sensitivity": 0.40},
        ])
        df.to_csv(path, index=False, encoding="utf-8")
        return df

    return pd.read_csv(path)


def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def fig_to_png_bytes(fig) -> bytes:
    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=160)
    buf.seek(0)
    return buf.read()


def _safe_float(x, default=np.nan):
    try:
        return float(x)
    except Exception:
        return default


# -----------------------------
# NASA POWER fetch
# -----------------------------
@st.cache_data(show_spinner=False, ttl=24 * 3600)
def nasa_power_climatology_monthly(lat: float, lon: float, parameters: list[str], community: str = "AG") -> dict:
    """Fetch monthly climatology values for one or more parameters.
    Returns: dict[param] -> dict[month_key] -> value
    """
    params = ",".join(parameters)
    url = (
        "https://power.larc.nasa.gov/api/temporal/climatology/point"
        f"?parameters={params}&community={community}&longitude={lon}&latitude={lat}&format=JSON"
    )
    r = requests.get(url, timeout=25)
    r.raise_for_status()
    data = r.json()

    out = {}
    for p in parameters:
        if "properties" not in data or "parameter" not in data["properties"] or p not in data["properties"]["parameter"]:
            raise KeyError(f"NASA POWER response missing parameter: {p}")
        out[p] = data["properties"]["parameter"][p]
    return out


def _sum_12_months(monthly: dict) -> float:
    if all(str(m) in monthly for m in range(1, 13)):
        return float(sum(_safe_float(monthly[str(m)], 0.0) for m in range(1, 13)))

    mon_keys = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
    if all(k in monthly for k in mon_keys):
        return float(sum(_safe_float(monthly[k], 0.0) for k in mon_keys))

    vals = []
    for v in monthly.values():
        fv = _safe_float(v, np.nan)
        if not np.isnan(fv):
            vals.append(fv)
    if len(vals) >= 12:
        return float(sum(vals[:12]))

    raise ValueError(f"Unexpected month keys: {list(monthly.keys())[:20]}")


def _mean_12_months(monthly: dict) -> float:
    if all(str(m) in monthly for m in range(1, 13)):
        vals = [_safe_float(monthly[str(m)], np.nan) for m in range(1, 13)]
        return float(np.nanmean(vals))

    mon_keys = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
    if all(k in monthly for k in mon_keys):
        vals = [_safe_float(monthly[k], np.nan) for k in mon_keys]
        return float(np.nanmean(vals))

    vals = []
    for v in monthly.values():
        fv = _safe_float(v, np.nan)
        if not np.isnan(fv):
            vals.append(fv)
    if len(vals) >= 12:
        return float(np.nanmean(vals[:12]))

    raise ValueError(f"Unexpected month keys: {list(monthly.keys())[:20]}")


@st.cache_data(show_spinner=False, ttl=24 * 3600)
def rainfall_from_nasa_power(lat: float, lon: float) -> float:
    """Mean annual precipitation (mm/year) from NASA POWER climatology."""
    monthly = nasa_power_climatology_monthly(lat, lon, ["PRECTOTCORR"], community="AG")["PRECTOTCORR"]
    return _sum_12_months(monthly)


@st.cache_data(show_spinner=False, ttl=24 * 3600)
def agro_climate_from_nasa_power(lat: float, lon: float) -> dict:
    """Simple agro-climate features for MVP:
      - t2m_c: annual mean temperature (C)
      - solar_mj_m2_day: annual mean daily shortwave irradiance (MJ/m^2/day)
    """
    t2m_monthly = nasa_power_climatology_monthly(lat, lon, ["T2M"], community="AG")["T2M"]
    t2m_c = _mean_12_months(t2m_monthly)

    # Solar can work under AG; if not, fallback to RE community.
    solar = None
    last_err = None
    for comm in ["AG", "RE"]:
        try:
            sw_monthly = nasa_power_climatology_monthly(lat, lon, ["ALLSKY_SFC_SW_DWN"], community=comm)["ALLSKY_SFC_SW_DWN"]
            solar = _mean_12_months(sw_monthly)
            break
        except Exception as e:
            last_err = e

    if solar is None:
        raise Exception(f"NASA POWER solar fetch failed. Last error: {last_err}")

    return {"t2m_c": float(t2m_c), "solar_mj_m2_day": float(solar)}


# -----------------------------
# SoilGrids fetch (ISRIC) – optional
# -----------------------------
@st.cache_data(show_spinner=False, ttl=7 * 24 * 3600)
def soilgrids_point(lat: float, lon: float) -> dict:
    """Fetch SoilGrids properties for a point.

    Fix: depth labels must be '0-5', '5-15', '15-30' (NOT '0-5cm' etc).
    Also: retry once because SoilGrids sometimes throws transient 500s.
    """
    endpoint = "https://rest.isric.org/soilgrids/v2.0/properties/query"
    variables = ["sand", "clay", "soc"]

    # SoilGrids expects these depth labels
    depths = [("0-5", 5), ("5-15", 10), ("15-30", 15)]

    params = {
        "lat": lat,
        "lon": lon,
        "property": ",".join(variables),
        "depth": ",".join([d[0] for d in depths]),
        "value": "mean",
    }

    headers = {
        # Some gateways behave better when a UA and explicit Accept are present.
        "User-Agent": "AgriRisk/1.0 (+https://streamlit.app)",
        "Accept": "application/json",
    }

    def _call_once(timeout_s: int):
        r = requests.get(endpoint, params=params, headers=headers, timeout=timeout_s)
        # If the service returns a transient 5xx/429, we'll retry below.
        if r.status_code >= 400:
            r.raise_for_status()
        return r.json()

    # SoilGrids REST API can be intermittently unavailable (5xx / timeouts).
    # We retry a few times with exponential backoff and then fail gracefully.
    last_err = None
    data = None
    for i, timeout_s in enumerate([20, 25, 30, 35]):
        try:
            data = _call_once(timeout_s)
            last_err = None
            break
        except requests.HTTPError as e:
            last_err = e
            status = getattr(getattr(e, "response", None), "status_code", None)
            if status in (429, 500, 502, 503, 504):
                time.sleep(min(6.0, 0.8 * (2 ** i)))
                continue
            raise
        except (requests.Timeout, requests.ConnectionError) as e:
            last_err = e
            time.sleep(min(6.0, 0.8 * (2 ** i)))
            continue

    if data is None:
        msg = (
            "SoilGrids servisi şu anda geçici olarak yanıt vermiyor. "
            "Lütfen 'Basit seçim' ile devam edin veya biraz sonra tekrar deneyin. "
            f"(Detay: {last_err})"
        )
        raise RuntimeError(msg)

    def _weighted_mean(prop_name: str) -> float:
        layers = data.get("properties", {}).get("layers")
        if not isinstance(layers, list):
            raise KeyError("Unexpected SoilGrids response structure (layers missing)")

        layer = next((x for x in layers if x.get("name") == prop_name), None)
        if layer is None:
            raise KeyError(f"Missing soil property: {prop_name}")

        depths_list = layer.get("depths", [])
        if not isinstance(depths_list, list) or len(depths_list) == 0:
            raise KeyError(f"Missing depths for soil property: {prop_name}")

        total_w, total_v = 0.0, 0.0
        for depth_label, thickness in depths:
            d = next((dd for dd in depths_list if dd.get("label") == depth_label), None)
            if d is None:
                continue
            v = d.get("values", {}).get("mean")
            fv = _safe_float(v, np.nan)
            if np.isnan(fv):
                continue
            total_w += thickness
            total_v += fv * thickness

        if total_w <= 0:
            raise ValueError(f"No valid values for {prop_name}")
        return float(total_v / total_w)

    return {
        "sand_mean_0_30": _weighted_mean("sand"),
        "clay_mean_0_30": _weighted_mean("clay"),
        "soc_mean_0_30": _weighted_mean("soc"),
    }


def soil_texture_class_from_sand_clay(sand_gkg: float, clay_gkg: float) -> str:
    """Very simple texture class for MVP using sand/clay %."""
    sand = sand_gkg / 10.0  # g/kg -> %
    clay = clay_gkg / 10.0

    if sand >= 70 and clay < 15:
        return "Kumlu"
    if clay >= 35:
        return "Killi"
    if 40 <= sand < 70 and 15 <= clay < 35:
        return "Tınlı"
    if sand < 40 and clay < 27:
        return "Siltli/Tınlı"
    return "Karışık"


def soil_water_factor(texture_class: str) -> float:
    """Simple soil factor: sandy -> higher demand, clay -> lower."""
    mapping = {"Kumlu": 1.15, "Tınlı": 1.00, "Siltli/Tınlı": 0.95, "Killi": 0.90, "Karışık": 1.00}
    return float(mapping.get(texture_class, 1.00))


def climate_evap_factor(t2m_c: float, solar_mj_m2_day: float) -> float:
    """Explainable evap-demand factor: hotter + more solar => higher water demand."""
    # Reference: around 20°C and ~18 MJ/m²/day
    temp_term = 1.0 + 0.02 * (t2m_c - 20.0)

    # Solar effect: scaled gently
    solar_term = 1.0 + 0.006 * (solar_mj_m2_day - 18.0)  # small slope

    raw = 0.5 * temp_term + 0.5 * solar_term
    return float(np.clip(raw, 0.80, 1.35))


# -----------------------------
# Core model
# -----------------------------
def calc_supply_index(annual_rain_mm: float, reservoir_fullness_pct: float, reservoir_coeff: float) -> float:
    return max(1.0, float(annual_rain_mm) + float(reservoir_coeff) * float(reservoir_fullness_pct))


def calc_stress_ratio(water_need_mm: float, supply_index: float) -> float:
    return float(water_need_mm) / float(supply_index)


def stress_to_risk(stress: float, low_thr: float, mid_thr: float) -> str:
    if stress < low_thr:
        return "Düşük"
    if stress < mid_thr:
        return "Orta"
    return "Yüksek"


def yield_loss_pct(stress: float, sensitivity: float, low_thr: float, mid_thr: float) -> float:
    sensitivity = float(sensitivity)

    if stress <= low_thr:
        base = 0.03
    elif stress <= mid_thr:
        base = 0.10 + (stress - low_thr) * (0.50 / max(1e-6, (mid_thr - low_thr)))
    else:
        base = 0.25 + (stress - mid_thr) * 0.90

    loss = min(0.60, max(0.0, base * (0.6 + sensitivity)))
    return loss * 100.0


def score_option(stress: float, gross_margin_index: float, loss_pct: float, stress_penalty: float) -> float:
    net_margin = float(gross_margin_index) * (1 - float(loss_pct) / 100.0)
    return net_margin - float(stress_penalty) * float(stress)


def apply_interventions(water_need_mm: float, drip_irrigation: bool, night_irrigation: bool, leakage_control: bool) -> float:
    eff = float(water_need_mm)
    if drip_irrigation:
        eff *= 0.85
    if night_irrigation:
        eff *= 0.95
    if leakage_control:
        eff *= 0.93
    return eff


def compute_table(
    df_products: pd.DataFrame,
    annual_rain_mm: float,
    reservoir_fullness_pct: float,
    reservoir_coeff: float,
    low_thr: float,
    mid_thr: float,
    stress_penalty: float,
    climate_factor: float,
    soil_factor: float,
    interventions: dict,
) -> pd.DataFrame:
    supply = calc_supply_index(annual_rain_mm, reservoir_fullness_pct, reservoir_coeff)

    rows = []
    for _, row in df_products.iterrows():
        base_need = float(row["water_need_mm"])
        adjusted_need = base_need * float(climate_factor) * float(soil_factor)

        eff_need = apply_interventions(
            adjusted_need,
            interventions.get("drip_irrigation", False),
            interventions.get("night_irrigation", False),
            interventions.get("leakage_control", False),
        )

        stress = calc_stress_ratio(eff_need, supply)
        risk = stress_to_risk(stress, low_thr, mid_thr)
        loss = yield_loss_pct(stress, float(row["sensitivity"]), low_thr, mid_thr)
        score = score_option(stress, float(row["gross_margin_index"]), loss, stress_penalty)

        rows.append({
            "Ürün": str(row["crop"]),
            "Baz Su İhtiyacı (mm/sezon)": round(base_need, 1),
            "İklim Katsayısı (x)": round(float(climate_factor), 2),
            "Toprak Katsayısı (x)": round(float(soil_factor), 2),
            "Düzeltilmiş İhtiyaç (mm)": round(adjusted_need, 1),
            "Müdahale Sonrası İhtiyaç (mm)": round(eff_need, 1),
            "Su Arz İndeksi": round(supply, 1),
            "Stres Oranı": round(stress, 2),
            "Risk": risk,
            "Tahmini Verim Kaybı (%)": round(loss, 1),
            "Brüt Marj Endeksi": float(row["gross_margin_index"]),
            "Karar Skoru": round(score, 1),
        })

    out = pd.DataFrame(rows).sort_values("Karar Skoru", ascending=False).reset_index(drop=True)
    return out


def irrigation_plan_mm_per_week(season_need_mm: float, season_weeks: int = 16) -> float:
    return float(season_need_mm) / max(1, int(season_weeks))


# -----------------------------
# UI
# -----------------------------
st.title("AgriRisk")

# SOURCE BADGES (small, clean)
st.markdown(
    "Kaynaklar: **NASA POWER (climatology)** • **SoilGrids (0–30cm)** • (Opsiyon) **DSİ/İl su idaresi**",
)

with st.sidebar:
    st.header("Bölge")

    city = st.selectbox("Şehir", list(CITY_PRESETS.keys()), index=0)
    preset = CITY_PRESETS[city]

    col1, col2 = st.columns(2)
    with col1:
        lat = st.number_input("Enlem (lat)", value=float(preset["lat"]), step=0.01, format="%.2f")
    with col2:
        lon = st.number_input("Boylam (lon)", value=float(preset["lon"]), step=0.01, format="%.2f")

    st.subheader("Su arzı")
    data_mode = st.radio("Yağış verisi", ["Manuel", "NASA POWER"], index=0)

    annual_rain_mm = float(preset["default_rain"])
    if data_mode == "Manuel":
        annual_rain_mm = st.number_input(
            "Yıllık yağış (mm/yıl)",
            min_value=0.0,
            max_value=2500.0,
            value=float(preset["default_rain"]),
            step=10.0,
        )
    else:
        if st.button("NASA POWER’dan yağışı getir"):
            try:
                annual_rain_mm = float(rainfall_from_nasa_power(lat, lon))
                st.success(f"Yıllık yağış (climatology): {annual_rain_mm:.0f} mm/yıl")
            except Exception as e:
                st.error(f"NASA yağış hatası: {e}")
                annual_rain_mm = float(preset["default_rain"])

    reservoir_fullness_pct = st.slider("Baraj doluluk (%)", 0, 100, int(preset["default_reservoir"]))
    reservoir_coeff = st.slider(
        "Baraj katsayısı (mm eşdeğeri / %)",
        min_value=0.0,
        max_value=12.0,
        value=6.0,
        step=0.5,
        help="Demo parametresi: baraj doluluğunu mm eşdeğerine çeviren katsayı.",
    )

    st.subheader("Agro-iklim (güneş & sıcaklık)")
    climate_mode = st.radio("Güneş/Sıcaklık", ["Manuel", "NASA POWER"], index=1)

    if climate_mode == "NASA POWER":
        if st.button("NASA POWER’dan güneş & sıcaklık getir"):
            try:
                c = agro_climate_from_nasa_power(lat, lon)
                st.session_state["t2m_c"] = c["t2m_c"]
                st.session_state["solar_mj"] = c["solar_mj_m2_day"]
                st.success(f"T2M: {c['t2m_c']:.1f}°C • SW: {c['solar_mj_m2_day']:.1f} MJ/m²/gün")
            except Exception as e:
                st.error(f"NASA agro-iklim hatası: {e}")

        t2m_c = float(st.session_state.get("t2m_c", 20.0))
        solar_mj = float(st.session_state.get("solar_mj", 18.0))
    else:
        t2m_c = st.number_input("Ortalama sıcaklık (°C)", -10.0, 40.0, 20.0, 0.5)
        solar_mj = st.number_input("Güneş radyasyonu (MJ/m²/gün)", 5.0, 35.0, 18.0, 0.5)

    climate_factor = climate_evap_factor(t2m_c, solar_mj)
    st.caption(f"İklim katsayısı (MVP): **{climate_factor:.2f}x**")

    st.subheader("Toprak")
    soil_mode = st.radio("Toprak verisi", ["Basit seçim", "SoilGrids (otomatik)"], index=0)

    texture_class = "Tınlı"
    soil_factor = 1.00

    if soil_mode == "SoilGrids (otomatik)":
        if st.button("SoilGrids’ten toprak verisi getir"):
            try:
                s = soilgrids_point(lat, lon)
                st.session_state["soil_sand"] = s["sand_mean_0_30"]
                st.session_state["soil_clay"] = s["clay_mean_0_30"]
                st.session_state["soil_soc"] = s["soc_mean_0_30"]
                texture = soil_texture_class_from_sand_clay(s["sand_mean_0_30"], s["clay_mean_0_30"])
                st.session_state["soil_texture"] = texture
                st.success(f"Kum: {s['sand_mean_0_30']:.0f} g/kg • Kil: {s['clay_mean_0_30']:.0f} g/kg → {texture}")
            except Exception as e:
                st.error(f"SoilGrids hatası: {e}")

        texture_class = str(st.session_state.get("soil_texture", "Tınlı"))
        soil_factor = soil_water_factor(texture_class)
        st.caption(f"Toprak dokusu: **{texture_class}** • Katsayı (MVP): **{soil_factor:.2f}x**")
    else:
        texture_class = st.selectbox("Toprak dokusu", ["Kumlu", "Tınlı", "Siltli/Tınlı", "Killi"], index=1)
        soil_factor = soil_water_factor(texture_class)
        st.caption(f"Toprak katsayısı (MVP): **{soil_factor:.2f}x**")

    st.subheader("Müdahaleler")
    drip_irrigation = st.checkbox("Damla sulama", value=True)
    night_irrigation = st.checkbox("Gece sulama", value=False)
    leakage_control = st.checkbox("Kaçak azaltımı", value=False)

    st.subheader("Model ayarları")
    low_thr = st.slider("Düşük risk eşiği", 0.30, 1.20, 0.55, 0.05)
    mid_thr = st.slider("Orta risk eşiği", 0.40, 1.50, 0.85, 0.05)
    stress_penalty = st.slider("Stres ceza katsayısı", 10.0, 150.0, 80.0, 5.0)

    st.subheader("Ürün verisi (CSV)")
    csv_path = st.text_input("CSV yolu", value=DEFAULT_CSV_PATH)
    df_products = ensure_default_csv(csv_path)


# -----------------------------
# Compute outputs
# -----------------------------
interventions = {
    "drip_irrigation": drip_irrigation,
    "night_irrigation": night_irrigation,
    "leakage_control": leakage_control,
}

out = compute_table(
    df_products=df_products,
    annual_rain_mm=annual_rain_mm,
    reservoir_fullness_pct=reservoir_fullness_pct,
    reservoir_coeff=reservoir_coeff,
    low_thr=low_thr,
    mid_thr=mid_thr,
    stress_penalty=stress_penalty,
    climate_factor=climate_factor,
    soil_factor=soil_factor,
    interventions=interventions,
)

supply = calc_supply_index(annual_rain_mm, reservoir_fullness_pct, reservoir_coeff)
best = out.iloc[0]

# -----------------------------
# Top summary (clean, single-line)
# -----------------------------
st.markdown(
    f"**Öneri:** **{best['Ürün']}**  •  Risk: **{best['Risk']}**  •  Stres: **{best['Stres Oranı']}**  •  "
    f"Kayıp: **{best['Tahmini Verim Kaybı (%)']}%**  •  Su Arz: **{supply:.0f}**  •  "
    f"İklim: **{climate_factor:.2f}x**  •  Toprak: **{soil_factor:.2f}x**",
)

# -----------------------------
# Layout
# -----------------------------
left, right = st.columns([0.55, 0.45], gap="large")

with left:
    st.subheader("Ürün tablosu")
    st.dataframe(df_products, use_container_width=True)
    st.download_button(
        "Ürün CSV indir",
        data=df_to_csv_bytes(df_products),
        file_name="products.csv",
        mime="text/csv",
    )

with right:
    st.subheader("Sonuç tablosu")
    st.dataframe(out, use_container_width=True)

    # NEW: download results
    st.download_button(
        "Sonuç CSV indir",
        data=df_to_csv_bytes(out),
        file_name="agirisk_results.csv",
        mime="text/csv",
    )

    st.divider()
    st.subheader("Basit sulama önerisi")
    season_weeks = st.slider("Sezon uzunluğu (hafta)", 8, 28, 16)

    plan_rows = []
    for _, r in out.iterrows():
        weekly = irrigation_plan_mm_per_week(float(r["Müdahale Sonrası İhtiyaç (mm)"]), season_weeks)
        if weekly < 15:
            intensity = "Düşük"
        elif weekly < 25:
            intensity = "Orta"
        else:
            intensity = "Yüksek"
        plan_rows.append({"Ürün": r["Ürün"], "Haftalık (mm/hafta)": round(weekly, 1), "Yoğunluk": intensity})

    plan_df = pd.DataFrame(plan_rows)
    st.dataframe(plan_df, use_container_width=True)
    st.download_button(
        "Sulama planı CSV indir",
        data=df_to_csv_bytes(plan_df),
        file_name="agirisk_irrigation_plan.csv",
        mime="text/csv",
    )

    st.divider()
    st.subheader("Grafikler")

    fig1 = plt.figure()
    plt.bar(out["Ürün"], out["Stres Oranı"])
    plt.ylabel("Stres Oranı (yüksek = daha riskli)")
    plt.title("Risk/Stres Karşılaştırması")
    st.pyplot(fig1, clear_figure=True)
    st.download_button("Stres grafiği PNG", data=fig_to_png_bytes(fig1), file_name="stres.png", mime="image/png")

    fig2 = plt.figure()
    plt.bar(out["Ürün"], out["Karar Skoru"])
    plt.ylabel("Karar Skoru (yüksek = daha iyi)")
    plt.title("Öneri Skoru Karşılaştırması")
    st.pyplot(fig2, clear_figure=True)
    st.download_button("Skor grafiği PNG", data=fig_to_png_bytes(fig2), file_name="skor.png", mime="image/png")

st.caption(
    "Not: NASA POWER verileri **climatology** (uzun dönem ortalama) servisinden gelir. SoilGrids verileri 0–30cm katman ortalamasıdır. "
    "Bu bir ideathon MVP’sidir; pilot aşamada FAO-56 ET0 gibi standartlarla kalibre edilebilir."
)