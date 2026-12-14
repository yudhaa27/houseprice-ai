"""HousePrice AI — Real Estate Analytics Dashboard (Streamlit)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from predictor import (
    ROOT_DIR,
    check_logical_consistency,
    compute_frame_fingerprint,
    load_artifacts,
    predict_with_components,
)

st.set_page_config(
    page_title="HousePrice AI | Real Estate Analytics",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Scoped, accessible styling (respects native light theme & focus rings)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .hp-hero {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.5rem 1.75rem;
        margin-bottom: 1.25rem;
    }
    .hp-hero-title {
        color: #0F172A;
        font-size: 1.65rem;
        font-weight: 700;
        line-height: 1.25;
        margin: 0 0 0.35rem 0;
    }
    .hp-hero-sub {
        color: #475569;
        font-size: 0.95rem;
        margin: 0;
    }
    .hp-badge {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-bottom: 0.6rem;
    }
    .hp-badge-primary {
        background: #EFF6FF;
        color: #1D4ED8;
        border: 1px solid #BFDBFE;
    }
    .hp-badge-warn {
        background: #FFFBEB;
        color: #92400E;
        border: 1px solid #FDE68A;
    }
    .hp-badge-ok {
        background: #ECFDF5;
        color: #047857;
        border: 1px solid #A7F3D0;
    }
    .hp-comp-bar {
        display: flex;
        width: 100%;
        height: 36px;
        border-radius: 10px;
        overflow: hidden;
        border: 1px solid #E2E8F0;
        margin: 0.5rem 0 0.75rem 0;
    }
    .hp-comp-ridge {
        background: #0F172A;
        color: #FFFFFF;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 0.85rem;
        font-weight: 600;
        white-space: nowrap;
        padding: 0 0.5rem;
    }
    .hp-comp-xgb {
        background: #2563EB;
        color: #FFFFFF;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 0.85rem;
        font-weight: 600;
        white-space: nowrap;
        padding: 0 0.5rem;
    }
    .hp-price-card {
        background: #FFFFFF;
        border: 1px solid #BFDBFE;
        border-left: 5px solid #2563EB;
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        margin: 0.75rem 0 1rem 0;
    }
    .hp-price-label {
        color: #475569;
        font-size: 0.88rem;
        font-weight: 600;
        margin-bottom: 0.25rem;
    }
    .hp-price-value {
        color: #0F172A;
        font-size: 2rem;
        font-weight: 700;
        line-height: 1.15;
    }
    @media (max-width: 640px) {
        .hp-hero { padding: 1.1rem 1.15rem; }
        .hp-hero-title { font-size: 1.3rem; }
        .hp-price-value { font-size: 1.55rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached data & model loaders
# ---------------------------------------------------------------------------
@st.cache_resource
def get_models():
    return load_artifacts(ROOT_DIR)


@st.cache_data
def load_example_row() -> pd.DataFrame:
    return pd.read_csv(ROOT_DIR / "data" / "example.csv")


@st.cache_data
def load_csv_if_exists(rel_path: str) -> pd.DataFrame | None:
    path = ROOT_DIR / rel_path
    if not path.exists():
        return None
    return pd.read_csv(path)


metadata, ridge_model, xgb_model = get_models()

PAGES = ["Dashboard", "Prediksi Harga", "Evaluasi Model", "Tentang Proyek"]
if "nav_page" not in st.session_state:
    st.session_state["nav_page"] = "Dashboard"


def _go_to_predict() -> None:
    st.session_state["nav_page"] = "Prediksi Harga"


# ---------------------------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🏠 HousePrice AI")
    st.caption("Real Estate Analytics · Ames, Iowa")
    st.divider()
    page = st.radio(
        "Navigasi",
        PAGES,
        key="nav_page",
        label_visibility="collapsed",
    )
    st.divider()
    with st.container(border=True):
        st.caption("MODEL AKTIF")
        st.markdown(f"**{metadata['model']}**")
        ridge_pct = int(round(metadata["ridge_weight"] * 100))
        xgb_pct = int(round(metadata["xgb_weight"] * 100))
        st.caption(f"Hybrid {ridge_pct}% Ridge + {xgb_pct}% XGBoost · {len(metadata['features'])} Fitur")
        st.caption("Unit: USD & ft²")


# ---------------------------------------------------------------------------
# Page 1: Dashboard
# ---------------------------------------------------------------------------
def render_dashboard() -> None:
    st.markdown(
        """
        <div class="hp-hero">
            <span class="hp-badge hp-badge-primary">Real Estate Analytics Dashboard</span>
            <h1 class="hp-hero-title">Estimasi harga rumah berbasis Machine Learning</h1>
            <p class="hp-hero-sub">Ames, Iowa · USD · UAS Sistem Cerdas</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_cta, col_note = st.columns([1, 3])
    with col_cta:
        st.button(
            "Mulai Prediksi Harga →",
            type="primary",
            width="stretch",
            on_click=_go_to_predict,
        )
    with col_note:
        st.caption(
            "Prediksi menggunakan pipeline hybrid Ridge Regression & XGBoost dengan 79 fitur properti Ames Housing."
        )

    st.subheader("Ringkasan Kinerja Model")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        with st.container(border=True):
            st.metric("CV R² (5-Fold)", f"{metadata['cv_r2']:.2%}")
            st.caption("Kriteria seleksi utama")
    with c2:
        with st.container(border=True):
            st.metric("Test R² (Holdout)", f"{metadata['test_r2']:.2%}")
            st.caption("Evaluasi eksploratif")
    with c3:
        with st.container(border=True):
            st.metric("Test MAE", f"${metadata['test_mae']:,.2f}")
            st.caption("Rata-rata galat absolut")
    with c4:
        with st.container(border=True):
            st.metric("Data Berlabel", "1,460")
            st.caption("1,168 latih · 292 uji internal")

    left_col, right_col = st.columns([1, 1.35])

    with left_col:
        with st.container(border=True):
            st.subheader("Komposisi Model Hybrid")
            rw = metadata["ridge_weight"]
            xw = metadata["xgb_weight"]
            r_pct = int(round(rw * 100))
            x_pct = int(round(xw * 100))
            st.markdown(
                f"""
                <div class="hp-comp-bar" role="img" aria-label="Komposisi Hybrid {r_pct}% Ridge dan {x_pct}% XGBoost">
                    <div class="hp-comp-ridge" style="width:{r_pct}%;">Ridge {r_pct}%</div>
                    <div class="hp-comp-xgb" style="width:{x_pct}%;">XGBoost {x_pct}%</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown(
                f"- **Ridge Regression ({r_pct}%)**: Menangkap hubungan linear & regularisasi L2 setelah transformasi `log1p`.\n"
                f"- **XGBoost ({x_pct}%)**: Menangkap interaksi non-linear antar 79 fitur properti.\n"
                "- **Formula Prediksi**: `0.4 × expm1(Ridge) + 0.6 × expm1(XGBoost)` dalam USD."
            )

    with right_col:
        with st.container(border=True):
            st.subheader("Distribusi Harga Data Latih")
            st.caption("1,168 baris data latih (OOF) berdasarkan kelompok harga jual (USD)")
            dist_df = pd.DataFrame(
                {
                    "Rentang Harga (USD)": ["<100k", "100–200k", "200–300k", "≥300k"],
                    "Jumlah Rumah": [88, 727, 262, 91],
                }
            )
            order = ["<100k", "100–200k", "200–300k", "≥300k"]
            chart = (
                alt.Chart(dist_df)
                .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, color="#2563EB")
                .encode(
                    x=alt.X("Rentang Harga (USD):N", sort=order, axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("Jumlah Rumah:Q", title="Jumlah Baris Data Latih"),
                    tooltip=["Rentang Harga (USD)", "Jumlah Rumah"],
                )
                .properties(height=280)
            )
            st.altair_chart(chart, width="stretch")
            st.caption(
                "Mayoritas data latih berada di rentang USD 100–200k (727 dari 1,168 baris; 62.2%)."
            )

    with st.container(border=True):
        st.subheader("Catatan Metodologi & Keterbatasan")
        st.markdown(
            '<span class="hp-badge hp-badge-warn">Target +1 pp Test R² Belum Tercapai</span>',
            unsafe_allow_html=True,
        )
        m_col1, m_col2, m_col3 = st.columns(3)
        with m_col1:
            st.markdown(
                "**Seleksi Model Berbasis CV**\n\n"
                "Kandidat final dipilih berdasarkan **CV R² tertinggi (89.27%)** pada 5-Fold Cross-Validation."
            )
        with m_col2:
            st.markdown(
                "**Holdout Bersifat Eksploratif**\n\n"
                "Split uji internal (292 baris; Test R² 90.64%) bersifat eksploratif dan bukan dasar seleksi utama."
            )
        with m_col3:
            st.markdown(
                "**Eksperimen Balancing**\n\n"
                "Random Oversampling dan Sample Weighting telah diuji, namun kandidat **tanpa balancing** memiliki CV terbaik."
            )


# ---------------------------------------------------------------------------
# Page 2: Prediksi Harga
# ---------------------------------------------------------------------------
def _init_indiv_state(example_df: pd.DataFrame) -> None:
    if "indiv_row" not in st.session_state:
        st.session_state["indiv_row"] = example_df.copy()
    if "indiv_ver" not in st.session_state:
        st.session_state["indiv_ver"] = 0


def _reset_indiv_state(example_df: pd.DataFrame) -> None:
    st.session_state["indiv_row"] = example_df.copy()
    st.session_state["indiv_ver"] = st.session_state.get("indiv_ver", 0) + 1
    st.session_state.pop("indiv_result", None)


def _get_cell_float(df: pd.DataFrame, col: str) -> float | None:
    val = df.iloc[0][col]
    if pd.isna(val) or str(val).strip() == "":
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None


def _get_cell_str(df: pd.DataFrame, col: str) -> str:
    val = df.iloc[0][col]
    if pd.isna(val):
        return ""
    if isinstance(val, float) and val.is_integer():
        return str(int(val))
    return str(val)


def _render_num_field(
    col: str,
    label: str,
    help_text: str,
    ver: int,
    step: float = 1.0,
    is_int: bool = False,
    min_value: float | None = 0.0,
) -> None:
    row_df = st.session_state["indiv_row"]
    cur_val = _get_cell_float(row_df, col)
    widget_key = f"indiv_{col}_{ver}"

    if is_int:
        val_arg = int(round(cur_val)) if cur_val is not None else None
        new_val = st.number_input(
            label,
            value=val_arg,
            min_value=int(min_value) if min_value is not None else None,
            step=int(step),
            help=help_text,
            key=widget_key,
        )
    else:
        new_val = st.number_input(
            label,
            value=cur_val,
            min_value=min_value,
            step=float(step),
            format="%.1f",
            help=help_text,
            key=widget_key,
        )

    if new_val is None:
        st.session_state["indiv_row"].loc[0, col] = np.nan
    else:
        st.session_state["indiv_row"].loc[0, col] = new_val


def _render_text_field(col: str, label: str, help_text: str, ver: int) -> None:
    row_df = st.session_state["indiv_row"]
    cur_val = _get_cell_str(row_df, col)
    widget_key = f"indiv_{col}_{ver}"
    new_val = st.text_input(
        label,
        value=cur_val,
        help=help_text,
        placeholder="Kosong = NA",
        key=widget_key,
    )
    cleaned = new_val.strip()
    if cleaned == "":
        st.session_state["indiv_row"].loc[0, col] = np.nan
    else:
        # Preserve numeric type for numeric columns like MSSubClass if valid integer
        if col in metadata["numeric"]:
            try:
                st.session_state["indiv_row"].loc[0, col] = int(cleaned)
            except ValueError:
                st.session_state["indiv_row"].loc[0, col] = cleaned
        else:
            st.session_state["indiv_row"].loc[0, col] = cleaned


def _render_individual_mode(example_df: pd.DataFrame) -> None:
    _init_indiv_state(example_df)
    ver = st.session_state["indiv_ver"]

    st.warning(
        "**Sumber Template**: Baris awal berasal dari **1 contoh data latih** (`data/example.csv`), "
        "**bukan nilai default universal**. Atribut yang tidak Anda ubah tetap mempertahankan nilai dari "
        "baris contoh ini; sistem tidak menebak atau menginferensi nilai atribut yang dikosongkan. "
        "Satuan luas mengikuti dataset: **ft²**, mata uang: **USD**."
    )

    top_left, top_right = st.columns([3, 1])
    with top_left:
        st.caption(
            "Ubah atribut utama di bawah ini atau gunakan **Editor Lengkap 79 Fitur** untuk mengedit seluruh kolom."
        )
    with top_right:
        if st.button("↺ Reset ke Contoh Awal", width="stretch"):
            _reset_indiv_state(example_df)
            st.rerun()

    # Grouped convenience fields (6 readable groups with Indonesian labels)
    g1, g2 = st.columns(2)
    with g1:
        with st.container(border=True):
            st.markdown("**1. Lokasi & Tipe Bangunan**")
            c_a, c_b = st.columns(2)
            with c_a:
                _render_text_field(
                    "Neighborhood",
                    "Lingkungan / Area (Neighborhood)",
                    "Kode area di Ames: NAmes (North Ames), CollgCr (College Creek), OldTown, Edwards, Somerst, dll.",
                    ver,
                )
                _render_text_field(
                    "MSSubClass",
                    "Kode Tipe Hunian (MSSubClass)",
                    "Kode tipe bangunan Ames: 20 (1 lantai ≥1946), 60 (2 lantai ≥1946), 120 (townhouse 1 lantai), dll.",
                    ver,
                )
                _render_text_field(
                    "HouseStyle",
                    "Gaya Bangunan (HouseStyle)",
                    "Gaya lantai: 1Story (1 lantai), 2Story (2 lantai), 1.5Fin (1,5 lantai selesai), SLvl (Split Level).",
                    ver,
                )
            with c_b:
                _render_text_field(
                    "MSZoning",
                    "Klasifikasi Zonasi (MSZoning)",
                    "Zonasi lahan: RL (Hunian Kepadatan Rendah), RM (Menengah), FV (Floating Village), RH (Tinggi), C (all) (Komersial).",
                    ver,
                )
                _render_text_field(
                    "BldgType",
                    "Tipe Bangunan (BldgType)",
                    "Jenis hunian: 1Fam (Rumah Tunggal), TwnhsE (Townhouse Ujung), Twnhs (Townhouse Dalam), Duplex, 2fmCon.",
                    ver,
                )

    with g2:
        with st.container(border=True):
            st.markdown("**2. Dimensi & Luas (ft²)**")
            c_a, c_b = st.columns(2)
            with c_a:
                _render_num_field("LotArea", "Luas Tanah — ft² (LotArea)", "Total luas lahan/kavling dalam satuan ft².", ver, step=100.0, is_int=True)
                _render_num_field("GrLivArea", "Luas Hunian Atas Tanah — ft² (GrLivArea)", "Luas bangunan layak huni di atas permukaan tanah (ft²).", ver, step=50.0, is_int=True)
                _render_num_field("2ndFlrSF", "Luas Lantai 2 — ft² (2ndFlrSF)", "Luas lantai kedua dalam ft² (0 jika 1 lantai).", ver, step=50.0, is_int=True)
            with c_b:
                _render_num_field("LotFrontage", "Lebar Muka Jalan — ft (LotFrontage)", "Panjang sisi lahan yang berbatasan langsung dengan jalan (ft).", ver, step=5.0, is_int=False)
                _render_num_field("1stFlrSF", "Luas Lantai 1 — ft² (1stFlrSF)", "Luas lantai pertama dalam ft².", ver, step=50.0, is_int=True)

    g3, g4 = st.columns(2)
    with g3:
        with st.container(border=True):
            st.markdown("**3. Kualitas & Kondisi**")
            c_a, c_b = st.columns(2)
            with c_a:
                _render_num_field("OverallQual", "Kualitas Keseluruhan 1–10 (OverallQual)", "Skala 1 (Sangat Kurang) hingga 10 (Sangat Istimewa) untuk material & finishing.", ver, step=1.0, is_int=True, min_value=1.0)
                _render_text_field("ExterQual", "Kualitas Eksterior (ExterQual)", "Kode kualitas: Ex (Sangat Baik), Gd (Baik), TA (Rata-rata), Fa (Cukup), Po (Kurang).", ver)
                _render_text_field("HeatingQC", "Kualitas Pemanas (HeatingQC)", "Kode kualitas pemanas: Ex (Sangat Baik), Gd (Baik), TA (Rata-rata), Fa (Cukup), Po (Kurang).", ver)
            with c_b:
                _render_num_field("OverallCond", "Kondisi Keseluruhan 1–10 (OverallCond)", "Skala 1 (Sangat Buruk) hingga 10 (Sangat Terawat) untuk kondisi bangunan.", ver, step=1.0, is_int=True, min_value=1.0)
                _render_text_field("KitchenQual", "Kualitas Dapur (KitchenQual)", "Kode kualitas dapur: Ex (Sangat Baik), Gd (Baik), TA (Rata-rata), Fa (Cukup), Po (Kurang).", ver)

    with g4:
        with st.container(border=True):
            st.markdown("**4. Tahun & Penjualan**")
            c_a, c_b = st.columns(2)
            with c_a:
                _render_num_field("YearBuilt", "Tahun Dibangun (YearBuilt)", "Tahun konstruksi awal rumah selesai dibangun.", ver, step=1.0, is_int=True)
                _render_num_field("YrSold", "Tahun Terjual (YrSold)", "Tahun transaksi penjualan rumah (dataset Ames: 2006–2010).", ver, step=1.0, is_int=True)
                _render_text_field("SaleCondition", "Kondisi Penjualan (SaleCondition)", "Kode kondisi: Normal (Transaksi wajar), Partial (Rumah baru belum selesai), Abnorml (Penjualan khusus), Family.", ver)
            with c_b:
                _render_num_field("YearRemodAdd", "Tahun Renovasi (YearRemodAdd)", "Tahun renovasi terakhir (sama dengan YearBuilt jika belum pernah direnovasi).", ver, step=1.0, is_int=True)
                _render_num_field("MoSold", "Bulan Terjual 1–12 (MoSold)", "Bulan transaksi penjualan (1 = Januari, 12 = Desember).", ver, step=1.0, is_int=True, min_value=1.0)

    g5, g6 = st.columns(2)
    with g5:
        with st.container(border=True):
            st.markdown("**5. Ruangan & Fasilitas**")
            c_a, c_b = st.columns(2)
            with c_a:
                _render_num_field("BedroomAbvGr", "Kamar Tidur (BedroomAbvGr)", "Jumlah kamar tidur di atas basement.", ver, step=1.0, is_int=True)
                _render_num_field("HalfBath", "Kamar Mandi Setengah (HalfBath)", "Jumlah kamar mandi tanpa shower/bak (toilet + wastafel) di atas basement.", ver, step=1.0, is_int=True)
                _render_num_field("Fireplaces", "Jumlah Perapian (Fireplaces)", "Jumlah perapian di dalam rumah.", ver, step=1.0, is_int=True)
            with c_b:
                _render_num_field("FullBath", "Kamar Mandi Penuh (FullBath)", "Jumlah kamar mandi lengkap di atas basement.", ver, step=1.0, is_int=True)
                _render_num_field("TotRmsAbvGrd", "Total Ruangan (TotRmsAbvGrd)", "Total ruangan di atas basement (tidak termasuk kamar mandi).", ver, step=1.0, is_int=True)

    with g6:
        with st.container(border=True):
            st.markdown("**6. Garasi & Basement**")
            c_a, c_b = st.columns(2)
            with c_a:
                _render_num_field("GarageCars", "Kapasitas Mobil Garasi (GarageCars)", "Jumlah mobil yang dapat ditampung garasi.", ver, step=1.0, is_int=True)
                _render_text_field("GarageType", "Tipe Garasi (GarageType)", "Attchd (Menempel rumah), Detchd (Terpisah), BuiltIn (Menyatu bangunan), Basment, CarPort, atau kosong (NA).", ver)
                _render_text_field("BsmtQual", "Kualitas Basement (BsmtQual)", "Tinggi & kualitas basement: Ex (Sangat Baik), Gd (Baik), TA (Rata-rata), Fa (Cukup), atau kosong (NA).", ver)
            with c_b:
                _render_num_field("GarageArea", "Luas Garasi — ft² (GarageArea)", "Luas total garasi dalam satuan ft².", ver, step=20.0, is_int=True)
                _render_num_field("TotalBsmtSF", "Luas Total Basement — ft² (TotalBsmtSF)", "Luas total lantai basement dalam ft² (0 jika tidak ada basement).", ver, step=50.0, is_int=True)

    with st.expander("Panduan Singkat Kode Kategori Ames Housing", expanded=False):
        st.markdown(
            "- **Skala Kualitas/Kondisi** (`ExterQual`, `KitchenQual`, `HeatingQC`, `BsmtQual`): `Ex` = Sangat Baik, `Gd` = Baik, `TA` = Rata-rata, `Fa` = Cukup, `Po` = Kurang, `Kosong (NA)` = Tidak ada fasilitas.\n"
            "- **Zonasi (`MSZoning`)**: `RL` = Hunian Kepadatan Rendah, `RM` = Kepadatan Menengah, `FV` = Floating Village, `RH` = Kepadatan Tinggi, `C (all)` = Komersial.\n"
            "- **Tipe Bangunan (`BldgType`)**: `1Fam` = Rumah Tunggal, `TwnhsE` = Townhouse Ujung, `Twnhs` = Townhouse Tengah, `Duplex` = Dupleks, `2fmCon` = Konversi 2 Keluarga.\n"
            "- **Tipe Garasi (`GarageType`)**: `Attchd` = Menempel, `Detchd` = Terpisah, `BuiltIn` = Menyatu dengan bangunan, `Basment` = Di basement, `Kosong (NA)` = Tanpa garasi.\n"
            "- **Kondisi Penjualan (`SaleCondition`)**: `Normal` = Transaksi biasa, `Partial` = Rumah baru, `Abnorml` = Penjualan tidak normal (mis. lelang/sita), `Family` = Antar keluarga."
        )

    # Full 79-feature editor (authoritative fallback & sync)
    with st.expander("Editor Lengkap 79 Fitur (Authoritative)", expanded=False):
        st.caption(
            "Seluruh 79 fitur input dapat diedit langsung di tabel berikut. Perubahan di sini otomatis menyinkronkan form di atas."
        )
        edited_full = st.data_editor(
            st.session_state["indiv_row"],
            num_rows="fixed",
            width="stretch",
            key=f"full_79_editor_{ver}",
        )
        if compute_frame_fingerprint(edited_full) != compute_frame_fingerprint(st.session_state["indiv_row"]):
            st.session_state["indiv_row"] = edited_full.copy()
            st.session_state["indiv_ver"] = ver + 1
            st.session_state.pop("indiv_result", None)
            st.rerun()

    # Logical consistency checks (advisory, non-mutating)
    consistency_warnings = check_logical_consistency(st.session_state["indiv_row"])
    if consistency_warnings:
        st.warning(
            "**Pemeriksaan Konsistensi Input** (tidak mengubah nilai Anda secara otomatis):\n"
            + "\n".join(f"- {w}" for w in consistency_warnings)
        )

    # Review of complete input before predict
    with st.expander("Tinjau Ringkasan Input Lengkap (79 Fitur) Sebelum Prediksi", expanded=False):
        review_df = st.session_state["indiv_row"].T.reset_index()
        review_df.columns = ["Fitur", "Nilai Input"]
        review_df["Nilai Input"] = review_df["Nilai Input"].map(
            lambda v: "NA (Kosong)" if pd.isna(v) else (str(int(v)) if isinstance(v, float) and v.is_integer() else str(v))
        )
        st.dataframe(review_df, width="stretch", height=320)

    # Invalidate stale prediction if input changed
    current_fp = compute_frame_fingerprint(st.session_state["indiv_row"])
    stored_res = st.session_state.get("indiv_result")
    if stored_res is not None and stored_res.get("fingerprint") != current_fp:
        st.session_state.pop("indiv_result", None)
        stored_res = None

    if st.button("Prediksi Harga Rumah", type="primary", key="btn_predict_indiv"):
        try:
            hybrid_p, ridge_p, xgb_p = predict_with_components(
                st.session_state["indiv_row"], metadata, ridge_model, xgb_model
            )
            out_df = st.session_state["indiv_row"].copy()
            out_df["PredictedSalePrice"] = hybrid_p
            st.session_state["indiv_result"] = {
                "fingerprint": current_fp,
                "hybrid": float(hybrid_p[0]),
                "ridge": float(ridge_p[0]),
                "xgb": float(xgb_p[0]),
                "out_df": out_df,
            }
            stored_res = st.session_state["indiv_result"]
        except (ValueError, TypeError) as exc:
            st.session_state.pop("indiv_result", None)
            st.error(f"Input tidak valid: {exc}")
            stored_res = None

    if stored_res is not None:
        rw_pct = int(round(metadata["ridge_weight"] * 100))
        xw_pct = int(round(metadata["xgb_weight"] * 100))
        st.markdown(
            f"""
            <div class="hp-price-card">
                <div class="hp-price-label">Estimasi Harga Jual Hybrid ({rw_pct}% Ridge + {xw_pct}% XGBoost)</div>
                <div class="hp-price-value">${stored_res['hybrid']:,.2f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        comp1, comp2 = st.columns(2)
        with comp1:
            with st.container(border=True):
                st.metric(f"Komponen Ridge ({rw_pct}%)", f"${stored_res['ridge']:,.2f}")
        with comp2:
            with st.container(border=True):
                st.metric(f"Komponen XGBoost ({xw_pct}%)", f"${stored_res['xgb']:,.2f}")

        st.caption(
            "Estimasi berlaku untuk properti dengan karakteristik historis dataset Ames Housing (2006–2010); "
            "bukan penilaian properti profesional dan tidak menyertakan interval kepercayaan."
        )
        st.download_button(
            "Unduh Hasil Prediksi (CSV)",
            data=stored_res["out_df"].to_csv(index=False),
            file_name="prediksi_rumah_individual.csv",
            mime="text/csv",
            key="dl_indiv_csv",
        )


def _render_batch_mode(example_df: pd.DataFrame) -> None:
    st.markdown(
        "Unggah file CSV yang memuat **seluruh 79 fitur** sesuai urutan/nama kolom template. "
        "Kolom tambahan akan diabaikan saat prediksi, sedangkan kolom wajib yang hilang akan ditolak."
    )
    st.download_button(
        "Unduh Template CSV (79 Fitur)",
        data=example_df.to_csv(index=False),
        file_name="template_rumah.csv",
        mime="text/csv",
        key="dl_template_batch",
    )

    uploaded = st.file_uploader(
        "Pilih file CSV untuk prediksi batch",
        type=["csv"],
        key="batch_csv_uploader",
    )

    if uploaded is None:
        st.session_state.pop("batch_result", None)
        st.info("Unggah file CSV terlebih dahulu untuk melihat pratinjau dan menjalankan prediksi batch.")
        return

    file_bytes = uploaded.getvalue()
    file_fp = hashlib.sha256(file_bytes).hexdigest()

    stored_batch = st.session_state.get("batch_result")
    if stored_batch is not None and stored_batch.get("fingerprint") != file_fp:
        st.session_state.pop("batch_result", None)
        stored_batch = None

    try:
        batch_df = pd.read_csv(uploaded)
    except pd.errors.EmptyDataError:
        st.error("File CSV kosong (tidak ada header atau baris data).")
        return
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        st.error(f"Format CSV tidak dapat dibaca (malformed CSV): {exc}")
        return
    except Exception as exc:
        st.error(f"Gagal membaca file CSV: {exc}")
        return

    if batch_df.empty:
        st.error("File CSV memiliki header tetapi 0 baris data.")
        return

    missing_cols = set(metadata["features"]) - set(batch_df.columns)
    if missing_cols:
        st.error(
            f"File CSV kekurangan {len(missing_cols)} kolom wajib: "
            + ", ".join(sorted(missing_cols))
        )
        return

    st.success(f"File valid: **{len(batch_df):,} baris** dan **{len(batch_df.columns)} kolom** terbaca.")
    with st.expander("Pratinjau Data Input (maks. 20 baris pertama)", expanded=True):
        st.dataframe(batch_df.head(20), width="stretch")

    if st.button("Jalankan Prediksi Batch", type="primary", key="btn_predict_batch"):
        try:
            hybrid_p, ridge_p, xgb_p = predict_with_components(
                batch_df, metadata, ridge_model, xgb_model
            )
            out_df = batch_df.copy()
            out_df["PredictedSalePrice"] = hybrid_p
            st.session_state["batch_result"] = {
                "fingerprint": file_fp,
                "out_df": out_df,
                "hybrid": hybrid_p,
            }
            stored_batch = st.session_state["batch_result"]
        except (ValueError, TypeError) as exc:
            st.session_state.pop("batch_result", None)
            st.error(f"Validasi input gagal: {exc}")
            stored_batch = None

    if stored_batch is not None:
        preds = stored_batch["hybrid"]
        st.subheader("Hasil Prediksi Batch")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Jumlah Baris", f"{len(preds):,}")
        m2.metric("Rata-rata (USD)", f"${np.mean(preds):,.2f}")
        m3.metric("Median (USD)", f"${np.median(preds):,.2f}")
        m4.metric("Rentang (Min–Maks)", f"${np.min(preds):,.0f} – ${np.max(preds):,.0f}")

        st.dataframe(stored_batch["out_df"], width="stretch")
        st.download_button(
            "Unduh Hasil Prediksi Batch (CSV)",
            data=stored_batch["out_df"].to_csv(index=False),
            file_name="prediksi_batch_houseprice.csv",
            mime="text/csv",
            key="dl_batch_csv",
        )
        st.caption(
            "Urutan baris output identik dengan urutan baris CSV input. Kolom `PredictedSalePrice` dalam satuan USD."
        )


def render_predict() -> None:
    st.title("Prediksi Harga Rumah")
    st.caption("Estimasi harga jual (USD) menggunakan Hybrid Ridge 40% + XGBoost 60%.")
    example_df = load_example_row()

    mode = st.radio(
        "Mode Input",
        ["Prediksi Individual", "Batch CSV"],
        horizontal=True,
        key="predict_mode",
    )
    st.divider()
    if mode == "Prediksi Individual":
        _render_individual_mode(example_df)
    else:
        _render_batch_mode(example_df)


# ---------------------------------------------------------------------------
# Page 3: Evaluasi Model
# ---------------------------------------------------------------------------
def render_evaluation() -> None:
    st.title("Evaluasi Model")
    st.caption("Perbandingan kinerja model regresi, analisis galat per rentang harga, dan eksperimen balancing.")

    model_df = load_csv_if_exists("data/model_results.csv")
    band_df = load_csv_if_exists("data/band_results.csv")

    if model_df is None:
        st.error("File `data/model_results.csv` tidak ditemukan.")
        return

    if "Model" not in model_df.columns:
        model_df = model_df.rename(columns={model_df.columns[0]: "Model"})

    # Summary cards for selected final candidate
    st.subheader("Kandidat Terpilih (Berdasarkan CV R²)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Model Final", "Hybrid Ridge 40% + XGB 60%")
    c2.metric("CV R² (5-Fold)", f"{metadata['cv_r2']:.2%}")
    c3.metric("Test R² (Eksploratif)", f"{metadata['test_r2']:.2%}")
    c4.metric("Test MAE", f"${metadata['test_mae']:,.2f}")

    st.info(
        "**Catatan Evaluasi**: R² adalah koefisien determinasi regresi (bukan accuracy klasifikasi). "
        "Kandidat final dipilih berdasarkan **CV R² tertinggi (89.27%)** tanpa balancing. "
        "Target peningkatan Test R² **+1 pp** dibandingkan baseline S0 belum tercapai (-0.004 pp pada holdout eksploratif)."
    )

    # Horizontal Grouped CV R2 vs Test R2 Chart
    with st.container(border=True):
        st.subheader("Perbandingan CV R² dan Test R² (%)")
        st.caption("Grafik batang horizontal terkelompok agar seluruh nama model terbaca utuh tanpa terpotong.")
        chart_df = model_df[["Model", "CV R2", "Test R2"]].copy()
        chart_df["CV R² (%)"] = chart_df["CV R2"] * 100.0
        chart_df["Test R² (%)"] = chart_df["Test R2"] * 100.0
        melted = chart_df.melt(
            id_vars="Model",
            value_vars=["CV R² (%)", "Test R² (%)"],
            var_name="Metrik",
            value_name="Skor (%)",
        )
        r2_chart = (
            alt.Chart(melted)
            .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
            .encode(
                y=alt.Y(
                    "Model:N",
                    sort=list(model_df["Model"]),
                    axis=alt.Axis(labelLimit=280, title=None),
                ),
                x=alt.X(
                    "Skor (%):Q",
                    scale=alt.Scale(domain=[55, 100]),
                    title="Skor R² (%)",
                ),
                yOffset="Metrik:N",
                color=alt.Color(
                    "Metrik:N",
                    scale=alt.Scale(
                        domain=["CV R² (%)", "Test R² (%)"],
                        range=["#0F172A", "#2563EB"],
                    ),
                    legend=alt.Legend(orient="top", title=None),
                ),
                tooltip=[
                    "Model",
                    "Metrik",
                    alt.Tooltip("Skor (%):Q", format=".2f"),
                ],
            )
            .properties(height=540)
        )
        st.altair_chart(r2_chart, width="stretch")

    # Full sortable results table
    st.subheader("Tabel Lengkap Hasil Eksperimen")
    display_df = model_df.copy()
    for col in ["Train R2", "Test R2", "CV R2", "CV SD", "R2 Gap"]:
        if col in display_df.columns:
            display_df[col] = display_df[col] * 100.0
    display_df = display_df.rename(
        columns={
            "Train R2": "Train R² (%)",
            "Test R2": "Test R² (%)",
            "CV R2": "CV R² (%)",
            "CV SD": "CV SD (%)",
            "R2 Gap": "R² Gap (pp)",
        }
    )
    st.dataframe(
        display_df,
        width="stretch",
        column_config={
            "Train R² (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "Test R² (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "CV R² (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "CV SD (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "R² Gap (pp)": st.column_config.NumberColumn(format="%.2f pp"),
            "Test MAE": st.column_config.NumberColumn("Test MAE (USD)", format="$%,.2f"),
            "Test RMSE": st.column_config.NumberColumn("Test RMSE (USD)", format="$%,.2f"),
            "OOF MAE": st.column_config.NumberColumn("OOF MAE (USD)", format="$%,.2f"),
            "OOF RMSE": st.column_config.NumberColumn("OOF RMSE (USD)", format="$%,.2f"),
            "Delta Test vs S0 (pp)": st.column_config.NumberColumn(format="%+.2f pp"),
            "Delta CV vs S0 (pp)": st.column_config.NumberColumn(format="%+.2f pp"),
        },
    )

    # Price Band MAE
    st.subheader("Analisis Galat (MAE) per Rentang Harga")
    if band_df is None:
        st.warning("File `data/band_results.csv` tidak tersedia.")
    else:
        split_choice = st.radio(
            "Pilih Split Evaluasi",
            ["OOF", "Holdout"],
            horizontal=True,
            format_func=lambda s: "OOF (1,168 data latih)" if s == "OOF" else "Holdout (292 data uji internal)",
        )
        sub_band = band_df[band_df["Split"] == split_choice].copy()
        all_models = list(sub_band["Model"].unique())
        default_models = [
            m_name
            for m_name in [
                "S0 XGB baseline",
                "Ridge robust alpha=10",
                "XGB tuned 2",
                "Hybrid XGB tuned 2 Ridge=0.4",
                "Hybrid fixed ROS",
                "Hybrid fixed Weight",
            ]
            if m_name in all_models
        ]
        selected_models = st.multiselect(
            "Filter Model",
            options=all_models,
            default=default_models or all_models[:4],
        )
        if selected_models:
            filtered_band = sub_band[sub_band["Model"].isin(selected_models)]
            band_order = ["<100k", "100–200k", "200–300k", ">=300k"]
            band_chart = (
                alt.Chart(filtered_band)
                .mark_bar()
                .encode(
                    x=alt.X("Rentang:N", sort=band_order, axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("MAE:Q", title="MAE (USD)"),
                    color=alt.Color("Model:N", legend=alt.Legend(orient="top", title="Model")),
                    xOffset="Model:N",
                    tooltip=["Model", "Rentang", "N", alt.Tooltip("MAE:Q", format=",.2f"), alt.Tooltip("Bias:Q", format=",.2f")],
                )
                .properties(height=360)
            )
            st.altair_chart(band_chart, width="stretch")
            st.dataframe(
                filtered_band,
                width="stretch",
                column_config={
                    "N": st.column_config.NumberColumn(format="%d"),
                    "MAE": st.column_config.NumberColumn("MAE (USD)", format="$%,.2f"),
                    "RMSE": st.column_config.NumberColumn("RMSE (USD)", format="$%,.2f"),
                    "Bias": st.column_config.NumberColumn("Bias (USD)", format="$%,.2f"),
                },
            )

    # Balancing comparison
    with st.container(border=True):
        st.subheader("Perbandingan Eksperimen Balancing")
        st.markdown(
            "- **Tanpa Balancing (`Hybrid XGB tuned 2 Ridge=0.4` / `Hybrid fixed none`)**: CV R² **89.27%**, OOF MAE **\\$14,081.13**, Test R² **90.64%**.\n"
            "- **Random Oversampling (`Hybrid fixed ROS`)**: CV R² **89.14%**, OOF MAE **\\$14,171.23**, Test R² **90.12%**.\n"
            "- **Sample Weighting (`Hybrid fixed Weight`)**: CV R² **89.12%**, OOF MAE **\\$14,227.95**, Test R² **91.17%**.\n\n"
            "Meskipun `Hybrid fixed Weight` dan `Hybrid 70:30 v1` tampak lebih tinggi pada satu split holdout, "
            "pemilihan model dilakukan secara objektif melalui **5-Fold Cross-Validation** untuk menghindari overfitting pada holdout."
        )

    # Optional CSVs
    cv_trials_df = load_csv_if_exists("data/cv_trials.csv")
    ridge_folds_df = load_csv_if_exists("data/ridge_folds.csv")
    if cv_trials_df is not None or ridge_folds_df is not None:
        with st.expander("Data Tambahan (CV Trials & Ridge Folds)", expanded=False):
            if cv_trials_df is not None:
                st.markdown("**Top CV Trials (`data/cv_trials.csv`)**")
                st.dataframe(cv_trials_df.head(20), width="stretch")
            if ridge_folds_df is not None:
                st.markdown("**Stabilitas 5-Fold Ridge (`data/ridge_folds.csv`)**")
                st.dataframe(ridge_folds_df, width="stretch")


# ---------------------------------------------------------------------------
# Page 4: Tentang Proyek
# ---------------------------------------------------------------------------
def render_about() -> None:
    st.title("Tentang Proyek")
    st.caption("Dokumentasi metodologi, referensi akademik, dan batasan penelitian HousePrice AI.")

    with st.container(border=True):
        st.subheader("Tujuan & Ruang Lingkup")
        st.markdown(
            "**HousePrice AI** adalah dashboard analitik estimasi harga rumah yang dikembangkan untuk proyek "
            "**UAS Sistem Cerdas** menggunakan dataset Ames Housing (Ames, Iowa). "
            "Aplikasi ini menerapkan model **Hybrid Ridge Regression (40%) + XGBoost (60%)** untuk menghasilkan "
            "estimasi harga jual properti dalam **USD**.\n\n"
            "**Transformasi Target (`log1p` & `expm1`)**:\n"
            "- **Saat Pelatihan (`log1p`)**: Nilai target `SalePrice` ditransformasikan menggunakan `np.log1p(SalePrice)` "
            "untuk menstabilkan varians dan mengurangi kemencengan (*skewness*) distribusi harga.\n"
            "- **Saat Inferensi (`expm1`)**: Output masing-masing model pada skala log dikembalikan terlebih dahulu ke skala "
            "USD menggunakan transformasi invers `np.expm1(y_log)` tepat satu kali, lalu digabungkan secara linear: "
            "`0.4 × expm1(Ridge) + 0.6 × expm1(XGBoost)`."
        )

    with st.container(border=True):
        st.subheader("Identitas Akademik")
        id_c1, id_c2 = st.columns(2)
        with id_c1:
            st.markdown(
                "- **Mata Kuliah**: UAS Sistem Cerdas\n"
                "- **Proyek**: HousePrice AI — Real Estate Analytics Dashboard\n"
                "- **Metode Utama**: Hybrid Ridge Regression (40%) + XGBoost (60%)"
            )
        with id_c2:
            st.markdown(
                "- **Penyusun / NIM**: `[Lengkapi Nama & NIM Mahasiswa]`\n"
                "- **Program Studi / Institusi**: `[Lengkapi Program Studi & Universitas]`\n"
                "- **Dosen Pengampu**: `[Lengkapi Nama Dosen Pengampu]`"
            )

    st.subheader("Metodologi CRISP-DM (6 Tahap)")
    stages = [
        ("1. Business Understanding", "Merumuskan kebutuhan estimasi harga properti yang transparan dan akurat pada data Ames Housing."),
        ("2. Data Understanding", "Eksplorasi 1,460 data berlabel dan 79 fitur (numerik & kategorikal), distribusi harga timpang, serta pola nilai kosong (NA)."),
        ("3. Data Preparation", "Semantic NA cleaning, feature engineering (`TotalSF`, `HouseAge`, `TotalBathrooms`), `QuantileClipper`, dan transformasi log."),
        ("4. Modeling", "Pelatihan Ridge Regression (robust preprocessing) dan XGBoost ter-tuning, serta evaluasi Random Oversampling & Sample Weighting."),
        ("5. Evaluation", "Seleksi objektif menggunakan 5-Fold Cross-Validation (`CV R² 89.27%`) dan analisis MAE per kelompok harga."),
        ("6. Deployment", "Implementasi antarmuka Streamlit lokal dengan artifak portabel (`ridge.joblib`, `xgboost.ubj`, `xgb_preprocessing.joblib`)."),
    ]
    c_left, c_right = st.columns(2)
    for idx, (title, desc) in enumerate(stages):
        target_col = c_left if idx % 2 == 0 else c_right
        with target_col:
            with st.container(border=True):
                st.markdown(f"**{title}**")
                st.caption(desc)

    ref_col, lim_col = st.columns(2)
    with ref_col:
        with st.container(border=True):
            st.subheader("Referensi & Dataset")
            st.markdown(
                "- **Artikel Rujukan**: Baral & Zhou (2024), *A Hybrid Regression Method for Predicting Housing Prices*, "
                "DOI: [10.54941/ahfe1005725](https://doi.org/10.54941/ahfe1005725).\n"
                "- **Dataset**: Kaggle *House Prices: Advanced Regression Techniques* "
                "([kaggle.com](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)).\n"
                "- **Status Deployment**: Terverifikasi berjalan secara lokal melalui Streamlit."
            )

    with lim_col:
        with st.container(border=True):
            st.subheader("Kontribusi & Keterbatasan")
            st.markdown(
                "- **Kontribusi**: Preprocessing semantik & robust, kombinasi hybrid 40/60, serta evaluasi per rentang harga.\n"
                "- **Keterbatasan**: Target peningkatan **+1 pp Test R²** belum tercapai; holdout bersifat eksploratif; "
                "data historis Ames (2006–2010) sehingga bukan pengganti penilaian properti profesional."
            )


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
if page == "Dashboard":
    render_dashboard()
elif page == "Prediksi Harga":
    render_predict()
elif page == "Evaluasi Model":
    render_evaluation()
else:
    render_about()
