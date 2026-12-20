import os
import re
from datetime import date
from urllib.request import urlopen
import json

import altair as alt
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

# =====================================
# 1. KONFIGURASI
# =====================================
st.set_page_config(page_title="Sistem Informasi dan Pemetaan Kerawanan Stunting di Provinsi Lampung", page_icon="🌱", layout="wide")

FILE_PENELITIAN = "data_stunting_lampung.csv"
FILE_MANUAL = "data_stunting_manual.csv"

KOLOM_MANUAL = [
    "kabupaten_kota", "tahun", "jumlah_balita",
    "jumlah_stunting", "persentase", "sumber",
]
TARGET_NASIONAL = 14.2  # target RPJMN 2029 (%)
SUMBER_TAHUN = {2023: "SKI 2023"}  # tahun lain: SSGI

# Parameter K-Means (sesuai Bab 3 proposal)
K_MIN, K_MAX, K_DEFAULT = 2, 6, 2
N_INIT = 50
SEED = 42

KOORDINAT = {
    "Lampung Barat": (-5.04, 104.07), "Tanggamus": (-5.49, 104.62),
    "Lampung Selatan": (-5.74, 105.59), "Lampung Timur": (-5.06, 105.55),
    "Lampung Tengah": (-4.99, 105.20), "Lampung Utara": (-4.83, 104.88),
    "Way Kanan": (-4.47, 104.53), "Tulang Bawang": (-4.49, 105.23),
    "Pesawaran": (-5.38, 105.07), "Pringsewu": (-5.36, 104.97),
    "Mesuji": (-4.00, 105.35), "Tulang Bawang Barat": (-4.52, 105.11),
    "Pesisir Barat": (-5.19, 103.94), "Bandar Lampung": (-5.43, 105.26),
    "Metro": (-5.11, 105.31),
}
WILAYAH = list(KOORDINAT.keys())

st.markdown(
    """
    <style>
    div[data-testid="stMetric"] {
        background: rgba(46,160,67,0.08);
        border: 1px solid rgba(46,160,67,0.25);
        padding: 12px 16px; border-radius: 12px;
    }
    .hero {
        background: linear-gradient(135deg,#1b7f4b,#4cb782);
        color: white; padding: 28px 32px; border-radius: 16px; margin-bottom: 18px;
    }
    .hero h1 {color: white; margin: 0 0 6px 0;}
    .hero p {margin: 0; font-size: 1.05rem; opacity: .95;}
    </style>
    """,
    unsafe_allow_html=True,
)


# =====================================
# 2. FUNGSI BANTU
# =====================================
def normalisasi_wilayah(nama):
    """Samakan penulisan nama wilayah agar cocok dengan daftar WILAYAH."""
    if pd.isna(nama):
        return nama
    n = re.sub(r"^(kabupaten|kab\.?|kota)\s+", "", str(nama).strip(), flags=re.I)
    n = re.sub(r"\s+", " ", n).title()
    for w in WILAYAH:
        if w.lower() == n.lower():
            return w
    return n


def kategori_who(p):
    """Ambang prevalensi stunting WHO (2018)."""
    if p < 2.5:
        return "Sangat rendah"
    if p < 10:
        return "Rendah"
    if p < 20:
        return "Sedang"
    if p < 30:
        return "Tinggi"
    return "Sangat tinggi"


def warna_titik(p):
    if p < 10:
        return [46, 160, 67, 190]
    if p < 20:
        return [240, 190, 0, 190]
    if p < 30:
        return [240, 120, 0, 190]
    return [215, 40, 40, 190]


def hex_ke_rgba(hex_warna, alpha=200):
    h = hex_warna.lstrip("#")
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)] + [alpha]


def baca_penelitian():
    if not os.path.exists(FILE_PENELITIAN):
        return pd.DataFrame()
    try:
        df = pd.read_csv(FILE_PENELITIAN)
    except Exception:
        return pd.DataFrame()
    if "kabupaten_kota" not in df.columns:
        return pd.DataFrame()

    bagian = []
    for kolom in df.columns:
        cocok = re.search(r"(20\d{2})_pct$", kolom)
        if cocok:
            tahun = int(cocok.group(1))
            b = df[["kabupaten_kota", kolom]].copy()
            b.columns = ["kabupaten_kota", "persentase"]
            b["tahun"] = tahun
            b["jumlah_balita"] = np.nan
            b["jumlah_stunting"] = np.nan
            b["sumber"] = SUMBER_TAHUN.get(tahun, f"SSGI {tahun}")
            b["jenis_data"] = "Data penelitian"
            bagian.append(b)
    return pd.concat(bagian, ignore_index=True) if bagian else pd.DataFrame()


def baca_manual():
    if not os.path.exists(FILE_MANUAL):
        return pd.DataFrame(columns=KOLOM_MANUAL)
    try:
        m = pd.read_csv(FILE_MANUAL)
    except Exception:
        return pd.DataFrame(columns=KOLOM_MANUAL)
    for k in KOLOM_MANUAL:
        if k not in m.columns:
            m[k] = np.nan
    return m[KOLOM_MANUAL]


def mtime(path):
    return os.path.getmtime(path) if os.path.exists(path) else 0


@st.cache_data(show_spinner=False)
def muat_data(sig_penelitian, sig_manual):
    """sig_* hanya dipakai agar cache otomatis diperbarui saat file berubah."""
    penelitian = baca_penelitian()
    manual = baca_manual()
    if not manual.empty:
        manual["jenis_data"] = "Data manual"

    bagian = [x for x in (penelitian, manual) if not x.empty]
    if not bagian:
        return pd.DataFrame()

    hasil = pd.concat(bagian, ignore_index=True)
    hasil["kabupaten_kota"] = hasil["kabupaten_kota"].map(normalisasi_wilayah)
    hasil["persentase"] = pd.to_numeric(hasil["persentase"], errors="coerce")
    hasil["tahun"] = pd.to_numeric(hasil["tahun"], errors="coerce")
    hasil = hasil.dropna(subset=["kabupaten_kota", "tahun", "persentase"])
    hasil["tahun"] = hasil["tahun"].astype(int)
    # Jika wilayah+tahun sama, data manual (urutan terakhir) yang dipakai
    hasil = hasil.drop_duplicates(["kabupaten_kota", "tahun"], keep="last")
    hasil["kategori_who"] = hasil["persentase"].map(kategori_who)
    return hasil.sort_values(["tahun", "kabupaten_kota"]).reset_index(drop=True)


# ---------- K-Means (mengikuti Bab 3 proposal) ----------
PALET = {
    2: ["#2ea043", "#d72828"],
    3: ["#2ea043", "#f0be00", "#d72828"],
    4: ["#2ea043", "#f0be00", "#f07800", "#d72828"],
    5: ["#2ea043", "#8cc63f", "#f0be00", "#f07800", "#d72828"],
    6: ["#2ea043", "#8cc63f", "#f0be00", "#f07800", "#d72828", "#8b0000"],
}


def nama_klaster(k):
    """Nama klaster dari terendah ke tertinggi."""
    if k == 2:
        return ["Rendah", "Tinggi"]
    if k == 3:
        return ["Rendah", "Sedang", "Tinggi"]
    if k == 4:
        return ["Rendah", "Sedang", "Tinggi", "Sangat tinggi"]
    return [f"Tingkat {i + 1}" for i in range(k)]


def siapkan_matriks(data, tahun_dipakai):
    """Ubah data panjang menjadi matriks wilayah x tahun (hanya wilayah yang lengkap)."""
    sub = data[data["tahun"].isin(tahun_dipakai)]
    pivot = sub.pivot_table(index="kabupaten_kota", columns="tahun", values="persentase")
    lengkap = pivot.dropna()
    dibuang = sorted(set(pivot.index) - set(lengkap.index))
    return lengkap, dibuang


def sapuan_k(Z):
    """Elbow dan Silhouette untuk k = K_MIN..K_MAX."""
    baris = []
    for kk in range(K_MIN, min(K_MAX, len(Z) - 1) + 1):
        m = KMeans(n_clusters=kk, random_state=SEED, n_init=N_INIT).fit(Z)
        baris.append({
            "k": kk,
            "inertia": float(m.inertia_),
            "silhouette": float(silhouette_score(Z, m.labels_)),
        })
    return pd.DataFrame(baris)


def jalankan_kmeans(matriks, k):
    """Standardisasi z-score, K-Means, indeks validasi, label dari skor komposit, dan PCA."""
    Z = StandardScaler().fit_transform(matriks.values)
    model = KMeans(n_clusters=k, random_state=SEED, n_init=N_INIT).fit(Z)

    hasil = matriks.copy()
    hasil["skor_komposit"] = Z.mean(axis=1)  # rata-rata z-score semua tahun/indikator
    hasil["cluster"] = model.labels_
    urut = hasil.groupby("cluster")["skor_komposit"].mean().sort_values().index
    nama = nama_klaster(k)
    hasil["kategori"] = hasil["cluster"].map(dict(zip(urut, nama)))

    indeks = {
        "silhouette": float(silhouette_score(Z, model.labels_)),
        "davies_bouldin": float(davies_bouldin_score(Z, model.labels_)),
        "calinski_harabasz": float(calinski_harabasz_score(Z, model.labels_)),
        "inertia": float(model.inertia_),
    }

    pca = PCA(n_components=2, random_state=SEED)
    koord = pca.fit_transform(Z)
    hasil["PC1"], hasil["PC2"] = koord[:, 0], koord[:, 1]
    var = pca.explained_variance_ratio_ * 100
    return hasil.reset_index(), indeks, var, Z


def tafsir_silhouette(s):
    """Kategori Kaufman dan Rousseeuw (1990)."""
    if s > 0.70:
        return "struktur kuat"
    if s > 0.50:
        return "struktur wajar"
    if s > 0.25:
        return "struktur lemah"
    return "struktur tidak substansial"




# ---------- Proyeksi prevalensi stunting ----------
def analisis_proyeksi(data):
    """
    Evaluasi kronologis: data sebelum tahun terakhir untuk training,
    tahun terakhir untuk testing, lalu model dilatih ulang untuk proyeksi
    satu tahun setelah data terakhir.
    """
    pivot = data.pivot_table(
        index="kabupaten_kota", columns="tahun", values="persentase", aggfunc="mean"
    ).sort_index(axis=1)
    tahun = sorted(int(t) for t in pivot.columns)
    if len(tahun) < 4:
        return None

    tahun_uji = tahun[-1]
    tahun_latih = tahun[:-1]
    aktual_uji, prediksi_uji = [], []
    aktual_latih, prediksi_latih = [], []
    hasil_proyeksi = []

    for wilayah, baris in pivot.iterrows():
        tersedia = baris.dropna()
        data_latih = tersedia[tersedia.index.isin(tahun_latih)]
        if len(data_latih) < 3:
            continue

        X_latih = np.array(data_latih.index, dtype=float).reshape(-1, 1)
        y_latih = data_latih.values.astype(float)
        model = LinearRegression().fit(X_latih, y_latih)

        pred_latih = model.predict(X_latih)
        aktual_latih.extend(y_latih.tolist())
        prediksi_latih.extend(pred_latih.tolist())

        if tahun_uji in tersedia.index:
            y_uji = float(tersedia.loc[tahun_uji])
            pred_uji = float(model.predict(np.array([[tahun_uji]], dtype=float))[0])
            aktual_uji.append(y_uji)
            prediksi_uji.append(pred_uji)

        # Latih ulang menggunakan seluruh tahun yang tersedia untuk proyeksi.
        X_semua = np.array(tersedia.index, dtype=float).reshape(-1, 1)
        y_semua = tersedia.values.astype(float)
        model_akhir = LinearRegression().fit(X_semua, y_semua)
        tahun_proyeksi = max(tahun) + 1
        nilai_proyeksi = float(model_akhir.predict(np.array([[tahun_proyeksi]], dtype=float))[0])
        hasil_proyeksi.append({
            "Kabupaten/Kota": wilayah,
            "Tahun proyeksi": tahun_proyeksi,
            "Proyeksi Stunting (%)": float(np.clip(nilai_proyeksi, 0, 100)),
            "Data terakhir (%)": float(y_semua[-1]),
        })

    if len(aktual_uji) < 2 or not hasil_proyeksi:
        return None

    metrik = {
        "train_mae": mean_absolute_error(aktual_latih, prediksi_latih),
        "train_rmse": np.sqrt(mean_squared_error(aktual_latih, prediksi_latih)),
        "test_mae": mean_absolute_error(aktual_uji, prediksi_uji),
        "test_rmse": np.sqrt(mean_squared_error(aktual_uji, prediksi_uji)),
        "test_r2": r2_score(aktual_uji, prediksi_uji),
        "tahun_latih": tahun_latih,
        "tahun_uji": tahun_uji,
    }
    return metrik, pd.DataFrame(hasil_proyeksi), pd.DataFrame({
        "Aktual": aktual_uji, "Prediksi": prediksi_uji
    })


# Tabel tinggi/panjang badan menurut umur (TB/U atau PB/U), satuan cm.
# Sumber: WHO Child Growth Standards 2006 (0-60 bulan) dan WHO Growth Reference 2007 (61-228 bulan),
# "simplified field tables" z-score. Kolom: bulan, -3SD, -2SD, -1SD, median, +1SD, +2SD, +3SD.
# Nilai di antara titik umur dihitung dengan interpolasi linear.
_TBU_LAKI = """
0 44.2 46.1 48.0 49.9 51.8 53.7 55.6
3 55.3 57.3 59.4 61.4 63.5 65.5 67.6
6 61.2 63.3 65.5 67.6 69.8 71.9 74.0
9 65.2 67.5 69.7 72.0 74.2 76.5 78.7
12 68.6 71.0 73.4 75.7 78.1 80.5 82.9
15 71.6 74.1 76.6 79.1 81.7 84.2 86.7
18 74.2 76.9 79.6 82.3 85.0 87.7 90.4
21 76.5 79.4 82.3 85.1 88.0 90.9 93.8
23 78.0 81.0 83.9 86.9 89.9 92.9 95.9
24 78.0 81.0 84.1 87.1 90.2 93.2 96.3
27 79.9 83.1 86.4 89.6 92.9 96.1 99.3
30 81.7 85.1 88.5 91.9 95.3 98.7 102.1
33 83.4 86.9 90.5 94.1 97.6 101.2 104.8
36 85.0 88.7 92.4 96.1 99.8 103.5 107.2
39 86.5 90.3 94.2 98.0 101.8 105.7 109.5
42 88.0 91.9 95.9 99.9 103.8 107.8 111.7
45 89.4 93.5 97.5 101.6 105.7 109.8 113.9
48 90.7 94.9 99.1 103.3 107.5 111.7 115.9
51 92.1 96.4 100.7 105.0 109.3 113.6 117.9
54 93.4 97.8 102.3 106.7 111.1 115.5 119.9
57 94.7 99.3 103.8 108.3 112.8 117.4 121.9
60 96.1 100.7 105.3 110.0 114.6 119.2 123.9
61 96.5 101.1 105.7 110.3 114.9 119.4 124.0
66 98.7 103.4 108.2 112.9 117.7 122.4 127.1
72 101.2 106.1 111.0 116.0 120.9 125.8 130.7
78 103.6 108.7 113.8 118.9 124.0 129.1 134.2
84 105.9 111.2 116.4 121.7 127.0 132.3 137.6
90 108.1 113.6 119.1 124.5 130.0 135.5 140.9
96 110.3 116.0 121.6 127.3 132.9 138.6 144.2
102 112.4 118.3 124.1 129.9 135.8 141.6 147.4
108 114.5 120.5 126.6 132.6 138.6 144.6 150.6
114 116.6 122.8 129.0 135.2 141.4 147.6 153.8
120 118.7 125.0 131.4 137.8 144.2 150.5 156.9
126 120.7 127.3 133.8 140.4 146.9 153.5 160.1
132 122.9 129.7 136.4 143.1 149.8 156.6 163.3
138 125.3 132.2 139.1 146.0 152.9 159.8 166.7
144 127.8 134.9 142.0 149.1 156.2 163.3 170.3
150 130.7 137.9 145.2 152.4 159.7 167.0 174.2
156 133.8 141.2 148.6 156.0 163.5 170.9 178.3
162 137.0 144.5 152.1 159.7 167.3 174.8 182.4
168 140.1 147.8 155.5 163.2 170.9 178.6 186.3
174 143.0 150.8 158.5 166.3 174.1 181.8 189.6
180 145.5 153.4 161.2 169.0 176.8 184.6 192.4
186 147.7 155.5 163.3 171.1 178.9 186.8 194.6
192 149.6 157.4 165.1 172.9 180.7 188.4 196.2
198 151.1 158.8 166.5 174.2 181.9 189.7 197.4
204 152.2 159.9 167.5 175.2 182.8 190.4 198.1
210 153.1 160.6 168.2 175.8 183.3 190.9 198.4
216 153.7 161.2 168.7 176.1 183.6 191.1 198.6
222 154.2 161.6 169.0 176.4 183.8 191.1 198.5
228 154.6 161.9 169.2 176.5 183.8 191.1 198.4
"""

_TBU_PEREMPUAN = """
0 43.6 45.4 47.3 49.1 51.0 52.9 54.7
3 53.5 55.6 57.7 59.8 61.9 64.0 66.1
6 58.9 61.2 63.5 65.7 68.0 70.3 72.5
9 62.9 65.3 67.7 70.1 72.6 75.0 77.4
12 66.3 68.9 71.4 74.0 76.6 79.2 81.7
15 69.3 72.0 74.8 77.5 80.2 83.0 85.7
18 72.0 74.9 77.8 80.7 83.6 86.5 89.4
21 74.5 77.5 80.6 83.7 86.7 89.8 92.9
23 76.0 79.2 82.3 85.5 88.7 91.9 95.0
24 76.0 79.3 82.5 85.7 88.9 92.2 95.4
27 78.1 81.5 84.9 88.3 91.7 95.0 98.4
30 80.1 83.6 87.1 90.7 94.2 97.7 101.3
33 81.9 85.6 89.3 92.9 96.6 100.3 103.9
36 83.6 87.4 91.2 95.1 98.9 102.7 106.5
39 85.3 89.2 93.1 97.1 101.0 105.0 108.9
42 86.8 90.9 95.0 99.0 103.1 107.2 111.2
45 88.4 92.5 96.7 100.9 105.1 109.3 113.5
48 89.8 94.1 98.4 102.7 107.0 111.3 115.7
51 91.2 95.6 100.1 104.5 108.9 113.3 117.7
54 92.6 97.1 101.6 106.2 110.7 115.2 119.8
57 93.9 98.5 103.2 107.8 112.5 117.1 121.8
60 95.2 99.9 104.7 109.4 114.2 118.9 123.7
61 95.3 100.1 104.8 109.6 114.4 119.1 123.9
66 97.4 102.3 107.2 112.2 117.1 122.0 127.0
72 99.8 104.9 110.0 115.1 120.2 125.4 130.5
78 102.1 107.4 112.7 118.0 123.3 128.6 133.9
84 104.4 109.9 115.3 120.8 126.3 131.7 137.2
90 106.8 112.4 118.0 123.7 129.3 134.9 140.6
96 109.2 115.0 120.8 126.6 132.4 138.2 143.9
102 111.6 117.6 123.5 129.5 135.5 141.4 147.4
108 114.2 120.3 126.4 132.5 138.6 144.7 150.8
114 116.8 123.0 129.3 135.5 141.8 148.1 154.3
120 119.4 125.8 132.2 138.6 145.0 151.4 157.8
126 122.2 128.7 135.3 141.8 148.3 154.8 161.4
132 125.1 131.7 138.3 145.0 151.6 158.3 164.9
138 127.9 134.7 141.4 148.2 154.9 161.7 168.4
144 130.7 137.6 144.4 151.2 158.1 164.9 171.8
150 133.3 140.2 147.1 154.0 160.9 167.8 174.7
156 135.6 142.5 149.4 156.4 163.3 170.3 177.2
162 137.4 144.4 151.3 158.3 165.3 172.2 179.2
168 139.0 145.9 152.8 159.8 166.7 173.7 180.6
174 140.1 147.1 154.0 160.9 167.8 174.7 181.6
180 141.0 147.9 154.8 161.7 168.5 175.4 182.3
186 141.7 148.5 155.4 162.2 169.0 175.9 182.7
192 142.2 148.9 155.7 162.5 169.3 176.1 182.9
198 142.5 149.2 156.0 162.7 169.5 176.2 182.9
204 142.8 149.5 156.2 162.9 169.5 176.2 182.9
210 143.0 149.7 156.3 163.0 169.6 176.3 182.9
216 143.2 149.8 156.5 163.1 169.7 176.3 182.9
222 143.4 150.0 156.6 163.1 169.7 176.3 182.9
228 143.5 150.1 156.6 163.2 169.7 176.2 182.8
"""


def _parse_tabel(teks):
    return np.array([[float(x) for x in baris.split()] for baris in teks.strip().splitlines()])


TABEL_TBU = {"Laki-laki": _parse_tabel(_TBU_LAKI), "Perempuan": _parse_tabel(_TBU_PEREMPUAN)}
UMUR_MAKS_BULAN = 228  # 19 tahun


def hitung_zscore(sex, umur_bulan, tinggi):
    """Z-score TB/U (PB/U). Mengembalikan (z, batas[-3..+3 SD]) atau None bila umur di luar tabel."""
    if umur_bulan < 0 or umur_bulan > UMUR_MAKS_BULAN:
        return None
    t = TABEL_TBU[sex]
    batas = [float(np.interp(umur_bulan, t[:, 0], t[:, i])) for i in range(1, 8)]
    sd = [-3, -2, -1, 0, 1, 2, 3]
    if tinggi <= batas[0]:
        z = -3 + (tinggi - batas[0]) / (batas[1] - batas[0])
    elif tinggi >= batas[6]:
        z = 3 + (tinggi - batas[6]) / (batas[6] - batas[5])
    else:
        z = float(np.interp(tinggi, batas, sd))
    return z, batas


def status_tbu(z, umur_bulan):
    """Kategori status TB/U menurut Permenkes No. 2 Tahun 2020."""
    balita = umur_bulan < 60
    if z < -3:
        return ("Stunting (sangat pendek / severely stunted)" if balita
                else "Sangat pendek (severely stunted)"), "error"
    if z < -2:
        return ("Stunting (pendek / stunted)" if balita else "Pendek (stunted)"), "warning"
    if z <= 3:
        return "Tidak stunting (tinggi badan normal)", "success"
    return "Tinggi menurut umur (di atas +3 SD)", "info"


def format_umur(bulan):
    t, b = divmod(int(bulan), 12)
    return f"{t} tahun {b} bulan" if t else f"{b} bulan"


# =====================================
# DATA BATAS ADMINISTRASI UNTUK PETA BLOK
# =====================================
GEOJSON_LAMPUNG_URL = "https://raw.githubusercontent.com/AlfianAliM/Indonesia-GeoJSON/master/kab_kota.geojson"


@st.cache_data(ttl=86400, show_spinner=False)
def muat_batas_lampung():
    """Mengambil batas kabupaten/kota Indonesia dan menyaring 15 wilayah Lampung."""
    try:
        with urlopen(GEOJSON_LAMPUNG_URL, timeout=45) as response:
            geojson = json.loads(response.read().decode("utf-8"))
        fitur_lampung = []
        for fitur in geojson.get("features", []):
            props = fitur.get("properties", {})
            nama_asli = str(props.get("name", props.get("NAME_2", props.get("kabupaten", ""))))
            nama = re.sub(r"^(Kabupaten|Kota)\s+", "", nama_asli, flags=re.IGNORECASE).strip()
            # Cocokkan nama batas administrasi dengan nama pada dataset penelitian.
            nama_norm = re.sub(r"\s+", " ", nama).casefold()
            if nama_norm in {x.casefold() for x in WILAYAH}:
                fitur_baru = dict(fitur)
                fitur_baru["properties"] = dict(props)
                fitur_baru["properties"]["kabupaten_kota"] = nama
                fitur_lampung.append(fitur_baru)
        return {"type": "FeatureCollection", "features": fitur_lampung}
    except Exception as e:
        return {"type": "FeatureCollection", "features": [], "error": str(e)}


def siapkan_peta_blok(geojson, data_warna, warna_map, kolom_kategori, teks_tambahan):
    """Gabungkan hasil analisis ke bentuk poligon kabupaten/kota."""
    lookup = {}
    for _, baris in data_warna.iterrows():
        kunci = str(baris["kabupaten_kota"]).strip().casefold()
        lookup[kunci] = baris

    fitur_hasil = []
    for fitur in geojson.get("features", []):
        props = dict(fitur.get("properties", {}))
        nama = props.get("kabupaten_kota", "")
        baris = lookup.get(str(nama).strip().casefold())
        if baris is None:
            continue
        kategori = str(baris[kolom_kategori])
        hex_warna = warna_map.get(kategori, "#BDBDBD")
        props["kabupaten_kota"] = nama
        props["kategori_peta"] = kategori
        props["nilai_peta"] = str(teks_tambahan(baris))
        props["fill_color"] = hex_ke_rgba(hex_warna, 185)
        fitur_hasil.append({"type": "Feature", "geometry": fitur["geometry"], "properties": props})

    return {"type": "FeatureCollection", "features": fitur_hasil}


# =====================================
# 3. SIDEBAR
# =====================================
st.sidebar.title("🌱 STUNTING LAMPUNG")
st.sidebar.caption("Sistem Informasi dan Pemetaan Kerawanan Stunting di Provinsi Lampung")

menu = st.sidebar.radio(
    "MENU UTAMA",
    [
        "Beranda", "Data Prevalensi Stunting", "Pemetaan Wilayah", "Analisis Pengelompokan Wilayah",
        "Kalkulator Status Gizi Anak", "Pusat Informasi Stunting",
    ],
)

df = muat_data(mtime(FILE_PENELITIAN), mtime(FILE_MANUAL))

# =====================================
# 4. BERANDA
# =====================================
if menu == "Beranda":
    st.markdown(
        """<div class="hero"><h1>🌱 Sistem Informasi dan Pemetaan Kerawanan Stunting di Provinsi Lampung</h1>
        <p>Platform informasi untuk melihat data prevalensi, peta sebaran, pengelompokan wilayah, dan proyeksi prevalensi stunting di Provinsi Lampung:
        data, peta sebaran, analisis pengelompokan wilayah, proyeksi prevalensi, dan edukasi masyarakat.</p></div>""",
        unsafe_allow_html=True,
    )

    if df.empty:
        st.info("Belum ada data yang tersedia.")
    else:
        terbaru = int(df["tahun"].max())
        d_now = df[df["tahun"] == terbaru]
        d_prev = df[df["tahun"] == terbaru - 1]

        rata_now = d_now["persentase"].mean()
        delta = None
        if not d_prev.empty:
            delta = f"{rata_now - d_prev['persentase'].mean():+.2f} poin"

        tertinggi = d_now.loc[d_now["persentase"].idxmax()]
        terendah = d_now.loc[d_now["persentase"].idxmin()]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Wilayah Terdata", df["kabupaten_kota"].nunique())
        c2.metric(f"Rata-rata {terbaru}", f"{rata_now:.2f}%", delta, delta_color="inverse",
                  help="Rata-rata sederhana 15 kabupaten/kota, bukan angka resmi prevalensi provinsi.")
        c3.metric("Tertinggi", f"{tertinggi['persentase']:.1f}%", tertinggi["kabupaten_kota"], delta_color="off")
        c4.metric("Terendah", f"{terendah['persentase']:.1f}%", terendah["kabupaten_kota"], delta_color="off")

        kiri, kanan = st.columns(2)

        with kiri:
            st.subheader(f"Peringkat Wilayah ({terbaru})")
            bar = (
                alt.Chart(d_now)
                .mark_bar(cornerRadiusEnd=4)
                .encode(
                    x=alt.X("persentase:Q", title="Persentase stunting (%)"),
                    y=alt.Y("kabupaten_kota:N", sort="-x", title=None),
                    color=alt.Color("persentase:Q", scale=alt.Scale(scheme="redyellowgreen", reverse=True), legend=None),
                    tooltip=["kabupaten_kota", "persentase", "kategori_who"],
                )
            )
            garis = alt.Chart(pd.DataFrame({"x": [TARGET_NASIONAL]})).mark_rule(
                color="red", strokeDash=[6, 4]
            ).encode(x="x:Q")
            st.altair_chart(bar + garis, use_container_width=True)
            st.caption(f"Garis putus-putus merah: target nasional RPJMN 2029 ({TARGET_NASIONAL:.1f}%).".replace(".", ",", 1))

        with kanan:
            st.subheader("Tren Rata-rata 15 Kabupaten/Kota")
            tren = df.groupby("tahun", as_index=False)["persentase"].mean()
            line = (
                alt.Chart(tren)
                .mark_line(point=True, color="#1b7f4b")
                .encode(
                    x=alt.X("tahun:O", title="Tahun"),
                    y=alt.Y("persentase:Q", title="Rata-rata (%)", scale=alt.Scale(zero=False)),
                    tooltip=["tahun", alt.Tooltip("persentase:Q", format=".2f")],
                )
            )
            st.altair_chart(line, use_container_width=True)
            st.caption("Rata-rata sederhana antarwilayah, bukan prevalensi resmi tingkat provinsi.")

    st.divider()
    st.subheader("Tujuan Website")
    st.write(
        "1. Menyediakan informasi stunting di Provinsi Lampung.\n"
        "2. Menampilkan data berdasarkan kabupaten/kota.\n"
        "3. Mengelompokkan wilayah rawan stunting menggunakan K-Means Clustering "
        "(peta dan tabel pengelompokan, profil tiap klaster).\n"
        "4. Memberikan informasi dan edukasi kepada masyarakat."
    )

# =====================================
# 5. DATA STUNTING (PUBLIK)
# =====================================
elif menu == "Data Prevalensi Stunting":
    st.title("📊 Data Prevalensi Stunting")

    if df.empty:
        st.info("Belum tersedia data.")
    else:
        tab_cari, tab_tren = st.tabs(["🔎 Pencarian Data", "📈 Tren per Wilayah"])

        with tab_cari:
            f1, f2, f3 = st.columns([2, 2, 1])
            cari = f1.text_input("Cari kabupaten/kota")
            tahun_pilih = f2.multiselect(
                "Tahun", sorted(df["tahun"].unique().tolist()),
                placeholder="Semua tahun",
            )
            kat = f3.selectbox("Kategori WHO", ["Semua"] + sorted(df["kategori_who"].unique()))

            hasil = df.copy()
            if cari:
                hasil = hasil[hasil["kabupaten_kota"].str.contains(cari, case=False, na=False)]
            if tahun_pilih:
                hasil = hasil[hasil["tahun"].isin(tahun_pilih)]
            if kat != "Semua":
                hasil = hasil[hasil["kategori_who"] == kat]

            tampil = hasil[
                ["kabupaten_kota", "tahun", "persentase", "kategori_who",
                 "jumlah_balita", "jumlah_stunting", "sumber"]
            ]
            st.dataframe(
                tampil,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "kabupaten_kota": "Kabupaten/Kota",
                    "tahun": st.column_config.NumberColumn("Tahun", format="%d"),
                    "persentase": st.column_config.ProgressColumn(
                        "Persentase (%)", format="%.2f", min_value=0, max_value=50
                    ),
                    "kategori_who": "Kategori WHO",
                    "jumlah_balita": "Jumlah Balita",
                    "jumlah_stunting": "Balita Stunting",
                    "sumber": "Sumber",
                },
            )
            a, b = st.columns([3, 1])
            a.write(f"Jumlah data ditemukan: **{len(tampil)}**")
            b.download_button(
                "⬇️ Unduh hasil (CSV)", tampil.to_csv(index=False).encode("utf-8"),
                "hasil_pencarian_stunting.csv", "text/csv",
            )
            st.caption("Kategori WHO: <2,5% sangat rendah; 2,5–<10% rendah; 10–<20% sedang; 20–<30% tinggi; ≥30% sangat tinggi.")
            st.caption(
                "Sumber data: SSGI (2021, 2022, 2024) dan SKI (2023), Kementerian Kesehatan RI. "
                "Rancangan survei SSGI dan SKI tidak sama persis, sehingga perbandingan antartahun perlu dilakukan dengan hati-hati. "
                "Kategori WHO di halaman ini berbeda dari label klaster K-Means."
            )

        with tab_tren:
            pilih = st.multiselect(
                "Bandingkan wilayah",
                sorted(df["kabupaten_kota"].unique()),
                default=sorted(df["kabupaten_kota"].unique())[:3],
            )
            if pilih:
                d = df[df["kabupaten_kota"].isin(pilih)]
                ch = (
                    alt.Chart(d)
                    .mark_line(point=True)
                    .encode(
                        x=alt.X("tahun:O", title="Tahun"),
                        y=alt.Y("persentase:Q", title="Persentase (%)", scale=alt.Scale(zero=False)),
                        color=alt.Color("kabupaten_kota:N", title="Wilayah"),
                        tooltip=["kabupaten_kota", "tahun", "persentase"],
                    )
                )
                st.altair_chart(ch, use_container_width=True)
            else:
                st.info("Pilih minimal satu wilayah.")

# =====================================
# 6. PETA WILAYAH
# =====================================
elif menu == "Pemetaan Wilayah":
    st.title("🗺️ Pemetaan Sebaran Stunting Provinsi Lampung")
    st.write("Setiap kabupaten/kota ditampilkan sebagai area berwarna sesuai hasil pengelompokan atau kategori prevalensi.")

    if df.empty:
        st.info("Belum ada data wilayah.")
    else:
        mode = st.radio(
            "Warna wilayah berdasarkan",
            ["Klaster K-Means (wilayah rawan)", "Ambang WHO (per tahun)"],
            horizontal=True,
        )
        batas_lampung = muat_batas_lampung()
        if not batas_lampung.get("features"):
            st.error("Batas wilayah belum berhasil dimuat. Periksa koneksi internet, lalu muat ulang halaman.")
            st.caption("Sumber batas administrasi: Indonesia-GeoJSON (data visualisasi; bukan acuan hukum batas wilayah).")
        else:
            if len(batas_lampung["features"]) != 15:
                st.warning(f"Batas wilayah yang berhasil dimuat: {len(batas_lampung['features'])} dari 15 kabupaten/kota Lampung. Periksa kembali kecocokan nama wilayah.")

            if mode.startswith("Klaster"):
                semua_tahun = sorted(df["tahun"].unique().tolist())
                c1, c2 = st.columns([3, 1])
                tahun_dipakai = c1.multiselect("Tahun yang dipakai", semua_tahun, default=semua_tahun)
                k_peta = c2.select_slider("Jumlah klaster (k)", options=list(range(K_MIN, K_MAX + 1)), value=K_DEFAULT)

                if len(tahun_dipakai) < 2:
                    st.warning("Pilih minimal dua tahun agar pengelompokan bermakna.")
                else:
                    matriks, dibuang = siapkan_matriks(df, tahun_dipakai)
                    if len(matriks) <= k_peta:
                        st.warning("Data lengkap belum cukup untuk membentuk klaster sebanyak itu.")
                    else:
                        hasil, indeks, var, _ = jalankan_kmeans(matriks, k_peta)
                        nama = nama_klaster(k_peta)
                        warna_map = dict(zip(nama, PALET[k_peta]))
                        peta_blok = siapkan_peta_blok(
                            batas_lampung, hasil, warna_map, "kategori",
                            lambda b: f"Rata-rata stunting: {b[tahun_dipakai].mean():.2f}%"
                        )
                        layer = pdk.Layer(
                            "GeoJsonLayer",
                            data=peta_blok,
                            pickable=True,
                            stroked=True,
                            filled=True,
                            get_fill_color="properties.fill_color",
                            get_line_color=[55, 65, 75, 230],
                            line_width_min_pixels=1.2,
                            get_line_width=80,
                            auto_highlight=True,
                            highlight_color=[255, 255, 255, 110],
                        )
                        st.pydeck_chart(
                            pdk.Deck(
                                layers=[layer],
                                initial_view_state=pdk.ViewState(latitude=-4.9, longitude=105.1, zoom=7.1, pitch=0),
                                tooltip={"html": "<b>{kabupaten_kota}</b><br/>Klaster: {kategori_peta}<br/>{nilai_peta}", "style": {"backgroundColor": "#222", "color": "white"}},
                                map_style="https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
                            ),
                            use_container_width=True,
                        )
                        st.markdown(" **Legenda klaster:** " + " &nbsp; ".join(
                            f"<span style='color:{warna_map[n]}'>■</span> {n}" for n in nama
                        ), unsafe_allow_html=True)
                        tabel = hasil[["kabupaten_kota", "kategori"] + list(tahun_dipakai)].copy()
                        tabel["urut"] = tabel["kategori"].map({n: i for i, n in enumerate(nama)})
                        tabel = tabel.sort_values(["urut", "kabupaten_kota"], ascending=[False, True]).drop(columns="urut")
                        st.dataframe(tabel, use_container_width=True, hide_index=True)
                        if dibuang:
                            st.caption("Tidak diikutkan karena data tahun terpilih tidak lengkap: " + ", ".join(dibuang) + ".")
                        st.caption("Warna mengisi seluruh area kabupaten/kota. Klik salah satu wilayah untuk melihat nama klaster dan rata-rata prevalensinya. Label klaster bersifat relatif terhadap data yang dipakai, bukan kategori resmi WHO atau pemerintah.")
            else:
                tahun_peta = st.selectbox("Pilih Tahun", sorted(df["tahun"].unique(), reverse=True))
                peta = df[df["tahun"] == tahun_peta].copy()
                if peta.empty:
                    st.warning("Data untuk tahun tersebut belum tersedia.")
                else:
                    peta["kategori_who"] = peta["persentase"].map(kategori_who)
                    warna_who = {
                        "Sangat rendah": "#238B45",
                        "Rendah": "#A1D99B",
                        "Sedang": "#FEE08B",
                        "Tinggi": "#FC8D59",
                        "Sangat tinggi": "#D73027",
                    }
                    peta_blok = siapkan_peta_blok(
                        batas_lampung, peta, warna_who, "kategori_who",
                        lambda b: f"Prevalensi stunting: {float(b['persentase']):.2f}%"
                    )
                    layer = pdk.Layer(
                        "GeoJsonLayer",
                        data=peta_blok,
                        pickable=True,
                        stroked=True,
                        filled=True,
                        get_fill_color="properties.fill_color",
                        get_line_color=[55, 65, 75, 230],
                        line_width_min_pixels=1.2,
                        get_line_width=80,
                        auto_highlight=True,
                        highlight_color=[255, 255, 255, 110],
                    )
                    st.pydeck_chart(
                        pdk.Deck(
                            layers=[layer],
                            initial_view_state=pdk.ViewState(latitude=-4.9, longitude=105.1, zoom=7.1, pitch=0),
                            tooltip={"html": "<b>{kabupaten_kota}</b><br/>Kategori WHO: {kategori_peta}<br/>{nilai_peta}", "style": {"backgroundColor": "#222", "color": "white"}},
                            map_style="https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
                        ),
                        use_container_width=True,
                    )
                    st.markdown(" **Legenda kategori WHO:** " + " &nbsp; ".join(
                        f"<span style='color:{warna_who[n]}'>■</span> {n}" for n in warna_who
                    ), unsafe_allow_html=True)
                    st.dataframe(
                        peta[["kabupaten_kota", "tahun", "persentase", "kategori_who"]].sort_values("persentase", ascending=False),
                        use_container_width=True, hide_index=True,
                    )
                    st.caption("Warna mengisi seluruh area kabupaten/kota. Klik salah satu wilayah untuk melihat persentase dan kategori WHO. Batas wilayah digunakan untuk visualisasi, bukan acuan hukum administrasi.")
            st.caption("Sumber batas administrasi: Indonesia-GeoJSON, https://github.com/AlfianAliM/Indonesia-GeoJSON (lisensi MIT). Peta memerlukan koneksi internet untuk mengambil data batas dan menampilkan basemap.")

# =====================================
# 7. K-MEANS
# =====================================
elif menu == "Analisis Pengelompokan Wilayah":
    st.title("📈 Analisis Pengelompokan Wilayah Berdasarkan Prevalensi Stunting")
    st.write(
        "Analisis 15 kabupaten/kota berdasarkan data prevalensi stunting beberapa tahun. "
        "Tahapan mengikuti metode penelitian: standardisasi z-score, penentuan k dengan Elbow Method dan "
        "Silhouette Coefficient, metode pengelompokan berbasis kemiripan data dengan 50 kali inisialisasi, lalu evaluasi menggunakan tiga indeks validasi."
    )

    if df.empty:
        st.info("Masukkan data terlebih dahulu.")
    else:
        semua_tahun = sorted(df["tahun"].unique().tolist())
        c1, c2 = st.columns([3, 1])
        tahun_dipakai = c1.multiselect("Tahun data yang dianalisis", semua_tahun, default=semua_tahun)
        k = c2.select_slider("Jumlah kelompok wilayah", options=list(range(K_MIN, K_MAX + 1)), value=K_DEFAULT)

        if len(tahun_dipakai) < 2:
            st.warning("Pilih minimal dua tahun sebagai fitur.")
        else:
            matriks, dibuang = siapkan_matriks(df, tahun_dipakai)
            if dibuang:
                st.warning("Wilayah berikut tidak diikutkan karena data tahun terpilih tidak lengkap: " + ", ".join(dibuang) + ".")

            if len(matriks) <= k:
                st.warning(f"Data lengkap hanya {len(matriks)} wilayah, belum cukup untuk k = {k}.")
            else:
                Z = StandardScaler().fit_transform(matriks.values)
                tabel_k = sapuan_k(Z)
                hasil, indeks, var, _ = jalankan_kmeans(matriks, k)
                nama = nama_klaster(k)
                warna_map = dict(zip(nama, PALET[k]))
                skala_warna = alt.Scale(domain=nama, range=PALET[k])

                tab_k, tab_hasil, tab_eval, tab_proyeksi = st.tabs(
                    ["1️⃣ Penentuan Jumlah Kelompok", "2️⃣ Hasil Analisis Wilayah",
                     "3️⃣ Evaluasi Hasil Analisis", "4️⃣ Proyeksi Prevalensi Stunting"]
                )

                # ---- Penentuan k ----
                with tab_k:
                    st.subheader("Elbow Method dan Silhouette Coefficient")
                    k_terbaik = int(tabel_k.loc[tabel_k["silhouette"].idxmax(), "k"])
                    st.write(
                        f"Jumlah kelompok yang paling disarankan berdasarkan nilai Silhouette tertinggi adalah "
                        f"**k = {k_terbaik}** ({tabel_k['silhouette'].max():.3f}). "
                        f"Pada tampilan ini digunakan **k = {k}**."
                    )
                    st.caption(
                        "Penentuan jumlah kelompok dilakukan dengan membandingkan penurunan nilai Inertia pada Elbow "
                        "dan nilai Silhouette. Silhouette tertinggi menjadi rekomendasi numerik; "
                        "bentuk kurva Elbow digunakan sebagai pemeriksaan pendukung."
                    )
                    g1, g2 = st.columns(2)
                    with g1:
                        elbow = (
                            alt.Chart(tabel_k)
                            .mark_line(point=True, color="#1f77b4")
                            .encode(
                                x=alt.X("k:O", title="Jumlah kelompok wilayah"),
                                y=alt.Y("inertia:Q", title="Inertia (WCSS)", scale=alt.Scale(zero=False)),
                                tooltip=["k", alt.Tooltip("inertia:Q", format=".2f")],
                            )
                            .properties(title="Elbow Method", height=300)
                        )
                        st.altair_chart(elbow, use_container_width=True)
                    with g2:
                        sil = (
                            alt.Chart(tabel_k)
                            .mark_line(point=True, color="#2ca02c")
                            .encode(
                                x=alt.X("k:O", title="Jumlah kelompok wilayah"),
                                y=alt.Y("silhouette:Q", title="Skor", scale=alt.Scale(zero=False)),
                                tooltip=["k", alt.Tooltip("silhouette:Q", format=".3f")],
                            )
                            .properties(title="Silhouette Coefficient", height=300)
                        )
                        st.altair_chart(sil, use_container_width=True)
                    st.dataframe(
                        tabel_k.round({"inertia": 2, "silhouette": 3}),
                        hide_index=True, use_container_width=True,
                    )

                # ---- Hasil ----
                with tab_hasil:
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Wilayah yang dianalisis", len(hasil))
                    m2.metric("Jumlah kelompok wilayah", k)
                    m3.metric("Tahun sebagai fitur", ", ".join(str(t) for t in tahun_dipakai))

                    kiri, kanan = st.columns([3, 2])
                    with kiri:
                        st.subheader("Pola Kemiripan Wilayah")
                        titik = (
                            alt.Chart(hasil)
                            .mark_circle(size=140)
                            .encode(
                                x=alt.X("PC1:Q", title=f"PC1 ({var[0]:.1f}%)"),
                                y=alt.Y("PC2:Q", title=f"PC2 ({var[1]:.1f}%)"),
                                color=alt.Color("kategori:N", scale=skala_warna, title="Kategori Kerawanan"),
                                tooltip=["kabupaten_kota", "kategori"],
                            )
                        )
                        teks = (
                            alt.Chart(hasil)
                            .mark_text(align="left", dx=8, dy=-6, fontSize=11)
                            .encode(x="PC1:Q", y="PC2:Q", text="kabupaten_kota:N")
                        )
                        st.altair_chart((titik + teks).properties(height=420), use_container_width=True)
                    with kanan:
                        st.subheader("Ringkasan Kelompok Wilayah")
                        profil = hasil.groupby("kategori")[list(tahun_dipakai)].mean().round(1)
                        profil.insert(0, "Jumlah wilayah", hasil.groupby("kategori").size())
                        profil = profil.reindex(nama)
                        profil.columns = [str(c) for c in profil.columns]
                        st.dataframe(profil, use_container_width=True)
                        st.caption("Nilai tahun = rata-rata prevalensi stunting (%) anggota kelompok wilayah.")

                    st.subheader("Ringkasan Wilayah Berdasarkan Tingkat Kerawanan")
                    ringkas = []
                    for n in reversed(nama):
                        anggota = hasil.loc[hasil["kategori"] == n, "kabupaten_kota"].tolist()
                        ringkas.append({"Kategori Kerawanan": n, "Jumlah Wilayah": len(anggota), "Daftar Kabupaten/Kota": ", ".join(anggota)})
                    st.dataframe(pd.DataFrame(ringkas), hide_index=True, use_container_width=True)

                    detail = hasil[["kabupaten_kota"] + list(tahun_dipakai) + ["kategori"]].copy()
                    detail.columns = ["Kabupaten/Kota"] + [str(t) for t in tahun_dipakai] + ["Kategori Kerawanan"]
                    st.dataframe(detail.sort_values("Kategori Kerawanan"), hide_index=True, use_container_width=True)
                    st.download_button(
                        "⬇️ Unduh Ringkasan Hasil Analisis (CSV)",
                        detail.to_csv(index=False).encode("utf-8"),
                        "ringkasan_analisis_wilayah_lampung.csv", "text/csv",
                    )
                    st.caption(
                        "Tingkat kerawanan ditentukan berdasarkan skor gabungan dari data beberapa tahun pada setiap kelompok wilayah, "
                        "jadi bersifat relatif terhadap data yang dipakai."
                    )

                # ---- Evaluasi ----
                with tab_eval:
                    st.subheader("Indikator Kualitas Pengelompokan")
                    e1, e2, e3 = st.columns(3)
                    e1.metric("Silhouette Coefficient", f"{indeks['silhouette']:.3f}",
                              help="Mendekati 1 lebih baik.")
                    e2.metric("Davies-Bouldin Index", f"{indeks['davies_bouldin']:.3f}",
                              help="Makin kecil makin baik.")
                    e3.metric("Calinski-Harabasz Index", f"{indeks['calinski_harabasz']:.3f}",
                              help="Makin besar makin baik.")
                    st.write(
                        f"Nilai Silhouette {indeks['silhouette']:.3f} termasuk kategori "
                        f"**{tafsir_silhouette(indeks['silhouette'])}** (Kaufman dan Rousseeuw, 1990)."
                    )
                    st.dataframe(
                        pd.DataFrame({
                            "Silhouette": ["0,71 – 1,00", "0,51 – 0,70", "0,26 – 0,50", "≤ 0,25"],
                            "Tafsir": ["Struktur kuat", "Struktur wajar", "Struktur lemah", "Struktur tidak substansial"],
                        }),
                        hide_index=True, use_container_width=True,
                    )
                    st.caption(
                        "Pengolahan menggunakan standardisasi data dan pengukuran jarak Euclidean, "
                        f"{N_INIT} kali inisialisasi acak, random_state = {SEED}. "
                        "Data 2023 berasal dari SKI sedangkan tahun lain dari SSGI, sehingga hasil perlu ditafsirkan hati-hati."
                    )


                # ---- Proyeksi: analisis prediksi terpisah dari K-Means ----
                with tab_proyeksi:
                    st.subheader("Proyeksi Prevalensi Stunting")
                    st.write(
                        "Bagian ini menggunakan regresi linear berdasarkan urutan tahun. "
                        "Proyeksi merupakan analisis perkiraan tren dan terpisah dari proses pengelompokan wilayah."
                    )
                    hasil_prediksi = analisis_proyeksi(df)
                    if hasil_prediksi is None:
                        st.warning(
                            "Proyeksi belum dapat dihitung. Diperlukan minimal empat tahun data "
                            "dan sedikitnya dua wilayah yang memiliki minimal tiga tahun data training "
                            "serta data pada tahun testing."
                        )
                    else:
                        met, tabel_proyeksi, _ = hasil_prediksi
                        st.markdown("**1. Error data training**")
                        a1, a2 = st.columns(2)
                        a1.metric("MAE Training", f"{met['train_mae']:.3f} poin persentase")
                        a2.metric("RMSE Training", f"{met['train_rmse']:.3f} poin persentase")
                        st.caption(
                            f"Model dilatih menggunakan data tahun {', '.join(map(str, met['tahun_latih']))}."
                        )

                        st.markdown("**2. Error data testing**")
                        b1, b2 = st.columns(2)
                        b1.metric("MAE Testing", f"{met['test_mae']:.3f} poin persentase")
                        b2.metric("RMSE Testing", f"{met['test_rmse']:.3f} poin persentase")
                        st.caption(
                            f"Pengujian menggunakan tahun {met['tahun_uji']} yang tidak disertakan "
                            "dalam proses training."
                        )

                        st.markdown("**3. Koefisien determinasi (R²) testing**")
                        st.metric("R² Testing", f"{met['test_r2']:.3f}")
                        st.caption(
                            "R² menunjukkan seberapa baik prediksi menjelaskan variasi data testing. "
                            "Nilai dapat negatif jika prediksi lebih buruk daripada menggunakan rata-rata aktual."
                        )

                        st.markdown("**4. Hasil proyeksi**")
                        tahun_target = int(tabel_proyeksi["Tahun proyeksi"].iloc[0])
                        st.write(f"Perkiraan prevalensi untuk tahun **{tahun_target}**:")
                        st.dataframe(
                            tabel_proyeksi.sort_values("Proyeksi Stunting (%)", ascending=False)
                            .round({"Proyeksi Stunting (%)": 2, "Data terakhir (%)": 2}),
                            use_container_width=True, hide_index=True
                        )
                        chart_proyeksi = alt.Chart(tabel_proyeksi).mark_bar().encode(
                            x=alt.X("Proyeksi Stunting (%):Q", title="Proyeksi Prevalensi Stunting (%)"),
                            y=alt.Y("Kabupaten/Kota:N", sort="-x", title=None),
                            tooltip=["Kabupaten/Kota", "Proyeksi Stunting (%)", "Data terakhir (%)"]
                        ).properties(height=430)
                        st.altair_chart(chart_proyeksi, use_container_width=True)
                        st.download_button(
                            "⬇️ Unduh Hasil Proyeksi (CSV)",
                            tabel_proyeksi.to_csv(index=False).encode("utf-8"),
                            f"proyeksi_stunting_{tahun_target}.csv", "text/csv"
                        )
                        st.warning(
                            "Catatan: jumlah data tahunan masih terbatas. Tahun 2023 berasal dari SKI, "
                            "sedangkan tahun lainnya berasal dari SSGI. Karena perbedaan survei dan "
                            "keterbatasan jumlah tahun, hasil proyeksi bersifat estimasi awal, bukan "
                            "angka resmi atau kepastian kondisi tahun berikutnya."
                        )

# =====================================
# 8. KALKULATOR PERTUMBUHAN
# =====================================
elif menu == "Kalkulator Status Gizi Anak":
    st.title("🧮 Kalkulator Status Gizi dan Pertumbuhan Anak")
    st.write(
        "Masukkan data anak untuk melihat hasil pengukuran tinggi/panjang badan, berat badan, "
        "IMT, dan lingkar kepala. Status stunting dinilai berdasarkan tinggi/panjang badan "
        "menurut umur dan jenis kelamin (TB/U atau PB/U)."
    )
    st.info(
        "Penting: stunting ditentukan dari indikator TB/U atau PB/U, bukan dari berat badan "
        "atau lingkar kepala. Berat badan, IMT, dan lingkar kepala ditampilkan sebagai informasi "
        "pertumbuhan tambahan. Hasil kalkulator merupakan skrining awal, bukan diagnosis medis."
    )

    with st.form("form_kalkulator"):
        a, b = st.columns(2)
        sex = a.selectbox("Jenis Kelamin", ["Laki-laki", "Perempuan"])
        posisi = b.selectbox(
            "Cara pengukuran tinggi/panjang badan",
            ["Sesuai standar (berbaring < 2 tahun, berdiri ≥ 2 tahun)", "Berbaring", "Berdiri"],
        )
        c, d = st.columns(2)
        lahir = c.date_input(
            "Tanggal Lahir",
            value=date(2016, 1, 1),
            min_value=date.today().replace(year=date.today().year - 19),
            max_value=date.today(),
        )
        ukur = d.date_input("Tanggal Pengukuran", value=date.today(), max_value=date.today())
        e, f = st.columns(2)
        berat = e.number_input("Berat Badan (kg)", min_value=2.0, max_value=120.0, value=24.0, step=0.1)
        tinggi = f.number_input("Tinggi/Panjang Badan (cm)", min_value=30.0, max_value=200.0, value=140.0, step=0.1)
        lingkar_kepala = st.number_input(
            "Lingkar Kepala (cm)", min_value=20.0, max_value=70.0, value=50.0, step=0.1
        )
        hitung = st.form_submit_button("Hitung Status", use_container_width=True)

    if hitung:
        if ukur < lahir:
            st.error("Tanggal pengukuran tidak boleh sebelum tanggal lahir.")
        else:
            umur_bulan = (ukur - lahir).days / 30.4375
            imt = berat / ((tinggi / 100) ** 2)

            if umur_bulan > UMUR_MAKS_BULAN:
                st.warning("Standar TB/U yang digunakan hanya mencakup anak sampai usia 19 tahun.")
            else:
                # Koreksi posisi ukur sesuai standar pengukuran panjang/tinggi badan.
                tinggi_hitung, catatan = tinggi, ""
                if posisi == "Berdiri" and umur_bulan < 24:
                    tinggi_hitung, catatan = tinggi + 0.7, "Tinggi dikoreksi +0,7 cm (anak < 2 tahun diukur berdiri)."
                elif posisi == "Berbaring" and umur_bulan >= 24:
                    tinggi_hitung, catatan = tinggi - 0.7, "Tinggi dikoreksi -0,7 cm (anak ≥ 2 tahun diukur berbaring)."

                z, batas = hitung_zscore(sex, umur_bulan, tinggi_hitung)
                label, tipe = status_tbu(z, umur_bulan)

                st.markdown("### Hasil Pengukuran Pertumbuhan")
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Umur Anak", format_umur(umur_bulan))
                k2.metric("Tinggi/Panjang Badan", f"{tinggi:.1f} cm")
                k3.metric("Berat Badan", f"{berat:.1f} kg")
                k4.metric("Lingkar Kepala", f"{lingkar_kepala:.1f} cm")

                st.markdown("### Kesimpulan Status Stunting")
                getattr(st, tipe)(f"**{label}**")
                st.write(
                    f"Berdasarkan indikator TB/U, z-score anak adalah **{z:.2f} SD**. "
                    f"Batas -2 SD untuk anak {sex.lower()} pada umur tersebut adalah "
                    f"**{batas[1]:.1f} cm**."
                )

                st.markdown("### Informasi Indikator Pertumbuhan")
                i1, i2, i3 = st.columns(3)
                i1.metric("Z-score TB/U", f"{z:.2f} SD")
                i2.metric("Indeks Massa Tubuh (IMT)", f"{imt:.1f} kg/m²")
                i3.metric("Median Tinggi WHO", f"{batas[3]:.1f} cm")

                if catatan:
                    st.caption(catatan)

                if z < -2:
                    st.warning(
                        "Hasil skrining menunjukkan indikasi pendek/stunting berdasarkan TB/U. "
                        "Disarankan melakukan pengukuran ulang dan pemeriksaan di posyandu atau puskesmas."
                    )
                elif z <= 3:
                    st.success(
                        "Tidak terindikasi stunting berdasarkan indikator TB/U dari data yang dimasukkan."
                    )
                else:
                    st.info(
                        "Tinggi badan berada di atas +3 SD menurut umur. Sebaiknya lakukan pemeriksaan "
                        "lebih lanjut untuk memastikan hasil pengukuran."
                    )

                if abs(z) > 5:
                    st.warning("Nilai z-score sangat ekstrem. Periksa kembali tanggal lahir dan tinggi badan yang dimasukkan.")

                with st.expander("Lihat batas tinggi badan WHO untuk umur ini"):
                    st.dataframe(
                        pd.DataFrame({
                            "Z-score": ["-3 SD", "-2 SD", "-1 SD", "Median", "+1 SD", "+2 SD", "+3 SD"],
                            "Tinggi (cm)": [round(x, 1) for x in batas],
                        }),
                        hide_index=True, use_container_width=True,
                    )

                with st.expander("Keterangan berat badan, IMT, dan lingkar kepala"):
                    st.write(f"- Berat badan yang dimasukkan: **{berat:.1f} kg**.")
                    st.write(f"- IMT hasil perhitungan: **{imt:.1f} kg/m²**.")
                    st.write(f"- Lingkar kepala yang dimasukkan: **{lingkar_kepala:.1f} cm**.")
                    st.caption(
                        "Nilai berat badan, IMT, dan lingkar kepala ditampilkan sebagai data pendukung. "
                        "Kalkulator ini belum menghitung z-score BB/U, IMT/U, BB/TB, atau LK/U, sehingga "
                        "tidak memberikan label normal/tidak normal untuk indikator tersebut. "
                        "Penilaiannya perlu dibandingkan dengan standar antropometri menurut umur dan jenis kelamin."
                    )

            st.caption(
                "Perhitungan TB/U memakai tabel WHO Child Growth Standards 2006 (0–60 bulan) dan "
                "WHO Growth Reference 2007 (5–19 tahun) dengan interpolasi linear antar-umur. "
                "Kategori mengikuti Permenkes No. 2 Tahun 2020. Istilah stunting secara resmi "
                "digunakan untuk balita; pada usia lebih besar hasil TB/U disebut pendek. "
                "Hasil kalkulator ini merupakan skrining awal, bukan diagnosis. Konsultasikan "
                "hasil pengukuran dengan tenaga kesehatan."
            )

# =====================================
# 9. INFORMASI
# =====================================
elif menu == "Pusat Informasi Stunting":
    st.title("📚 Pusat Informasi dan Edukasi Stunting")

    st.write(
        "**Stunting** adalah kondisi gagal tumbuh pada anak akibat kekurangan gizi kronis dan infeksi berulang, "
        "terutama pada 1.000 hari pertama kehidupan (sejak masa kehamilan sampai anak berusia 2 tahun). "
        "Anak dikatakan stunting bila **tinggi/panjang badannya menurut umur berada di bawah -2 SD** "
        "standar pertumbuhan anak WHO."
    )

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
        ["Mengenali", "Penyebab", "Dampak", "Pencegahan", "Mitos & Fakta", "Sumber"]
    )

    with tab1:
        st.subheader("Cara menentukan stunting")
        st.write(
            "Stunting dinilai dengan mengukur **panjang badan** (anak < 2 tahun, berbaring) atau **tinggi badan** "
            "(≥ 2 tahun, berdiri), lalu membandingkannya dengan standar WHO menurut umur dan jenis kelamin. "
            "Hasilnya dinyatakan dalam z-score (SD, standar deviasi)."
        )
        st.dataframe(
            pd.DataFrame({
                "Z-score TB/U atau PB/U": ["< -3 SD", "-3 SD sampai < -2 SD", "-2 SD sampai +3 SD", "> +3 SD"],
                "Kategori (Permenkes 2/2020)": ["Sangat pendek (severely stunted)", "Pendek (stunted)", "Normal", "Tinggi"],
            }),
            hide_index=True, use_container_width=True,
        )
        st.write(
            "Penting dibedakan dari masalah gizi lain: **wasting** (kurus, berat badan rendah terhadap tinggi) dan "
            "**underweight** (berat badan rendah menurut umur). Anak bisa pendek tetapi tidak kurus, "
            "sehingga **berat badan saja tidak cukup** untuk menilai stunting."
        )
        st.write(
            "Pada tingkat wilayah, WHO mengelompokkan prevalensi stunting: < 2,5% sangat rendah; 2,5–<10% rendah; "
            "10–<20% sedang; 20–<30% tinggi; ≥ 30% sangat tinggi. Kategori ini juga dipakai pada halaman Data Stunting."
        )
        st.info("Tinggi badan anak yang tampak lebih pendek dari teman sebaya belum tentu stunting. Pastikan lewat pengukuran dan pemeriksaan tenaga kesehatan.")

    with tab2:
        st.subheader("Penyebab langsung")
        st.markdown(
            "- Asupan gizi yang kurang atau tidak seimbang, terutama protein hewani, zat besi, zinc, dan kalsium.\n"
            "- Penyakit infeksi berulang, misalnya diare dan infeksi saluran pernapasan, yang mengganggu penyerapan gizi."
        )
        st.subheader("Penyebab tidak langsung")
        st.markdown(
            "- Ibu kurang gizi atau anemia sebelum dan saat hamil, serta kehamilan pada usia remaja.\n"
            "- Pola asuh dan pemberian makan yang kurang tepat (ASI tidak eksklusif, MPASI kurang bergizi).\n"
            "- Akses terbatas ke layanan kesehatan, imunisasi, dan pemantauan pertumbuhan.\n"
            "- Sanitasi dan air minum yang tidak layak, serta kebiasaan buang air besar sembarangan.\n"
            "- Ketahanan pangan keluarga dan kondisi ekonomi."
        )

    with tab3:
        st.subheader("Dampak jangka pendek")
        st.markdown(
            "- Perkembangan otak dan kecerdasan terganggu.\n"
            "- Pertumbuhan fisik terhambat.\n"
            "- Daya tahan tubuh rendah sehingga mudah sakit."
        )
        st.subheader("Dampak jangka panjang")
        st.markdown(
            "- Prestasi belajar dan kemampuan kognitif lebih rendah.\n"
            "- Produktivitas dan penghasilan saat dewasa cenderung lebih rendah.\n"
            "- Risiko penyakit tidak menular (diabetes, hipertensi, penyakit jantung) lebih tinggi saat dewasa.\n"
            "- Berisiko melanjutkan masalah gizi pada generasi berikutnya."
        )
        st.write(
            "Karena sebagian dampaknya sulit dipulihkan sepenuhnya setelah masa 1.000 hari pertama, "
            "**pencegahan sejak sebelum kehamilan sampai anak usia 2 tahun adalah kunci**."
        )

    with tab4:
        st.subheader("Pencegahan berdasarkan tahap kehidupan")
        with st.expander("Remaja putri dan calon pengantin", expanded=True):
            st.markdown(
                "- Makan bergizi seimbang dan cukup protein.\n"
                "- Minum tablet tambah darah (TTD) rutin, umumnya 1 tablet per minggu untuk remaja putri.\n"
                "- Pemeriksaan kesehatan dan status gizi (termasuk lingkar lengan atas) sebelum menikah."
            )
        with st.expander("Ibu hamil"):
            st.markdown(
                "- Periksa kehamilan (ANC) secara teratur di fasilitas kesehatan.\n"
                "- Minum tablet tambah darah selama kehamilan (minimal 90 tablet).\n"
                "- Makan makanan bergizi seimbang, tambah porsi dan protein hewani.\n"
                "- Penuhi kebutuhan kalori dan protein; waspada kekurangan energi kronis (KEK)."
            )
        with st.expander("Bayi 0–6 bulan"):
            st.markdown(
                "- Inisiasi Menyusu Dini (IMD) segera setelah lahir.\n"
                "- ASI eksklusif selama 6 bulan tanpa makanan atau minuman lain.\n"
                "- Imunisasi dasar lengkap sesuai jadwal."
            )
        with st.expander("Bayi dan anak 6–23 bulan"):
            st.markdown(
                "- Mulai MPASI pada usia 6 bulan, tetap lanjutkan ASI sampai 2 tahun atau lebih.\n"
                "- MPASI beragam, termasuk protein hewani (telur, ikan, daging, hati) setiap hari.\n"
                "- Imunisasi lengkap dan vitamin A sesuai jadwal.\n"
                "- Timbang dan ukur panjang badan setiap bulan di posyandu."
            )
        with st.expander("Anak balita dan lingkungan"):
            st.markdown(
                "- Pemantauan pertumbuhan rutin (berat dan tinggi) sampai usia 5 tahun.\n"
                "- Cuci tangan pakai sabun, air minum aman, jamban sehat, dan sanitasi layak.\n"
                "- Segera berobat bila anak sakit berulang atau berat badan tidak naik."
            )

        st.subheader("Kapan harus ke tenaga kesehatan?")
        st.markdown(
            "- Hasil pengukuran menunjukkan tinggi badan di bawah -2 SD.\n"
            "- Berat atau tinggi anak tidak naik selama beberapa bulan berturut-turut.\n"
            "- Anak sering sakit, nafsu makan sangat kurang, atau perkembangan tampak terlambat.\n"
            "Pemeriksaan dapat dilakukan di **posyandu, puskesmas**, atau dokter anak."
        )

    with tab5:
        st.subheader("Mitos dan fakta")
        mitos = [
            ("Stunting hanya karena faktor keturunan (gen pendek).",
             "Faktor genetik berperan kecil. Penyebab utamanya adalah gizi kurang kronis dan infeksi berulang, terutama pada 1.000 hari pertama."),
            ("Anak yang pendek pasti stunting.",
             "Tidak selalu. Status stunting ditentukan dengan membandingkan tinggi badan dengan umur dan jenis kelamin menurut standar WHO."),
            ("Stunting hanya terjadi pada keluarga miskin.",
             "Stunting juga ditemukan pada keluarga mampu, misalnya karena pola asuh dan pola makan yang kurang tepat serta sanitasi yang buruk."),
            ("Anak gemuk tidak mungkin stunting.",
             "Bisa saja. Anak dapat bertubuh pendek sekaligus memiliki berat badan yang tampak cukup atau berlebih."),
            ("Stunting bisa dikejar dengan memberi banyak makan setelah usia besar.",
             "Perbaikan gizi tetap penting di usia berapa pun, tetapi dampak stunting sulit dipulihkan sepenuhnya, sehingga pencegahan dini jauh lebih efektif."),
        ]
        for m, f in mitos:
            with st.expander(f"Mitos: {m}"):
                st.write(f"**Fakta:** {f}")

    with tab6:
        st.subheader("Sumber informasi")
        st.markdown(
            "- WHO Child Growth Standards (2006) dan WHO Growth Reference 5–19 tahun (2007).\n"
            "- Peraturan Menteri Kesehatan No. 2 Tahun 2020 tentang Standar Antropometri Anak.\n"
            "- Peraturan Presiden No. 72 Tahun 2021 tentang Percepatan Penurunan Stunting.\n"
            "- Kementerian Kesehatan RI (Survei Status Gizi Indonesia dan Survei Kesehatan Indonesia).\n"
            "- Badan Pusat Statistik (BPS)."
        )
        st.caption("Informasi ini bersifat edukasi dan tidak menggantikan pemeriksaan atau saran tenaga kesehatan.")

# =====================================
# 10. FOOTER
# =====================================
st.sidebar.divider()
st.sidebar.caption("Sistem Informasi dan Pemetaan Kerawanan Stunting di Provinsi Lampung")

