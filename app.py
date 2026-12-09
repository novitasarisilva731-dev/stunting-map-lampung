import streamlit as st
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Konfigurasi halaman
st.set_page_config(
    page_title="Stunting Map Lampung",
    page_icon="🌱",
    layout="wide"
)

# Membaca data
@st.cache_data
def load_data():
    return pd.read_csv("data_stunting_lampung.csv")

try:
    df = load_data()
except Exception as e:
    st.error(f"Data gagal dibaca: {e}")
    st.stop()

# Kolom data
kolom_tahun = [
    "stunting_ssgi_2021_pct",
    "stunting_ssgi_2022_pct",
    "stunting_ski_2023_pct",
    "stunting_ssgi_2024_pct"
]

nama_tahun = ["2021", "2022", "2023", "2024"]

# Sidebar
st.sidebar.title("🌱 Stunting Map Lampung")
halaman = st.sidebar.radio(
    "Menu Utama",
    [
        "Beranda",
        "Data Stunting",
        "Peta Wilayah",
        "Hasil Penelitian",
        "Informasi Stunting"
    ]
)

# Menghitung clustering K-Means
X = df[kolom_tahun].copy()
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

df["Cluster"] = model.fit_predict(X_scaled)

# Mengurutkan cluster berdasarkan rata-rata data
rata_cluster = df.groupby("Cluster")[kolom_tahun].mean().mean(axis=1)
urutan = rata_cluster.sort_values().index.tolist()

nama_cluster = {
    urutan[0]: "Rendah",
    urutan[1]: "Sedang",
    urutan[2]: "Tinggi"
}

df["Kategori"] = df["Cluster"].map(nama_cluster)

# Beranda
if halaman == "Beranda":
    st.title("🌱 STUNTING MAP LAMPUNG")
    st.subheader("Pemetaan dan Pusat Informasi Stunting Provinsi Lampung")

    st.write(
        "Website ini menyajikan data prevalensi stunting, "
        "visualisasi, dan pengelompokan kabupaten/kota "
        "di Provinsi Lampung menggunakan metode K-Means Clustering."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Jumlah Kabupaten/Kota", len(df))

    with col2:
        st.metric(
            "Rata-rata Stunting 2024",
            f"{df[kolom_tahun[-1]].mean():.2f}%"
        )

    with col3:
        st.metric(
            "Prevalensi Tertinggi 2024",
            f"{df[kolom_tahun[-1]].max():.1f}%"
        )

    st.subheader("Grafik Prevalensi Stunting Tahun 2024")

    grafik = df.set_index("kabupaten_kota")[kolom_tahun[-1]]
    st.bar_chart(grafik)

# Data Stunting
elif halaman == "Data Stunting":
    st.title("Data Stunting Kabupaten/Kota")

    st.write("Data prevalensi stunting Provinsi Lampung tahun 2021–2024.")

    st.dataframe(
        df[["kabupaten_kota"] + kolom_tahun],
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Statistik Data Tahun 2024")
    st.write(df[kolom_tahun[-1]].describe())

# Peta Wilayah
elif halaman == "Peta Wilayah":

    st.title("Peta Persebaran Stunting Provinsi Lampung")

    # Koordinat perkiraan pusat kabupaten/kota
    koordinat = {
        "Lampung Barat": [-5.00, 104.08],
        "Lampung Utara": [-4.82, 104.88],
        "Way Kanan": [-4.50, 104.54],
        "Tanggamus": [-5.48, 104.62],
        "Lampung Tengah": [-4.80, 105.30],
        "Pesisir Barat": [-5.19, 103.94],
        "Pringsewu": [-5.36, 104.97],
        "Lampung Timur": [-5.11, 105.68],
        "Bandar Lampung": [-5.43, 105.26],
        "Tulang Bawang Barat": [-4.43, 105.05],
        "Lampung Selatan": [-5.56, 105.55],
        "Pesawaran": [-5.39, 105.05],
        "Tulang Bawang": [-4.25, 105.55],
        "Metro": [-5.12, 105.30],
        "Mesuji": [-4.00, 105.35]
    }

    df_peta = df.copy()

    df_peta["latitude"] = df_peta["kabupaten_kota"].map(
        lambda x: koordinat[x][0]
    )

    df_peta["longitude"] = df_peta["kabupaten_kota"].map(
        lambda x: koordinat[x][1]
    )

    # Warna berdasarkan kategori K-Means
    warna = {
        "Rendah": "#2ecc71",
        "Sedang": "#f1c40f",
        "Tinggi": "#e74c3c"
    }

    df_peta["warna"] = df_peta["Kategori"].map(warna)

    st.subheader("Peta Interaktif Persebaran Stunting")

    st.write(
        "Titik menunjukkan lokasi perkiraan pusat "
        "masing-masing kabupaten/kota."
    )

    st.map(
        df_peta,
        latitude="latitude",
        longitude="longitude",
        color="warna",
        size=100,
        zoom=7
    )

    st.subheader("Keterangan Kategori")

    st.markdown("""
    🟢 Rendah

    🟡 Sedang

    🔴 Tinggi
    """)

    st.subheader("Data Persebaran Stunting")

    st.dataframe(
        df_peta[
            ["kabupaten_kota",
             kolom_tahun[-1],
             "Kategori"]
        ],
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Jumlah Wilayah Setiap Cluster")

    st.bar_chart(df_peta["Kategori"].value_counts())

# Hasil Penelitian
elif halaman == "Hasil Penelitian":
    st.title("Hasil Penelitian K-Means Clustering")

    st.write(
        "Pengelompokan dilakukan menggunakan data prevalensi "
        "stunting tahun 2021–2024 dengan jumlah cluster sebanyak 3."
    )

    st.subheader("Hasil Pengelompokan")

    st.dataframe(
        df[["kabupaten_kota", "Kategori"]],
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Jumlah Anggota Setiap Cluster")

    hasil = df["Kategori"].value_counts()
    st.bar_chart(hasil)

    st.subheader("Rata-rata Prevalensi Setiap Cluster")

    rata = df.groupby("Kategori")[kolom_tahun].mean()
    st.dataframe(rata, use_container_width=True)

# Informasi Stunting
elif halaman == "Informasi Stunting":
    st.title("Informasi Stunting")

    st.subheader("Apa Itu Stunting?")
    st.write(
        "Stunting adalah kondisi gangguan pertumbuhan dan "
        "perkembangan anak akibat kekurangan gizi kronis "
        "dan infeksi berulang, yang ditandai dengan panjang "
        "atau tinggi badan di bawah standar."
    )

    st.subheader("Penyebab Stunting")
    st.write("""
    - Kekurangan asupan gizi dalam jangka panjang.
    - Kurangnya pengetahuan tentang gizi.
    - Infeksi berulang pada anak.
    - Sanitasi dan akses air bersih yang kurang baik.
    """)

    st.subheader("Pencegahan Stunting")
    st.write("""
    - Memenuhi kebutuhan gizi ibu hamil.
    - Memberikan ASI eksklusif.
    - Memberikan MPASI bergizi seimbang.
    - Memantau pertumbuhan dan perkembangan anak.
    - Menjaga kebersihan lingkungan dan sanitasi.
    """)

st.sidebar.markdown("---")
st.sidebar.caption("Stunting Map Lampung | Data 2021–2024")
