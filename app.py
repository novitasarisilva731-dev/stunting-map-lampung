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

    import requests
    import plotly.express as px

    st.title("Peta Persebaran Stunting Provinsi Lampung")

    st.subheader("Peta Kategori Stunting Hasil K-Means")

    # Mengambil batas wilayah kabupaten/kota dari BIG
    @st.cache_data(ttl=86400)
    def ambil_geojson():
        url = (
            "https://geoservices.big.go.id/rbi/rest/services/"
            "BATASWILAYAH/BATAS_KABKOTA_AR/MapServer/0/query"
        )

        params = {
            "where": (
                "WADMPR='Lampung' "
                "AND WADMKC IS NULL "
                "AND WADMKD IS NULL"
            ),
            "outFields": "WADMKK,WADMPR",
            "returnGeometry": "true",
            "outSR": "4326",
            "f": "geojson"
        }

        response = requests.get(
            url, params=params, timeout=60
        )
        response.raise_for_status()

        hasil = response.json()

        if "features" not in hasil:
            raise ValueError("Data batas wilayah tidak ditemukan.")

        return hasil

    # Menyamakan nama wilayah
    def normalisasi_nama(nama):
        nama = str(nama).strip()

        for awalan in ["Kabupaten ", "Kota "]:
            if nama.startswith(awalan):
                nama = nama[len(awalan):]

        return nama

    try:
        geojson = ambil_geojson()

        # Menambahkan nama singkat pada setiap wilayah
        for fitur in geojson["features"]:
            nama = fitur["properties"].get("WADMKK", "")
            fitur["properties"]["nama_singkat"] = (
                normalisasi_nama(nama)
            )

        df_peta = df.copy()

        df_peta["nama_peta"] = (
            df_peta["kabupaten_kota"].apply(normalisasi_nama)
        )

        warna = {
            "Rendah": "#2ecc71",
            "Sedang": "#f1c40f",
            "Tinggi": "#e74c3c"
        }

        fig = px.choropleth_mapbox(
            df_peta,
            geojson=geojson,
            locations="nama_peta",
            featureidkey="properties.nama_singkat",
            color="Kategori",
            color_discrete_map=warna,
            hover_name="kabupaten_kota",
            hover_data={
                "Kategori": True,
                kolom_tahun[-1]: True,
                "nama_peta": False
            },
            mapbox_style="carto-positron",
            center={
                "lat": -4.9,
                "lon": 105.0
            },
            zoom=6,
            opacity=0.75
        )

        fig.update_layout(
            height=650,
            margin={
                "r": 0,
                "t": 10,
                "l": 0,
                "b": 0
            },
            legend_title_text="Kategori Stunting"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("Keterangan Kategori")

        st.markdown("""
        🟢 **Rendah**

        🟡 **Sedang**

        🔴 **Tinggi**
        """)

        st.subheader("Data Persebaran Stunting")

        st.dataframe(
            df_peta[
                ["kabupaten_kota", kolom_tahun[-1], "Kategori"]
            ],
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Jumlah Wilayah Setiap Cluster")

        st.bar_chart(df_peta["Kategori"].value_counts())

    except Exception as e:
        st.error("Peta belum berhasil ditampilkan.")
        st.write("Keterangan kesalahan:", str(e))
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
