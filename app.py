import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ==========================================
# 1. KONFIGURASI WEBSITE
# ==========================================

st.set_page_config(
    page_title="Stunting Map Lampung",
    page_icon="🌱",
    layout="wide"
)

st.title("🌱 STUNTING MAP LAMPUNG")
st.caption(
    "Portal Informasi, Pencarian, dan Analisis Data "
    "Stunting Provinsi Lampung"
)

# ==========================================
# 2. MEMBACA DATA CSV
# ==========================================

FILE_DATA = Path("data_stunting_lampung.csv")


def baca_data():

    if not FILE_DATA.exists():
        return pd.DataFrame(
            columns=["Kabupaten/Kota", "Tahun", "Persentase"]
        )

    df = pd.read_csv(FILE_DATA)
    df.columns = df.columns.str.strip()

    # Format data lama: satu baris per wilayah,
    # kolom terpisah untuk setiap tahun.
    kolom = {c.lower(): c for c in df.columns}

    nama_wilayah = kolom.get("kabupaten_kota")

    if nama_wilayah is None:
        nama_wilayah = kolom.get("kabupaten/kota")

    if nama_wilayah is None:
        return pd.DataFrame(
            columns=["Kabupaten/Kota", "Tahun", "Persentase"]
        )

    hasil = []

    for c in df.columns:
        if "stunting" in c.lower():
            for tahun in range(2021, 2027):
                if str(tahun) in c:
                    temp = df[[nama_wilayah, c]].copy()
                    temp.columns = ["Kabupaten/Kota", "Persentase"]
                    temp["Tahun"] = tahun
                    temp["Persentase"] = pd.to_numeric(
                        temp["Persentase"], errors="coerce"
                    )

                    hasil.append(temp)

    if not hasil:
        return pd.DataFrame(
            columns=["Kabupaten/Kota", "Tahun", "Persentase"]
        )

    return pd.concat(hasil, ignore_index=True).dropna(
        subset=["Kabupaten/Kota", "Persentase"]
    )


# ==========================================
# 3. PENYIMPANAN INPUT PENGGUNA
# ==========================================

if "data_pengguna" not in st.session_state:
    st.session_state.data_pengguna = []

data_awal = baca_data()

data_input = pd.DataFrame(
    st.session_state.data_pengguna,
    columns=["Kabupaten/Kota", "Tahun", "Persentase"]
)

data = pd.concat(
    [data_awal, data_input],
    ignore_index=True
)

if not data.empty:
    data["Tahun"] = pd.to_numeric(
        data["Tahun"], errors="coerce"
    )
    data["Persentase"] = pd.to_numeric(
        data["Persentase"], errors="coerce"
    )
    data = data.dropna(
        subset=["Kabupaten/Kota", "Tahun", "Persentase"]
    )
    data["Kabupaten/Kota"] = (
        data["Kabupaten/Kota"].astype(str).str.strip()
    )


# ==========================================
# 4. MENU NAVIGASI
# ==========================================

menu = st.sidebar.radio(
    "MENU WEBSITE",
    [
        "Beranda",
        "Data Stunting",
        "Input Data",
        "Pencarian Data",
        "Peta Wilayah",
        "Hasil K-Means",
        "Informasi Stunting"
    ]
)


# ==========================================
# 5. BERANDA
# ==========================================

if menu == "Beranda":

    st.header("Selamat Datang")

    st.write("""
    Website Stunting Map Lampung merupakan portal
    informasi yang menyediakan data stunting di
    kabupaten/kota Provinsi Lampung.

    Pengguna dapat melihat data yang tersedia,
    memasukkan data secara mandiri, mencari informasi
    berdasarkan wilayah dan tahun, serta melihat
    hasil pengelompokan menggunakan metode K-Means.
    """)

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Jumlah Data",
        len(data)
    )

    col2.metric(
        "Jumlah Wilayah",
        data["Kabupaten/Kota"].nunique()
        if not data.empty else 0
    )

    col3.metric(
        "Jumlah Tahun",
        data["Tahun"].nunique()
        if not data.empty else 0
    )

    st.subheader("Tujuan Website")

    st.write("""
    1. Menyediakan informasi stunting di Provinsi Lampung.
    2. Memudahkan masyarakat mencari data berdasarkan wilayah.
    3. Menyediakan fasilitas input data secara mandiri.
    4. Menampilkan visualisasi dan analisis data stunting.
    """)


# ==========================================
# 6. DATA STUNTING
# ==========================================

elif menu == "Data Stunting":

    st.header("📊 Data Stunting Provinsi Lampung")

    if data.empty:
        st.info("Belum tersedia data.")
    else:

        tahun = st.selectbox(
            "Pilih Tahun",
            sorted(data["Tahun"].unique(), reverse=True)
        )

        tampil = data[data["Tahun"] == tahun]

        st.dataframe(
            tampil.sort_values("Kabupaten/Kota"),
            use_container_width=True,
            hide_index=True
        )

        fig = px.bar(
            tampil,
            x="Kabupaten/Kota",
            y="Persentase",
            color="Persentase",
            title=f"Persentase Stunting Tahun {int(tahun)}",
            text_auto=".2f"
        )

        fig.update_layout(
            xaxis_title="Kabupaten/Kota",
            yaxis_title="Persentase (%)"
        )

        st.plotly_chart(fig, use_container_width=True)

        csv = data.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇️ Unduh Data CSV",
            csv,
            "data_stunting_lampung.csv",
            "text/csv"
        )


# ==========================================
# 7. INPUT DATA PENGGUNA
# ==========================================

elif menu == "Input Data":

    st.header("📝 Input Data Stunting")

    st.write("""
    Masukkan data stunting wilayah secara manual.
    Setelah disimpan, data akan langsung ditampilkan
    dalam website pada sesi penggunaan ini.
    """)

    with st.form("form_input"):

        wilayah = st.text_input(
            "Nama Kabupaten/Kota",
            placeholder="Contoh: Lampung Selatan"
        )

        tahun = st.number_input(
            "Tahun Data",
            min_value=2021,
            max_value=2026,
            value=2024,
            step=1
        )

        persentase = st.number_input(
            "Persentase Stunting (%)",
            min_value=0.0,
            max_value=100.0,
            value=0.0,
            step=0.1
        )

        simpan = st.form_submit_button(
            "Simpan dan Tampilkan Data"
        )

    if simpan:

        if not wilayah.strip():
            st.error("Nama kabupaten/kota harus diisi.")

        elif persentase <= 0:
            st.error("Masukkan persentase yang lebih dari 0.")

        else:

            data_baru = {
                "Kabupaten/Kota": wilayah.strip(),
                "Tahun": int(tahun),
                "Persentase": float(persentase)
            }

            st.session_state.data_pengguna.append(data_baru)

            st.success("Data berhasil ditambahkan!")

            st.subheader("Data yang Baru Dimasukkan")
            st.dataframe(
                pd.DataFrame([data_baru]),
                use_container_width=True,
                hide_index=True
            )

    st.divider()

    st.subheader("Data yang Sudah Dimasukkan")

    if st.session_state.data_pengguna:

        st.dataframe(
            pd.DataFrame(st.session_state.data_pengguna),
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info("Belum ada data yang dimasukkan pada sesi ini.")


# ==========================================
# 8. PENCARIAN DATA
# ==========================================

elif menu == "Pencarian Data":

    st.header("🔎 Pencarian Data Stunting")

    kata = st.text_input(
        "Masukkan nama kabupaten/kota"
    )

    tahun_cari = st.selectbox(
        "Pilih Tahun",
        ["Semua Tahun"] +
        sorted(data["Tahun"].unique().tolist(), reverse=True)
        if not data.empty else ["Semua Tahun"]
    )

    hasil = data.copy()

    if kata:
        hasil = hasil[
            hasil["Kabupaten/Kota"].str.contains(
                kata, case=False, na=False
            )
        ]

    if tahun_cari != "Semua Tahun":
        hasil = hasil[
            hasil["Tahun"] == tahun_cari
        ]

    st.subheader("Hasil Pencarian")

    if hasil.empty:
        st.warning("Data tidak ditemukan.")
    else:
        st.dataframe(
            hasil,
            use_container_width=True,
            hide_index=True
        )


# ==========================================
# 9. VISUALISASI WILAYAH
# ==========================================

elif menu == "Peta Wilayah":

    st.header("🗺️ Visualisasi Data Wilayah")

    if data.empty:
        st.info("Belum tersedia data untuk ditampilkan.")

    else:

        tahun_peta = st.selectbox(
            "Pilih Tahun Data",
            sorted(data["Tahun"].unique(), reverse=True)
        )

        wilayah_data = data[
            data["Tahun"] == tahun_peta
        ]

        wilayah_data = wilayah_data.groupby(
            "Kabupaten/Kota", as_index=False
        )["Persentase"].mean()

        fig = px.bar(
            wilayah_data,
            x="Kabupaten/Kota",
            y="Persentase",
            color="Persentase",
            title=f"Perbandingan Stunting Tahun {int(tahun_peta)}",
            text_auto=".2f"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.caption(
            "Visualisasi ini membandingkan persentase antarwilayah. "
            "Peta geografis memerlukan data koordinat atau batas wilayah."
        )


# ==========================================
# 10. ANALISIS K-MEANS
# ==========================================

elif menu == "Hasil K-Means":

    st.header("📈 Pengelompokan Wilayah dengan K-Means")

    st.write("""
    Metode K-Means digunakan untuk mengelompokkan
    kabupaten/kota berdasarkan persentase stunting.
    """)

    if data.empty:

        st.warning("Data belum tersedia.")

    else:

        tahun_kmeans = st.selectbox(
            "Pilih Tahun Analisis",
            sorted(data["Tahun"].unique(), reverse=True)
        )

        analisis = data[
            data["Tahun"] == tahun_kmeans
        ].groupby(
            "Kabupaten/Kota", as_index=False
        )["Persentase"].mean()

        if len(analisis) < 3:

            st.warning(
                "Diperlukan minimal 3 wilayah berbeda "
                "untuk melakukan pengelompokan."
            )

        else:

            scaler = StandardScaler()

            X = scaler.fit_transform(
                analisis[["Persentase"]]
            )

            model = KMeans(
                n_clusters=3,
                random_state=42,
                n_init=10
            )

            label = model.fit_predict(X)

            analisis["Cluster"] = label

            pusat = analisis.groupby(
                "Cluster"
            )["Persentase"].mean().sort_values()

            nama_cluster = {
                pusat.index[0]: "Rendah",
                pusat.index[1]: "Sedang",
                pusat.index[2]: "Tinggi"
            }

            analisis["Kategori"] = (
                analisis["Cluster"].map(nama_cluster)
            )

            st.subheader("Hasil Pengelompokan")

            st.dataframe(
                analisis.sort_values("Cluster"),
                use_container_width=True,
                hide_index=True
            )

            fig = px.scatter(
                analisis,
                x="Kabupaten/Kota",
                y="Persentase",
                color="Kategori",
                title="Hasil Pengelompokan K-Means",
                hover_data=["Cluster"]
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.subheader("Jumlah Wilayah Setiap Kategori")

            jumlah = analisis["Kategori"].value_counts()

            st.bar_chart(jumlah)


# ==========================================
# 11. INFORMASI STUNTING
# ==========================================

elif menu == "Informasi Stunting":

    st.header("📚 Informasi Stunting")

    st.subheader("Apa Itu Stunting?")

    st.write("""
    Stunting merupakan kondisi gangguan pertumbuhan
    dan perkembangan anak akibat kekurangan gizi
    kronis dan infeksi berulang, terutama pada
    periode 1.000 hari pertama kehidupan.
    """)

    st.subheader("Penyebab Stunting")

    st.markdown("""
    - Kekurangan asupan gizi dalam jangka panjang.
    - Kurangnya pengetahuan tentang gizi.
    - Infeksi berulang pada anak.
    - Sanitasi dan akses air bersih yang kurang baik.
    """)

    st.subheader("Pencegahan Stunting")

    st.markdown("""
    - Memenuhi kebutuhan gizi ibu hamil.
    - Memberikan ASI eksklusif.
    - Memberikan MPASI bergizi seimbang.
    - Memantau pertumbuhan dan perkembangan anak.
    - Menjaga kebersihan lingkungan dan sanitasi.
    """)

    st.info(
        "Untuk pemeriksaan dan penanganan, "
        "masyarakat dapat mengunjungi posyandu "
        "atau fasilitas pelayanan kesehatan."
    )


# ==========================================
# 12. FOOTER
# ==========================================

st.sidebar.divider()

st.sidebar.caption(
    "Stunting Map Lampung"
)

st.sidebar.caption(
    "Portal Informasi Data Stunting Provinsi Lampung"
)
