import streamlit as st
import pandas as pd
import numpy as np
import os
from datetime import date
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# =====================================
# KONFIGURASI WEBSITE
# =====================================

st.set_page_config(
    page_title="Stunting Lampung",
    page_icon="🌱",
    layout="wide"
)

FILE_DATA = "data_stunting.csv"

WILAYAH = [
    "Lampung Barat",
    "Tanggamus",
    "Lampung Selatan",
    "Lampung Timur",
    "Lampung Tengah",
    "Lampung Utara",
    "Way Kanan",
    "Tulang Bawang",
    "Pesawaran",
    "Pringsewu",
    "Mesuji",
    "Tulang Bawang Barat",
    "Pesisir Barat",
    "Bandar Lampung",
    "Metro"
]

# =====================================
# MEMBUAT DATABASE
# =====================================

KOLOM = [
    "Kabupaten/Kota",
    "Tahun",
    "Jumlah Balita",
    "Jumlah Stunting",
    "Persentase",
    "Latitude",
    "Longitude",
    "Sumber"
]

if not os.path.exists(FILE_DATA):
    pd.DataFrame(columns=KOLOM).to_csv(
        FILE_DATA, index=False
    )

def baca_data():
    return pd.read_csv(FILE_DATA)

def simpan_data(df):
    df.to_csv(FILE_DATA, index=False)

# =====================================
# SIDEBAR DAN MENU
# =====================================

st.sidebar.title("🌱 STUNTING LAMPUNG")
st.sidebar.caption(
    "Portal Informasi dan Pemantauan Stunting"
)

menu = st.sidebar.radio(
    "Menu Utama",
    [
        "Beranda",
        "Data Stunting",
        "Pencarian Data",
        "Peta Wilayah",
        "Hasil K-Means",
        "Kalkulator Pertumbuhan",
        "Informasi Stunting"
    ]
)

df = baca_data()

# =====================================
# BERANDA
# =====================================

if menu == "Beranda":

    st.title("🌱 STUNTING LAMPUNG")
    st.subheader(
        "Portal Informasi dan Pemantauan Stunting "
        "di Provinsi Lampung"
    )

    st.write("""
    Website ini menyediakan informasi mengenai
    kondisi stunting di kabupaten dan kota di
    Provinsi Lampung.

    Masyarakat dapat mencari data stunting,
    melihat peta wilayah, mempelajari hasil
    pengelompokan K-Means, serta memperoleh
    informasi mengenai pertumbuhan anak.
    """)

    st.divider()

    col1, col2, col3 = st.columns(3)

    total_balita = (
        df["Jumlah Balita"].sum() if not df.empty else 0
    )

    total_stunting = (
        df["Jumlah Stunting"].sum() if not df.empty else 0
    )

    jumlah_wilayah = (
        df["Kabupaten/Kota"].nunique() if not df.empty else 0
    )

    col1.metric("Total Balita", f"{total_balita:,.0f}")
    col2.metric("Total Balita Stunting", f"{total_stunting:,.0f}")
    col3.metric("Wilayah Terdata", jumlah_wilayah)

    st.divider()

    st.subheader("Tujuan Website")

    st.write("""
    1. Menyediakan informasi stunting di Provinsi Lampung.
    2. Menampilkan persebaran stunting berdasarkan wilayah.
    3. Mengelompokkan wilayah menggunakan metode K-Means.
    4. Memberikan edukasi mengenai pencegahan stunting.
    """)

# =====================================
# INPUT DATA STUNTING
# =====================================

elif menu == "Data Stunting":

    st.title("📊 Input Data Stunting")
    st.write(
        "Masukkan data stunting kabupaten/kota "
        "secara manual."
    )

    with st.form("form_data"):

        wilayah = st.selectbox(
            "Kabupaten/Kota",
            WILAYAH
        )

        tahun = st.selectbox(
            "Tahun Data",
            list(range(2021, date.today().year + 1))
        )

        jumlah_balita = st.number_input(
            "Jumlah Balita",
            min_value=1,
            step=1
        )

        jumlah_stunting = st.number_input(
            "Jumlah Balita Stunting",
            min_value=0,
            step=1
        )

        st.caption(
            "Opsional: masukkan koordinat titik wilayah "
            "untuk menampilkan lokasi pada peta."
        )

        latitude = st.number_input(
            "Latitude",
            value=0.0,
            format="%.6f"
        )

        longitude = st.number_input(
            "Longitude",
            value=0.0,
            format="%.6f"
        )

        sumber = st.text_input(
            "Sumber Data",
            placeholder="Contoh: BPS atau Dinas Kesehatan"
        )

        submit = st.form_submit_button(
            "💾 Simpan Data",
            use_container_width=True
        )

        if submit:

            if jumlah_stunting > jumlah_balita:
                st.error(
                    "Jumlah stunting tidak boleh "
                    "melebihi jumlah balita."
                )

            elif not sumber.strip():
                st.error("Sumber data harus diisi.")

            else:

                persentase = (
                    jumlah_stunting / jumlah_balita
                ) * 100

                data_baru = pd.DataFrame([{
                    "Kabupaten/Kota": wilayah,
                    "Tahun": tahun,
                    "Jumlah Balita": jumlah_balita,
                    "Jumlah Stunting": jumlah_stunting,
                    "Persentase": round(persentase, 2),
                    "Latitude": latitude,
                    "Longitude": longitude,
                    "Sumber": sumber
                }])

                df = baca_data()

                df = pd.concat(
                    [df, data_baru],
                    ignore_index=True
                )

                simpan_data(df)

                st.success(
                    "Data berhasil disimpan!"
                )

    st.divider()

    st.subheader("Data yang Sudah Dimasukkan")

    df = baca_data()

    st.dataframe(
        df,
        use_container_width=True
    )

    if not df.empty:

        st.download_button(
            "⬇️ Download Backup Data",
            df.to_csv(index=False).encode("utf-8"),
            "data_stunting.csv",
            "text/csv"
        )

        hapus = st.selectbox(
            "Pilih nomor baris untuk dihapus",
            ["Tidak ada"] + list(range(len(df)))
        )

        if st.button("Hapus Data"):

            if hapus != "Tidak ada":

                df = df.drop(
                    index=int(hapus)
                ).reset_index(drop=True)

                simpan_data(df)

                st.success("Data berhasil dihapus.")
                st.rerun()

    st.subheader("Impor Data dari CSV")

    file_upload = st.file_uploader(
        "Pilih file data_stunting.csv",
        type=["csv"]
    )

    if file_upload is not None:

        if st.button("Impor Data"):

            data_impor = pd.read_csv(file_upload)

            if all(k in data_impor.columns for k in KOLOM):

                simpan_data(data_impor[KOLOM])

                st.success("Data berhasil diimpor.")
                st.rerun()

            else:
                st.error(
                    "Format kolom CSV tidak sesuai."
                )

# =====================================
# PENCARIAN DATA
# =====================================

elif menu == "Pencarian Data":

    st.title("🔎 Pencarian Data Stunting")

    df = baca_data()

    if df.empty:

        st.info("Belum ada data yang dimasukkan.")

    else:

        cari = st.text_input(
            "Cari Kabupaten/Kota"
        )

        tahun_pilih = st.selectbox(
            "Pilih Tahun",
            ["Semua"] + sorted(
                df["Tahun"].dropna().unique().tolist()
            )
        )

        hasil = df.copy()

        if cari:
            hasil = hasil[
                hasil["Kabupaten/Kota"].str.contains(
                    cari, case=False, na=False
                )
            ]

        if tahun_pilih != "Semua":
            hasil = hasil[
                hasil["Tahun"] == tahun_pilih
            ]

        st.write("Hasil Pencarian:")

        st.dataframe(
            hasil,
            use_container_width=True
        )

        st.write(
            f"Jumlah data ditemukan: {len(hasil)}"
        )

# =====================================
# PETA WILAYAH
# =====================================

elif menu == "Peta Wilayah":

    st.title("🗺️ Peta Sebaran Stunting Lampung")

    df = baca_data()

    if df.empty:

        st.info(
            "Masukkan data terlebih dahulu melalui "
            "menu Data Stunting."
        )

    else:

        tahun_peta = st.selectbox(
            "Pilih Tahun",
            sorted(df["Tahun"].dropna().unique())
        )

        peta = df[
            (df["Tahun"] == tahun_peta) &
            (df["Latitude"] != 0) &
            (df["Longitude"] != 0)
        ].copy()

        if not peta.empty:

            st.map(
                peta.rename(
                    columns={
                        "Latitude": "latitude",
                        "Longitude": "longitude"
                    }
                ),
                latitude="latitude",
                longitude="longitude"
            )

            st.dataframe(
                peta[
                    [
                        "Kabupaten/Kota",
                        "Persentase",
                        "Tahun"
                    ]
                ],
                use_container_width=True
            )

        else:

            st.warning(
                "Belum ada koordinat wilayah untuk "
                "ditampilkan pada peta."
            )

# =====================================
# K-MEANS CLUSTERING
# =====================================

elif menu == "Hasil K-Means":

    st.title("📈 Pengelompokan Wilayah dengan K-Means")

    df = baca_data()

    if len(df) < 3:

        st.warning(
            "Masukkan minimal 3 data wilayah "
            "agar K-Means dapat dijalankan."
        )

    else:

        tahun_cluster = st.selectbox(
            "Pilih Tahun Data",
            sorted(df["Tahun"].dropna().unique())
        )

        data = df[
            df["Tahun"] == tahun_cluster
        ].copy()

        if len(data) < 3:

            st.warning(
                "Data pada tahun ini belum cukup "
                "untuk membentuk 3 cluster."
            )

        else:

            fitur = data[
                ["Persentase", "Jumlah Balita"]
            ].copy()

            scaler = StandardScaler()

            X = scaler.fit_transform(fitur)

            model = KMeans(
                n_clusters=3,
                random_state=42,
                n_init=10
            )

            data["Cluster"] = model.fit_predict(X)

            urutan = (
                data.groupby("Cluster")["Persentase"]
                .mean()
                .sort_values()
            )

            nama_cluster = {
                cluster: nama
                for cluster, nama in zip(
                    urutan.index,
                    [
                        "Cluster 1 - Rendah",
                        "Cluster 2 - Sedang",
                        "Cluster 3 - Tinggi"
                    ]
                )
            }

            data["Kategori"] = (
                data["Cluster"].map(nama_cluster)
            )

            st.subheader("Hasil Pengelompokan")

            st.dataframe(
                data[
                    [
                        "Kabupaten/Kota",
                        "Persentase",
                        "Kategori"
                    ]
                ],
                use_container_width=True
            )

            st.subheader("Jumlah Wilayah per Cluster")

            jumlah = data["Kategori"].value_counts()

            st.bar_chart(jumlah)

            st.caption(
                "Kategori dibuat berdasarkan rata-rata "
                "persentase stunting pada masing-masing "
                "cluster. Hasil ini merupakan analisis "
                "pengelompokan, bukan kategori resmi WHO."
            )

# =====================================
# KALKULATOR PERTUMBUHAN
# =====================================

elif menu == "Kalkulator Pertumbuhan":

    st.title("🧮 Kalkulator Pertumbuhan Anak")

    st.write(
        "Masukkan data pengukuran anak untuk "
        "memperoleh informasi perhitungan dasar."
    )

    nama = st.text_input("Nama Anak")

    jenis_kelamin = st.selectbox(
        "Jenis Kelamin",
        ["Laki-laki", "Perempuan"]
    )

    tanggal_lahir = st.date_input(
        "Tanggal Lahir",
        value=date(2024, 1, 1),
        max_value=date.today()
    )

    tanggal_ukur = st.date_input(
        "Tanggal Pengukuran",
        value=date.today(),
        min_value=tanggal_lahir
    )

    berat = st.number_input(
        "Berat Badan (kg)",
        min_value=0.1,
        max_value=150.0,
        value=10.0
    )

    tinggi = st.number_input(
        "Tinggi/Panjang Badan (cm)",
        min_value=1.0,
        max_value=200.0,
        value=80.0
    )

    if st.button("Hitung Pertumbuhan"):

        if tanggal_ukur < tanggal_lahir:
            st.error(
                "Tanggal pengukuran tidak boleh "
                "sebelum tanggal lahir."
            )

        else:

            umur_hari = (
                tanggal_ukur - tanggal_lahir
            ).days

            umur_bulan = umur_hari / 30.4375

            bmi = berat / ((tinggi / 100) ** 2)

            st.success("Perhitungan berhasil!")

            st.metric(
                "Umur Anak",
                f"{umur_bulan:.1f} bulan"
            )

            st.metric(
                "Indeks Massa Tubuh (IMT)",
                f"{bmi:.2f}"
            )

            st.info(
                "IMT di atas hanya hasil perhitungan dasar. "
                "Penentuan status pertumbuhan anak harus "
                "menggunakan standar antropometri WHO "
                "sesuai umur dan jenis kelamin, termasuk "
                "perhitungan z-score. Hasil ini bukan "
                "diagnosis medis."
            )

# =====================================
# INFORMASI STUNTING
# =====================================

elif menu == "Informasi Stunting":

    st.title("📚 Informasi dan Edukasi Stunting")

    st.write("""
    Stunting merupakan kondisi gangguan pertumbuhan
    dan perkembangan anak akibat kekurangan gizi
    kronis dan infeksi berulang, yang ditandai dengan
    panjang atau tinggi badan di bawah standar
    pertumbuhan anak seusianya.
    """)

    st.divider()

    with st.expander("Apa penyebab stunting?"):

        st.write("""
        - Kekurangan asupan gizi dalam jangka panjang.
        - Kurangnya pengetahuan mengenai gizi.
        - Infeksi berulang pada anak.
        - Sanitasi dan akses air bersih yang kurang baik.
        """)

    with st.expander("Bagaimana cara mencegah stunting?"):

        st.write("""
        - Memenuhi kebutuhan gizi ibu hamil.
        - Memberikan ASI eksklusif selama 6 bulan.
        - Memberikan MPASI bergizi seimbang.
        - Memantau pertumbuhan anak secara rutin.
        - Menjaga kebersihan dan sanitasi lingkungan.
        """)

    with st.expander("Kapan anak harus diperiksa?"):

        st.write("""
        Lakukan pemantauan pertumbuhan secara rutin
        melalui posyandu atau fasilitas kesehatan.
        Jika ditemukan masalah pertumbuhan,
        konsultasikan dengan tenaga kesehatan.
        """)

    st.divider()

    st.subheader("Sumber Informasi")

    st.write("""
    - World Health Organization (WHO)
    - Kementerian Kesehatan Republik Indonesia
    - Badan Pusat Statistik (BPS)
    """)

# =====================================
# FOOTER
# =====================================

st.sidebar.divider()

st.sidebar.caption(
    "Stunting Map Lampung"
)

st.sidebar.caption(
    "Portal Informasi Stunting Provinsi Lampung"
)import streamlit as st
import pandas as pd
import numpy as np
import os
from datetime import date
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# =====================================
# KONFIGURASI WEBSITE
# =====================================

st.set_page_config(
    page_title="Stunting Lampung",
    page_icon="🌱",
    layout="wide"
)

FILE_DATA = "data_stunting.csv"

WILAYAH = [
    "Lampung Barat",
    "Tanggamus",
    "Lampung Selatan",
    "Lampung Timur",
    "Lampung Tengah",
    "Lampung Utara",
    "Way Kanan",
    "Tulang Bawang",
    "Pesawaran",
    "Pringsewu",
    "Mesuji",
    "Tulang Bawang Barat",
    "Pesisir Barat",
    "Bandar Lampung",
    "Metro"
]

# =====================================
# MEMBUAT DATABASE
# =====================================

KOLOM = [
    "Kabupaten/Kota",
    "Tahun",
    "Jumlah Balita",
    "Jumlah Stunting",
    "Persentase",
    "Latitude",
    "Longitude",
    "Sumber"
]

if not os.path.exists(FILE_DATA):
    pd.DataFrame(columns=KOLOM).to_csv(
        FILE_DATA, index=False
    )

def baca_data():
    return pd.read_csv(FILE_DATA)

def simpan_data(df):
    df.to_csv(FILE_DATA, index=False)

# =====================================
# SIDEBAR DAN MENU
# =====================================

st.sidebar.title("🌱 STUNTING LAMPUNG")
st.sidebar.caption(
    "Portal Informasi dan Pemantauan Stunting"
)

menu = st.sidebar.radio(
    "Menu Utama",
    [
        "Beranda",
        "Data Stunting",
        "Pencarian Data",
        "Peta Wilayah",
        "Hasil K-Means",
        "Kalkulator Pertumbuhan",
        "Informasi Stunting"
    ]
)

df = baca_data()

# =====================================
# BERANDA
# =====================================

if menu == "Beranda":

    st.title("🌱 STUNTING LAMPUNG")
    st.subheader(
        "Portal Informasi dan Pemantauan Stunting "
        "di Provinsi Lampung"
    )

    st.write("""
    Website ini menyediakan informasi mengenai
    kondisi stunting di kabupaten dan kota di
    Provinsi Lampung.

    Masyarakat dapat mencari data stunting,
    melihat peta wilayah, mempelajari hasil
    pengelompokan K-Means, serta memperoleh
    informasi mengenai pertumbuhan anak.
    """)

    st.divider()

    col1, col2, col3 = st.columns(3)

    total_balita = (
        df["Jumlah Balita"].sum() if not df.empty else 0
    )

    total_stunting = (
        df["Jumlah Stunting"].sum() if not df.empty else 0
    )

    jumlah_wilayah = (
        df["Kabupaten/Kota"].nunique() if not df.empty else 0
    )

    col1.metric("Total Balita", f"{total_balita:,.0f}")
    col2.metric("Total Balita Stunting", f"{total_stunting:,.0f}")
    col3.metric("Wilayah Terdata", jumlah_wilayah)

    st.divider()

    st.subheader("Tujuan Website")

    st.write("""
    1. Menyediakan informasi stunting di Provinsi Lampung.
    2. Menampilkan persebaran stunting berdasarkan wilayah.
    3. Mengelompokkan wilayah menggunakan metode K-Means.
    4. Memberikan edukasi mengenai pencegahan stunting.
    """)

# =====================================
# INPUT DATA STUNTING
# =====================================

elif menu == "Data Stunting":

    st.title("📊 Input Data Stunting")
    st.write(
        "Masukkan data stunting kabupaten/kota "
        "secara manual."
    )

    with st.form("form_data"):

        wilayah = st.selectbox(
            "Kabupaten/Kota",
            WILAYAH
        )

        tahun = st.selectbox(
            "Tahun Data",
            list(range(2021, date.today().year + 1))
        )

        jumlah_balita = st.number_input(
            "Jumlah Balita",
            min_value=1,
            step=1
        )

        jumlah_stunting = st.number_input(
            "Jumlah Balita Stunting",
            min_value=0,
            step=1
        )

        st.caption(
            "Opsional: masukkan koordinat titik wilayah "
            "untuk menampilkan lokasi pada peta."
        )

        latitude = st.number_input(
            "Latitude",
            value=0.0,
            format="%.6f"
        )

        longitude = st.number_input(
            "Longitude",
            value=0.0,
            format="%.6f"
        )

        sumber = st.text_input(
            "Sumber Data",
            placeholder="Contoh: BPS atau Dinas Kesehatan"
        )

        submit = st.form_submit_button(
            "💾 Simpan Data",
            use_container_width=True
        )

        if submit:

            if jumlah_stunting > jumlah_balita:
                st.error(
                    "Jumlah stunting tidak boleh "
                    "melebihi jumlah balita."
                )

            elif not sumber.strip():
                st.error("Sumber data harus diisi.")

            else:

                persentase = (
                    jumlah_stunting / jumlah_balita
                ) * 100

                data_baru = pd.DataFrame([{
                    "Kabupaten/Kota": wilayah,
                    "Tahun": tahun,
                    "Jumlah Balita": jumlah_balita,
                    "Jumlah Stunting": jumlah_stunting,
                    "Persentase": round(persentase, 2),
                    "Latitude": latitude,
                    "Longitude": longitude,
                    "Sumber": sumber
                }])

                df = baca_data()

                df = pd.concat(
                    [df, data_baru],
                    ignore_index=True
                )

                simpan_data(df)

                st.success(
                    "Data berhasil disimpan!"
                )

    st.divider()

    st.subheader("Data yang Sudah Dimasukkan")

    df = baca_data()

    st.dataframe(
        df,
        use_container_width=True
    )

    if not df.empty:

        st.download_button(
            "⬇️ Download Backup Data",
            df.to_csv(index=False).encode("utf-8"),
            "data_stunting.csv",
            "text/csv"
        )

        hapus = st.selectbox(
            "Pilih nomor baris untuk dihapus",
            ["Tidak ada"] + list(range(len(df)))
        )

        if st.button("Hapus Data"):

            if hapus != "Tidak ada":

                df = df.drop(
                    index=int(hapus)
                ).reset_index(drop=True)

                simpan_data(df)

                st.success("Data berhasil dihapus.")
                st.rerun()

    st.subheader("Impor Data dari CSV")

    file_upload = st.file_uploader(
        "Pilih file data_stunting.csv",
        type=["csv"]
    )

    if file_upload is not None:

        if st.button("Impor Data"):

            data_impor = pd.read_csv(file_upload)

            if all(k in data_impor.columns for k in KOLOM):

                simpan_data(data_impor[KOLOM])

                st.success("Data berhasil diimpor.")
                st.rerun()

            else:
                st.error(
                    "Format kolom CSV tidak sesuai."
                )

# =====================================
# PENCARIAN DATA
# =====================================

elif menu == "Pencarian Data":

    st.title("🔎 Pencarian Data Stunting")

    df = baca_data()

    if df.empty:

        st.info("Belum ada data yang dimasukkan.")

    else:

        cari = st.text_input(
            "Cari Kabupaten/Kota"
        )

        tahun_pilih = st.selectbox(
            "Pilih Tahun",
            ["Semua"] + sorted(
                df["Tahun"].dropna().unique().tolist()
            )
        )

        hasil = df.copy()

        if cari:
            hasil = hasil[
                hasil["Kabupaten/Kota"].str.contains(
                    cari, case=False, na=False
                )
            ]

        if tahun_pilih != "Semua":
            hasil = hasil[
                hasil["Tahun"] == tahun_pilih
            ]

        st.write("Hasil Pencarian:")

        st.dataframe(
            hasil,
            use_container_width=True
        )

        st.write(
            f"Jumlah data ditemukan: {len(hasil)}"
        )

# =====================================
# PETA WILAYAH
# =====================================

elif menu == "Peta Wilayah":

    st.title("🗺️ Peta Sebaran Stunting Lampung")

    df = baca_data()

    if df.empty:

        st.info(
            "Masukkan data terlebih dahulu melalui "
            "menu Data Stunting."
        )

    else:

        tahun_peta = st.selectbox(
            "Pilih Tahun",
            sorted(df["Tahun"].dropna().unique())
        )

        peta = df[
            (df["Tahun"] == tahun_peta) &
            (df["Latitude"] != 0) &
            (df["Longitude"] != 0)
        ].copy()

        if not peta.empty:

            st.map(
                peta.rename(
                    columns={
                        "Latitude": "latitude",
                        "Longitude": "longitude"
                    }
                ),
                latitude="latitude",
                longitude="longitude"
            )

            st.dataframe(
                peta[
                    [
                        "Kabupaten/Kota",
                        "Persentase",
                        "Tahun"
                    ]
                ],
                use_container_width=True
            )

        else:

            st.warning(
                "Belum ada koordinat wilayah untuk "
                "ditampilkan pada peta."
            )

# =====================================
# K-MEANS CLUSTERING
# =====================================

elif menu == "Hasil K-Means":

    st.title("📈 Pengelompokan Wilayah dengan K-Means")

    df = baca_data()

    if len(df) < 3:

        st.warning(
            "Masukkan minimal 3 data wilayah "
            "agar K-Means dapat dijalankan."
        )

    else:

        tahun_cluster = st.selectbox(
            "Pilih Tahun Data",
            sorted(df["Tahun"].dropna().unique())
        )

        data = df[
            df["Tahun"] == tahun_cluster
        ].copy()

        if len(data) < 3:

            st.warning(
                "Data pada tahun ini belum cukup "
                "untuk membentuk 3 cluster."
            )

        else:

            fitur = data[
                ["Persentase", "Jumlah Balita"]
            ].copy()

            scaler = StandardScaler()

            X = scaler.fit_transform(fitur)

            model = KMeans(
                n_clusters=3,
                random_state=42,
                n_init=10
            )

            data["Cluster"] = model.fit_predict(X)

            urutan = (
                data.groupby("Cluster")["Persentase"]
                .mean()
                .sort_values()
            )

            nama_cluster = {
                cluster: nama
                for cluster, nama in zip(
                    urutan.index,
                    [
                        "Cluster 1 - Rendah",
                        "Cluster 2 - Sedang",
                        "Cluster 3 - Tinggi"
                    ]
                )
            }

            data["Kategori"] = (
                data["Cluster"].map(nama_cluster)
            )

            st.subheader("Hasil Pengelompokan")

            st.dataframe(
                data[
                    [
                        "Kabupaten/Kota",
                        "Persentase",
                        "Kategori"
                    ]
                ],
                use_container_width=True
            )

            st.subheader("Jumlah Wilayah per Cluster")

            jumlah = data["Kategori"].value_counts()

            st.bar_chart(jumlah)

            st.caption(
                "Kategori dibuat berdasarkan rata-rata "
                "persentase stunting pada masing-masing "
                "cluster. Hasil ini merupakan analisis "
                "pengelompokan, bukan kategori resmi WHO."
            )

# =====================================
# KALKULATOR PERTUMBUHAN
# =====================================

elif menu == "Kalkulator Pertumbuhan":

    st.title("🧮 Kalkulator Pertumbuhan Anak")

    st.write(
        "Masukkan data pengukuran anak untuk "
        "memperoleh informasi perhitungan dasar."
    )

    nama = st.text_input("Nama Anak")

    jenis_kelamin = st.selectbox(
        "Jenis Kelamin",
        ["Laki-laki", "Perempuan"]
    )

    tanggal_lahir = st.date_input(
        "Tanggal Lahir",
        value=date(2024, 1, 1),
        max_value=date.today()
    )

    tanggal_ukur = st.date_input(
        "Tanggal Pengukuran",
        value=date.today(),
        min_value=tanggal_lahir
    )

    berat = st.number_input(
        "Berat Badan (kg)",
        min_value=0.1,
        max_value=150.0,
        value=10.0
    )

    tinggi = st.number_input(
        "Tinggi/Panjang Badan (cm)",
        min_value=1.0,
        max_value=200.0,
        value=80.0
    )

    if st.button("Hitung Pertumbuhan"):

        if tanggal_ukur < tanggal_lahir:
            st.error(
                "Tanggal pengukuran tidak boleh "
                "sebelum tanggal lahir."
            )

        else:

            umur_hari = (
                tanggal_ukur - tanggal_lahir
            ).days

            umur_bulan = umur_hari / 30.4375

            bmi = berat / ((tinggi / 100) ** 2)

            st.success("Perhitungan berhasil!")

            st.metric(
                "Umur Anak",
                f"{umur_bulan:.1f} bulan"
            )

            st.metric(
                "Indeks Massa Tubuh (IMT)",
                f"{bmi:.2f}"
            )

            st.info(
                "IMT di atas hanya hasil perhitungan dasar. "
                "Penentuan status pertumbuhan anak harus "
                "menggunakan standar antropometri WHO "
                "sesuai umur dan jenis kelamin, termasuk "
                "perhitungan z-score. Hasil ini bukan "
                "diagnosis medis."
            )

# =====================================
# INFORMASI STUNTING
# =====================================

elif menu == "Informasi Stunting":

    st.title("📚 Informasi dan Edukasi Stunting")

    st.write("""
    Stunting merupakan kondisi gangguan pertumbuhan
    dan perkembangan anak akibat kekurangan gizi
    kronis dan infeksi berulang, yang ditandai dengan
    panjang atau tinggi badan di bawah standar
    pertumbuhan anak seusianya.
    """)

    st.divider()

    with st.expander("Apa penyebab stunting?"):

        st.write("""
        - Kekurangan asupan gizi dalam jangka panjang.
        - Kurangnya pengetahuan mengenai gizi.
        - Infeksi berulang pada anak.
        - Sanitasi dan akses air bersih yang kurang baik.
        """)

    with st.expander("Bagaimana cara mencegah stunting?"):

        st.write("""
        - Memenuhi kebutuhan gizi ibu hamil.
        - Memberikan ASI eksklusif selama 6 bulan.
        - Memberikan MPASI bergizi seimbang.
        - Memantau pertumbuhan anak secara rutin.
        - Menjaga kebersihan dan sanitasi lingkungan.
        """)

    with st.expander("Kapan anak harus diperiksa?"):

        st.write("""
        Lakukan pemantauan pertumbuhan secara rutin
        melalui posyandu atau fasilitas kesehatan.
        Jika ditemukan masalah pertumbuhan,
        konsultasikan dengan tenaga kesehatan.
        """)

    st.divider()

    st.subheader("Sumber Informasi")

    st.write("""
    - World Health Organization (WHO)
    - Kementerian Kesehatan Republik Indonesia
    - Badan Pusat Statistik (BPS)
    """)

# =====================================
# FOOTER
# =====================================

st.sidebar.divider()

st.sidebar.caption(
    "Stunting Map Lampung"
)

st.sidebar.caption(
    "Portal Informasi Stunting Provinsi Lampung"
)
