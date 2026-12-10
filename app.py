import streamlit as st
import pandas as pd
import numpy as np
import os
import re
from datetime import date
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# =====================================
# 1. KONFIGURASI WEBSITE
# =====================================

st.set_page_config(
    page_title="Stunting Lampung",
    page_icon="🌱",
    layout="wide"
)

FILE_PENELITIAN = "data_stunting_lampung.csv"
FILE_MANUAL = "data_stunting_manual.csv"

KOLOM_MANUAL = [
    "kabupaten_kota", "tahun", "jumlah_balita",
    "jumlah_stunting", "persentase", "sumber"
]

WILAYAH = [
    "Lampung Barat", "Tanggamus", "Lampung Selatan",
    "Lampung Timur", "Lampung Tengah", "Lampung Utara",
    "Way Kanan", "Tulang Bawang", "Pesawaran",
    "Pringsewu", "Mesuji", "Tulang Bawang Barat",
    "Pesisir Barat", "Bandar Lampung", "Metro"
]

# Koordinat perkiraan pusat kabupaten/kota
KOORDINAT = {
    "Lampung Barat": (-5.04, 104.07),
    "Tanggamus": (-5.49, 104.62),
    "Lampung Selatan": (-5.74, 105.59),
    "Lampung Timur": (-5.06, 105.55),
    "Lampung Tengah": (-4.99, 105.20),
    "Lampung Utara": (-4.83, 104.88),
    "Way Kanan": (-4.47, 104.53),
    "Tulang Bawang": (-4.49, 105.23),
    "Pesawaran": (-5.38, 105.07),
    "Pringsewu": (-5.36, 104.97),
    "Mesuji": (-4.00, 105.35),
    "Tulang Bawang Barat": (-4.52, 105.11),
    "Pesisir Barat": (-5.19, 103.94),
    "Bandar Lampung": (-5.43, 105.26),
    "Metro": (-5.11, 105.31)
}

# =====================================
# 2. MEMBACA DATA PENELITIAN
# =====================================

def baca_penelitian():

    if not os.path.exists(FILE_PENELITIAN):
        return pd.DataFrame()

    df = pd.read_csv(FILE_PENELITIAN)

    if "kabupaten_kota" not in df.columns:
        return pd.DataFrame()

    daftar = []

    for kolom in df.columns:

        cocok = re.search(r"(20\d{2})_pct$", kolom)

        if cocok:

            tahun = int(cocok.group(1))

            bagian = df[
                ["kabupaten_kota", kolom]
            ].copy()

            bagian.columns = [
                "kabupaten_kota", "persentase"
            ]

            bagian["tahun"] = tahun
            bagian["jumlah_balita"] = np.nan
            bagian["jumlah_stunting"] = np.nan
            bagian["sumber"] = "Data penelitian"
            bagian["jenis_data"] = "Data penelitian"

            daftar.append(bagian)

    if not daftar:
        return pd.DataFrame()

    return pd.concat(daftar, ignore_index=True)


# =====================================
# 3. MEMBACA DATA MANUAL
# =====================================

def baca_manual():

    if not os.path.exists(FILE_MANUAL):
        return pd.DataFrame()

    try:
        return pd.read_csv(FILE_MANUAL)
    except Exception:
        return pd.DataFrame()


def semua_data():

    penelitian = baca_penelitian()
    manual = baca_manual()

    if not penelitian.empty:
        penelitian = penelitian.copy()

    if not manual.empty:
        manual = manual.copy()

    if penelitian.empty and manual.empty:
        return pd.DataFrame()

    hasil = pd.concat(
        [penelitian, manual],
        ignore_index=True
    )

    hasil["persentase"] = pd.to_numeric(
        hasil["persentase"], errors="coerce"
    )

    hasil["tahun"] = pd.to_numeric(
        hasil["tahun"], errors="coerce"
    )

    return hasil.dropna(
        subset=["kabupaten_kota", "tahun", "persentase"]
    )


# =====================================
# 4. SIDEBAR MENU
# =====================================

st.sidebar.title("🌱 STUNTING LAMPUNG")

st.sidebar.write(
    "Portal Informasi dan Pemantauan Stunting "
    "Provinsi Lampung"
)

menu = st.sidebar.radio(
    "MENU UTAMA",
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

df = semua_data()

# =====================================
# 5. BERANDA
# =====================================

if menu == "Beranda":

    st.title("🌱 STUNTING LAMPUNG")

    st.subheader(
        "Portal Informasi dan Pemantauan Stunting "
        "di Provinsi Lampung"
    )

    st.write("""
    Website ini menyediakan informasi mengenai
    kondisi stunting di kabupaten/kota Provinsi Lampung.

    Pengunjung dapat mencari data stunting, melihat
    persebaran wilayah, mempelajari hasil analisis
    K-Means, serta memperoleh informasi mengenai
    pertumbuhan dan pencegahan stunting.
    """)

    st.divider()

    if not df.empty:

        total_wilayah = df["kabupaten_kota"].nunique()

        rata_rata = df["persentase"].mean()

        tahun_terbaru = int(df["tahun"].max())

        c1, c2, c3 = st.columns(3)

        c1.metric("Wilayah Terdata", total_wilayah)

        c2.metric(
            "Rata-rata Persentase",
            f"{rata_rata:.2f}%"
        )

        c3.metric("Tahun Terbaru", tahun_terbaru)

        st.subheader("Grafik Data Stunting")

        grafik = df.groupby(
            "tahun"
        )["persentase"].mean()

        st.line_chart(grafik)

    else:

        st.info(
            "Belum ada data yang tersedia."
        )

    st.divider()

    st.subheader("Tujuan Website")

    st.write("""
    1. Menyediakan informasi stunting di Provinsi Lampung.
    2. Menampilkan data berdasarkan kabupaten/kota.
    3. Mengelompokkan wilayah menggunakan metode K-Means.
    4. Memberikan informasi dan edukasi kepada masyarakat.
    """)

# =====================================
# 6. INPUT DATA ADMIN
# =====================================

elif menu == "Data Stunting":

    st.title("📊 Input Data Stunting")

    st.write(
        "Admin dapat menambahkan data secara manual."
    )

    # Pengamanan halaman admin menggunakan Secrets
    password_admin = st.secrets.get(
        "ADMIN_PASSWORD", ""
    )

    if not password_admin:

        st.warning(
            "Halaman admin belum diaktifkan. "
            "Atur ADMIN_PASSWORD melalui pengaturan "
            "Secrets di Streamlit Cloud terlebih dahulu."
        )

    else:

        password = st.text_input(
            "Masukkan Password Admin",
            type="password"
        )

        if password != password_admin:

            st.info(
                "Masukkan password admin untuk membuka "
                "formulir input data."
            )

        else:

            st.success("Akses admin berhasil.")

            jenis_input = st.radio(
                "Pilih Jenis Input Data",
                [
                    "Persentase Stunting",
                    "Jumlah Balita dan Balita Stunting"
                ]
            )

            with st.form("form_input"):

                wilayah = st.selectbox(
                    "Kabupaten/Kota",
                    WILAYAH
                )

                tahun = st.number_input(
                    "Tahun Data",
                    min_value=2000,
                    max_value=2100,
                    value=2025,
                    step=1
                )

                if jenis_input == "Persentase Stunting":

                    persentase = st.number_input(
                        "Persentase Stunting (%)",
                        min_value=0.0,
                        max_value=100.0,
                        value=0.0,
                        step=0.1
                    )

                    jumlah_balita = None
                    jumlah_stunting = None

                else:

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

                    persentase = (
                        jumlah_stunting / jumlah_balita * 100
                    )

                    st.info(
                        f"Persentase otomatis: "
                        f"{persentase:.2f}%"
                    )

                sumber = st.text_input(
                    "Sumber Data",
                    placeholder="Contoh: BPS atau Dinas Kesehatan"
                )

                simpan = st.form_submit_button(
                    "💾 SIMPAN DATA",
                    use_container_width=True
                )

                if simpan:

                    if not sumber.strip():

                        st.error("Sumber data wajib diisi.")

                    elif (
                        jumlah_stunting is not None
                        and jumlah_stunting > jumlah_balita
                    ):

                        st.error(
                            "Jumlah balita stunting tidak "
                            "boleh melebihi jumlah balita."
                        )

                    elif (
                        jenis_input == "Persentase Stunting"
                        and persentase <= 0
                    ):

                        st.error(
                            "Masukkan persentase yang valid."
                        )

                    else:

                        data_baru = pd.DataFrame([{
                            "kabupaten_kota": wilayah,
                            "tahun": int(tahun),
                            "jumlah_balita": jumlah_balita,
                            "jumlah_stunting": jumlah_stunting,
                            "persentase": round(
                                persentase, 2
                            ),
                            "sumber": sumber,
                            "jenis_data": "Data manual"
                        }])

                        lama = baca_manual()

                        gabungan = pd.concat(
                            [lama, data_baru],
                            ignore_index=True
                        )

                        gabungan.to_csv(
                            FILE_MANUAL,
                            index=False
                        )

                        st.success(
                            "Data berhasil ditambahkan!"
                        )

                        st.rerun()

            st.divider()

            st.subheader("Data Manual yang Tersimpan")

            manual = baca_manual()

            if not manual.empty:

                st.dataframe(
                    manual,
                    use_container_width=True
                )

                st.download_button(
                    "⬇️ Download Backup CSV",
                    manual.to_csv(
                        index=False
                    ).encode("utf-8"),
                    "backup_data_stunting.csv",
                    "text/csv"
                )

            else:

                st.info("Belum ada data manual.")

# =====================================
# 7. PENCARIAN DATA
# =====================================

elif menu == "Pencarian Data":

    st.title("🔎 Pencarian Data Stunting")

    if df.empty:

        st.info("Belum tersedia data.")

    else:

        cari = st.text_input(
            "Masukkan nama kabupaten/kota"
        )

        tahun_pilih = st.selectbox(
            "Pilih Tahun",
            ["Semua"] + sorted(
                df["tahun"].astype(int).unique().tolist()
            )
        )

        hasil = df.copy()

        if cari:

            hasil = hasil[
                hasil["kabupaten_kota"].str.contains(
                    cari,
                    case=False,
                    na=False
                )
            ]

        if tahun_pilih != "Semua":

            hasil = hasil[
                hasil["tahun"] == tahun_pilih
            ]

        st.subheader("Hasil Pencarian")

        st.dataframe(
            hasil,
            use_container_width=True
        )

        st.write(
            f"Jumlah data ditemukan: {len(hasil)}"
        )

# =====================================
# 8. PETA WILAYAH
# =====================================

elif menu == "Peta Wilayah":

    st.title("🗺️ Peta Sebaran Stunting Lampung")

    if df.empty:

        st.info("Belum ada data wilayah.")

    else:

        tahun_peta = st.selectbox(
            "Pilih Tahun",
            sorted(df["tahun"].astype(int).unique())
        )

        peta = df[
            df["tahun"] == tahun_peta
        ].copy()

        peta = peta.drop_duplicates(
            subset=["kabupaten_kota"],
            keep="last"
        )

        peta["latitude"] = peta[
            "kabupaten_kota"
        ].map(
            lambda x: KOORDINAT.get(x, (np.nan, np.nan))[0]
        )

        peta["longitude"] = peta[
            "kabupaten_kota"
        ].map(
            lambda x: KOORDINAT.get(x, (np.nan, np.nan))[1]
        )

        peta = peta.dropna(
            subset=["latitude", "longitude"]
        )

        if not peta.empty:

            st.map(
                peta,
                latitude="latitude",
                longitude="longitude"
            )

            st.dataframe(
                peta[
                    [
                        "kabupaten_kota",
                        "tahun",
                        "persentase"
                    ]
                ],
                use_container_width=True
            )

            st.caption(
                "Titik menunjukkan perkiraan pusat wilayah, "
                "bukan batas administrasi atau peta choropleth."
            )

        else:

            st.warning(
                "Koordinat wilayah belum tersedia."
            )

# =====================================
# 9. ANALISIS K-MEANS
# =====================================

elif menu == "Hasil K-Means":

    st.title("📈 Hasil Pengelompokan K-Means")

    st.write(
        "Pengelompokan wilayah berdasarkan persentase "
        "stunting yang tersedia."
    )

    if df.empty:

        st.info("Masukkan data terlebih dahulu.")

    else:

        tahun_kmeans = st.selectbox(
            "Pilih Tahun Analisis",
            sorted(df["tahun"].astype(int).unique())
        )

        data = df[
            df["tahun"] == tahun_kmeans
        ].copy()

        data = data.dropna(
            subset=["persentase"]
        )

        data = data.drop_duplicates(
            subset=["kabupaten_kota"],
            keep="last"
        )

        if len(data) < 3:

            st.warning(
                "Minimal diperlukan 3 wilayah untuk "
                "membentuk 3 cluster."
            )

        else:

            X = data[["persentase"]].values

            scaler = StandardScaler()

            X_scaled = scaler.fit_transform(X)

            model = KMeans(
                n_clusters=3,
                random_state=42,
                n_init=10
            )

            data["cluster"] = model.fit_predict(
                X_scaled
            )

            rata_cluster = data.groupby(
                "cluster"
            )["persentase"].mean().sort_values()

            label = {
                cluster: nama
                for cluster, nama in zip(
                    rata_cluster.index,
                    [
                        "Rendah",
                        "Sedang",
                        "Tinggi"
                    ]
                )
            }

            data["kategori"] = data[
                "cluster"
            ].map(label)

            st.subheader("Hasil Pengelompokan")

            st.dataframe(
                data[
                    [
                        "kabupaten_kota",
                        "persentase",
                        "kategori"
                    ]
                ].sort_values("persentase"),
                use_container_width=True
            )

            st.subheader("Jumlah Wilayah")

            st.bar_chart(
                data["kategori"].value_counts()
            )

            st.caption(
                "Analisis awal ini menggunakan satu variabel, "
                "yaitu persentase stunting. Hasil cluster "
                "bukan kategori resmi WHO atau pemerintah."
            )

# =====================================
# 10. KALKULATOR PERTUMBUHAN
# =====================================

elif menu == "Kalkulator Pertumbuhan":

    st.title("🧮 Kalkulator Pertumbuhan Anak")

    st.write(
        "Masukkan data pengukuran anak untuk "
        "memperoleh hasil perhitungan dasar."
    )

    jenis_kelamin = st.selectbox(
        "Jenis Kelamin",
        ["Laki-laki", "Perempuan"]
    )

    lahir = st.date_input(
        "Tanggal Lahir",
        value=date(2024, 1, 1),
        max_value=date.today()
    )

    ukur = st.date_input(
        "Tanggal Pengukuran",
        value=date.today(),
        min_value=lahir
    )

    berat = st.number_input(
        "Berat Badan (kg)",
        min_value=0.1,
        value=10.0
    )

    tinggi = st.number_input(
        "Tinggi/Panjang Badan (cm)",
        min_value=1.0,
        value=80.0
    )

    if st.button("Hitung"):

        umur_hari = (ukur - lahir).days

        umur_bulan = umur_hari / 30.4375

        imt = berat / ((tinggi / 100) ** 2)

        st.success("Perhitungan selesai.")

        st.metric(
            "Umur Anak",
            f"{umur_bulan:.1f} bulan"
        )

        st.metric(
            "Indeks Massa Tubuh",
            f"{imt:.2f}"
        )

        st.warning(
            "Hasil ini hanya perhitungan umur dan IMT. "
            "Penilaian status pertumbuhan memerlukan "
            "standar antropometri WHO dan perhitungan "
            "z-score berdasarkan umur serta jenis kelamin. "
            "Hasil ini bukan diagnosis medis."
        )

# =====================================
# 11. INFORMASI STUNTING
# =====================================

elif menu == "Informasi Stunting":

    st.title("📚 Informasi dan Edukasi Stunting")

    st.write("""
    Stunting merupakan gangguan pertumbuhan dan
    perkembangan anak akibat kekurangan gizi kronis
    dan infeksi berulang.
    """)

    with st.expander("Penyebab Stunting"):

        st.write("""
        - Kekurangan asupan gizi dalam jangka panjang.
        - Kurangnya pengetahuan tentang gizi.
        - Infeksi berulang pada anak.
        - Sanitasi dan akses air bersih yang kurang baik.
        """)

    with st.expander("Pencegahan Stunting"):

        st.write("""
        - Memenuhi kebutuhan gizi ibu hamil.
        - Memberikan ASI eksklusif selama 6 bulan.
        - Memberikan MPASI bergizi seimbang.
        - Memantau pertumbuhan anak secara rutin.
        - Menjaga kebersihan lingkungan.
        """)

    with st.expander("Tindak Lanjut"):

        st.write("""
        Lakukan pemeriksaan pertumbuhan anak secara
        berkala melalui posyandu atau fasilitas kesehatan.
        Konsultasikan hasil pengukuran kepada tenaga
        kesehatan jika ditemukan masalah pertumbuhan.
        """)

    st.subheader("Sumber Informasi")

    st.write("""
    - World Health Organization (WHO)
    - Kementerian Kesehatan Republik Indonesia
    - Badan Pusat Statistik (BPS)
    """)

# =====================================
# 12. FOOTER
# =====================================

st.sidebar.divider()

st.sidebar.caption(
    "Stunting Map Lampung"
)

st.sidebar.caption(
    "Portal Informasi Stunting Provinsi Lampung"
)
