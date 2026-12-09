import streamlit as st

# Pengaturan halaman
st.set_page_config(
    page_title="Stunting Map Lampung",
    page_icon="🌱",
    layout="wide"
)

# Navigasi halaman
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

# Halaman Beranda
if halaman == "Beranda":
    st.title("STUNTING MAP LAMPUNG")

    st.subheader(
        "Pemetaan dan Pusat Informasi Stunting "
        "Provinsi Lampung"
    )

    st.write(
        "Selamat datang di Stunting Map Lampung!"
    )

    st.write(
        "Website ini dikembangkan untuk menyajikan "
        "informasi stunting, data wilayah, pemetaan, "
        "serta hasil penelitian menggunakan "
        "metode K-Means Clustering."
    )

    st.info(
        "Mari mengenal kondisi stunting di "
        "Provinsi Lampung melalui data dan informasi."
    )

    st.subheader("Jelajahi Website")

    kolom1, kolom2 = st.columns(2)

    with kolom1:
        st.success("Data Stunting")
        st.write(
            "Melihat data stunting kabupaten/kota "
            "di Provinsi Lampung."
        )

        st.success("Peta Wilayah")
        st.write(
            "Melihat pemetaan wilayah berdasarkan "
            "hasil pengelompokan."
        )

    with kolom2:
        st.success("Hasil Penelitian")
        st.write(
            "Mengenal proses dan hasil "
            "K-Means Clustering."
        )

        st.success("Informasi Stunting")
        st.write(
            "Mempelajari pengertian, dampak, "
            "dan pencegahan stunting."
        )

# Halaman Data Stunting
elif halaman == "Data Stunting":
    st.title("Data Stunting Provinsi Lampung")
    st.write(
        "Halaman ini akan menampilkan data stunting "
        "15 kabupaten/kota di Provinsi Lampung."
    )
    st.warning(
        "Data penelitian akan dimasukkan setelah "
        "sumber dan angkanya diverifikasi."
    )

# Halaman Peta Wilayah
elif halaman == "Peta Wilayah":
    st.title("Peta Wilayah Rawan Stunting")
    st.write(
        "Halaman ini akan menampilkan peta "
        "hasil K-Means Clustering."
    )
    st.info("Peta akan ditambahkan pada tahap berikutnya.")

# Halaman Hasil Penelitian
elif halaman == "Hasil Penelitian":
    st.title("Hasil Penelitian")
    st.write(
        "Pengelompokan Wilayah Rawan Stunting "
        "di Provinsi Lampung Menggunakan "
        "K-Means Clustering."
    )
    st.info(
        "Hasil perhitungan dan visualisasi cluster "
        "akan ditampilkan di halaman ini."
    )

# Halaman Informasi Stunting
elif halaman == "Informasi Stunting":
    st.title("Pusat Informasi Stunting")
    st.write(
        "Halaman edukasi mengenai pengertian, "
        "faktor risiko, dampak, dan pencegahan stunting."
    )
    st.info(
        "Materi edukasi akan dilengkapi menggunakan "
        "sumber kesehatan resmi."
    )

# Bagian bawah website
st.sidebar.divider()
st.sidebar.caption("Stunting Map Lampung")
st.sidebar.caption("Informasi dan Pemetaan Stunting")
