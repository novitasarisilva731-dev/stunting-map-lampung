import hmac
import os
import re
from datetime import date

import altair as alt
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# =====================================
# 1. KONFIGURASI
# =====================================
st.set_page_config(page_title="Stunting Lampung", page_icon="🌱", layout="wide")

FILE_PENELITIAN = "data_stunting_lampung.csv"
FILE_MANUAL = "data_stunting_manual.csv"
FILE_WHO = "who_tbu_lms.csv"  # opsional: kolom jenis_kelamin, bulan, L, M, S

KOLOM_MANUAL = [
    "kabupaten_kota", "tahun", "jumlah_balita",
    "jumlah_stunting", "persentase", "sumber",
]
TARGET_NASIONAL = 14.0  # target prevalensi stunting nasional (%)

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
            b = df[["kabupaten_kota", kolom]].copy()
            b.columns = ["kabupaten_kota", "persentase"]
            b["tahun"] = int(cocok.group(1))
            b["jumlah_balita"] = np.nan
            b["jumlah_stunting"] = np.nan
            b["sumber"] = "Data penelitian"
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


def ambil_password():
    try:
        pw = st.secrets.get("ADMIN_PASSWORD", "")
    except Exception:
        pw = ""
    return pw or os.environ.get("ADMIN_PASSWORD", "")


def hitung_zscore(sex, bulan, tinggi):
    """Z-score TB/U dari tabel LMS WHO (jika file tersedia)."""
    if not os.path.exists(FILE_WHO):
        return None
    try:
        t = pd.read_csv(FILE_WHO)
        baris = t[(t["jenis_kelamin"] == sex) & (t["bulan"] == int(round(bulan)))]
        if baris.empty:
            return None
        L, M, S = (float(baris.iloc[0][c]) for c in ("L", "M", "S"))
        if L == 0:
            return float(np.log(tinggi / M) / S)
        return float(((tinggi / M) ** L - 1) / (L * S))
    except Exception:
        return None


def status_tbu(z):
    if z < -3:
        return "Sangat pendek (severely stunted)", "error"
    if z < -2:
        return "Pendek (stunted)", "warning"
    if z <= 3:
        return "Normal", "success"
    return "Tinggi", "info"


# =====================================
# 3. SIDEBAR
# =====================================
st.sidebar.title("🌱 STUNTING LAMPUNG")
st.sidebar.caption("Portal Informasi dan Pemantauan Stunting Provinsi Lampung")

menu = st.sidebar.radio(
    "MENU UTAMA",
    [
        "Beranda", "Data Stunting", "Peta Wilayah", "Hasil K-Means",
        "Kalkulator Pertumbuhan", "Informasi Stunting", "Admin",
    ],
)

df = muat_data(mtime(FILE_PENELITIAN), mtime(FILE_MANUAL))

# =====================================
# 4. BERANDA
# =====================================
if menu == "Beranda":
    st.markdown(
        """<div class="hero"><h1>🌱 STUNTING LAMPUNG</h1>
        <p>Portal informasi dan pemantauan stunting di kabupaten/kota Provinsi Lampung:
        data, peta sebaran, pengelompokan K-Means, dan edukasi.</p></div>""",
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
        c2.metric(f"Rata-rata {terbaru}", f"{rata_now:.2f}%", delta, delta_color="inverse")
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
            st.caption(f"Garis putus-putus merah: target nasional {TARGET_NASIONAL:.0f}%.")

        with kanan:
            st.subheader("Tren Rata-rata Provinsi")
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

    st.divider()
    st.subheader("Tujuan Website")
    st.write(
        "1. Menyediakan informasi stunting di Provinsi Lampung.\n"
        "2. Menampilkan data berdasarkan kabupaten/kota.\n"
        "3. Mengelompokkan wilayah menggunakan metode K-Means.\n"
        "4. Memberikan informasi dan edukasi kepada masyarakat."
    )

# =====================================
# 5. DATA STUNTING (PUBLIK)
# =====================================
elif menu == "Data Stunting":
    st.title("📊 Data Stunting")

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
elif menu == "Peta Wilayah":
    st.title("🗺️ Peta Sebaran Stunting Lampung")

    if df.empty:
        st.info("Belum ada data wilayah.")
    else:
        tahun_peta = st.selectbox("Pilih Tahun", sorted(df["tahun"].unique(), reverse=True))
        peta = df[df["tahun"] == tahun_peta].copy()
        peta["latitude"] = peta["kabupaten_kota"].map(lambda x: KOORDINAT.get(x, (np.nan, np.nan))[0])
        peta["longitude"] = peta["kabupaten_kota"].map(lambda x: KOORDINAT.get(x, (np.nan, np.nan))[1])
        peta = peta.dropna(subset=["latitude", "longitude"])

        if peta.empty:
            st.warning("Koordinat wilayah belum tersedia.")
        else:
            peta["warna"] = peta["persentase"].map(warna_titik)
            peta["radius"] = 6000 + peta["persentase"] * 700
            peta["label"] = peta["persentase"].map(lambda v: f"{v:.2f}%")

            layer = pdk.Layer(
                "ScatterplotLayer",
                data=peta[["kabupaten_kota", "label", "kategori_who", "latitude", "longitude", "warna", "radius"]],
                get_position="[longitude, latitude]",
                get_fill_color="warna",
                get_radius="radius",
                pickable=True,
            )
            st.pydeck_chart(
                pdk.Deck(
                    layers=[layer],
                    initial_view_state=pdk.ViewState(latitude=-4.9, longitude=105.1, zoom=7.2),
                    tooltip={"text": "{kabupaten_kota}\nStunting: {label}\nKategori WHO: {kategori_who}"},
                ),
                use_container_width=True,
            )
            st.markdown(
                "🟢 < 10% &nbsp; 🟡 10–<20% &nbsp; 🟠 20–<30% &nbsp; 🔴 ≥ 30% "
                "&nbsp;(ukuran titik mengikuti besar persentase)"
            )
            st.dataframe(
                peta[["kabupaten_kota", "tahun", "persentase", "kategori_who"]].sort_values("persentase", ascending=False),
                use_container_width=True, hide_index=True,
            )
            st.caption("Titik menunjukkan perkiraan pusat wilayah, bukan batas administrasi atau peta choropleth.")

# =====================================
# 7. K-MEANS
# =====================================
elif menu == "Hasil K-Means":
    st.title("📈 Hasil Pengelompokan K-Means")
    st.write("Pengelompokan wilayah berdasarkan persentase stunting pada tahun yang dipilih.")

    if df.empty:
        st.info("Masukkan data terlebih dahulu.")
    else:
        c1, c2 = st.columns(2)
        tahun_k = c1.selectbox("Tahun Analisis", sorted(df["tahun"].unique(), reverse=True))
        k = c2.select_slider("Jumlah cluster (k)", options=[2, 3, 4], value=3)

        data = df[df["tahun"] == tahun_k].copy()

        if len(data) < k or data["persentase"].nunique() < k:
            st.warning(f"Data tidak cukup untuk membentuk {k} cluster (butuh minimal {k} wilayah dengan nilai berbeda).")
        else:
            X = data[["persentase"]].values  # 1 variabel: penskalaan tidak mengubah hasil
            model = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X)
            data["cluster"] = model.labels_

            urut = data.groupby("cluster")["persentase"].mean().sort_values().index
            nama = {2: ["Rendah", "Tinggi"], 3: ["Rendah", "Sedang", "Tinggi"],
                    4: ["Rendah", "Sedang", "Tinggi", "Sangat tinggi"]}[k]
            data["kategori"] = data["cluster"].map(dict(zip(urut, nama)))

            sil = silhouette_score(X, model.labels_)
            m1, m2, m3 = st.columns(3)
            m1.metric("Jumlah wilayah", len(data))
            m2.metric("Silhouette score", f"{sil:.2f}", help="Makin mendekati 1 berarti cluster makin terpisah jelas.")
            m3.metric("Inertia (SSE)", f"{model.inertia_:.1f}")

            warna_kat = alt.Scale(domain=nama, range=["#2ea043", "#f0be00", "#f07800", "#d72828"][: len(nama)] if k == 4
                                  else (["#2ea043", "#d72828"] if k == 2 else ["#2ea043", "#f0be00", "#d72828"]))

            kiri, kanan = st.columns([3, 2])
            with kiri:
                st.subheader("Sebaran Wilayah")
                ch = (
                    alt.Chart(data)
                    .mark_bar(cornerRadiusEnd=4)
                    .encode(
                        x=alt.X("persentase:Q", title="Persentase (%)"),
                        y=alt.Y("kabupaten_kota:N", sort="-x", title=None),
                        color=alt.Color("kategori:N", scale=warna_kat, title="Cluster"),
                        tooltip=["kabupaten_kota", "persentase", "kategori"],
                    )
                )
                st.altair_chart(ch, use_container_width=True)
            with kanan:
                st.subheader("Ringkasan Cluster")
                ring = (
                    data.groupby("kategori")["persentase"]
                    .agg(Jumlah="count", Rata_rata="mean", Min="min", Maks="max")
                    .round(2).reindex(nama)
                )
                st.dataframe(ring, use_container_width=True)

            st.subheader("Daftar Wilayah per Cluster")
            st.dataframe(
                data[["kabupaten_kota", "persentase", "kategori"]].sort_values("persentase", ascending=False),
                use_container_width=True, hide_index=True,
            )

            with st.expander("Bantu pilih k: perbandingan silhouette"):
                baris = []
                for kk in (2, 3, 4):
                    if len(data) > kk and data["persentase"].nunique() >= kk:
                        mm = KMeans(n_clusters=kk, random_state=42, n_init=10).fit(X)
                        baris.append({"k": kk, "silhouette": round(silhouette_score(X, mm.labels_), 3),
                                      "inertia": round(mm.inertia_, 2)})
                st.dataframe(pd.DataFrame(baris), hide_index=True)

            st.caption(
                "Analisis ini memakai satu variabel (persentase stunting). Label cluster bersifat relatif "
                "terhadap data tahun terpilih dan bukan kategori resmi WHO atau pemerintah."
            )

# =====================================
# 8. KALKULATOR PERTUMBUHAN
# =====================================
elif menu == "Kalkulator Pertumbuhan":
    st.title("🧮 Kalkulator Pertumbuhan Anak")
    st.write("Hitung umur, IMT, dan (jika tabel WHO tersedia) z-score tinggi/panjang badan menurut umur (TB/U).")

    with st.form("form_kalkulator"):
        a, b = st.columns(2)
        sex = a.selectbox("Jenis Kelamin", ["Laki-laki", "Perempuan"])
        lahir = b.date_input("Tanggal Lahir", value=date(2024, 1, 1), max_value=date.today())
        c, d = st.columns(2)
        ukur = c.date_input("Tanggal Pengukuran", value=date.today(), max_value=date.today())
        berat = d.number_input("Berat Badan (kg)", min_value=0.5, max_value=40.0, value=10.0, step=0.1)
        tinggi = st.number_input("Tinggi/Panjang Badan (cm)", min_value=30.0, max_value=130.0, value=80.0, step=0.1)
        hitung = st.form_submit_button("Hitung", use_container_width=True)

    if hitung:
        if ukur < lahir:
            st.error("Tanggal pengukuran tidak boleh sebelum tanggal lahir.")
        else:
            umur_bulan = (ukur - lahir).days / 30.4375
            imt = berat / ((tinggi / 100) ** 2)

            m1, m2 = st.columns(2)
            m1.metric("Umur Anak", f"{umur_bulan:.1f} bulan")
            m2.metric("Indeks Massa Tubuh", f"{imt:.2f}")

            if umur_bulan > 60:
                st.warning("Standar WHO TB/U pada kalkulator ini untuk anak 0–60 bulan.")
            else:
                z = hitung_zscore(sex, umur_bulan, tinggi)
                if z is None:
                    st.info(
                        f"Z-score TB/U belum dapat dihitung karena file `{FILE_WHO}` (tabel LMS WHO) belum ada. "
                        "Unggah file tersebut dengan kolom: jenis_kelamin, bulan, L, M, S."
                    )
                else:
                    label, tipe = status_tbu(z)
                    st.metric("Z-score TB/U", f"{z:.2f}")
                    getattr(st, tipe)(f"Status tinggi menurut umur: **{label}**")

            st.caption(
                "Anak < 24 bulan sebaiknya diukur berbaring (panjang badan). Hasil ini bukan diagnosis medis; "
                "konsultasikan dengan tenaga kesehatan atau posyandu."
            )

# =====================================
# 9. INFORMASI
# =====================================
elif menu == "Informasi Stunting":
    st.title("📚 Informasi dan Edukasi Stunting")
    st.write(
        "Stunting adalah gangguan pertumbuhan dan perkembangan anak akibat kekurangan gizi kronis "
        "dan infeksi berulang, ditandai tinggi/panjang badan di bawah standar menurut umur (z-score TB/U < -2 SD)."
    )

    with st.expander("Penyebab Stunting", expanded=True):
        st.markdown(
            "- Kekurangan asupan gizi jangka panjang.\n- Kurangnya pengetahuan tentang gizi.\n"
            "- Infeksi berulang pada anak.\n- Sanitasi dan akses air bersih yang kurang baik."
        )
    with st.expander("Pencegahan Stunting"):
        st.markdown(
            "- Memenuhi kebutuhan gizi ibu hamil.\n- ASI eksklusif selama 6 bulan.\n"
            "- MPASI bergizi seimbang.\n- Memantau pertumbuhan anak rutin.\n- Menjaga kebersihan lingkungan."
        )
    with st.expander("Tindak Lanjut"):
        st.write(
            "Lakukan pemeriksaan pertumbuhan anak berkala di posyandu atau fasilitas kesehatan, "
            "dan konsultasikan hasil pengukuran kepada tenaga kesehatan jika ditemukan masalah."
        )
    st.subheader("Sumber Informasi")
    st.markdown("- World Health Organization (WHO)\n- Kementerian Kesehatan RI\n- Badan Pusat Statistik (BPS)")

# =====================================
# 10. ADMIN
# =====================================
elif menu == "Admin":
    st.title("🔐 Admin: Kelola Data")
    password_admin = ambil_password()

    if not password_admin:
        st.warning(
            "Halaman admin belum aktif. Atur `ADMIN_PASSWORD` di Secrets "
            "(Streamlit Cloud) atau variabel lingkungan."
        )
    else:
        if not st.session_state.get("admin_ok"):
            pw = st.text_input("Password Admin", type="password")
            if st.button("Masuk"):
                if hmac.compare_digest(pw.encode(), password_admin.encode()):
                    st.session_state["admin_ok"] = True
                    st.rerun()
                else:
                    st.error("Password salah.")
        else:
            if st.sidebar.button("Keluar dari admin"):
                st.session_state["admin_ok"] = False
                st.rerun()

            tab_tambah, tab_kelola = st.tabs(["➕ Tambah Data", "🗂️ Kelola Data"])

            with tab_tambah:
                jenis = st.radio(
                    "Jenis input", ["Persentase Stunting", "Jumlah Balita dan Balita Stunting"], horizontal=True
                )
                with st.form("form_input", clear_on_submit=True):
                    a, b = st.columns(2)
                    wilayah = a.selectbox("Kabupaten/Kota", WILAYAH)
                    tahun = b.number_input("Tahun Data", 2000, 2100, date.today().year, 1)

                    if jenis == "Persentase Stunting":
                        persen_input = st.number_input("Persentase Stunting (%)", 0.0, 100.0, 0.0, 0.1)
                        jml_balita = jml_stunting = None
                    else:
                        c, d = st.columns(2)
                        jml_balita = c.number_input("Jumlah Balita", min_value=1, step=1)
                        jml_stunting = d.number_input("Jumlah Balita Stunting", min_value=0, step=1)
                        persen_input = None
                        st.caption("Persentase dihitung otomatis saat disimpan.")

                    sumber = st.text_input("Sumber Data", placeholder="Contoh: BPS atau Dinas Kesehatan")
                    simpan = st.form_submit_button("💾 SIMPAN DATA", use_container_width=True)

                if simpan:
                    persen = persen_input if jenis == "Persentase Stunting" else (
                        jml_stunting / jml_balita * 100
                    )
                    lama = baca_manual()
                    ada = (
                        not lama.empty
                        and ((lama["kabupaten_kota"] == wilayah) & (lama["tahun"] == int(tahun))).any()
                    )
                    if not sumber.strip():
                        st.error("Sumber data wajib diisi.")
                    elif jml_stunting is not None and jml_stunting > jml_balita:
                        st.error("Balita stunting tidak boleh melebihi jumlah balita.")
                    elif persen <= 0:
                        st.error("Masukkan persentase yang valid (> 0).")
                    elif ada:
                        st.error(f"Data {wilayah} tahun {int(tahun)} sudah ada. Hapus dulu di tab Kelola Data.")
                    else:
                        baru = pd.DataFrame([{
                            "kabupaten_kota": wilayah, "tahun": int(tahun),
                            "jumlah_balita": jml_balita, "jumlah_stunting": jml_stunting,
                            "persentase": round(persen, 2), "sumber": sumber.strip(),
                        }])
                        pd.concat([lama, baru], ignore_index=True).to_csv(FILE_MANUAL, index=False)
                        muat_data.clear()
                        st.success(f"Data tersimpan ({persen:.2f}%).")
                        st.rerun()

            with tab_kelola:
                manual = baca_manual()
                if manual.empty:
                    st.info("Belum ada data manual.")
                else:
                    st.dataframe(manual, use_container_width=True)
                    hapus = st.multiselect(
                        "Pilih baris yang akan dihapus (nomor indeks)", manual.index.tolist()
                    )
                    if hapus and st.button("🗑️ Hapus baris terpilih"):
                        manual.drop(index=hapus).to_csv(FILE_MANUAL, index=False)
                        muat_data.clear()
                        st.rerun()
                    st.download_button(
                        "⬇️ Download Backup CSV", manual.to_csv(index=False).encode("utf-8"),
                        "backup_data_stunting.csv", "text/csv",
                    )
                    st.caption(
                        "Penyimpanan file di Streamlit Cloud bersifat sementara dan bisa hilang saat aplikasi "
                        "restart. Unduh backup secara rutin."
                    )

# =====================================
# 11. FOOTER
# =====================================
st.sidebar.divider()
st.sidebar.caption("Portal Informasi Stunting Provinsi Lampung")
