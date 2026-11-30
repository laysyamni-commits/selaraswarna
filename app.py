"""
SelarasWarna
Sistem Penunjang Keputusan pemilihan warna hijab berdasarkan undertone kulit
atau seasonal color, dengan metode TOPSIS (Technique for Order Preference by
Similarity to Ideal Solution) dan pembobotan Rank Order Centroid (ROC).

Disusun oleh: Laysya Amani Fatihah (Mahae), NPM 10123607, Kelas 4KA31
Mata kuliah: Sistem Penunjang Keputusan, Universitas Gunadarma

Cara menjalankan:
    python -m pip install -r requirements.txt
    python -m streamlit run app.py
"""

import inspect
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------- konfigurasi

APP_DIR = Path(__file__).parent
DATA_FILE = APP_DIR / "data_warna.csv"

KRITERIA = {
    "C1": "Kecocokan undertone",
    "C2": "Kesesuaian kedalaman dan kontras",
    "C3": "Kemudahan dipadukan",
}

# Skor C2 menurut preferensi kontras dan kelas kedalaman warna.
SKOR_C2 = {
    "Lembut": {"Terang": 5, "Sedang": 4, "Gelap": 2},
    "Seimbang": {"Terang": 4, "Sedang": 5, "Gelap": 4},
    "Tegas": {"Terang": 2, "Sedang": 4, "Gelap": 5},
}

# Kuesioner undertone. Setiap jawaban memberi 1 poin untuk warm atau cool.
KUESIONER = [
    {
        "label": "1. Warna urat nadi di pergelangan tanganmu",
        "pilihan": {
            "Kehijauan": "warm",
            "Kebiruan atau keunguan": "cool",
            "Campuran, sulit dipastikan": "netral",
        },
    },
    {
        "label": "2. Perhiasan yang lebih cocok di kulitmu",
        "pilihan": {
            "Emas": "warm",
            "Perak": "cool",
            "Keduanya sama saja": "netral",
        },
    },
    {
        "label": "3. Saat kain putih didekatkan ke wajah, kulitmu tampak",
        "pilihan": {
            "Kekuningan atau hangat": "warm",
            "Kemerahan muda atau sejuk": "cool",
            "Tidak ada perubahan jelas": "netral",
        },
    },
]

st.set_page_config(
    page_title="SelarasWarna",
    page_icon="◍",
    layout="centered",
    initial_sidebar_state="collapsed",
)


# ------------------------------------------------------------------- fungsi

def lebar_penuh(fungsi) -> dict:
    """Pilih argumen lebar penuh yang dikenal versi Streamlit yang terpasang."""
    try:
        parameter = inspect.signature(fungsi).parameters
    except (TypeError, ValueError):
        return {}
    if "width" in parameter:
        return {"width": "stretch"}
    if "use_container_width" in parameter:
        return {"use_container_width": True}
    return {}


LEBAR_GRAFIK = lebar_penuh(st.altair_chart)
LEBAR_TABEL = lebar_penuh(st.dataframe)

KODE_KRITERIA = ("C1", "C2", "C3")


@st.cache_data
def muat_data(path: Path) -> pd.DataFrame:
    """Baca data alternatif warna dari berkas CSV."""
    return pd.read_csv(path)


def bobot_roc(n: int) -> list[float]:
    """Hitung bobot Rank Order Centroid untuk n kriteria terurut."""
    return [sum(1 / i for i in range(j, n + 1)) / n for j in range(1, n + 1)]


def tentukan_undertone(jawaban: list[str]) -> tuple[str, int, int]:
    """Tentukan undertone dari jawaban kuesioner. Poin terbanyak menang."""
    warm = jawaban.count("warm")
    cool = jawaban.count("cool")
    if warm > cool:
        return "Warm", warm, cool
    if cool > warm:
        return "Cool", warm, cool
    return "Neutral", warm, cool


MUSIM = ["Spring", "Summer", "Autumn", "Winter"]


def tentukan_musim(undertone: str, terang: bool) -> str:
    """Tentukan seasonal color dari undertone dan kedalaman warna alami.

    Musim adalah undertone (warm atau cool) digabung sumbu terang atau gelap.
    Warm + terang = Spring, Warm + gelap = Autumn, Cool + terang = Summer,
    Cool + gelap = Winter. Undertone Neutral dipetakan ke musim lembut:
    terang ke Summer, gelap ke Autumn.
    """
    if undertone == "Warm":
        return "Spring" if terang else "Autumn"
    if undertone == "Cool":
        return "Summer" if terang else "Winter"
    return "Summer" if terang else "Autumn"


def hitung_topsis(df: pd.DataFrame, c1_kolom: str, kontras: str,
                  bobot: list[float]) -> tuple[pd.DataFrame, dict]:
    """Jalankan metode TOPSIS. Semua kriteria berjenis benefit.

    Langkah: normalisasi vektor, pembobotan, solusi ideal positif dan negatif,
    jarak ke kedua solusi, lalu nilai kedekatan V. c1_kolom memilih dasar skor
    C1: kolom undertone (c1_warm, c1_cool, c1_neutral) atau kolom seasonal
    color (c1_spring, c1_summer, c1_autumn, c1_winter).
    """
    hasil = df.copy()
    hasil["C1"] = hasil[c1_kolom]
    hasil["C2"] = hasil["kedalaman"].map(SKOR_C2[kontras])
    hasil["C3"] = hasil["c3"]

    pembagi, a_plus, a_min = {}, {}, {}
    for i, k in enumerate(KODE_KRITERIA):
        pembagi[k] = (hasil[k] ** 2).sum() ** 0.5          # akar jumlah kuadrat
        hasil["r_" + k] = hasil[k] / pembagi[k]            # normalisasi vektor
        hasil["y_" + k] = bobot[i] * hasil["r_" + k]       # matriks terbobot
        a_plus[k] = hasil["y_" + k].max()                  # benefit: ideal = maks
        a_min[k] = hasil["y_" + k].min()

    jarak_plus = sum((hasil["y_" + k] - a_plus[k]) ** 2 for k in KODE_KRITERIA) ** 0.5
    jarak_min = sum((hasil["y_" + k] - a_min[k]) ** 2 for k in KODE_KRITERIA) ** 0.5
    hasil["D_plus"] = jarak_plus
    hasil["D_min"] = jarak_min
    hasil["V"] = jarak_min / (jarak_plus + jarak_min)
    hasil["peringkat"] = hasil["V"].rank(ascending=False, method="min").astype(int)

    info = {"pembagi": pembagi, "a_plus": a_plus, "a_min": a_min}
    return hasil.sort_values(["peringkat", "kode"]).reset_index(drop=True), info


def fmt(x: float, digit: int = 4) -> str:
    """Tulis angka dengan koma desimal, seperti di makalah."""
    return f"{x:.{digit}f}".replace(".", ",")


df_warna = muat_data(DATA_FILE)

# ================================================================ antarmuka
#
# Tampilan dibuat bertahap (wizard) untuk pengguna awam:
#   0 = beranda, 1 = warna kulit, 2 = gaya warna, 3 = prioritas, 4 = hasil.
# Jawaban disimpan di st.session_state["jawab"], jadi tidak hilang saat
# pengguna maju atau mundur langkah.

S = st.session_state
S.setdefault("langkah", 0)
S.setdefault("mode", "cepat")
S.setdefault("jawab", {})
J = S["jawab"]

NAMA_UNDERTONE = {
    "Warm": "Warm (hangat)",
    "Cool": "Cool (sejuk)",
    "Neutral": "Neutral (netral)",
}
ARTI_UNDERTONE = {
    "Warm": "Kulitmu punya rona kekuningan atau keemasan.",
    "Cool": "Kulitmu punya rona kemerahan atau kebiruan.",
    "Neutral": "Kulitmu punya campuran rona hangat dan sejuk.",
}
ARTI_MUSIM = {
    "Spring": "rona hangat dengan warna alami yang terang",
    "Summer": "rona sejuk dengan warna alami yang terang dan lembut",
    "Autumn": "rona hangat dengan warna alami yang gelap",
    "Winter": "rona sejuk dengan warna alami yang gelap dan kontras",
}
GAYA = {
    "Lembut": ("Lembut", "Warna muda dan kalem.", "Terang"),
    "Seimbang": ("Seimbang", "Tidak terlalu muda, tidak terlalu gelap.", "Sedang"),
    "Tegas": ("Tegas", "Warna gelap dan pekat yang menonjol.", "Gelap"),
}
LANGKAH = ["Warna kulit", "Gaya warna", "Prioritas", "Hasil"]


def pindah(ke: int) -> None:
    """Pindah ke langkah lain. Dipakai sebagai on_click tombol."""
    S["langkah"] = ke


def mulai(mode: str) -> None:
    """Mulai tes baru dengan mode cepat (undertone) atau lengkap (seasonal)."""
    S["mode"] = mode
    S["jawab"] = {}
    S["langkah"] = 1


def nama_kriteria(seasonal: bool) -> dict:
    """Nama kriteria dalam bahasa sehari-hari."""
    return {
        "C1": "Cocok dengan musim warnamu" if seasonal else "Cocok dengan warna kulit",
        "C2": "Sesuai gaya warna pilihanmu",
        "C3": "Mudah dipadukan dengan baju",
    }


def penanda_langkah(aktif: int) -> None:
    """Tampilkan posisi pengguna: langkah ke berapa dari berapa.

    Di layar sempit nama langkah disembunyikan dari bar, dan diganti satu
    baris teks "Langkah x dari y" agar tidak terpotong.
    """
    butir = []
    for i, nama in enumerate(LANGKAH, start=1):
        kelas = "on" if i == aktif else ("done" if i < aktif else "")
        tanda = "✓" if i < aktif else str(i)
        butir.append(f'<li class="{kelas}"><span>{tanda}</span>'
                     f'<em>{nama}</em></li>')
    st.markdown(
        f'<ol class="sw-steps" aria-label="Langkah {aktif} dari {len(LANGKAH)}">'
        f'{"".join(butir)}</ol>'
        f'<p class="sw-steps-label">Langkah {aktif} dari {len(LANGKAH)}: '
        f'<b>{LANGKAH[aktif - 1]}</b></p>',
        unsafe_allow_html=True)


def navigasi(key: str):
    """Wadah tombol navigasi yang tetap berdampingan di layar ponsel."""
    return st.container(key=f"nav-{key}")


def kepala(aktif: int, judul: str, sub: str) -> None:
    st.markdown('<p class="sw-brand">SelarasWarna</p>', unsafe_allow_html=True)
    penanda_langkah(aktif)
    st.markdown(f'<h1 class="sw-h1">{judul}</h1><p class="sw-sub">{sub}</p>',
                unsafe_allow_html=True)


def strip_warna(df: pd.DataFrame) -> str:
    kotak = "".join(f'<i style="background:{h}"></i>' for h in df["hex"])
    return f'<div class="sw-strip">{kotak}</div>'


def grid_kartu(df: pd.DataFrame, kelas: str = "") -> str:
    """Kartu warna dalam grid CSS: 2 kolom di ponsel, melebar di layar besar."""
    isi = "".join(
        f'<div class="sw-card"><div class="sw-card-swatch" '
        f'style="background:{item["hex"]}"><span class="sw-rank">'
        f'#{item["peringkat"]}</span></div><div class="sw-card-body">'
        f'<p class="sw-card-name">{item["warna"]}</p><p class="sw-card-v">'
        f'Skor {round(item["V"] * 100)} dari 100</p></div></div>'
        for _, item in df.iterrows()
    )
    return f'<div class="sw-grid {kelas}">{isi}</div>'


def hitung_profil() -> dict:
    """Ubah jawaban yang tersimpan menjadi profil dan bobot."""
    seasonal = S["mode"] == "lengkap"
    kode_jawab = [KUESIONER[i]["pilihan"][J[f"q{i}"]] for i in range(len(KUESIONER))]
    undertone, poin_warm, poin_cool = tentukan_undertone(kode_jawab)
    profil = {"seasonal": seasonal, "undertone": undertone,
              "poin_warm": poin_warm, "poin_cool": poin_cool,
              "kontras": J.get("kontras", "Seimbang")}
    if seasonal:
        terang = J["kedalaman"].startswith("Terang")
        musim = J.get("musim_manual") or tentukan_musim(undertone, terang)
        profil.update(terang=terang, musim=musim, c1_kolom=f"c1_{musim.lower()}")
    else:
        profil.update(terang=None, musim=None, c1_kolom=f"c1_{undertone.lower()}")

    if J.get("manual"):
        persen = [J.get("p1", 61), J.get("p2", 28), J.get("p3", 11)]
        profil["bobot_valid"] = sum(persen) == 100
        profil["bobot"] = [p / 100 for p in persen]
    else:
        utama = J.get("utama", "C1")
        kedua = J.get("kedua", "C2")
        sisa = [k for k in KODE_KRITERIA if k not in (utama, kedua)][0]
        peta = dict(zip([utama, kedua, sisa], bobot_roc(3)))
        profil["bobot_valid"] = True
        profil["urutan"] = f"{utama} > {kedua} > {sisa}"
        profil["bobot"] = [peta["C1"], peta["C2"], peta["C3"]]
    return profil


CSS_BARU = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #FBF9FA;
    --surface: #FFFFFF;
    --ink: #2B2130;
    --muted: #675C6B;
    --line: #EAE1E7;
    --primary: #7A2E5E;
    --primary-soft: #F5E9F0;
    --ok: #2F6B4F;
}
/*
 * Mobile first: aturan dasar di bawah ini untuk layar ponsel (mulai 320px).
 * Layar lebih besar ditambah lewat @media (min-width: ...) di bagian akhir:
 *   640px  = tablet / ponsel landscape (juga batas kolom Streamlit menumpuk)
 *   960px  = laptop dan desktop
 */
html { -webkit-text-size-adjust: 100%; text-size-adjust: 100%; }
.stApp { background: var(--bg); }
html, body, .stApp, .stMarkdown, p, li, label, div, button, input {
    font-family: 'Plus Jakarta Sans', system-ui, sans-serif;
}
.stApp, .stMarkdown p, label, li { color: var(--ink); }
#MainMenu, footer, header[data-testid="stHeader"],
[data-testid="stSidebarCollapsedControl"] { display: none !important; }
h1, h2, h3, .sw-h1, .sw-hero-title, .sw-brand, .sw-result-name {
    font-family: 'Plus Jakarta Sans', system-ui, sans-serif !important; }
.block-container {
    max-width: 780px;
    padding-top: 1.25rem !important;
    padding-left: max(1rem, env(safe-area-inset-left)) !important;
    padding-right: max(1rem, env(safe-area-inset-right)) !important;
    padding-bottom: calc(3rem + env(safe-area-inset-bottom)) !important;
}
.stMarkdown, .sw-result-name, .sw-card-name { overflow-wrap: anywhere; }

.sw-brand { font-weight: 800; font-size: 1rem; color: var(--primary) !important;
    margin: 0 0 .9rem 0 !important; letter-spacing: -0.01em; }

/* penanda langkah: di ponsel hanya angka, nama langkah aktif di bawahnya */
.sw-steps { display: flex; gap: .35rem; list-style: none; padding: 0; margin: 0 0 .5rem 0; }
.sw-steps li { flex: 1; font-size: .82rem; color: var(--muted); display: flex;
    align-items: center; gap: .45rem; padding-top: .5rem; min-width: 0;
    border-top: 3px solid var(--line); margin: 0; }
.sw-steps li em { display: none; font-style: normal; white-space: nowrap;
    overflow: hidden; text-overflow: ellipsis; }
.sw-steps li span { width: 1.5rem; height: 1.5rem; border-radius: 50%;
    display: inline-flex; align-items: center; justify-content: center;
    font-size: .74rem; font-weight: 700; background: var(--line); color: var(--muted); flex: none; }
.sw-steps li.on { color: var(--ink); font-weight: 700; border-top-color: var(--primary); }
.sw-steps li.on span { background: var(--primary); color: #fff; }
.sw-steps li.done { border-top-color: var(--primary); }
.sw-steps li.done span { background: var(--primary-soft); color: var(--primary); }
.sw-steps-label { font-size: .85rem !important; color: var(--muted) !important; margin: 0 0 1.2rem 0 !important; }
.sw-steps-label b { color: var(--ink); }

.sw-h1 { font-size: 1.5rem !important; font-weight: 800 !important; line-height: 1.2 !important;
    letter-spacing: -0.02em; margin: 0 0 .4rem 0 !important; padding: 0 !important; color: var(--ink); }
.sw-sub { color: var(--muted) !important; font-size: 1rem; line-height: 1.55; margin: 0 0 1.2rem 0 !important; }
.sw-h2 { font-size: 1.1rem; font-weight: 700; margin: 1.6rem 0 .7rem 0; color: var(--ink); }
.sw-small { color: var(--muted) !important; font-size: .88rem !important; line-height: 1.6 !important; }

/* beranda */
.sw-hero-title { font-size: 1.95rem !important; font-weight: 800 !important; line-height: 1.12 !important;
    letter-spacing: -0.03em; margin: .3rem 0 .8rem 0 !important; color: var(--ink); }
.sw-hero-title em { font-style: normal; color: var(--primary); }
.sw-palette { display: flex; height: 48px; border-radius: 12px; overflow: hidden; margin: 1.2rem 0 1.5rem 0; }
.sw-palette i { flex: 1; }
.sw-howto { display: grid; grid-template-columns: 1fr; gap: .6rem; margin: 0 0 1.5rem 0; }
.sw-howto > div { background: var(--surface); border: 1px solid var(--line); border-radius: 12px; padding: .8rem 1rem; }
.sw-howto b { display: block; font-size: .95rem; margin-bottom: .2rem; }
.sw-howto p { margin: 0; font-size: .88rem; color: var(--muted) !important; line-height: 1.5; }

/* kartu dan kontainer (st.container dengan key berawalan "kartu-") */
[class*="st-key-kartu-"] { background: var(--surface); border-radius: 14px !important;
    border-color: var(--line) !important; }
.sw-q { font-weight: 700; font-size: 1rem; margin: 0 0 .15rem 0; }
.sw-qnum { font-size: .8rem; color: var(--primary) !important; font-weight: 600; margin: 0 0 .2rem 0; }
.sw-strip { display: flex; height: 40px; border-radius: 10px; overflow: hidden; margin: .2rem 0 .6rem 0; }
.sw-strip i { flex: 1; }

/* pilihan gaya warna: satu kolom di ponsel */
.sw-gaya { display: grid; grid-template-columns: 1fr; gap: .6rem; margin: 0 0 1rem 0; }
.sw-gaya > div { background: var(--surface); border: 1px solid var(--line); border-radius: 12px; padding: .8rem 1rem; }
.sw-gaya p { margin: 0 !important; }

/* pilihan radio: area sentuh minimal 44px */
[data-testid="stRadio"] label[data-baseweb="radio"] { min-height: 44px; align-items: center;
    margin-bottom: 0; padding: .15rem 0; }
[data-testid="stRadio"] [role="radiogroup"] { gap: 0 1rem; flex-wrap: wrap; }
/* input 16px agar Safari iOS tidak memperbesar halaman saat diketuk */
input, select, textarea, [data-baseweb="select"] * { font-size: 16px !important; }
[data-testid="stSlider"] { padding: 0 .4rem; }

/* tombol */
.stButton button, .stDownloadButton button { border-radius: 10px; font-weight: 600;
    padding: .6rem 1rem; min-height: 3rem; font-size: 1rem; touch-action: manipulation; }
.stButton button[kind="primary"] { background: var(--primary); border-color: var(--primary); color: #fff; }
.stButton button[kind="primary"]:hover { background: #63244C; border-color: #63244C; color: #fff; }
.stButton button[kind="primary"]:disabled { background: #D9C9D3; border-color: #D9C9D3; color: #fff; }
.stButton button[kind="secondary"], .stDownloadButton button { background: var(--surface);
    border: 1px solid var(--line); color: var(--ink); }
.stButton button:focus-visible, .stDownloadButton button:focus-visible { outline: 3px solid #C98DB4; outline-offset: 2px; }

/* tombol Kembali / Lanjut tetap berdampingan walau layar sempit */
[class*="st-key-nav-"] [data-testid="stHorizontalBlock"] { flex-wrap: nowrap !important; gap: .6rem; }
[class*="st-key-nav-"] [data-testid="stColumn"] { min-width: 0 !important; width: auto !important; flex: 1 1 0 !important; }
[class*="st-key-nav-"] { margin-top: .6rem; }

/* hasil: warna di atas, keterangan di bawah */
.sw-result { display: flex; flex-direction: column; background: var(--surface); border: 1px solid var(--line);
    border-radius: 16px; overflow: hidden; margin-bottom: 1rem; }
.sw-result-swatch { width: 100%; min-height: 140px; }
.sw-result-body { flex: 1; padding: 1.1rem 1.15rem 1.2rem; }
.sw-result-tag { display: inline-block; background: var(--primary-soft); color: var(--primary);
    font-weight: 700; font-size: .8rem; padding: .25rem .65rem; border-radius: 99px; margin: 0 0 .7rem 0; }
.sw-result-name { font-size: 2rem !important; font-weight: 800 !important; line-height: 1.08 !important;
    letter-spacing: -0.025em; margin: 0 0 .8rem 0 !important; color: var(--ink); }
.sw-meter { height: 10px; background: var(--line); border-radius: 99px; overflow: hidden; margin: .35rem 0 .3rem 0; }
.sw-meter i { display: block; height: 100%; background: var(--primary); border-radius: 99px; }
.sw-score { font-size: .9rem !important; color: var(--muted) !important; margin: 0 0 1rem 0 !important; }
.sw-score b { font-size: 1.5rem; color: var(--ink); font-weight: 800; }
.sw-why { margin: 0 !important; padding: 0 !important; list-style: none; }
.sw-why li { font-size: .9rem !important; line-height: 1.5; padding: .4rem 0 !important; margin: 0 !important;
    border-top: 1px solid var(--line); color: var(--ink); }

/* grid kartu warna: 2 kolom di ponsel */
.sw-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .6rem; margin: 0 0 1rem 0; }
.sw-card { background: var(--surface); border: 1px solid var(--line); border-radius: 12px; overflow: hidden; }
.sw-card-swatch { height: 72px; position: relative; }
.sw-rank { position: absolute; top: .4rem; left: .4rem; background: rgba(255,255,255,.94);
    color: var(--ink); font-weight: 800; font-size: .78rem; padding: .12rem .45rem; border-radius: 99px; }
.sw-card-body { padding: .55rem .65rem .65rem; }
.sw-card-name { font-size: .9rem !important; font-weight: 700 !important; margin: 0 !important; line-height: 1.25 !important; }
.sw-card-v { font-size: .8rem !important; color: var(--muted) !important; margin: .15rem 0 0 0 !important; }

[data-testid="stExpander"] details { border-radius: 12px; border-color: var(--line); background: var(--surface); }
[data-testid="stExpander"] summary { min-height: 44px; }
[data-testid="stExpander"] summary p { font-weight: 600; }
/* rumus dan tabel lebar bisa digeser, tidak merusak tata letak */
.katex-display { overflow-x: auto; overflow-y: hidden; padding: .3rem 0; }
[data-testid="stDataFrame"], [data-testid="stVegaLiteChart"] { max-width: 100%; overflow-x: auto; }

/* ---------------------------------------------- tablet, mulai 640px */
@media (min-width: 640px) {
    .block-container { padding-top: 2rem !important;
        padding-left: 1.5rem !important; padding-right: 1.5rem !important; }
    .sw-brand { font-size: 1.05rem; margin-bottom: 1.1rem !important; }
    .sw-steps { gap: .4rem; margin-bottom: 1.8rem; }
    .sw-steps li em { display: inline; }
    .sw-steps-label { display: none; }
    .sw-h1 { font-size: 1.85rem !important; }
    .sw-sub { margin-bottom: 1.4rem !important; }
    .sw-h2 { font-size: 1.15rem; margin-top: 2rem; }
    .sw-hero-title { font-size: 2.4rem !important; }
    .sw-palette { height: 64px; border-radius: 14px; margin: 1.6rem 0 2rem 0; }
    .sw-howto { grid-template-columns: repeat(3, 1fr); gap: .8rem; }
    .sw-gaya { grid-template-columns: repeat(3, 1fr); gap: .8rem; }
    .sw-strip { height: 46px; }
    .sw-result { flex-direction: row; border-radius: 18px; }
    .sw-result-swatch { width: 40%; min-height: 260px; }
    .sw-result-body { padding: 1.5rem 1.6rem; }
    .sw-result-name { font-size: 2.3rem !important; }
    .sw-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); gap: .8rem; }
    .sw-grid.sw-grid-4 { grid-template-columns: repeat(4, minmax(0, 1fr)); }
    .sw-card-swatch { height: 82px; }
}

/* ---------------------------------------------- desktop, mulai 960px */
@media (min-width: 960px) {
    .block-container { padding-top: 2.4rem !important; }
    .sw-hero-title { font-size: 2.6rem !important; }
    .sw-result-swatch { width: 42%; min-height: 280px; }
    .sw-result-body { padding: 1.6rem 1.7rem; }
    .sw-result-name { font-size: 2.6rem !important; }
    .sw-grid.sw-grid-5 { grid-template-columns: repeat(5, minmax(0, 1fr)); }
}

/* hormati pengguna yang mengurangi animasi */
@media (prefers-reduced-motion: reduce) {
    * { transition: none !important; animation: none !important; scroll-behavior: auto !important; }
}
</style>
"""
st.markdown(CSS_BARU, unsafe_allow_html=True)

langkah = S["langkah"]

# ------------------------------------------------------------------ beranda
if langkah == 0:
    st.markdown('<p class="sw-brand">SelarasWarna</p>', unsafe_allow_html=True)
    st.markdown(
        '<h1 class="sw-hero-title">Cari warna hijab yang <em>paling cocok</em> '
        'dengan kulitmu.</h1>'
        '<p class="sw-sub">Jawab beberapa pertanyaan singkat tentang warna kulitmu. '
        f'Aplikasi akan mengurutkan {len(df_warna)} warna hijab dari yang paling '
        'cocok sampai yang paling kurang cocok.</p>',
        unsafe_allow_html=True,
    )
    palet = "".join(f'<i style="background:{h}"></i>' for h in df_warna["hex"])
    st.markdown(f'<div class="sw-palette">{palet}</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sw-howto">'
        '<div><b>1. Warna kulit</b><p>Jawab 3 pertanyaan tentang kulitmu.</p></div>'
        '<div><b>2. Gaya warna</b><p>Pilih warna muda, sedang, atau gelap.</p></div>'
        '<div><b>3. Prioritas</b><p>Pilih hal yang paling penting buatmu.</p></div>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.markdown('<p class="sw-h2">Pilih jenis tes</p>', unsafe_allow_html=True)
    k1, k2 = st.columns(2)
    with k1.container(border=True, key="kartu-cepat"):
        st.markdown('<p class="sw-q">Tes cepat</p><p class="sw-small">'
                    '3 pertanyaan, sekitar 1 menit. Hasil berdasarkan '
                    '<b>undertone</b> (rona kulit).</p>', unsafe_allow_html=True)
        st.button("Mulai tes cepat", type="primary", on_click=mulai,
                  args=("cepat",), key="b_cepat", **lebar_penuh(st.button))
    with k2.container(border=True, key="kartu-lengkap"):
        st.markdown('<p class="sw-q">Tes lengkap</p><p class="sw-small">'
                    '4 pertanyaan, sekitar 2 menit. Hasil berdasarkan '
                    '<b>seasonal color</b> (musim warna).</p>', unsafe_allow_html=True)
        st.button("Mulai tes lengkap", on_click=mulai, args=("lengkap",),
                  key="b_lengkap", **lebar_penuh(st.button))
    st.markdown(
        '<p class="sw-small" style="margin-top:1.4rem">Belum yakin? Pilih tes '
        'cepat. Kamu bisa kembali dan mengganti jenis tes kapan saja.</p>',
        unsafe_allow_html=True,
    )

# ------------------------------------------------------- langkah 1: kulit
elif langkah == 1:
    seasonal = S["mode"] == "lengkap"
    jumlah = len(KUESIONER) + (1 if seasonal else 0)
    kepala(1, "Kenali warna kulitmu",
           f"Jawab {jumlah} pertanyaan di bawah. Lihat kulitmu di bawah cahaya "
           "alami, misalnya dekat jendela pada siang hari.")

    bantuan = [
        "Lihat urat di bagian dalam pergelangan tangan.",
        "Bayangkan atau coba kalung atau cincin emas dan perak.",
        "Dekatkan kain atau kertas putih ke wajah, lalu lihat di cermin.",
    ]
    for i, soal in enumerate(KUESIONER):
        pilihan = list(soal["pilihan"].keys())
        teks = soal["label"].split(". ", 1)[1]
        with st.container(border=True, key=f"kartu-q{i}"):
            st.markdown(f'<p class="sw-qnum">Pertanyaan {i + 1} dari {jumlah}</p>'
                        f'<p class="sw-q">{teks}</p>', unsafe_allow_html=True)
            tersimpan = J.get(f"q{i}")
            J[f"q{i}"] = st.radio(
                teks, pilihan, key=f"w_q{i}", label_visibility="collapsed",
                index=pilihan.index(tersimpan) if tersimpan in pilihan else None,
                help=bantuan[i],
            )

    if seasonal:
        opsi = ["Terang atau lembut", "Gelap atau kontras tinggi"]
        with st.container(border=True, key="kartu-kedalaman"):
            st.markdown(f'<p class="sw-qnum">Pertanyaan {jumlah} dari {jumlah}</p>'
                        '<p class="sw-q">Warna rambut, mata, dan kulitmu '
                        'cenderung</p>', unsafe_allow_html=True)
            tersimpan = J.get("kedalaman")
            J["kedalaman"] = st.radio(
                "Warna alami", opsi, key="w_kedalaman", label_visibility="collapsed",
                index=opsi.index(tersimpan) if tersimpan in opsi else None,
                help="Contoh terang: rambut cokelat muda dan kulit cerah. "
                     "Contoh gelap: rambut hitam pekat dan mata gelap.",
            )

    wajib = [f"q{i}" for i in range(len(KUESIONER))] + (["kedalaman"] if seasonal else [])
    belum = [k for k in wajib if not J.get(k)]

    if belum:
        st.info(f"Masih ada {len(belum)} pertanyaan yang belum dijawab. "
                "Jawab semua pertanyaan untuk lanjut.")
    else:
        p = hitung_profil()
        if seasonal:
            musim_auto = tentukan_musim(p["undertone"], p["terang"])
            st.success(f"Musim warnamu: **{p['musim']}**. Artinya kamu punya "
                       f"{ARTI_MUSIM[p['musim']]}.")
            with st.expander("Saya sudah tahu musim warna saya (opsional)"):
                pilih_musim = st.selectbox(
                    "Pilih musim warnamu", MUSIM, key="w_musim",
                    index=MUSIM.index(J.get("musim_manual") or musim_auto),
                )
                J["musim_manual"] = pilih_musim if pilih_musim != musim_auto else None
        else:
            st.success(f"Undertone kamu: **{NAMA_UNDERTONE[p['undertone']]}**. "
                       f"{ARTI_UNDERTONE[p['undertone']]}")

    with navigasi("1"):
        a, b = st.columns(2)
        a.button("Kembali", on_click=pindah, args=(0,), key="k1", **lebar_penuh(st.button))
        b.button("Lanjut", type="primary", on_click=pindah, args=(2,), key="l1",
                 disabled=bool(belum), **lebar_penuh(st.button))

# ------------------------------------------------------- langkah 2: gaya
elif langkah == 2:
    kepala(2, "Pilih gaya warna yang kamu suka",
           "Gaya ini menentukan seberapa muda atau gelap warna hijab yang "
           "disarankan. Kalau ragu, pilih Seimbang.")
    st.markdown(
        '<div class="sw-gaya">'
        + "".join(f'<div><p class="sw-q">{nama}</p>'
                  + strip_warna(df_warna[df_warna.kedalaman == kelas])
                  + f'<p class="sw-small">{arti}</p></div>'
                  for nama, arti, kelas in GAYA.values())
        + '</div>', unsafe_allow_html=True)

    pilihan = list(GAYA.keys())
    J["kontras"] = st.radio(
        "Gaya warna pilihanmu", pilihan, horizontal=True, key="w_kontras",
        index=pilihan.index(J.get("kontras", "Seimbang")),
    )
    st.success(f"Kamu memilih gaya **{J['kontras']}**.")

    with navigasi("2"):
        a, b = st.columns(2)
        a.button("Kembali", on_click=pindah, args=(1,), key="k2", **lebar_penuh(st.button))
        b.button("Lanjut", type="primary", on_click=pindah, args=(3,), key="l2",
                 **lebar_penuh(st.button))

# --------------------------------------------------- langkah 3: prioritas
elif langkah == 3:
    seasonal = S["mode"] == "lengkap"
    NK = nama_kriteria(seasonal)
    kepala(3, "Apa yang paling penting buat kamu?",
           "Pilihanmu menentukan bobot setiap pertimbangan. Kalau ragu, "
           "biarkan pilihan yang sudah ada.")

    manual = S.get("w_manual", J.get("manual", False))
    J["manual"] = manual
    if not manual:
        kode = list(KODE_KRITERIA)
        with st.container(border=True, key="kartu-utama"):
            st.markdown('<p class="sw-qnum">Prioritas pertama</p>'
                        '<p class="sw-q">Hal yang paling penting</p>',
                        unsafe_allow_html=True)
            utama = st.radio(
                "Prioritas pertama", kode, key="w_utama", label_visibility="collapsed",
                index=kode.index(J.get("utama", "C1")), format_func=NK.get,
            )
        if J.get("utama") != utama:
            J["kedua"] = None
        J["utama"] = utama
        sisa = [k for k in kode if k != utama]
        with st.container(border=True, key="kartu-kedua"):
            st.markdown('<p class="sw-qnum">Prioritas kedua</p>'
                        '<p class="sw-q">Lalu, hal yang penting kedua</p>',
                        unsafe_allow_html=True)
            kedua_awal = J.get("kedua") if J.get("kedua") in sisa else sisa[0]
            J["kedua"] = st.radio(
                "Prioritas kedua", sisa, key=f"w_kedua_{utama}", label_visibility="collapsed",
                index=sisa.index(kedua_awal), format_func=NK.get,
            )
        p = hitung_profil()
        urut = p["urutan"].split(" > ")
        persen = dict(zip(KODE_KRITERIA, p["bobot"]))
        st.markdown(
            '<p class="sw-small">Bobot yang dipakai: '
            + "; ".join(f"{NK[k].lower()} {round(persen[k] * 100)}%" for k in urut)
            + ".</p>", unsafe_allow_html=True)
        valid = True
    else:
        st.markdown('<p class="sw-small">Geser setiap pertimbangan. Jumlah '
                    'ketiganya harus 100%.</p>', unsafe_allow_html=True)
        J["p1"] = st.slider(f"{NK['C1']} (%)", 0, 100, J.get("p1", 61), key="w_p1")
        J["p2"] = st.slider(f"{NK['C2']} (%)", 0, 100, J.get("p2", 28), key="w_p2")
        J["p3"] = st.slider(f"{NK['C3']} (%)", 0, 100, J.get("p3", 11), key="w_p3")
        total = J["p1"] + J["p2"] + J["p3"]
        valid = total == 100
        if valid:
            st.success("Total bobot 100%. Bobot sudah benar.")
        else:
            selisih = 100 - total
            arah = f"Tambah {selisih}%" if selisih > 0 else f"Kurangi {-selisih}%"
            st.error(f"Total bobot {total}%, harus tepat 100%. {arah} lagi "
                     "untuk lanjut.")

    st.toggle("Atur persentase sendiri (untuk pengguna mahir)",
              value=manual, key="w_manual")

    with navigasi("3"):
        a, b = st.columns(2)
        a.button("Kembali", on_click=pindah, args=(2,), key="k3", **lebar_penuh(st.button))
        b.button("Lihat hasil", type="primary", on_click=pindah, args=(4,), key="l3",
                 disabled=not valid, **lebar_penuh(st.button))

# ------------------------------------------------------------ langkah 4: hasil
else:
    p = hitung_profil()
    if not p["bobot_valid"]:
        S["langkah"] = 3
        st.rerun()
    seasonal = p["seasonal"]
    NK = nama_kriteria(seasonal)
    bobot = p["bobot"]
    hasil, info = hitung_topsis(df_warna, p["c1_kolom"], p["kontras"], bobot)
    teratas = hasil.iloc[0]

    if seasonal:
        profil_teks = f"musim warna {p['musim']}"
    else:
        profil_teks = f"undertone {NAMA_UNDERTONE[p['undertone']]}"
    kepala(4, "Ini warna hijab yang cocok untukmu",
           f"Hasil untuk {profil_teks} dengan gaya {p['kontras']}.")

    skor = round(teratas["V"] * 100)
    alasan = [
        f"{NK['C1']}: skor {int(teratas['C1'])} dari 5",
        f"{NK['C2']}: skor {int(teratas['C2'])} dari 5",
        f"{NK['C3']}: skor {int(teratas['C3'])} dari 5",
    ]
    st.markdown(
        f"""
        <div class="sw-result">
          <div class="sw-result-swatch" style="background:{teratas['hex']}"></div>
          <div class="sw-result-body">
            <span class="sw-result-tag">Paling cocok</span>
            <p class="sw-result-name">{teratas['warna']}</p>
            <div class="sw-meter"><i style="width:{skor}%"></i></div>
            <p class="sw-score"><b>{skor}</b> dari 100 skor kecocokan
               (nilai V = {fmt(teratas['V'])})</p>
            <ul class="sw-why">{''.join(f'<li>{x}</li>' for x in alasan)}</ul>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<p class="sw-h2">Pilihan lain yang juga cocok</p>',
                unsafe_allow_html=True)

    st.markdown(grid_kartu(hasil.iloc[1:5], "sw-grid-4"), unsafe_allow_html=True)

    with st.expander(f"Lihat urutan lengkap {len(hasil)} warna"):
        st.markdown(grid_kartu(hasil, "sw-grid-5"), unsafe_allow_html=True)
        grafik_df = hasil.assign(label=hasil["warna"])
        grafik = (
            alt.Chart(grafik_df)
            .mark_bar(height=14, cornerRadiusEnd=3)
            .encode(
                x=alt.X("V:Q", title="Nilai kedekatan V (0 sampai 1)",
                        scale=alt.Scale(domain=[0, 1])),
                y=alt.Y("label:N", title=None, sort=list(grafik_df["label"])),
                color=alt.Color("hex:N", scale=None, legend=None),
                tooltip=[alt.Tooltip("warna:N", title="Warna"),
                         alt.Tooltip("V:Q", title="Nilai V", format=".4f"),
                         alt.Tooltip("peringkat:Q", title="Peringkat")],
            )
            .properties(height=420)
            .configure_view(strokeWidth=0)
            .configure_axis(labelColor="#2B2130", titleColor="#675C6B",
                            domainColor="#EAE1E7", tickColor="#EAE1E7",
                            gridColor="#EAE1E7", labelFont="Plus Jakarta Sans",
                            titleFont="Plus Jakarta Sans")
        )
        st.altair_chart(grafik, **LEBAR_GRAFIK)

    with st.expander("Detail perhitungan TOPSIS (untuk penilai)"):
        if seasonal:
            st.markdown(
                f"**Profil.** Undertone dari kuesioner: {p['undertone']} "
                f"({p['poin_warm']} poin warm, {p['poin_cool']} poin cool). Warna "
                f"alami {'terang' if p['terang'] else 'gelap'}, sehingga musim "
                f"{p['musim']}. Skor C1 memakai kolom `{p['c1_kolom']}`.")
        else:
            st.markdown(
                f"**Profil.** Kuesioner memberi {p['poin_warm']} poin warm dan "
                f"{p['poin_cool']} poin cool, sehingga undertone {p['undertone']}. "
                f"Skor C1 memakai kolom `{p['c1_kolom']}`.")
        st.markdown(
            f"**Kriteria.** C1 = {NK['C1'].lower()}, C2 = {NK['C2'].lower()}, "
            f"C3 = {NK['C3'].lower()}. Semua kriteria berjenis benefit.")
        if p.get("urutan"):
            st.markdown(f"**Bobot ROC** dengan urutan {p['urutan']}: C1 = "
                        f"{fmt(bobot[0])}, C2 = {fmt(bobot[1])}, C3 = {fmt(bobot[2])}.")
        else:
            st.markdown(f"**Bobot manual:** C1 = {fmt(bobot[0])}, C2 = "
                        f"{fmt(bobot[1])}, C3 = {fmt(bobot[2])}.")
        st.latex(r"r_{ij} = \frac{x_{ij}}{\sqrt{\sum_{i=1}^{m} x_{ij}^{2}}} "
                 r"\qquad y_{ij} = w_j\, r_{ij}")
        st.latex(r"D_i^{+} = \sqrt{\sum_{j} (y_{ij}-y_j^{+})^{2}} \qquad "
                 r"D_i^{-} = \sqrt{\sum_{j} (y_{ij}-y_j^{-})^{2}} \qquad "
                 r"V_i = \frac{D_i^{-}}{D_i^{+}+D_i^{-}}")

        st.markdown("**1. Matriks keputusan**")
        st.dataframe(
            hasil[["kode", "warna", "kedalaman", "C1", "C2", "C3"]]
            .rename(columns={"kode": "Kode", "warna": "Warna", "kedalaman": "Kedalaman"}),
            hide_index=True, height=420, **LEBAR_TABEL)

        st.markdown(
            f"**2. Matriks ternormalisasi (r).** Pembagi akar jumlah kuadrat: "
            f"C1 = {fmt(info['pembagi']['C1'])}, C2 = {fmt(info['pembagi']['C2'])}, "
            f"C3 = {fmt(info['pembagi']['C3'])}.")
        st.dataframe(
            hasil[["kode", "warna", "r_C1", "r_C2", "r_C3"]].round(4)
            .rename(columns={"kode": "Kode", "warna": "Warna", "r_C1": "r1",
                             "r_C2": "r2", "r_C3": "r3"}),
            hide_index=True, height=420, **LEBAR_TABEL)

        st.markdown("**3. Matriks terbobot (y) dan solusi ideal**")
        st.dataframe(
            hasil[["kode", "warna", "y_C1", "y_C2", "y_C3"]].round(4)
            .rename(columns={"kode": "Kode", "warna": "Warna", "y_C1": "y1",
                             "y_C2": "y2", "y_C3": "y3"}),
            hide_index=True, height=420, **LEBAR_TABEL)
        st.dataframe(pd.DataFrame({
            "Solusi": ["A+ (ideal positif)", "A- (ideal negatif)"],
            "y1 (C1)": [fmt(info["a_plus"]["C1"]), fmt(info["a_min"]["C1"])],
            "y2 (C2)": [fmt(info["a_plus"]["C2"]), fmt(info["a_min"]["C2"])],
            "y3 (C3)": [fmt(info["a_plus"]["C3"]), fmt(info["a_min"]["C3"])],
        }), hide_index=True, **LEBAR_TABEL)

        st.markdown("**4. Jarak ke solusi ideal dan nilai kedekatan**")
        st.dataframe(
            hasil[["kode", "warna", "D_plus", "D_min", "V", "peringkat"]].round(4)
            .rename(columns={"kode": "Kode", "warna": "Warna", "D_plus": "D+",
                             "D_min": "D-", "peringkat": "Peringkat"}),
            hide_index=True, height=420, **LEBAR_TABEL)
        st.markdown(
            f"**Contoh {teratas['kode']} ({teratas['warna']}).** "
            f"V = {fmt(teratas['D_min'])} / ({fmt(teratas['D_plus'])} + "
            f"{fmt(teratas['D_min'])}) = {fmt(teratas['V'])}.")

    unduh = hasil[["peringkat", "kode", "warna", "hex", "kedalaman", "C1", "C2",
                   "C3", "r_C1", "r_C2", "r_C3", "y_C1", "y_C2", "y_C3",
                   "D_plus", "D_min", "V"]].round(4)
    st.markdown('<p class="sw-h2">Selanjutnya</p>', unsafe_allow_html=True)
    a, b, c = st.columns(3)
    a.button("Ubah jawaban", on_click=pindah, args=(1,), key="k4",
             **lebar_penuh(st.button))
    b.button("Mulai dari awal", on_click=pindah, args=(0,), key="awal",
             **lebar_penuh(st.button))
    c.download_button("Unduh hasil (CSV)", unduh.to_csv(index=False).encode("utf-8"),
                      file_name=f"selaraswarna_{p['undertone'].lower()}_{p['kontras'].lower()}.csv",
                      mime="text/csv", **lebar_penuh(st.download_button))

    st.markdown(
        '<p class="sw-small" style="margin-top:2rem">Hasil ini adalah saran '
        'berdasarkan teori warna, bukan aturan mutlak. Palet warna dari Aslan dkk. '
        '(2026), Butarbutar dkk. (2025), dan Farahat (2021). Warna di layar adalah '
        'perkiraan dan bisa sedikit berbeda dengan kain asli.</p>',
        unsafe_allow_html=True,
    )
