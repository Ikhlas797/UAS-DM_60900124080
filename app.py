import io
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

st.set_page_config(
    page_title="Health Insurance Clustering",
    page_icon="📊",
    layout="wide"
)

st.title("Health Insurance Clustering")
st.caption("Segmentasi pemegang asuransi berdasarkan karakteristik demografi, kesehatan, dan biaya asuransi.")

REQUIRED_COLUMNS = [
    "age", "sex", "bmi", "children", "smoker", "region", "charges"
]
NUMERIC_COLUMNS = ["age", "bmi", "children", "charges"]
CATEGORICAL_COLUMNS = ["sex", "smoker", "region"]


@st.cache_data
def load_csv(file_bytes):
    return pd.read_csv(io.BytesIO(file_bytes))


def clean_data(data):
    df = data.copy()
    df.columns = df.columns.str.strip().str.lower()

    missing_columns = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_columns:
        raise ValueError(
            "Kolom dataset tidak lengkap. Kolom yang tidak ditemukan: "
            + ", ".join(missing_columns)
        )

    df = df[REQUIRED_COLUMNS].copy()

    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in CATEGORICAL_COLUMNS:
        df[col] = df[col].astype("string").str.strip().str.lower()
        df[col] = df[col].replace({"": pd.NA, "nan": pd.NA})

    # Nilai numerik yang tidak masuk akal ditandai sebagai missing.
    df.loc[df["age"] <= 0, "age"] = np.nan
    df.loc[df["bmi"] <= 0, "bmi"] = np.nan
    df.loc[df["children"] < 0, "children"] = np.nan
    df.loc[df["charges"] < 0, "charges"] = np.nan

    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    duplicates_removed = before - len(df)

    # Dataset ini menggunakan kategori yang diketahui dari data Kaggle.
    valid_categories = {
        "sex": ["male", "female"],
        "smoker": ["yes", "no"],
        "region": ["southwest", "southeast", "northwest", "northeast"]
    }
    for col, valid_values in valid_categories.items():
        df.loc[~df[col].isin(valid_values), col] = pd.NA

    return df, duplicates_removed


def make_preprocessor():
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer(
        [
            ("numeric", numeric_pipeline, NUMERIC_COLUMNS),
            ("categorical", categorical_pipeline, CATEGORICAL_COLUMNS)
        ],
        sparse_threshold=0  # GMM membutuhkan matriks dense.
    )


@st.cache_resource
def train_and_compare(data_json, max_clusters):
    # JSON digunakan agar hasil training dapat di-cache secara konsisten.
    df = pd.read_json(io.StringIO(data_json), orient="records")
    X = df[REQUIRED_COLUMNS]

    preprocessor = make_preprocessor()
    X_processed = preprocessor.fit_transform(X)

    results = []
    candidates = []

    for k in range(2, max_clusters + 1):
        # K-Means
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km_labels = km.fit_predict(X_processed)
        km_score = silhouette_score(X_processed, km_labels)

        results.append({
            "Model": "K-Means",
            "Jumlah Cluster": k,
            "Silhouette Score": km_score
        })
        candidates.append({
            "name": "K-Means",
            "k": k,
            "score": km_score,
            "model": km,
            "labels": km_labels
        })

        # Gaussian Mixture Model
        gmm = GaussianMixture(
            n_components=k,
            covariance_type="diag",
            reg_covar=1e-5,
            random_state=42,
            n_init=2
        )
        gmm_labels = gmm.fit_predict(X_processed)
        if len(np.unique(gmm_labels)) < 2 or len(np.unique(gmm_labels)) >= len(gmm_labels):
            continue
        gmm_score = silhouette_score(X_processed, gmm_labels)

        results.append({
            "Model": "Gaussian Mixture",
            "Jumlah Cluster": k,
            "Silhouette Score": gmm_score
        })
        candidates.append({
            "name": "Gaussian Mixture",
            "k": k,
            "score": gmm_score,
            "model": gmm,
            "labels": gmm_labels
        })

    best = max(candidates, key=lambda item: item["score"])
    final_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("cluster_model", best["model"])
    ])

    # Simpan pipeline lengkap agar preprocessing dan model konsisten.
    bundle = {
        "pipeline": final_pipeline,
        "model_name": best["name"],
        "n_clusters": best["k"],
        "silhouette_score": best["score"],
        "features": REQUIRED_COLUMNS
    }

    return pd.DataFrame(results), best, bundle, X_processed


st.sidebar.header("Navigasi")
page = st.sidebar.radio(
    "Pilih halaman",
    ["Beranda", "Data & EDA", "Clustering & Evaluasi", "Prediksi Cluster", "Tentang Proyek"]
)

st.sidebar.markdown("---")
st.sidebar.caption("Dataset: Health Insurance Cost Prediction - Kaggle")

uploaded_file = st.sidebar.file_uploader(
    "Upload insurance.csv",
    type=["csv"],
    help="Unggah file insurance.csv dari dataset Kaggle."
)

default_path = Path("data/insurance.csv")

try:
    if uploaded_file is not None:
        raw_df = load_csv(uploaded_file.getvalue())
        source_name = uploaded_file.name
    elif default_path.exists():
        raw_df = pd.read_csv(default_path)
        source_name = str(default_path)
    else:
        raw_df = None
        source_name = None

    if raw_df is not None:
        df, duplicates_removed = clean_data(raw_df)
    else:
        df = None
        duplicates_removed = 0

except Exception as exc:
    st.error(f"Gagal membaca dataset: {exc}")
    st.stop()


if df is None:
    st.warning("Dataset belum tersedia. Letakkan insurance.csv di folder data/ atau unggah melalui sidebar.")
    st.info("Unduh dataset dari Kaggle, lalu unggah file insurance.csv.")
    st.link_button(
        "Buka Dataset Kaggle",
        "https://www.kaggle.com/datasets/annetxu/health-insurance-cost-prediction"
    )
    st.stop()

if len(df) < 3:
    st.error("Dataset harus memiliki minimal 3 baris valid untuk proses clustering.")
    st.stop()

if page == "Beranda":
    st.subheader("Dashboard Segmentasi Asuransi")
    st.write(
        "Aplikasi ini menerapkan unsupervised learning untuk menemukan pola "
        "kelompok pemegang asuransi. Model dibandingkan menggunakan Silhouette Score."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah Data", f"{len(df):,}")
    c2.metric("Jumlah Atribut", len(REQUIRED_COLUMNS))
    c3.metric("Duplikat Dihapus", f"{duplicates_removed:,}")
    c4.metric("Missing Values", f"{int(df.isna().sum().sum()):,}")

    st.markdown("### Preview Dataset")
    st.dataframe(df.head(10), use_container_width=True)

    st.markdown("### Ringkasan Statistik")
    st.dataframe(df.describe(include="all").T, use_container_width=True)

    st.markdown("### Alur Analisis")
    st.markdown("""
    1. Memuat dan memeriksa dataset.
    2. Membersihkan data duplikat dan nilai tidak valid.
    3. Melakukan preprocessing numerik dan kategorikal.
    4. Membandingkan K-Means dan Gaussian Mixture Model.
    5. Mengevaluasi model menggunakan Silhouette Score.
    6. Memilih dan menyimpan model dengan skor terbaik.
    """)

elif page == "Data & EDA":
    st.subheader("Exploratory Data Analysis (EDA)")
    st.write("Gunakan halaman ini untuk memahami distribusi dan hubungan antaratribut sebelum clustering.")

    st.markdown("### Pemeriksaan Data")
    left, right = st.columns(2)
    with left:
        st.write("**Tipe Data**")
        st.dataframe(df.dtypes.astype(str).rename("Data Type"), use_container_width=True)
    with right:
        st.write("**Missing Values per Kolom**")
        missing = df.isna().sum().rename("Missing Values").reset_index()
        missing.columns = ["Kolom", "Missing Values"]
        st.dataframe(missing, use_container_width=True)

    st.markdown("### Distribusi Atribut Numerik")
    numeric_choice = st.selectbox("Pilih atribut numerik", NUMERIC_COLUMNS)
    fig = px.histogram(
        df, x=numeric_choice, nbins=30, marginal="box",
        title=f"Distribusi {numeric_choice}"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Distribusi Atribut Kategorikal")
    category_choice = st.selectbox("Pilih atribut kategorikal", CATEGORICAL_COLUMNS)
    category_counts = (
        df[category_choice].fillna("missing")
        .value_counts().rename_axis(category_choice)
        .reset_index(name="Jumlah")
    )
    fig = px.bar(
        category_counts, x=category_choice, y="Jumlah",
        color=category_choice, title=f"Distribusi {category_choice}"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Korelasi Atribut Numerik")
    corr = df[NUMERIC_COLUMNS].corr(numeric_only=True)
    fig = px.imshow(
        corr, text_auto=".2f", aspect="auto",
        title="Correlation Heatmap", color_continuous_scale="RdBu_r"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Hubungan BMI dan Biaya Asuransi")
    fig = px.scatter(
        df, x="bmi", y="charges", color="smoker",
        hover_data=["age", "children", "region"],
        title="BMI vs Charges berdasarkan Status Merokok"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Distribusi Biaya berdasarkan Status Merokok")
    fig = px.box(df, x="smoker", y="charges", color="smoker",
                 title="Charges berdasarkan Smoker")
    st.plotly_chart(fig, use_container_width=True)

elif page == "Clustering & Evaluasi":
    st.subheader("Perbandingan Model Clustering")
    max_k = st.slider("Jumlah cluster maksimum yang diuji", 3, 8, 6)

    with st.spinner("Melakukan preprocessing, training, dan evaluasi model..."):
        try:
            result_df, best, bundle, X_processed = train_and_compare(
                df.to_json(orient="records"), max_k
            )
        except Exception as exc:
            st.error(f"Proses clustering gagal: {exc}")
            st.stop()

    st.markdown("### Hasil Evaluasi Silhouette Score")
    st.dataframe(
        result_df.sort_values("Silhouette Score", ascending=False),
        use_container_width=True,
        hide_index=True
    )

    fig = px.line(
        result_df, x="Jumlah Cluster", y="Silhouette Score",
        color="Model", markers=True,
        title="Perbandingan Silhouette Score"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Model Terbaik")
    a, b, c = st.columns(3)
    a.metric("Model Terpilih", best["name"])
    b.metric("Jumlah Cluster", best["k"])
    c.metric("Silhouette Score", f"{best['score']:.4f}")

    st.caption(
        "Model dipilih berdasarkan Silhouette Score tertinggi dari kombinasi "
        "algoritma dan jumlah cluster yang diuji."
    )

    result_with_cluster = df.copy()
    result_with_cluster["cluster"] = best["labels"]

    st.markdown("### Visualisasi Cluster (PCA)")
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_processed.toarray() if hasattr(X_processed, "toarray") else X_processed)
    plot_df = pd.DataFrame({
        "PCA 1": coords[:, 0],
        "PCA 2": coords[:, 1],
        "Cluster": best["labels"].astype(str)
    })
    fig = px.scatter(
        plot_df, x="PCA 1", y="PCA 2", color="Cluster",
        title="Visualisasi Cluster menggunakan PCA"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Profil Rata-rata Setiap Cluster")
    profile = result_with_cluster.groupby("cluster")[NUMERIC_COLUMNS].mean().round(2)
    st.dataframe(profile, use_container_width=True)

    st.markdown("### Komposisi Kategorikal per Cluster")
    cat_profile = (
        result_with_cluster.groupby("cluster")[CATEGORICAL_COLUMNS]
        .agg(lambda x: x.mode().iloc[0] if not x.mode().empty else "-")
    )
    st.dataframe(cat_profile, use_container_width=True)

    st.markdown("### Hasil Pengelompokan")
    st.dataframe(result_with_cluster, use_container_width=True)

    csv_data = result_with_cluster.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Unduh Hasil Clustering CSV",
        data=csv_data,
        file_name="hasil_clustering_insurance.csv",
        mime="text/csv"
    )

    model_bytes = io.BytesIO()
    joblib.dump(bundle, model_bytes)
    st.download_button(
        "Unduh Model Terbaik (.pkl)",
        data=model_bytes.getvalue(),
        file_name="best_clustering_model.pkl",
        mime="application/octet-stream"
    )

    os.makedirs("models", exist_ok=True)
    joblib.dump(bundle, "models/best_clustering_model.pkl")

elif page == "Prediksi Cluster":
    st.subheader("Pengelompokan Data Individu Baru")
    st.write(
        "Masukkan karakteristik individu untuk mengetahui cluster berdasarkan "
        "model terbaik yang sudah dilatih pada halaman Clustering & Evaluasi."
    )

    max_k = st.slider("Jumlah cluster maksimum (samakan dengan halaman evaluasi)", 3, 8, 6, key="predict_k")

    with st.spinner("Menyiapkan model clustering..."):
        try:
            _, best, bundle, _ = train_and_compare(df.to_json(orient="records"), max_k)
        except Exception as exc:
            st.error(f"Model belum dapat disiapkan: {exc}")
            st.stop()

    with st.form("new_person_form"):
        col1, col2 = st.columns(2)
        with col1:
            age = st.number_input("Usia", min_value=18, max_value=100, value=30)
            sex = st.selectbox("Jenis kelamin", ["male", "female"])
            bmi = st.number_input("BMI", min_value=10.0, max_value=70.0, value=25.0, step=0.1)
            children = st.number_input("Jumlah anak", min_value=0, max_value=15, value=0)
        with col2:
            smoker = st.selectbox("Status merokok", ["no", "yes"])
            region = st.selectbox(
                "Wilayah",
                ["southwest", "southeast", "northwest", "northeast"]
            )
            charges = st.number_input(
                "Biaya asuransi (charges)",
                min_value=0.0, max_value=1000000.0, value=5000.0, step=100.0
            )
        submitted = st.form_submit_button("Tentukan Cluster")

    if submitted:
        new_data = pd.DataFrame([{
            "age": age, "sex": sex, "bmi": bmi,
            "children": children, "smoker": smoker,
            "region": region, "charges": charges
        }])
        predicted_cluster = bundle["pipeline"].predict(new_data)[0]
        st.success(f"Data individu termasuk ke **Cluster {predicted_cluster}**.")
        st.info(
            "Nomor cluster merupakan label kelompok, bukan tingkat risiko medis "
            "atau penilaian kelayakan asuransi."
        )
        st.caption(
            f"Model: {bundle['model_name']} | Jumlah cluster: {bundle['n_clusters']} "
            f"| Silhouette Score: {bundle['silhouette_score']:.4f}"
        )

elif page == "Tentang Proyek":
    st.subheader("Informasi Proyek")
    st.markdown("""
    **Judul:** Segmentasi Pemegang Asuransi Kesehatan Menggunakan Algoritma Clustering

    **Business Problem**

    Perusahaan asuransi membutuhkan pemahaman mengenai kelompok pemegang polis
    berdasarkan karakteristik demografi, kesehatan, dan biaya asuransi. Tanpa
    segmentasi, pola karakteristik kelompok pelanggan sulit dianalisis secara
    sistematis.

    **Data Problem**

    Dataset berisi atribut numerik dan kategorikal dengan skala yang berbeda.
    Data perlu diperiksa dari missing values, duplikasi, nilai tidak valid,
    serta diubah melalui imputasi, encoding, dan standardisasi sebelum clustering.

    **Algoritma**
    - K-Means
    - Gaussian Mixture Model (GMM)

    **Evaluasi**
    - Silhouette Score

    **Batasan**
    Hasil clustering merupakan segmentasi pola pada dataset, bukan diagnosis,
    penilaian medis, atau rekomendasi harga premi.
    """)
    st.link_button(
        "Sumber Dataset Kaggle",
        "https://www.kaggle.com/datasets/annetxu/health-insurance-cost-prediction"
    )

st.sidebar.markdown("---")
st.sidebar.caption("UAS Data Mining | Unsupervised Learning")
