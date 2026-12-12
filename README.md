# Health Insurance Clustering

Aplikasi UAS Data Mining untuk segmentasi data asuransi kesehatan menggunakan:
- K-Means
- Gaussian Mixture Model (GMM)
- Silhouette Score
- Streamlit untuk dashboard interaktif dan EDA

## Dataset
Unduh `insurance.csv` dari:
https://www.kaggle.com/datasets/annetxu/health-insurance-cost-prediction

Letakkan file pada `data/insurance.csv`, atau unggah melalui sidebar aplikasi.

Kolom yang diperlukan:
`age, sex, bmi, children, smoker, region, charges`

## Menjalankan secara lokal
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

## Deployment ke Streamlit Community Cloud
1. Unggah seluruh isi folder proyek ke repository GitHub.
2. Pastikan `app.py` dan `requirements.txt` berada di root repository.
3. Sertakan `data/insurance.csv` di folder `data/`, atau unggah CSV melalui sidebar.
4. Buka https://share.streamlit.io dan login menggunakan GitHub.
5. Pilih repository, branch, dan file utama `app.py`.
6. Deploy aplikasi.

## Catatan metodologi
Aplikasi menguji K-Means dan GMM untuk beberapa nilai k, lalu memilih kombinasi
dengan Silhouette Score tertinggi. Preprocessing menggunakan median imputation
dan StandardScaler untuk fitur numerik, serta most-frequent imputation dan
OneHotEncoder untuk fitur kategorikal.

PCA hanya digunakan untuk visualisasi dua dimensi. Model clustering dilatih
pada fitur hasil preprocessing, bukan pada koordinat PCA.

Nomor cluster adalah label kelompok dan tidak otomatis berarti tingkat risiko
medis atau kategori premi.
