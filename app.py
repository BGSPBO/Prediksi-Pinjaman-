import streamlit as st
import pandas as pd
import joblib

# --- PERBAIKAN: st.set_page_config WAJIB DITARUH PALING ATAS ---
st.set_page_config(
    page_title="Prediksi Pinjaman", 
    page_icon="💰",
    layout="centered"
)
# ---------------------------------------------------------------

# 1. Load Model
# Pastikan file .pkl ada di satu folder dengan file ini
try:
    model = joblib.load('model_regresi_pinjaman.pkl')
except FileNotFoundError:
    st.error("File 'model_regresi_pinjaman.pkl' tidak ditemukan. Pastikan file tersebut ada di folder yang sama.")
    st.stop()

# 2. Judul & Deskripsi
st.title("💰 Prediksi Limit Pinjaman")
st.write("Aplikasi AI untuk menentukan plafon pinjaman nasabah (Linear Regression).")
st.markdown("---")

# 3. Sidebar Input User
st.sidebar.header("📋 Data Nasabah")

# Input Widget
usia = st.sidebar.number_input("Usia Nasabah", min_value=17, max_value=90, value=30)
pendapatan = st.sidebar.number_input("Pendapatan Tahunan (Rp/USD)", min_value=0, value=50000)
skor = st.sidebar.number_input("Skor Kredit (0-1000)", min_value=0, max_value=1000, value=600)
lama = st.sidebar.number_input("Lama Bekerja (Tahun)", min_value=0.0, max_value=60.0, value=5.0)

# 4. Logika Prediksi
if st.button("Hitung Prediksi Pinjaman", type="primary"):
    # Membuat DataFrame untuk input model
    # PENTING: Nama kolom harus SAMA PERSIS dengan saat training di Colab
    input_data = pd.DataFrame([[usia, pendapatan, skor, lama]], 
                              columns=['usia', 'pendapatan_tahunan', 'skor_kredit', 'lama_bekerja_tahun'])
    
    # Melakukan prediksi
    try:
        prediksi = model.predict(input_data)[0]
        
        # Tampilkan Hasil
        st.success("✅ Perhitungan Selesai!")
        st.metric(label="Rekomendasi Jumlah Pinjaman", value=f"{prediksi:,.0f}")
        
        # Logika tambahan untuk pesan
        if prediksi < 0:
            st.warning("⚠️ Hasil prediksi negatif. Profil nasabah mungkin tidak memenuhi syarat untuk pinjaman.")
        else:
            st.info("Angka ini adalah estimasi berdasarkan algoritma Regresi Linier.")
            
    except Exception as e:
        st.error(f"Terjadi kesalahan saat prediksi: {e}")