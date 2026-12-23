import joblib
import pandas as pd
import streamlit as st
from pathlib import Path

st.set_page_config(
    page_title="Prediksi IPK Kelulusan",
    page_icon="🎓",
    layout="centered",
)

MODEL_PATH = Path(__file__).parent / "model_ipk_pipeline.pkl"
FITUR = ["IPS1", "IPS2", "IPS3"]
RENTANG_LATIH = {
    "IPS1": (2.40, 3.80),
    "IPS2": (2.60, 3.70),
    "IPS3": (2.70, 3.75),
}

@st.cache_resource
def muat_model(path):
    return joblib.load(path)

def predikat_ipk(ipk):
    if ipk <= 2.25:
        return "Kurang"
    elif ipk <= 2.75:
        return "Cukup"
    elif ipk <= 3.00:
        return "Memuaskan"
    elif ipk <= 3.50:
        return "Sangat Memuaskan"
    return "Pujian"

st.title("🎓 Prediksi IPK Kelulusan")
st.write(
    "Masukkan IP semester 1 sampai 3 untuk memperoleh estimasi IPK akhir "
    "berdasarkan model regresi linear berganda."
)
st.caption("Model dilatih menggunakan dataset alumni yang disertakan pada praktikum.")

try:
    model = muat_model(MODEL_PATH)
except FileNotFoundError:
    st.error("File model_ipk_pipeline.pkl tidak ditemukan. Letakkan file model satu folder dengan ipk_app.py.")
    st.stop()
except Exception as exc:
    st.error(f"Model gagal dimuat: {exc}")
    st.stop()

col1, col2 = st.columns(2)
with col1:
    ips1 = st.number_input("IP Semester 1", min_value=0.0, max_value=4.0, value=3.0, step=0.01, format="%.2f")
    ips2 = st.number_input("IP Semester 2", min_value=0.0, max_value=4.0, value=3.0, step=0.01, format="%.2f")
with col2:
    ips3 = st.number_input("IP Semester 3", min_value=0.0, max_value=4.0, value=3.0, step=0.01, format="%.2f")

if st.button("Prediksi IPK Akhir", type="primary", use_container_width=True):
    nilai = {"IPS1": ips1, "IPS2": ips2, "IPS3": ips3}
    if all(v == 0 for v in nilai.values()):
        st.error("Seluruh nilai IP bernilai 0. Masukkan nilai semester yang valid.")
    else:
        luar = [
            f"{fitur} ({bawah:.2f}-{atas:.2f})"
            for fitur, (bawah, atas) in RENTANG_LATIH.items()
            if not bawah <= nilai[fitur] <= atas
        ]
        if luar:
            st.warning(
                "Input berada di luar rentang data latih untuk: "
                + ", ".join(luar)
                + ". Prediksi dapat kurang andal karena model melakukan ekstrapolasi."
            )
        try:
            data = pd.DataFrame([nilai], columns=FITUR)
            hasil_asli = float(model.predict(data)[0])
            hasil = min(max(hasil_asli, 0.0), 4.0)
        except Exception as exc:
            st.error(f"Prediksi gagal dilakukan: {exc}")
        else:
            st.subheader("Hasil Prediksi")
            st.metric("Estimasi IPK Akhir", f"{hasil:.2f}")
            st.success(f"Predikat kelulusan: {predikat_ipk(hasil)}")
            if hasil != hasil_asli:
                st.info(f"Prediksi asli model {hasil_asli:.2f}; nilai ditampilkan setelah dibatasi ke rentang 0-4.")
            grafik = pd.DataFrame(
                {"Nilai": [ips1, ips2, ips3, hasil]},
                index=["IP Semester 1", "IP Semester 2", "IP Semester 3", "Prediksi IPK Akhir"],
            )
            st.bar_chart(grafik, y="Nilai")
            st.caption("Hasil adalah estimasi berdasarkan pola pada data latih, bukan jaminan IPK akhir.")

with st.expander("Rentang nilai data latih"):
    st.write({
        "IPS1": "2.40 - 3.80",
        "IPS2": "2.60 - 3.70",
        "IPS3": "2.70 - 3.75",
    })
