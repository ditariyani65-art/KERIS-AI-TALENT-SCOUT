from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import random
import string
import json 
from thefuzz import fuzz, process

app = FastAPI(title="KERIS AI Engine API", version="1.1.0")

# ==========================================
# 1. LOAD MODEL RANDOM FOREST
# ==========================================
print("⏳ Loading Models ke dalam Memory (RAM)...")
try:
    model_rf = joblib.load('ai_talent_scout_keris.pkl')
except Exception as e:
    model_rf = None
    print(f"Error loading RF model: {e}")

# ==========================================
# 2. LOAD DATA FAQ DARI FILE JSON
# ==========================================
try:
    with open('faq_data.json', 'r', encoding='utf-8') as file:
        buku_panduan = json.load(file)
        print("✅ Data FAQ berhasil dimuat!")
except FileNotFoundError:
    buku_panduan = {"error": "Maaf, buku panduan tidak ditemukan."}

daftar_pertanyaan_kunci = list(buku_panduan.keys())
daftar_jawaban_resmi = list(buku_panduan.values())

vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(daftar_pertanyaan_kunci)
print("✅ Semua Mesin Siap!")

# ==========================================
# 3. SKEMA INPUT
# ==========================================
class PayloadKuesioner(BaseModel):
    kuesioner: dict 

class PayloadPertanyaan(BaseModel):
    pertanyaan: str 

# ==========================================
# 4. ROUTING & ENDPOINTS
# ==========================================
@app.get("/")
def home():
    return {"message": "Server KERIS AI Berjalan Normal!"}

@app.post("/api/talent-scout")
def prediksi_bakat(payload: PayloadKuesioner):
    if model_rf is None:
        raise HTTPException(status_code=500, detail="Mesin AI Talent Scout tidak aktif.")
    
    kamus_angka = {'A': 1, 'B': 2, 'C': 3}
    jawaban_angka = {}
    for i in range(1, 16):
        q = f'Q{i}'
        jawaban_huruf = payload.kuesioner.get(q, 'A') 
        jawaban_angka[q] = kamus_angka.get(jawaban_huruf, 1)

    data_tabel = pd.DataFrame([jawaban_angka])
    hasil_prediksi = model_rf.predict(data_tabel)[0]
    
    karakter_acak = ''.join(random.choices(string.ascii_uppercase + string.digits, k=4))
    kode_akses = f"KERIS-{hasil_prediksi.upper()}-{karakter_acak}"
    
    return {
        "status": "success", 
        "jurusan": hasil_prediksi,
        "workspace_code": kode_akses,
        "pesan": f"Gunakan kode unik {kode_akses} untuk membuka Project Workspace {hasil_prediksi}."
    }

@app.post("/api/faq-chatbot")
def tanya_faq(payload: PayloadPertanyaan):
    pertanyaan_user = payload.pertanyaan.lower()

    # ----------------------------------------------------
    # OTAK 1: TF-IDF (Pencarian Kata Tepat)
    # ----------------------------------------------------
    teks_vektor = vectorizer.transform([pertanyaan_user])
    kemiripan = cosine_similarity(teks_vektor, tfidf_matrix)
    index_terbaik = kemiripan.argmax()
    skor_tfidf = kemiripan[0, index_terbaik]

    # ----------------------------------------------------
    # OTAK 2: FUZZY MATCHING (Penoleransi Typo)
    # ----------------------------------------------------
    fuzzy_match = process.extractOne(pertanyaan_user, daftar_pertanyaan_kunci, scorer=fuzz.token_set_ratio)
    kunci_terbaik_fuzzy = fuzzy_match[0]
    skor_fuzzy = fuzzy_match[1] # Menghasilkan angka 0 sampai 100

    # ----------------------------------------------------
    # DECISION ENGINE (Pembuat Keputusan)
    # ----------------------------------------------------
    jawaban_ai = ""
    confidence_final = 0.0
    
    # Syarat 1: Jika TF-IDF sangat yakin (skor > 0.15)
    if skor_tfidf > 0.15:
        jawaban_ai = daftar_jawaban_resmi[index_terbaik]
        confidence_final = float(skor_tfidf)
        
    # Syarat 2: Jika TF-IDF gagal, tapi Fuzzy yakin itu cuma Typo (skor mirip > 70%)
    elif skor_fuzzy > 70:
        index_fuzzy = daftar_pertanyaan_kunci.index(kunci_terbaik_fuzzy)
        jawaban_ai = daftar_jawaban_resmi[index_fuzzy]
        confidence_final = float(skor_fuzzy / 100)
        
    # Syarat 3: Keduanya gagal (Pertanyaan benar-benar tidak ada di database)
    else:
        return {
            "status": "success", 
            "jawaban": "Maaf, KeBot belum mengerti maksudmu. Tapi tenang, pertanyaanmu sudah dicatat agar KeBot bisa mempelajarinya nanti!", 
            "action": "LOG_FAILED_QUESTION", 
            "pertanyaan_gagal": payload.pertanyaan,
            "confidence": float(skor_tfidf)
        }

    # ----------------------------------------------------
    # DETEKSI TRIGGER TES BAKAT
    # ----------------------------------------------------
    action_flag = "NORMAL"
    if "Wah, pas sekali" in jawaban_ai:
        action_flag = "SUGGEST_TEST"
    
    return {
        "status": "success", 
        "jawaban": jawaban_ai, 
        "action": action_flag, 
        "confidence": confidence_final
    }