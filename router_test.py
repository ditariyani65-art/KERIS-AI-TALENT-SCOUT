import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

print("=====================================================")
print("🚀 MENYALAKAN SERVER API KERIS (VERSI INTEGRASI)")
print("=====================================================\n")

# =========================================================
# BAGIAN 1: MESIN AI TALENT SCOUT (GURU BK)
# =========================================================
try:
    print("⏳ Sedang memasang mesin Guru BK (Random Forest)...")
    model_rf = joblib.load('ai_talent_scout_keris.pkl')
    print("✅ Guru BK siap melayani kuesioner!\n")
except Exception as e:
    print(f"❌ ERROR GAGAL MEMUAT MODEL AI: {e}")
    model_rf = None

def proses_tebak_bakat(jawaban_user):
    if model_rf is None:
        return "ERROR: Mesin AI belum terpasang."

    kamus_angka = {'A': 1, 'B': 2, 'C': 3}
    jawaban_angka = {}
    for i in range(1, 16):
        q = f'Q{i}'
        # Jika user lupa jawab satu nomor, otomatis diisi 'A' biar sistem tidak crash
        jawaban_huruf = jawaban_user.get(q, 'A') 
        jawaban_angka[q] = kamus_angka[jawaban_huruf]

    data_tabel = pd.DataFrame([jawaban_angka])
    hasil_prediksi = model_rf.predict(data_tabel)
    return hasil_prediksi[0] 

# =========================================================
# BAGIAN 2: MESIN CHATBOT FAQ (MBAK RESEPSIONIS)
# =========================================================
print("⏳ Sedang memasang otak Mbak Resepsionis (TF-IDF)...")
buku_panduan = {
    "apa itu aplikasi keris keris itu apa": 
        "KERIS adalah platform edukasi IT berbasis proyek dengan konsep role player.",
    "gimana cara kerja sistem role player peran": 
        "Di sistem Role Player, kamu akan diberi tugas yang mensimulasikan pekerjaan nyata sesuai peran yang dipilih (misal: Web Developer).",
    "apa itu fitur clue card apakah ini hadiah reward": 
        "Clue Card BUKAN sistem reward. Ini adalah bantuan pintar yang langsung memberikan potongan kode program beserta penjelasannya saat kamu stuck.",
    "bagaimana cara pilih jurusan program studi yang cocok": 
        "Gunakan fitur AI Talent Scout (KeBot)! Sistem akan memberikan kuesioner untuk menganalisis bakat dan pola pikirmu."
}
daftar_pertanyaan_kunci = list(buku_panduan.keys())
daftar_jawaban_resmi = list(buku_panduan.values())

vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(daftar_pertanyaan_kunci)
print("✅ Mbak Resepsionis siap menjawab pertanyaan!\n")

def cari_jawaban_faq(teks_user):
    teks_vektor = vectorizer.transform([teks_user])
    kemiripan = cosine_similarity(teks_vektor, tfidf_matrix)
    index_terbaik = kemiripan.argmax()
    skor_tertinggi = kemiripan[0, index_terbaik]
    
    if skor_tertinggi > 0.2:
        return f"{daftar_jawaban_resmi[index_terbaik]}"
    else:
        return "Maaf, KeBot belum punya jawaban untuk itu. Ada hal lain seputar fitur KERIS yang ingin ditanyakan?"

# =========================================================
# BAGIAN 3: PINTU GERBANG UTAMA (ROUTER)
# =========================================================
def gerbang_utama_kebot(payload_masuk):
    print("🔔 Ting Tong! Ada pesan masuk dari aplikasi KERIS...")
    
    # Jika paket yang datang isinya Kuesioner -> Kasih ke Guru BK
    if "kuesioner" in payload_masuk:
        print("-> [Router] Mengarahkan ke Guru BK (Talent Scout)...")
        jawaban_user = payload_masuk["kuesioner"]
        hasil_prediksi = proses_tebak_bakat(jawaban_user) 
        return {"status": "sukses", "tipe_balasan": "hasil_bakat", "data": f"Selamat! Kamu cocok masuk program: {hasil_prediksi}"}
    
    # Jika paket yang datang isinya Teks Chat -> Kasih ke Mbak Resepsionis
    elif "pertanyaan" in payload_masuk:
        print("-> [Router] Mengarahkan ke Mbak Resepsionis (Chatbot FAQ)...")
        teks_user = payload_masuk["pertanyaan"]
        jawaban_faq = cari_jawaban_faq(teks_user) 
        return {"status": "sukses", "tipe_balasan": "teks_chat", "data": jawaban_faq}
    
    else:
        return {"status": "error", "pesan": "Format tidak dikenali."}

# =========================================================
# BAGIAN 4: PENGUJIAN AKHIR (SIMULASI APLIKASI)
# =========================================================
print("=== MULAI TES SKENARIO 1 (KIRIM KUESIONER) ===")
# User A (Dominan jawab A -> Harusnya masuk AI)
data_dari_frontend_A = {
    "kuesioner": {
        "Q1": "A", "Q2": "A", "Q3": "C", "Q4": "A", "Q5": "B", 
        "Q6": "B", "Q7": "A", "Q8": "C", "Q9": "A", "Q10": "A", 
        "Q11": "A", "Q12": "B", "Q13": "B", "Q14": "C", "Q15": "B"
    } 
}
print(gerbang_utama_kebot(data_dari_frontend_A))

print("\n=== MULAI TES SKENARIO 2 (TANYA FITUR) ===")
# User B nanya soal Role Player pake bahasa santai
data_dari_frontend_B = {
    "pertanyaan": "kak, role player itu ngapain aja sih tugasnya?"
}
print(gerbang_utama_kebot(data_dari_frontend_B))

print("\n=== MULAI TES SKENARIO 3 (TANYA NGAWUR) ===")
# User C nanya hal di luar konteks
data_dari_frontend_C = {
    "pertanyaan": "info tempat nongkrong murah buat mahasiswa dong"
}
print(gerbang_utama_kebot(data_dari_frontend_C))