from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

print("⏳ Sedang melatih Otak Bahasa Mbak Resepsionis...\n")

# 1. KNOWLEDGE BASE (Buku Panduan KERIS)
# Bagian kiri adalah "Kata Kunci Pertanyaan", bagian kanan adalah "Jawaban Resmi"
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

# 2. PROSES TF-IDF (Mengubah Teks menjadi Vektor Matematika)
# Komputer tidak mengerti huruf, jadi kalimat di atas diubah jadi angka
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(daftar_pertanyaan_kunci)

# 3. FUNGSI CHATBOT (Mencocokkan kemiripan kata)
def tanya_kebot(teks_user):
    # Ubah teks ketikan user jadi angka juga
    teks_vektor = vectorizer.transform([teks_user])
    
    # Hitung kemiripan (0% sampai 100%) antara ketikan user dengan Buku Panduan
    kemiripan = cosine_similarity(teks_vektor, tfidf_matrix)
    
    # Cari indeks dengan skor kemiripan paling tinggi
    index_terbaik = kemiripan.argmax()
    skor_tertinggi = kemiripan[0, index_terbaik]
    
    # Jika kemiripannya di atas 20% (0.2), berikan jawaban. Jika tidak, bilang tidak tahu.
    if skor_tertinggi > 0.2:
        return f"🤖 [Akurasi Cocok: {skor_tertinggi*100:.0f}%] -> {daftar_jawaban_resmi[index_terbaik]}"
    else:
        return "🤖 Maaf, KeBot belum punya jawaban untuk itu. Coba tanyakan dengan kata lain!"

# ==========================================
# 4. MARI KITA UJI MBAK RESEPSIONIS!
# ==========================================

print("🗣️ Pengunjung: 'keris itu aplikasi apaan sih?'")
print(tanya_kebot("keris itu aplikasi apaan sih?"))
print("-" * 50)

print("🗣️ Pengunjung: 'clue card itu fungsinya buat dapetin hadiah ya?'")
print(tanya_kebot("clue card itu fungsinya buat dapetin hadiah ya?"))
print("-" * 50)

print("🗣️ Pengunjung: 'besok cuacanya hujan gak?'")
print(tanya_kebot("besok cuacanya hujan gak?"))