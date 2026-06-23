import pandas as pd
import numpy as np
import joblib

print("⏳ Sedang menyiapkan 100 lembar soal ujian...")

# 1. KUNCI JAWABAN ASLI
kunci_jawaban = {
    'Q1': {'A': 'AI', 'B': 'Web', 'C': 'Mobile'}, 'Q2': {'A': 'AI', 'B': 'Web', 'C': 'Mobile'},
    'Q3': {'A': 'Mobile', 'B': 'Web', 'C': 'AI'}, 'Q4': {'A': 'AI', 'B': 'Web', 'C': 'Mobile'},
    'Q5': {'A': 'Web', 'B': 'AI', 'C': 'Mobile'}, 'Q6': {'A': 'Mobile', 'B': 'AI', 'C': 'Web'},
    'Q7': {'A': 'AI', 'B': 'Web', 'C': 'Mobile'}, 'Q8': {'A': 'Mobile', 'B': 'Web', 'C': 'AI'},
    'Q9': {'A': 'AI', 'B': 'Web', 'C': 'Mobile'}, 'Q10': {'A': 'AI', 'B': 'Web', 'C': 'Mobile'},
    'Q11': {'A': 'AI', 'B': 'Mobile', 'C': 'Web'}, 'Q12': {'A': 'Mobile', 'B': 'AI', 'C': 'Web'},
    'Q13': {'A': 'Web', 'B': 'AI', 'C': 'Mobile'}, 'Q14': {'A': 'Mobile', 'B': 'Web', 'C': 'AI'},
    'Q15': {'A': 'Web', 'B': 'AI', 'C': 'Mobile'}
}

# 2. GENERATE 100 KOMBINASI JAWABAN ACAK
np.random.seed(99) # Angka acak baru biar datanya beda dari data training
pertanyaan = [f'Q{i}' for i in range(1, 16)]
data_uji = np.random.choice(['A', 'B', 'C'], size=(100, 15))
df_uji = pd.DataFrame(data_uji, columns=pertanyaan)

# 3. PERHITUNGAN MANUAL (Guru Manusia)
def hitung_manual(row):
    skor = {'AI': 0, 'Web': 0, 'Mobile': 0}
    for q in pertanyaan:
        skor[kunci_jawaban[q][row[q]]] += 1
    return max(skor, key=skor.get)

df_uji['Jawaban_Seharusnya'] = df_uji.apply(hitung_manual, axis=1)

# 4. TEBAKAN ROBOT AI (Load model .pkl)
print("🤖 Memanggil Mesin AI untuk mengerjakan 100 soal...")
model_rf = joblib.load('ai_talent_scout_keris.pkl')

# Preprocessing: ubah huruf ke angka khusus untuk robot
df_robot = df_uji.copy()
for q in pertanyaan:
    df_robot[q] = df_robot[q].map({'A': 1, 'B': 2, 'C': 3})
X_uji = df_robot.drop('Jawaban_Seharusnya', axis=1)

# Robot mulai menebak
df_uji['Tebakan_Robot_AI'] = model_rf.predict(X_uji)

# 5. PENILAIAN (Apakah tebakan robot sama dengan hitungan manual?)
df_uji['Apakah_Tepat?'] = df_uji['Jawaban_Seharusnya'] == df_uji['Tebakan_Robot_AI']

# Menghitung persentase ketepatan
total_tepat = df_uji['Apakah_Tepat?'].sum()
print(f"✅ Ujian Selesai! Robot berhasil menebak {total_tepat} dari 100 soal dengan tepat.")

# 6. EXPORT KE CSV (Biar bisa dibuka di Excel)
df_uji.to_csv('laporan_100_ujian_keris.csv', index=False)
print("📂 File 'laporan_100_ujian_keris.csv' sudah berhasil dibuat di foldermu!")