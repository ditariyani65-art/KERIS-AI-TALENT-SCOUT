import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report
import joblib

print("===========================================")
print("🚀 MEMULAI PIPELINE MACHINE LEARNING KERIS")
print("===========================================\n")

# --- TAHAP 1 & 2: PROBLEM FRAMING & DATA PREP (Sama seperti sebelumnya) ---
print("⏳ Tahap 1 & 2: Menyiapkan dan Preprocessing Data...")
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

np.random.seed(42)
pertanyaan = [f'Q{i}' for i in range(1, 16)]
df = pd.DataFrame(np.random.choice(['A', 'B', 'C'], size=(1000, 15)), columns=pertanyaan)

def hitung_skor(row):
    skor = {'AI': 0, 'Web': 0, 'Mobile': 0}
    for q in pertanyaan:
        skor[kunci_jawaban[q][row[q]]] += 1
    return max(skor, key=skor.get)

df['Target_Program'] = df.apply(hitung_skor, axis=1)

for q in pertanyaan:
    df[q] = df[q].map({'A': 1, 'B': 2, 'C': 3})

X = df.drop('Target_Program', axis=1)
y = df['Target_Program']

# *REVISI TAHAP 2*: Memecah data jadi Data Latih (80%) dan Data Ujian (20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- TAHAP 3: MODEL INITIALIZATION & TRAINING ---
print("⏳ Tahap 3: Melatih Model (Setelan Pabrik)...")
model_dasar = RandomForestClassifier(random_state=42)
model_dasar.fit(X_train, y_train)

# --- TAHAP 4: MODEL EVALUATION ---
print("⏳ Tahap 4: Sesi Ujian (Evaluasi Akurasi)...")
y_pred_dasar = model_dasar.predict(X_test)
akurasi_dasar = accuracy_score(y_test, y_pred_dasar)
print(f"   -> Nilai Ujian Model Dasar: {akurasi_dasar * 100:.2f}%")

# --- TAHAP 5: HYPERPARAMETER TUNING ---
print("\n⏳ Tahap 5: Memulai Hyperparameter Tuning (Mencari setelan rahasia terbaik)...")
# Kita minta komputer mencoba kombinasi setelan ini:
grid_kombinasi = {
    'n_estimators': [50, 100, 200], # Jumlah pohon keputusan
    'max_depth': [None, 10, 20],    # Kedalaman maksimal pohon
    'min_samples_split': [2, 5]     # Minimal sampel untuk membelah
}

# Mesin pencari otomatis (GridSearchCV)
mesin_pencari = GridSearchCV(estimator=RandomForestClassifier(random_state=42),
                             param_grid=grid_kombinasi, 
                             cv=3, n_jobs=-1, verbose=0)
mesin_pencari.fit(X_train, y_train)

# Ambil robot yang paling jenius dari hasil pencarian
model_terbaik = mesin_pencari.best_estimator_
print(f"   -> Setelan Tombol Terbaik Ditemukan: {mesin_pencari.best_params_}")

# Kita uji lagi robot yang sudah dituning
y_pred_terbaik = model_terbaik.predict(X_test)
akurasi_terbaik = accuracy_score(y_test, y_pred_terbaik)
print(f"   -> Nilai Ujian Setelah Tuning: {akurasi_terbaik * 100:.2f}%\n")

print("📑 LAPORAN RAPOR LENGKAP (Classification Report):")
print(classification_report(y_test, y_pred_terbaik))

# --- TAHAP 6: MODEL SAVING ---
print("\n⏳ Tahap 6: Menyimpan Model...")
joblib.dump(model_terbaik, 'ai_talent_scout_keris.pkl')
print("✅ BERHASIL! 6 Tahapan ML Pipeline Terpenuhi 100%!")