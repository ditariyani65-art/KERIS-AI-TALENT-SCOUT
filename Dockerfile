# Gunakan image Python ringan
FROM python:3.9-slim

# Atur direktori kerja di dalam server
WORKDIR /code

# Copy file requirements dan install library
COPY ./requirements.txt /code/requirements.txt
RUN pip install --no-cache-dir --upgrade -r /code/requirements.txt

# Copy semua file sisa (main.py dan .pkl)
COPY . .

# Perintah untuk menyalakan FastAPI (Hugging Face WAJIB pakai port 7860)
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]