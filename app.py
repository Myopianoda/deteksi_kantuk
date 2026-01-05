import streamlit as st
from streamlit_webrtc import webrtc_streamer
import cv2
import numpy as np
import tensorflow as tf
import av
import time
import os

# --- SETUP HALAMAN ---
st.set_page_config(page_title="Deteksi Kantuk TFLite", layout="centered")
st.title("😴 Deteksi Kantuk (WebRTC Version)")
st.caption("Menggunakan Model TFLite & Streamlit WebRTC")

# --- 1. LOAD MODEL TFLITE (Dicache biar cepat) ---
@st.cache_resource
def load_model():
    # Pastikan file deteksi-kantuk.tflite ada satu folder dengan file ini
    interpreter = tf.lite.Interpreter(model_path="deteksi-kantuk.tflite")
    interpreter.allocate_tensors()
    return interpreter

# Load Haar Cascade untuk deteksi wajah & mata
# Menggunakan path bawaan cv2 agar aman di Cloud
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

try:
    interpreter = load_model()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
except Exception as e:
    st.error(f"Error: {e}")
    st.stop()

# --- 2. LOGIKA PEMROSESAN VIDEO ---
class VideoProcessor:
    def __init__(self):
        # Variabel untuk logika Timer Kantuk (seperti di kode lamamu)
        self.start_time_closed = None
        self.alarm_active = False

    def recv(self, frame):
        # Konversi frame dari WebRTC ke format OpenCV (numpy array)
        img = frame.to_ndarray(format="bgr24")
        
        # 1. Grayscale untuk deteksi wajah
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # 2. Deteksi Wajah
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        status_mata = "TIDAK TERDETEKSI"
        color_status = (200, 200, 200) # Abu-abu
        
        for (x, y, w, h) in faces:
            # Gambar kotak wajah
            cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)
            
            # Crop area wajah untuk cari mata (biar lebih cepat & akurat)
            roi_gray = gray[y:y+h, x:x+w]
            roi_color = img[y:y+h, x:x+w]
            
            # 3. Deteksi Mata di dalam Wajah
            eyes = eye_cascade.detectMultiScale(roi_gray)
            
            # Jika mata ditemukan, kita prediksi
            if len(eyes) > 0:
                # Ambil mata pertama saja untuk sampel (bisa diimprovisasi)
                (ex, ey, ew, eh) = eyes[0] 
                
                # Preprocessing untuk Model TFLite (64x64 RGB)
                eye_img = roi_color[ey:ey+eh, ex:ex+ew]
                eye_input = cv2.resize(eye_img, (64, 64))
                eye_input = cv2.cvtColor(eye_input, cv2.COLOR_BGR2RGB)
                eye_input = eye_input.astype(np.float32) / 255.0
                eye_input = np.expand_dims(eye_input, axis=0)
                
                # Jalankan Model TFLite
                interpreter.set_tensor(input_details[0]['index'], eye_input)
                interpreter.invoke()
                prediction = interpreter.get_tensor(output_details[0]['index'])
                
                # Logika Prediksi (Asumsi: < 0.5 = Tertutup/Ngantuk)
                # SESUAIKAN JIKA TERBALIK HASILNYA
                probabilitas = prediction[0][0]
                
                if probabilitas > 0.5:
                    status_mata = "TERBUKA"
                    color_status = (0, 255, 0) # Hijau
                    self.start_time_closed = None # Reset timer
                else:
                    status_mata = "TERTUTUP"
                    color_status = (0, 0, 255) # Merah
                    
                    # Logika Timer Kantuk
                    if self.start_time_closed is None:
                        self.start_time_closed = time.time()
                    
                    duration = time.time() - self.start_time_closed
                    
                    # Tampilkan Timer di layar
                    cv2.putText(img, f"Mata Tertutup: {duration:.1f}s", (10, 60),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
                    
                    # Jika tertutup lebih dari 2 detik -> ALARM VISUAL
                    if duration > 2.0:
                        cv2.putText(img, "BANGUN!!!", (50, 200),
                                    cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 5)
                        # Buat border merah tebal di sekeliling layar
                        cv2.rectangle(img, (0,0), (img.shape[1], img.shape[0]), (0,0,255), 20)
            
            # Gambar kotak mata (visualisasi saja)
            for (ex, ey, ew, eh) in eyes:
                cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (0, 255, 255), 2)

        # Tampilkan Status di Pojok Kiri Atas
        cv2.putText(img, f"Status: {status_mata}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color_status, 2)

        # Kembalikan frame yang sudah diedit ke browser
        return av.VideoFrame.from_ndarray(img, format="bgr24")

# --- 3. TAMPILAN UTAMA ---
st.write("Klik **START** untuk memulai kamera.")

# Komponen WebRTC
webrtc_streamer(
    key="drowsiness-tflite",
    video_processor_factory=VideoProcessor,
    media_stream_constraints={"video": True, "audio": False}, # Matikan audio input
    rtc_configuration={
        "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
    }
)

st.info("Tips: Pastikan pencahayaan cukup agar wajah terdeteksi.")