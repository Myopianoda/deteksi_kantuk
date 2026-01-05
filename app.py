import streamlit as st
from streamlit_webrtc import webrtc_streamer
import cv2
import numpy as np
import tensorflow as tf
import av
import time

# --- 1. SETUP HALAMAN ---
st.set_page_config(page_title="Pendeteksi Kantuk Final", layout="centered")
st.title("😴 Pendeteksi Kantuk Real-Time")
st.write("Versi: WebRTC + Audio Auto-Unlock")

# --- 2. LOAD MODEL TFLITE & CASCADE ---
@st.cache_resource
def load_resources():
    # Load Model TFLite
    try:
        interpreter = tf.lite.Interpreter(model_path="deteksi-kantuk.tflite")
        interpreter.allocate_tensors()
    except Exception as e:
        st.error(f"Gagal memuat model tflite: {e}")
        return None, None, None, None

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    # Load Haar Cascade (Deteksi Wajah & Mata)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

    return interpreter, input_details, output_details, (face_cascade, eye_cascade)

# Panggil fungsi load
interpreter, input_d, output_d, cascades = load_resources()

if not interpreter:
    st.stop() # Berhenti jika model error

face_cascade, eye_cascade = cascades

# --- 3. FITUR SUARA / AUDIO ---
# Kita pakai Base64 untuk suara BEEP agar tidak perlu upload file mp3 terpisah
BEEP_SOUND_HTML = """
<audio autoplay>
  <source src="data:audio/wav;base64,UklGRl9vT19XQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YU" type="audio/wav">
</audio>
<script>
  // Script cadangan jika base64 gagal, pakai link online
  var audio = new Audio("https://actions.google.com/sounds/v1/alarms/beep_short.ogg");
  audio.play();
</script>
"""

# --- TOMBOL PANCINGAN IZIN AUDIO (PENTING!) ---
st.info("👇 KLIK TOMBOL INI DULU AGAR ALARM BISA BUNYI 👇")
if st.button("🔊 TES SUARA & IZINKAN ALARM"):
    st.markdown(BEEP_SOUND_HTML, unsafe_allow_html=True)
    st.success("Suara aktif! Sekarang nyalakan kamera.")

# --- 4. LOGIKA PEMROSESAN VIDEO (PROCESSOR) ---
class VideoProcessor:
    def __init__(self):
        self.start_time_closed = None
        self.alarm_active = False # Status alarm untuk dikirim ke UI

    def recv(self, frame):
        # 1. Ambil Gambar
        img = frame.to_ndarray(format="bgr24")
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # 2. Deteksi Wajah
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        status_mata = "MATA TIDAK TERDETEKSI"
        color_status = (200, 200, 200) # Abu-abu
        alarm_now = False

        for (x, y, w, h) in faces:
            cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)
            
            # Crop Mata
            roi_gray = gray[y:y+h, x:x+w]
            roi_color = img[y:y+h, x:x+w]
            eyes = eye_cascade.detectMultiScale(roi_gray)
            
            if len(eyes) > 0:
                # Ambil 1 mata saja
                (ex, ey, ew, eh) = eyes[0]
                
                # Preprocessing (64x64, RGB, Normalisasi)
                eye_img = roi_color[ey:ey+eh, ex:ex+ew]
                eye_input = cv2.resize(eye_img, (64, 64))
                eye_input = cv2.cvtColor(eye_input, cv2.COLOR_BGR2RGB)
                eye_input = eye_input.astype(np.float32) / 255.0
                eye_input = np.expand_dims(eye_input, axis=0)
                
                # Prediksi TFLite
                interpreter.set_tensor(input_d[0]['index'], eye_input)
                interpreter.invoke()
                prediction = interpreter.get_tensor(output_d[0]['index'])
                probabilitas = prediction[0][0] # Nilai 0.0 - 1.0

                # --- LOGIKA UTAMA (TUKAR > atau < JIKA HASIL TERBALIK) ---
                if probabilitas > 0.5: 
                    # Kondisi: MATA TERBUKA
                    status_mata = "TERBUKA (AMAN)"
                    color_status = (0, 255, 0) # Hijau
                    self.start_time_closed = None # Reset Timer
                else:
                    # Kondisi: MATA TERTUTUP
                    status_mata = "TERTUTUP (NGANTUK)"
                    color_status = (0, 0, 255) # Merah
                    
                    # Hitung Durasi Tutup Mata
                    if self.start_time_closed is None:
                        self.start_time_closed = time.time()
                    
                    duration = time.time() - self.start_time_closed
                    
                    # Tampilkan Timer
                    cv2.putText(img, f"Tutup: {duration:.1f}s", (10, 70),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                    
                    # Jika > 2 Detik -> ALARM
                    if duration > 2.0:
                        alarm_now = True
                        cv2.putText(img, "BANGUN!!!", (50, 200),
                                    cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 5)
                        # Bingkai Merah Layar
                        cv2.rectangle(img, (0,0), (img.shape[1], img.shape[0]), (0,0,255), 20)

        # Update status alarm ke class
        self.alarm_active = alarm_now

        # Tulis Status di Pojok
        cv2.putText(img, status_mata, (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color_status, 2)

        return av.VideoFrame.from_ndarray(img, format="bgr24")

# --- 5. TAMPILAN WEBCAM ---
st.divider()
col1, col2 = st.columns([3, 1])
with col1:
    # Placeholder Audio (Tempat suara akan disuntikkan)
    sound_placeholder = st.empty()

    # WebRTC Streamer
    ctx = webrtc_streamer(
        key="drowsiness-final",
        video_processor_factory=VideoProcessor,
        media_stream_constraints={"video": True, "audio": False},
        rtc_configuration={
            "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
        }
    )

with col2:
    st.write("**Indikator:**")
    st.success("Hijau: Aman")
    st.error("Merah: Bahaya")

# --- 6. LOOP CHECKER (JEMBATAN SUARA) ---
# Kode ini berjalan terus menerus di background untuk cek status alarm
if ctx.state.playing:
    while True:
        if ctx.video_processor:
            if ctx.video_processor.alarm_active:
                # INJECT SUARA JIKA ALARM AKTIF
                sound_placeholder.markdown(BEEP_SOUND_HTML, unsafe_allow_html=True)
            else:
                # MATIKAN SUARA JIKA AMAN
                sound_placeholder.empty()
        
        time.sleep(1) # Jeda 1 detik biar server tidak berat