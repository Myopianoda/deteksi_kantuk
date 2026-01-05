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

# --- 2. LOAD MODEL TFLITE & CASCADE ---
@st.cache_resource
def load_resources():
    try:
        interpreter = tf.lite.Interpreter(model_path="deteksi-kantuk.tflite")
        interpreter.allocate_tensors()
    except Exception as e:
        st.error(f"Gagal memuat model tflite: {e}")
        return None, None, None, None

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

    return interpreter, input_details, output_details, (face_cascade, eye_cascade)

interpreter, input_d, output_d, cascades = load_resources()
if not interpreter: st.stop()
face_cascade, eye_cascade = cascades

# --- 3. FITUR SUARA (AUDIO PLAYER) ---
# Kita gunakan File Audio Online yang pasti bunyi (Alarm Beep)
ALARM_URL = "https://www.soundjay.com/buttons/beep-01a.mp3"

st.info("👇 **LANGKAH 1: WAJIB TES SUARA DULU** 👇")
st.write("Klik tombol 'Play' di bawah ini. Kalau bunyi, berarti browser aman.")

# Player Audio Manual (Pancingan Paling Ampuh)
st.audio(ALARM_URL, format="audio/mp3")

# Kode HTML untuk Alarm Otomatis (Hidden)
alarm_sound_html = f"""
<audio autoplay>
  <source src="{ALARM_URL}" type="audio/mp3">
</audio>
"""

# --- 4. LOGIKA PEMROSESAN VIDEO ---
# --- GANTI BAGIAN CLASS VideoProcessor DENGAN INI ---
class VideoProcessor:
    def __init__(self):
        self.start_time_closed = None
        self.alarm_active = False 

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # --- PERBAIKAN 1: SETTINGAN LEBIH SENSITIF ---
        # scaleFactor: 1.1 (Lebih teliti) vs 1.3 (Lebih cepat tapi kurang teliti)
        # minNeighbors: 3 (Lebih gampang deteksi wajah) vs 5 (Lebih ketat)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3)
        
        status_mata = "Wajah Tidak Ada"
        color_status = (100, 100, 100) # Abu-abu
        alarm_now = False
        
        # Variabel debug untuk ditampilkan di layar
        debug_score = 0.0 

        for (x, y, w, h) in faces:
            cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)
            roi_gray = gray[y:y+h, x:x+w]
            roi_color = img[y:y+h, x:x+w]
            
            # Deteksi mata juga dilonggarkan (minNeighbors=3)
            eyes = eye_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=3)
            
            if len(eyes) > 0:
                (ex, ey, ew, eh) = eyes[0]
                eye_img = roi_color[ey:ey+eh, ex:ex+ew]
                eye_input = cv2.resize(eye_img, (64, 64))
                eye_input = cv2.cvtColor(eye_input, cv2.COLOR_BGR2RGB)
                eye_input = eye_input.astype(np.float32) / 255.0
                eye_input = np.expand_dims(eye_input, axis=0)
                
                interpreter.set_tensor(input_d[0]['index'], eye_input)
                interpreter.invoke()
                prediction = interpreter.get_tensor(output_d[0]['index'])
                
                # Simpan skor probabilitas
                probabilitas = prediction[0][0]
                debug_score = probabilitas 

                # --- PERBAIKAN 2: AMBANG BATAS (THRESHOLD) ---
                # Kalau merasa susah terdeteksi "Tertutup", coba naikkan angkanya
                # Misal: ganti 0.5 jadi 0.6 atau 0.4 (Tergantung hasil debugmu)
                THRESHOLD = 0.5 
                
                if probabilitas > THRESHOLD: 
                    status_mata = "TERBUKA"
                    color_status = (0, 255, 0) # Hijau
                    self.start_time_closed = None
                else:
                    status_mata = "TERTUTUP"
                    color_status = (0, 0, 255) # Merah
                    
                    if self.start_time_closed is None:
                        self.start_time_closed = time.time()
                    
                    duration = time.time() - self.start_time_closed
                    cv2.putText(img, f"Tutup: {duration:.1f}s", (10, 100),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                    
                    if duration > 2.0:
                        alarm_now = True
                        cv2.putText(img, "BANGUN!!!", (50, 200),
                                    cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 5)
                        cv2.rectangle(img, (0,0), (img.shape[1], img.shape[0]), (0,0,255), 20)
            
            else:
                status_mata = "Mata Tidak Ketemu"

        self.alarm_active = alarm_now
        
        # Tampilkan Status
        cv2.putText(img, status_mata, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color_status, 2)
        
        # --- PERBAIKAN 3: TAMPILKAN SKOR ANGKA ---
        # Ini penting biar kamu tahu kenapa dia bilang terbuka/tertutup
        cv2.putText(img, f"Skor: {debug_score:.4f}", (10, 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        return av.VideoFrame.from_ndarray(img, format="bgr24")

# --- 5. TAMPILAN WEBCAM ---
st.divider()
st.write("**LANGKAH 2: MULAI KAMERA**")

# Placeholder Audio Otomatis
sound_placeholder = st.empty()

ctx = webrtc_streamer(
    key="drowsiness-fix-sound",
    video_processor_factory=VideoProcessor,
    media_stream_constraints={"video": True, "audio": False},
    rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)

# --- 6. LOGIKA PEMBUNYI ALARM ---
if ctx.state.playing:
    while True:
        if ctx.video_processor:
            if ctx.video_processor.alarm_active:
                # Inject Audio HTML agar bunyi otomatis
                sound_placeholder.markdown(alarm_sound_html, unsafe_allow_html=True)
            else:
                # Kosongkan agar diam
                sound_placeholder.empty()
        time.sleep(1)