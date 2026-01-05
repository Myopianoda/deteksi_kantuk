import streamlit as st
from streamlit_webrtc import webrtc_streamer
import cv2
import numpy as np
import tensorflow as tf
import av
import time
import base64

# --- SETUP HALAMAN ---
st.set_page_config(page_title="Deteksi Kantuk TFLite", layout="centered")
st.title("😴 Deteksi Kantuk (WebRTC Version)")

# --- 1. LOAD MODEL TFLITE ---
@st.cache_resource
def load_model():
    interpreter = tf.lite.Interpreter(model_path="deteksi-kantuk.tflite")
    interpreter.allocate_tensors()
    return interpreter

# Setup Cascade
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
        self.start_time_closed = None
        # Variabel ini akan dibaca oleh main loop untuk membunyikan suara
        self.alarm_active = False 

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        status_mata = "TIDAK TERDETEKSI"
        color_status = (200, 200, 200)
        
        # Reset alarm status setiap frame (default mati)
        current_alarm_state = False 

        for (x, y, w, h) in faces:
            cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)
            roi_gray = gray[y:y+h, x:x+w]
            roi_color = img[y:y+h, x:x+w]
            eyes = eye_cascade.detectMultiScale(roi_gray)
            
            if len(eyes) > 0:
                (ex, ey, ew, eh) = eyes[0]
                eye_img = roi_color[ey:ey+eh, ex:ex+ew]
                eye_input = cv2.resize(eye_img, (64, 64))
                eye_input = cv2.cvtColor(eye_input, cv2.COLOR_BGR2RGB)
                eye_input = eye_input.astype(np.float32) / 255.0
                eye_input = np.expand_dims(eye_input, axis=0)
                
                interpreter.set_tensor(input_details[0]['index'], eye_input)
                interpreter.invoke()
                prediction = interpreter.get_tensor(output_details[0]['index'])
                
                probabilitas = prediction[0][0]
                
                # SESUAIKAN LOGIKA JIKA TERBALIK (misal ubah > jadi <)
                if probabilitas > 0.5: 
                    status_mata = "TERBUKA"
                    color_status = (0, 255, 0)
                    self.start_time_closed = None
                else:
                    status_mata = "TERTUTUP"
                    color_status = (0, 0, 255)
                    
                    if self.start_time_closed is None:
                        self.start_time_closed = time.time()
                    
                    duration = time.time() - self.start_time_closed
                    cv2.putText(img, f"Tutup: {duration:.1f}s", (10, 60),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
                    
                    # Jika tertutup > 2 detik, aktifkan ALARM
                    if duration > 2.0:
                        cv2.putText(img, "BANGUN!!!", (50, 200),
                                    cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 5)
                        cv2.rectangle(img, (0,0), (img.shape[1], img.shape[0]), (0,0,255), 20)
                        current_alarm_state = True # Tandai alarm nyala

        # Update status alarm global class
        self.alarm_active = current_alarm_state

        cv2.putText(img, f"Status: {status_mata}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color_status, 2)
        return av.VideoFrame.from_ndarray(img, format="bgr24")

# --- 3. TAMPILAN UTAMA & LOGIKA SUARA ---

# Container kosong untuk menaruh kode suara
sound_placeholder = st.empty()

ctx = webrtc_streamer(
    key="drowsiness-alarm",
    video_processor_factory=VideoProcessor,
    media_stream_constraints={"video": True, "audio": False},
    rtc_configuration={
        "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
    }
)

# Kode HTML untuk suara Beep (Base64) - Tidak perlu file mp3 luar
# Ini adalah suara "Beep" pendek
alarm_sound_html = """
<audio autoplay>
  <source src="data:audio/wav;base64,UklGRl9vT19XQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YU" type="audio/wav">
</audio>
<script>
  var audio = new Audio("https://actions.google.com/sounds/v1/alarms/beep_short.ogg");
  audio.play();
</script>
"""

# --- LOOPING PENGECEKAN SUARA ---
# Trik agar Streamlit terus mengecek status alarm tanpa refresh halaman
if ctx.state.playing:
    while True:
        if ctx.video_processor:
            # Ambil status dari processor
            if ctx.video_processor.alarm_active:
                # Jika status True, masukkan kode HTML suara ke placeholder
                sound_placeholder.markdown(alarm_sound_html, unsafe_allow_html=True)
            else:
                # Jika aman, kosongkan placeholder biar diam
                sound_placeholder.empty()
        
        # Jeda sedikit agar CPU tidak jebol
        time.sleep(1)