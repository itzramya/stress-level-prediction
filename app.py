import cv2
import numpy as np
from flask import Flask, render_template, Response



from fer import FER

app = Flask(__name__)

# Load the face detector and emotion recognition model
face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
emotion_detector = FER()

# Function to detect stress
def detect_stress(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    for (x, y, w, h) in faces:
        face_roi = frame[y:y+h, x:x+w]
        
        # Convert to RGB for FER
        face_rgb = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)
        
        # Detect emotions
        emotion_results = emotion_detector.detect_emotions(face_rgb)
        
        if emotion_results:
            emotions = emotion_results[0]["emotions"]
            max_emotion = max(emotions, key=emotions.get)  # Get the highest detected emotion
            max_percentage = round(emotions[max_emotion] * 100, 2)  # Convert to percentage

            # Calculate stress percentage (Angry + Fear + Sad)
            stress_level = emotions.get("angry", 0) + emotions.get("fear", 0) + emotions.get("sad", 0)
            stress_percentage = round(stress_level * 100, 2)

            # Define message based on stress level
            if stress_percentage > 60:
                message = "Take a break!"
                message_color = (0, 0, 255)  # Red
            else:
                message = "You're good!"
                message_color = (0, 255, 0)  # Green

            # Draw a rectangle around the face
            cv2.rectangle(frame, (x, y), (x + w, y + h), message_color, 2)
            
            # Display the dominant emotion and stress level
            text = f"{max_emotion.capitalize()}: {max_percentage}% | Stress: {stress_percentage}%"
            cv2.putText(frame, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, message_color, 2)
            
            # Display the stress message below the face
            cv2.putText(frame, message, (x, y + h + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, message_color, 2)

    return frame

# Video Streaming Generator
def generate_frames():
    cap = cv2.VideoCapture(0)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = detect_stress(frame)
        
        _, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

    cap.release()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(debug=True)
