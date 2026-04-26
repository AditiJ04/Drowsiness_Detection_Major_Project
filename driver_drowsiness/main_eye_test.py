import cv2
import mediapipe as mp
import numpy as np
from scipy.spatial import distance as dist

# ---------------- MEDIAPIPE ----------------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh()

# ---------------- EAR FUNCTION ----------------
def calculate_EAR(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

# ---------------- CAMERA ----------------
cap = cv2.VideoCapture(0)

# 🔥 Set camera resolution (HD)
cap.set(3, 1280)
cap.set(4, 720)

# 🔥 FULLSCREEN WINDOW
cv2.namedWindow("Drowsiness Detection (EAR)", cv2.WINDOW_NORMAL)
cv2.setWindowProperty("Drowsiness Detection (EAR)", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

closed_counter = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 🔥 Resize frame to fill screen
    frame = cv2.resize(frame, (1280, 720))

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    status = "LOW ALERT"

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            h, w, _ = frame.shape

            coords = [(int(lm.x * w), int(lm.y * h)) for lm in face_landmarks.landmark]

            # Eye landmarks
            left_eye_idx = [33,160,158,133,153,144]
            right_eye_idx = [362,385,387,263,373,380]

            left_eye = [coords[i] for i in left_eye_idx]
            right_eye = [coords[i] for i in right_eye_idx]

            ear = (calculate_EAR(left_eye) + calculate_EAR(right_eye)) / 2.0

            # ---------------- LOGIC ----------------
            if ear < 0.23:
                closed_counter += 1
            else:
                closed_counter = 0

            # ---------------- ALERT LEVEL ----------------
            if closed_counter > 30:
                status = "DROWSY"
            elif closed_counter > 15:
                status = "MEDIUM ALERT"
            else:
                status = "LOW ALERT"

            # Draw eye landmarks
            for (x, y) in left_eye + right_eye:
                cv2.circle(frame, (x,y), 2, (0,255,0), -1)

            # Display EAR
            cv2.putText(frame, f"EAR: {ear:.2f}", (30,130),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    # ---------------- DISPLAY ----------------
    cv2.putText(frame, f"ALERT: {status}", (30,60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,0,255), 3)

    cv2.putText(frame, f"Closed Frames: {closed_counter}", (30,100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2)

    cv2.imshow("Drowsiness Detection (EAR)", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()