import cv2
import mediapipe as mp
from scipy.spatial import distance as dist

# ---------------- MEDIAPIPE ----------------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh()

# ---------------- MAR FUNCTION ----------------
def calculate_MAR(coords):
    A = dist.euclidean(coords[13], coords[14])
    B = dist.euclidean(coords[78], coords[308])
    return A / B

# ---------------- CAMERA ----------------
cap = cv2.VideoCapture(0)

# 🔥 Set camera resolution (HD)
cap.set(3, 1280)
cap.set(4, 720)

# 🔥 FULLSCREEN WINDOW
cv2.namedWindow("Yawn Detection (MAR)", cv2.WINDOW_NORMAL)
cv2.setWindowProperty("Yawn Detection (MAR)", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

yawn_counter = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 🔥 Resize frame to fill screen
    frame = cv2.resize(frame, (1280, 720))

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    status = "NO YAWN"

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            h, w, _ = frame.shape

            coords = [(int(lm.x * w), int(lm.y * h)) for lm in face_landmarks.landmark]

            mar = calculate_MAR(coords)

            # 🔥 Tuned threshold
            if mar > 0.42:
                yawn_counter += 1
            else:
                yawn_counter = 0

            # 🔥 Fast detection
            if yawn_counter > 3:
                status = "YAWNING"
            else:
                status = "NO YAWN"

            # Draw mouth points
            for i in [13, 14, 78, 308]:
                x, y = coords[i]
                cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)

            # Display MAR
            cv2.putText(frame, f"MAR: {mar:.2f}", (30, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # ---------------- DISPLAY ----------------
    cv2.putText(frame, status, (30, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)

    cv2.putText(frame, f"Yawn Frames: {yawn_counter}", (30, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    cv2.imshow("Yawn Detection (MAR)", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()