import cv2
import mediapipe as mp

from modules.eye import get_eye_status
from modules.yawn import get_yawn_status
from modules.head_tilt import get_head_tilt
from modules.proximity import get_proximity
from mlmodel import predict_state

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh()

cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

cv2.namedWindow("Driver Drowsiness System", cv2.WINDOW_NORMAL)
cv2.setWindowProperty("Driver Drowsiness System", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

closed_counter = 0
yawn_counter = 0

# 🔥 STABILITY PARAMETERS
YAWN_FRAMES = 10
STATUS_HOLD = 15

status = "LOW ALERT"
status_counter = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (1280, 720))
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    new_status = "LOW ALERT"

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            h, w, _ = frame.shape
            coords = [(int(lm.x*w), int(lm.y*h)) for lm in face_landmarks.landmark]

            # face box
            x_coords = [lm.x for lm in face_landmarks.landmark]
            y_coords = [lm.y for lm in face_landmarks.landmark]

            xmin, xmax = int(min(x_coords)*w), int(max(x_coords)*w)
            ymin, ymax = int(min(y_coords)*h), int(max(y_coords)*h)

            face_w = xmax - xmin
            face_h = ymax - ymin

            # modules
            ear, closed_counter = get_eye_status(coords, closed_counter)
            mar, yawn_counter = get_yawn_status(coords, yawn_counter)
            tilt, head_status = get_head_tilt(coords)
            face_area, distance_status = get_proximity(face_w, face_h)

            # 🔥 stable yawn
            yawn_active = yawn_counter > YAWN_FRAMES

            dist_flag = 1 if distance_status in ["NEAR", "TOO CLOSE"] else 0

            prediction = predict_state(ear, mar, tilt, dist_flag)

            # 🔥 decision
            if prediction == 0 or closed_counter > 30:
                new_status = "DROWSY"

            elif (
                yawn_active or
                head_status == "TILTED" or
                distance_status in ["FAR", "TOO CLOSE"]
            ):
                new_status = "MEDIUM ALERT"

            else:
                new_status = "LOW ALERT"

    # 🔥 STATUS HOLD (NO FLICKER)
    if new_status != status:
        status_counter += 1
        if status_counter > STATUS_HOLD:
            status = new_status
            status_counter = 0
    else:
        status_counter = 0

    # color
    color = (0,255,0)
    if status == "MEDIUM ALERT":
        color = (0,255,255)
    elif status == "DROWSY":
        color = (0,0,255)

    cv2.putText(frame, f"STATUS: {status}", (30,60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)

    cv2.imshow("Driver Drowsiness System", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()


"""
import cv2
import mediapipe as mp

from modules.eye import get_eye_status
from modules.yawn import get_yawn_status
from modules.head_tilt import get_head_tilt
from modules.proximity import get_proximity
from mlmodel import predict_state

# ---------------- MEDIAPIPE ----------------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh()

# ---------------- CAMERA ----------------
cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

cv2.namedWindow("Driver Drowsiness System", cv2.WINDOW_NORMAL)
cv2.setWindowProperty("Driver Drowsiness System", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

closed_counter = 0
yawn_counter = 0

# 🔥 STABILITY PARAMETERS
YAWN_FRAMES = 8
prev_status = "LOW ALERT"

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (1280, 720))

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    status = "LOW ALERT"

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            h, w, _ = frame.shape

            coords = [(int(lm.x * w), int(lm.y * h)) for lm in face_landmarks.landmark]

            # -------- FACE SIZE --------
            x_coords = [lm.x for lm in face_landmarks.landmark]
            y_coords = [lm.y for lm in face_landmarks.landmark]

            xmin, xmax = int(min(x_coords)*w), int(max(x_coords)*w)
            ymin, ymax = int(min(y_coords)*h), int(max(y_coords)*h)

            face_w = xmax - xmin
            face_h = ymax - ymin

            # -------- MODULES --------
            ear, closed_counter = get_eye_status(coords, closed_counter)
            mar, yawn_counter = get_yawn_status(coords, yawn_counter)
            tilt, head_status = get_head_tilt(coords)
            face_area, distance_status = get_proximity(face_w, face_h)

            # -------- STABLE YAWN --------
            yawn_active = yawn_counter > YAWN_FRAMES

            # -------- CONVERT DISTANCE --------
            dist_flag = 1 if distance_status in ["NEAR", "TOO CLOSE"] else 0

            # -------- ML PREDICTION --------
            prediction = predict_state(ear, mar, tilt, dist_flag)

            # -------- FINAL DECISION --------
            if prediction == 0 or closed_counter > 30:
                status = "DROWSY"

            elif (
                yawn_active or
                head_status == "TILTED" or
                distance_status in ["FAR", "TOO CLOSE"]
            ):
                status = "MEDIUM ALERT"

            else:
                status = "LOW ALERT"

            # -------- DISPLAY --------
            cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), (255,255,0), 2)

            cv2.putText(frame, f"EAR: {ear:.2f}", (30,130),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

            cv2.putText(frame, f"MAR: {mar:.2f}", (30,160),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

            cv2.putText(frame, f"Head: {head_status}", (30,190),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)

            cv2.putText(frame, f"Driver Distance: {distance_status}", (30,220),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)

            cv2.putText(frame, f"Area: {face_area}", (30,250),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    # 🔥 SMOOTH STATUS (NO FLICKER)
    if status != prev_status:
        prev_status = status

    display_status = prev_status

    # -------- STATUS COLOR --------
    color = (0,255,0)
    if display_status == "MEDIUM ALERT":
        color = (0,255,255)
    elif display_status == "DROWSY":
        color = (0,0,255)

    cv2.putText(frame, f"STATUS: {display_status}", (30,60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)

    cv2.imshow("Driver Drowsiness System", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
"""

"""
import cv2
import mediapipe as mp

from modules.eye import get_eye_status
from modules.yawn import get_yawn_status
from modules.head_tilt import get_head_tilt
from modules.proximity import get_proximity
from mlmodel import predict_state

# ---------------- MEDIAPIPE ----------------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh()

# ---------------- CAMERA ----------------
cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

cv2.namedWindow("Driver Drowsiness System", cv2.WINDOW_NORMAL)
cv2.setWindowProperty("Driver Drowsiness System", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

closed_counter = 0
yawn_counter = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (1280, 720))

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    status = "LOW ALERT"

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            h, w, _ = frame.shape

            coords = [(int(lm.x * w), int(lm.y * h)) for lm in face_landmarks.landmark]

            # -------- FACE SIZE --------
            x_coords = [lm.x for lm in face_landmarks.landmark]
            y_coords = [lm.y for lm in face_landmarks.landmark]

            xmin, xmax = int(min(x_coords)*w), int(max(x_coords)*w)
            ymin, ymax = int(min(y_coords)*h), int(max(y_coords)*h)

            face_w = xmax - xmin
            face_h = ymax - ymin

            # -------- MODULES --------
            ear, closed_counter = get_eye_status(coords, closed_counter)
            mar, yawn_counter = get_yawn_status(coords, yawn_counter)
            tilt, head_status = get_head_tilt(coords)
            face_area, distance_status = get_proximity(face_w, face_h)

            # -------- CONVERT DISTANCE --------
            dist_flag = 1 if distance_status in ["NEAR", "TOO CLOSE"] else 0

            # -------- ML PREDICTION --------
            prediction = predict_state(ear, mar, tilt, dist_flag)

            # -------- FINAL DECISION (HYBRID) --------
            if prediction == 0 or closed_counter > 30:
                status = "DROWSY"

            elif (
                yawn_counter > 3 or
                head_status == "TILTED" or
                distance_status in ["FAR", "TOO CLOSE"]
            ):
                status = "MEDIUM ALERT"

            else:
                status = "LOW ALERT"

            # -------- DISPLAY --------
            cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), (255,255,0), 2)

            cv2.putText(frame, f"EAR: {ear:.2f}", (30,130),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

            cv2.putText(frame, f"MAR: {mar:.2f}", (30,160),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

            cv2.putText(frame, f"Head: {head_status}", (30,190),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)

            cv2.putText(frame, f"Driver Distance: {distance_status}", (30,220),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)

            cv2.putText(frame, f"Area: {face_area}", (30,250),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    # -------- STATUS COLOR --------
    color = (0,255,0)

    if status == "MEDIUM ALERT":
        color = (0,255,255)
    elif status == "DROWSY":
        color = (0,0,255)

    cv2.putText(frame, f"STATUS: {status}", (30,60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)

    cv2.imshow("Driver Drowsiness System", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()

"""

"""
import cv2
import mediapipe as mp

from modules.eye import get_eye_status
from modules.yawn import get_yawn_status
from modules.head_tilt import get_head_tilt
from modules.proximity import get_proximity

# ---------------- MEDIAPIPE ----------------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh()

# ---------------- CAMERA ----------------
cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

cv2.namedWindow("Driver Drowsiness System", cv2.WINDOW_NORMAL)
cv2.setWindowProperty("Driver Drowsiness System", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

closed_counter = 0
yawn_counter = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (1280, 720))

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    status = "LOW ALERT"

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            h, w, _ = frame.shape

            coords = [(int(lm.x * w), int(lm.y * h)) for lm in face_landmarks.landmark]

            # -------- FACE SIZE --------
            x_coords = [lm.x for lm in face_landmarks.landmark]
            y_coords = [lm.y for lm in face_landmarks.landmark]

            xmin, xmax = int(min(x_coords)*w), int(max(x_coords)*w)
            ymin, ymax = int(min(y_coords)*h), int(max(y_coords)*h)

            face_w = xmax - xmin
            face_h = ymax - ymin

            # -------- MODULES --------
            ear, closed_counter = get_eye_status(coords, closed_counter)
            mar, yawn_counter = get_yawn_status(coords, yawn_counter)
            tilt, head_status = get_head_tilt(coords)
            face_area, distance_status = get_proximity(face_w, face_h)

            # -------- FINAL LOGIC --------
            if closed_counter > 30:
                status = "DROWSY"

            elif closed_counter > 15:
                status = "MEDIUM ALERT"

            elif yawn_counter > 3:
                status = "MEDIUM ALERT"

            elif head_status == "TILTED":
                status = "MEDIUM ALERT"

            # 🔥 PROXIMITY CONDITIONS
            elif distance_status == "TOO CLOSE":
                status = "MEDIUM ALERT"

            elif distance_status == "FAR":
                status = "MEDIUM ALERT"

            else:
                status = "LOW ALERT"

            # -------- DISPLAY --------
            cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), (255,255,0), 2)

            cv2.putText(frame, f"EAR: {ear:.2f}", (30,130),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

            cv2.putText(frame, f"MAR: {mar:.2f}", (30,160),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

            cv2.putText(frame, f"Head: {head_status}", (30,190),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)

            cv2.putText(frame, f"Driver Distance: {distance_status}", (30,220),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)

            cv2.putText(frame, f"Area: {face_area}", (30,250),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    # -------- STATUS COLOR --------
    color = (0,255,0)

    if status == "MEDIUM ALERT":
        color = (0,255,255)
    elif status == "DROWSY":
        color = (0,0,255)

    cv2.putText(frame, f"STATUS: {status}", (30,60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)

    cv2.imshow("Driver Drowsiness System", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()

"""