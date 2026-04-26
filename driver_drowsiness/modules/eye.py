from scipy.spatial import distance as dist

def calculate_EAR(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

def get_eye_status(coords, closed_counter):
    left_eye_idx = [33,160,158,133,153,144]
    right_eye_idx = [362,385,387,263,373,380]

    left_eye = [coords[i] for i in left_eye_idx]
    right_eye = [coords[i] for i in right_eye_idx]

    ear = (calculate_EAR(left_eye) + calculate_EAR(right_eye)) / 2.0

    if ear < 0.23:
        closed_counter += 1
    else:
        closed_counter = 0

    return ear, closed_counter