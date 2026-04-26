def get_proximity(face_w, face_h, prev_area=[0]):
    face_area = face_w * face_h

    # 🔥 smoothing
    if prev_area[0] == 0:
        prev_area[0] = face_area

    smoothed_area = int(0.7 * prev_area[0] + 0.3 * face_area)
    prev_area[0] = smoothed_area

    if smoothed_area < 30000:
        return smoothed_area, "FAR"
    elif smoothed_area > 85000:
        return smoothed_area, "TOO CLOSE"
    else:
        return smoothed_area, "NORMAL"