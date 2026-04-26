def get_head_tilt(coords):
    nose_y = coords[1][1]
    chin_y = coords[152][1]

    tilt = abs(nose_y - chin_y)

    if tilt < 80:
        return tilt, "TILTED"
    else:
        return tilt, "NORMAL"