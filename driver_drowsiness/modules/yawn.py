from scipy.spatial import distance as dist

def calculate_MAR(coords):
    A = dist.euclidean(coords[13], coords[14])
    B = dist.euclidean(coords[78], coords[308])
    return A / B

def get_yawn_status(coords, yawn_counter):
    mar = calculate_MAR(coords)

    if mar > 0.42:
        yawn_counter += 1
    else:
        yawn_counter = 0

    return mar, yawn_counter