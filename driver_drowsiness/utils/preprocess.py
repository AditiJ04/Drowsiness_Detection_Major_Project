import cv2
import numpy as np

def preprocess(img):
    img = cv2.resize(img, (34, 26))  # width, height (IMPORTANT ORDER)

    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # grayscale

    img = img / 255.0

    img = img.reshape(1, 26, 34, 1)  # EXACT SHAPE

    return img