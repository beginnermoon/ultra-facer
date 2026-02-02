import cv2
import numpy as np

from utils.common import tensor2im

def measure_sharpness(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  
    laplacian = cv2.Laplacian(gray, cv2.CV_64F) 
    return np.var(laplacian)

def quality_criteria(images):
    img = np.array(tensor2im(images[0]))
    s = measure_sharpness(img)

    return s > 40