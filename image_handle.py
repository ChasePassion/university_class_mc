import numpy as np
import cv2

kernels = {
    'Cross_5x5': np.array([[0, 0, 1, 0, 0],
                           [0, 0, 1, 0, 0],
                           [1, 1, 1, 1, 1],
                           [0, 0, 1, 0, 0],
                           [0, 0, 1, 0, 0]], dtype=np.float32),
    'Cross_7x7': np.array([[0, 0, 0, 1, 0, 0, 0],
                           [0, 0, 0, 1, 0, 0, 0],
                           [0, 0, 0, 1, 0, 0, 0],
                           [1, 1, 1, 1, 1, 1, 1],
                           [0, 0, 0, 1, 0, 0, 0],
                           [0, 0, 0, 1, 0, 0, 0],
                           [0, 0, 0, 1, 0, 0, 0]], dtype=np.float32),
    'Box_5x5': np.ones((5, 5), dtype=np.float32),
    'Box_7x7': np.ones((7, 7), dtype=np.float32),
}

def normalization(image_data):
    image_data = np.clip(image_data, 0.0, 1.0)
    return image_data

def calculate_image_entropy(image):
    if len(image.shape) == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
    hist = hist / hist.sum()
    return -np.sum(hist * np.log2(hist + 1e-10))

def scalar_quantization(image, num_intervals, left=True):
    image_float = image.astype(np.float32) / 255.0
    interval_size = 1.0 / num_intervals
    quantized = np.round(image_float / interval_size) * interval_size
    if not left:
        quantized += interval_size / 2
        quantized = normalization(quantized)
    return (quantized * 255).astype(np.uint8)

def adaptive_scalar_quantization(image):
    entropy = calculate_image_entropy(image)
    if entropy < 4.0:
        quantized = scalar_quantization(image, 2)
    elif 4.0 <= entropy <= 5.0:
        quantized = scalar_quantization(image, 4)
    else:
        quantized = scalar_quantization(image, 6)
        kernel = kernels['Cross_7x7']
        kernel /= np.sum(kernel)
        quantized = cv2.filter2D(quantized, -1, kernel)
    return quantized