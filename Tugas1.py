import cv2
import numpy as np
import matplotlib.pyplot as plt
import time
from sklearn.cluster import KMeans
import math

# ==========================================
# 1. LOAD 3 CITRA
# ==========================================

image_files = ["Terang.jpeg", "Normal.jpeg", "Redup.jpeg"]
images = []

for file in image_files:
    img = cv2.imread(file)
    if img is None:
        raise ValueError(f"Gambar {file} tidak ditemukan")
    images.append(img)

# ==========================================
# 2. FUNGSI KUANTISASI
# ==========================================

def uniform_quantization(image, levels=16):
    step = 256 // levels
    return (image // step)

def dequantize_uniform(q_image, levels=16):
    step = 256 // levels
    return (q_image * step).astype(np.uint8)

def kmeans_quantization(image, k=16):
    Z = image.reshape((-1,1)).astype(np.float32)
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(Z)
    centers = np.uint8(kmeans.cluster_centers_)
    labels = kmeans.labels_
    quantized = centers[labels.flatten()]
    return quantized.reshape(image.shape)

# ==========================================
# 3. METRIK KUALITAS
# ==========================================

def mse(original, compressed):
    return np.mean((original - compressed) ** 2)

def psnr(original, compressed):
    mse_val = mse(original, compressed)
    if mse_val == 0:
        return 100
    return 20 * math.log10(255.0 / math.sqrt(mse_val))

# ==========================================
# 4. ANALISIS FREKUENSI (Nyquist)
# ==========================================

def high_frequency_energy(image):
    f = np.fft.fft2(image)
    fshift = np.fft.fftshift(f)
    magnitude = np.abs(fshift)
    return np.sum(magnitude)

def memory_size(image):
    return image.nbytes / 1024  # KB
def bit_depth_from_levels(levels):
    return math.ceil(math.log2(levels))

def theoretical_compression_ratio(original_bits=8, quant_levels=16):
    new_bits = bit_depth_from_levels(quant_levels)
    return original_bits / new_bits

# ==========================================
# 5. PROSES ANALISIS
# ==========================================

for idx, img in enumerate(images):

    print("\n=================================================")
    print(f"ANALISIS CITRA: {image_files[idx]}")
    print("=================================================")

    # ===============================
    # KONVERSI WARNA + WAKTU
    # ===============================
    start = time.time()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    t_gray = time.time() - start

    start = time.time()
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    t_hsv = time.time() - start

    start = time.time()
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    t_lab = time.time() - start

    print(f"Waktu Gray : {t_gray:.6f}s")
    print(f"Waktu HSV  : {t_hsv:.6f}s")
    print(f"Waktu LAB  : {t_lab:.6f}s")

    # ===============================
    # KUANTISASI UNIFORM + WAKTU
    # ===============================
    start = time.time()
    gray_q = uniform_quantization(gray)
    gray_u = dequantize_uniform(gray_q)
    t_gray_uniform = time.time() - start

    start = time.time()
    gray_k = kmeans_quantization(gray)
    t_gray_kmeans = time.time() - start

    print(f"Waktu Gray Uniform  : {t_gray_uniform:.6f}s")
    print(f"Waktu Gray KMeans   : {t_gray_kmeans:.6f}s")

    hsv_u = np.zeros_like(hsv)
    hsv_k = np.zeros_like(hsv)
    for c in range(3):
        hsv_u[:,:,c] = dequantize_uniform(uniform_quantization(hsv[:,:,c]))
        hsv_k[:,:,c] = kmeans_quantization(hsv[:,:,c])

    lab_u = np.zeros_like(lab)
    lab_k = np.zeros_like(lab)
    for c in range(3):
        lab_u[:,:,c] = dequantize_uniform(uniform_quantization(lab[:,:,c]))
        lab_k[:,:,c] = kmeans_quantization(lab[:,:,c])

    # ===============================
    # MEMORI & RASIO KOMPRESI (TEORITIS)
    # ===============================

    print("\n--- Ukuran Memori Fisik (KB) ---")
    print(f"RGB Asli  : {memory_size(img):.2f} KB")
    print(f"Gray Asli : {memory_size(gray):.2f} KB")
    print(f"HSV Asli  : {memory_size(hsv):.2f} KB")
    print(f"LAB Asli  : {memory_size(lab):.2f} KB")

    # Hitung rasio kompresi teoritis (8-bit → 16 level)
    ratio_theoretical = theoretical_compression_ratio(8, 16)

    print("\n--- Rasio Kompresi Teoritis (8-bit → 16 level) ---")
    print(f"Gray  : {ratio_theoretical:.2f} : 1")
    print(f"HSV   : {ratio_theoretical:.2f} : 1")
    print(f"LAB   : {ratio_theoretical:.2f} : 1")

    # Hitung ukuran efektif berbasis bit-depth
    original_bits = 8
    new_bits = bit_depth_from_levels(16)

    gray_pixels = gray.size
    hsv_pixels = hsv.size
    lab_pixels = lab.size

    gray_original_bits = gray_pixels * original_bits
    gray_compressed_bits = gray_pixels * new_bits

    hsv_original_bits = hsv_pixels * original_bits
    hsv_compressed_bits = hsv_pixels * new_bits

    lab_original_bits = lab_pixels * original_bits
    lab_compressed_bits = lab_pixels * new_bits

    print("\n--- Ukuran Bit Efektif ---")
    print(f"Gray  Asli (bit): {gray_original_bits}")
    print(f"Gray  Quant(bit): {gray_compressed_bits}")
    print(f"HSV   Asli (bit): {hsv_original_bits}")
    print(f"HSV   Quant(bit): {hsv_compressed_bits}")
    print(f"LAB   Asli (bit): {lab_original_bits}")
    print(f"LAB   Quant(bit): {lab_compressed_bits}")
    # ===============================
    # PSNR
    # ===============================
    print(f"PSNR Gray Uniform : {psnr(gray, gray_u):.2f} dB")
    print(f"PSNR Gray KMeans  : {psnr(gray, gray_k):.2f} dB")

    # ===============================
    # HISTOGRAM GRAY
    # ===============================
    plt.figure(figsize=(15,4))
    plt.subplot(1,3,1)
    plt.hist(gray.ravel(), bins=256)
    plt.title("Gray Asli")

    plt.subplot(1,3,2)
    plt.hist(gray_u.ravel(), bins=16)
    plt.title("Gray Uniform")

    plt.subplot(1,3,3)
    plt.hist(gray_k.ravel(), bins=16)
    plt.title("Gray KMeans")
    plt.tight_layout()
    plt.show()

    # ===============================
    # HISTOGRAM HSV (ASLI)
    # ===============================
    plt.figure(figsize=(12,4))
    for c, title in enumerate(["H","S","V"]):
        plt.subplot(1,3,c+1)
        plt.hist(hsv[:,:,c].ravel(), bins=256)
        plt.title(f"HSV Asli - {title}")
    plt.tight_layout()
    plt.show()

    # ===============================
    # HISTOGRAM HSV - UNIFORM
    # ===============================
    plt.figure(figsize=(12,4))
    for c, title in enumerate(["H","S","V"]):
        plt.subplot(1,3,c+1)
        plt.hist(hsv_u[:,:,c].ravel(), bins=16)
        plt.title(f"HSV Uniform - {title}")
    plt.tight_layout()
    plt.show()

    # ===============================
    # HISTOGRAM HSV - KMEANS
    # ===============================
    plt.figure(figsize=(12,4))
    for c, title in enumerate(["H","S","V"]):
        plt.subplot(1,3,c+1)
        plt.hist(hsv_k[:,:,c].ravel(), bins=16)
        plt.title(f"HSV KMeans - {title}")
    plt.tight_layout()
    plt.show()

    # ===============================
    # HISTOGRAM LAB (ASLI)
    # ===============================
    plt.figure(figsize=(12,4))
    for c, title in enumerate(["L","a","b"]):
        plt.subplot(1,3,c+1)
        plt.hist(lab[:,:,c].ravel(), bins=256)
        plt.title(f"LAB Asli - {title}")
    plt.tight_layout()
    plt.show()

    # ===============================
    # HISTOGRAM LAB - UNIFORM
    # ===============================
    plt.figure(figsize=(12,4))
    for c, title in enumerate(["L","a","b"]):
        plt.subplot(1,3,c+1)
        plt.hist(lab_u[:,:,c].ravel(), bins=16)
        plt.title(f"LAB Uniform - {title}")
    plt.tight_layout()
    plt.show()

    # ===============================
    # HISTOGRAM LAB - KMEANS
    # ===============================
    plt.figure(figsize=(12,4))
    for c, title in enumerate(["L","a","b"]):
        plt.subplot(1,3,c+1)
        plt.hist(lab_k[:,:,c].ravel(), bins=16)
        plt.title(f"LAB KMeans - {title}")
    plt.tight_layout()
    plt.show()
    # ===============================
    # ANALISIS FREKUENSI
    # ===============================
    hf_original = high_frequency_energy(gray)
    hf_quant = high_frequency_energy(gray_u)
    loss_percent = ((hf_original - hf_quant) / hf_original) * 100

    print(f"Energi Frekuensi Tinggi Asli  : {hf_original:.2f}")
    print(f"Energi Frekuensi Tinggi Quant : {hf_quant:.2f}")
    print(f"Kehilangan Energi (%)         : {loss_percent:.2f}%")

    # ===============================
    # SEGMENTASI
    # ===============================
    _, seg_gray = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY)

    lower_red = np.array([0, 50, 50])
    upper_red = np.array([10, 255, 255])
    seg_hsv = cv2.inRange(hsv, lower_red, upper_red)

    a_channel = lab[:,:,1]
    _, seg_lab = cv2.threshold(a_channel, 150, 255, cv2.THRESH_BINARY)

    print("Jumlah piksel terdeteksi:")
    print(f"Gray : {np.sum(seg_gray==255)}")
    print(f"HSV  : {np.sum(seg_hsv==255)}")
    print(f"LAB  : {np.sum(seg_lab==255)}")

    # ===============================
    # VISUALISASI
    # ===============================
    plt.figure(figsize=(12,6))
    plt.subplot(2,2,1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title("RGB Asli")

    plt.subplot(2,2,2)
    plt.imshow(gray_u, cmap='gray')
    plt.title("Gray Uniform")

    plt.subplot(2,2,3)
    plt.imshow(cv2.cvtColor(hsv_u, cv2.COLOR_HSV2RGB))
    plt.title("HSV Uniform")

    plt.subplot(2,2,4)
    plt.imshow(cv2.cvtColor(lab_u, cv2.COLOR_LAB2RGB))
    plt.title("LAB Uniform")

    plt.tight_layout()
    plt.show()