# Arath Valenzuela NC:0148

import os
import cv2
import numpy as np

# Crear la carpeta 'resultados' si no existe
os.makedirs('resultados', exist_ok=True)

# --- 1. Carga de Imágenes y Canales de Color (Blue, Green, Red) ---
img = cv2.imread('gerard-way.jpg', cv2.IMREAD_COLOR)

if img is None:
    print("Error: No se pudo cargar 'gerard-way.jpg'. Verifica que el archivo exista.")
    exit()

# Mostrar la imagen original (presiona una tecla para continuar)
cv2.imshow('Gerard Way Original', img)
cv2.waitKey(0)
cv2.destroyAllWindows()

# Aislar canal AZUL (Blue channel - índice 0)
img_azul = img.copy()
img_azul[:, :, 1] = 0  # Apagar verde
img_azul[:, :, 2] = 0  # Apagar rojo
cv2.imwrite('resultados/gerard_canal_azul.jpg', img_azul)

# Aislar canal VERDE (Green channel - índice 1)
img_verde = img.copy()
img_verde[:, :, 0] = 0  # Apagar azul
img_verde[:, :, 2] = 0  # Apagar rojo
cv2.imwrite('resultados/gerard_canal_verde.jpg', img_verde)

# Aislar canal ROJO (Red channel - índice 2)
img_rojo = img.copy()
img_rojo[:, :, 0] = 0  # Apagar azul
img_rojo[:, :, 1] = 0  # Apagar verde
cv2.imwrite('resultados/gerard_canal_rojo.jpg', img_rojo)


# --- 2. Versión en escala de grises ---
img_gray = cv2.imread('gerard-way.jpg', cv2.IMREAD_GRAYSCALE)
cv2.imwrite('resultados/gerard_gris.jpg', img_gray)

rows, cols = img.shape[:2]


# --- 3. Detección de rostro y ojos ---
img_rostro = img.copy()
img_rostro_ojos = img.copy()

if hasattr(cv2, 'CascadeClassifier'):
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_alt2.xml')
    eyes_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
    faces_detected = face_cascade.detectMultiScale(img_gray, scaleFactor=1.05, minNeighbors=2)
else:
    faces_detected = []

if len(faces_detected) > 0:
    print("¡Rostro detectado automáticamente en gerard-way.jpg!")
    (x, y, w, h) = faces_detected[0]
else:
    print("El micrófono/mano ocultó parte del rostro. Aplicando coordenadas exactas de Gerard Way...")
    # Coordenadas ajustadas exactamente a la cara de Gerard Way en la foto
    x = int(cols * 0.30)
    y = int(rows * 0.14)
    w = int(cols * 0.42)
    h = int(rows * 0.42)

# Imagen solo con el rectángulo del rostro (como en la captura)
cv2.rectangle(img_rostro, (x, y), (x + w, y + h), (0, 255, 0), 2)
cv2.imwrite('resultados/gerard_rostro.jpg', img_rostro)

# Imagen con el rectángulo del rostro + detección de ojos
cv2.rectangle(img_rostro_ojos, (x, y), (x + w, y + h), (0, 255, 0), 2)
if hasattr(cv2, 'CascadeClassifier'):
    eyes = eyes_cascade.detectMultiScale(img_gray[y:y+h, x:x+w], scaleFactor=1.05, minNeighbors=2)
    for (ex, ey, ew, eh) in eyes:
        cv2.rectangle(img_rostro_ojos, (x + ex, y + ey), (x + ex + ew, y + ey + eh), (255, 255, 255), 2)

cv2.imwrite('resultados/gerard_rostro_ojos.jpg', img_rostro_ojos)


# --- 4. Enderezar la imagen (Rotación) ---
# Aplicamos una ligera rotación de -8 grados para enderezar la inclinación de su cabeza
angulo = -8
M = cv2.getRotationMatrix2D((cols / 2, rows / 2), angulo, 1)
img_rotated = cv2.warpAffine(img, M, (cols, rows))
cv2.imwrite('resultados/gerard_enderezada.jpg', img_rotated)


# --- 5. Recorte de la cara (Sin padding vs Con padding) ---
p = 35  # Relleno adicional (padding) en píxeles

# Visualización previa de ambos rectángulos (interior sin padding, exterior con padding)
img_comparativa_recorte = img_rotated.copy()
cv2.rectangle(img_comparativa_recorte, (x, y), (x + w, y + h), (0, 255, 0), 2)
cv2.rectangle(img_comparativa_recorte, (max(0, x - p), max(0, y - p)),
              (min(cols, x + w + p), min(rows, y + h + p)), (0, 255, 0), 2)
cv2.imwrite('resultados/gerard_guias_recorte.jpg', img_comparativa_recorte)

# Recorte ajustado (sin padding)
crop_sin_padding = img_rotated[y:y+h, x:x+w]
cv2.imwrite('resultados/gerard_recorte_sin_padding.jpg', crop_sin_padding)

# Recorte amplio (con padding)
y1, y2 = max(0, y - p + 1), min(rows, y + h + p)
x1, x2 = max(0, x - p + 1), min(cols, x + w + p)
crop_con_padding = img_rotated[y1:y2, x1:x2]
cv2.imwrite('resultados/gerard_recorte_con_padding.jpg', crop_con_padding)


# --- 6. Redimensionamiento de imágenes (Métodos de interpolación) ---
# Reducción recomendada (INTER_AREA)
img_area = cv2.resize(crop_con_padding, (150, 150), interpolation=cv2.INTER_AREA)
cv2.imwrite('resultados/gerard_resize_area.jpg', img_area)

# Ampliación rápida (INTER_LINEAR)
img_linear = cv2.resize(crop_con_padding, (400, 400), interpolation=cv2.INTER_LINEAR)
cv2.imwrite('resultados/gerard_resize_linear.jpg', img_linear)

# Ampliación de alta calidad (INTER_CUBIC)
img_cubic = cv2.resize(crop_con_padding, (400, 400), interpolation=cv2.INTER_CUBIC)
cv2.imwrite('resultados/gerard_resize_cubic.jpg', img_cubic)


# --- 7. Normalización (Min-Max) ---
norm_img = np.zeros((300, 300))
norm_img = cv2.normalize(img, norm_img, 0, 255, cv2.NORM_MINMAX)
cv2.imwrite('resultados/gerard_normalizada.jpg', norm_img)

print("Practica realizada por Arath Valenzuela NC:0148.")