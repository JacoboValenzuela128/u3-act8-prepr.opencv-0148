import cv2
import numpy as np

# Arath Valenzuela NC:0148

# --- 1. Carga de Imágenes ---
# Cargar la imagen a color (BGR)
img = cv2.imread('silla-coca.jpg', cv2.IMREAD_COLOR)

# Verificar que la imagen se haya cargado correctamente
if img is None:
    print("Error: No se pudo cargar 'silla-coca.jpg'. Verifica que el archivo exista y tenga extensión .jpg")
    exit()

# Aislar un solo canal (ejemplo dejando solo el canal verde activo)
img_verde = img.copy()
img_verde[:, :, 0] = 0  # Eliminar canal azul
img_verde[:, :, 2] = 0  # Eliminar canal rojo
cv2.imwrite('silla-coca_canal_verde.jpg', img_verde)


# --- 2. Versión en escala de grises ---
# Cargar la imagen directamente en escala de grises (un único canal)
img_gray = cv2.imread('silla-coca.jpg', cv2.IMREAD_GRAYSCALE)
cv2.imwrite('silla-coca_gris.jpg', img_gray)

rows, cols = img.shape[:2]


# --- 3. Detección de rostro y ojos ---
img_detecciones = img.copy()

if hasattr(cv2, 'CascadeClassifier'):
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_alt2.xml')
    eyes_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
    faces_detected = face_cascade.detectMultiScale(img_gray, scaleFactor=1.05, minNeighbors=2)
else:
    faces_detected = []

if len(faces_detected) > 0:
    print("¡Rostro detectado automáticamente en silla-coca!")
    (x, y, w, h) = faces_detected[0]
else:
    print("OpenCV no detectó un rostro automático en silla-coca. Usando coordenadas de respaldo...")
    # Coordenadas centrales por defecto (ajústalas si la imagen tiene rostro en otra zona)
    x = int(cols * 0.35)
    y = int(rows * 0.25)
    w = int(cols * 0.30)
    h = int(rows * 0.30)

# Dibujar el rectángulo del rostro detectado o delimitado
cv2.rectangle(img_detecciones, (x, y), (x + w, y + h), (0, 255, 0), 3)

# Buscar ojos dentro de esa región
if hasattr(cv2, 'CascadeClassifier'):
    eyes = eyes_cascade.detectMultiScale(img_gray[y:y+h, x:x+w], scaleFactor=1.05, minNeighbors=2)
    for (ex, ey, ew, eh) in eyes:
        cv2.rectangle(img_detecciones, (x + ex, y + ey), (x + ex + ew, y + ey + eh), (255, 255, 255), 2)

cv2.imwrite('silla-coca_rostro_ojos.jpg', img_detecciones)


# --- 4. Enderezar la imagen ---
angulo = 0  # Cambia este valor si la imagen necesita rotación
M = cv2.getRotationMatrix2D((cols / 2, rows / 2), angulo, 1)
img_rotated = cv2.warpAffine(img, M, (cols, rows))
cv2.imwrite('silla-coca_enderezada.jpg', img_rotated)


# --- 5. Recorte de la región de interés ---
p = 20  # Margen adicional (padding) en píxeles
y1 = max(0, y - p)
y2 = min(rows, y + h + p)
x1 = max(0, x - p)
x2 = min(cols, x + w + p)

crop_img = img_rotated[y1:y2, x1:x2]
cv2.imwrite('silla-coca_recorte.jpg', crop_img)


# --- 6. Redimensionamiento de imágenes ---
# Cambiar el tamaño a 224x224 píxeles usando interpolación lineal
img_resized = cv2.resize(img, (224, 224), interpolation=cv2.INTER_LINEAR)
cv2.imwrite('silla-coca_redimensionada.jpg', img_resized)


# --- 7. Normalización ---
# Aplicar normalización visual Min-Max (valores entre 0 y 255)
norm_img = np.zeros((300, 300))
norm_img = cv2.normalize(img, norm_img, 0, 255, cv2.NORM_MINMAX)
cv2.imwrite('silla-coca_normalizada.jpg', norm_img)

print("Practica realizada por Arath Valenzuela NC:0148.")