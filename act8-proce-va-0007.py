from pathlib import Path
import cv2
import numpy as np

print("Alexandro Aguilar NC 0007")
RUTA_IMAGEN = "imagen-0007/image.png"
CARPETA_SALIDA = Path("salidas_0007")
CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)


def calcular_angulo_ojos(eyes_list):
  """Calcula el ángulo en grados entre los centros de los dos primeros ojos detectados."""
  if len(eyes_list) < 2:
    return 0.0

  # Ordenar por coordenada x (izquierda a derecha)
  ojos_ordenados = sorted(eyes_list, key=lambda e: e[0])
  (ex1, ey1, ew1, eh1) = ojos_ordenados[0]
  (ex2, ey2, ew2, eh2) = ojos_ordenados[1]

  centro1 = (ex1 + ew1 / 2.0, ey1 + eh1 / 2.0)
  centro2 = (ex2 + ew2 / 2.0, ey2 + eh2 / 2.0)

  dy = centro2[1] - centro1[1]
  dx = centro2[0] - centro1[0]
  if dx == 0:
    return 0.0

  return float(np.degrees(np.arctan2(dy, dx)))


def normalizar_por_canal(imagen):
  """Normaliza cada canal a media 0 y desviación estándar 1 (útil para redes neuronales)."""
  img_float = imagen.astype(np.float32)
  if img_float.ndim == 2:
    media = np.mean(img_float)
    std = np.std(img_float)
    return (img_float - media) / (std if std > 1e-8 else 1.0)

  canales_norm = []
  for c in range(img_float.shape[2]):
    canal = img_float[:, :, c]
    media = np.mean(canal)
    std = np.std(canal)
    canales_norm.append((canal - media) / (std if std > 1e-8 else 1.0))
  return np.stack(canales_norm, axis=-1)


# 1. Carga de imagen a color
img = cv2.imread(RUTA_IMAGEN, cv2.IMREAD_COLOR)
if img is None:
  raise FileNotFoundError(f"No se pudo cargar la imagen '{RUTA_IMAGEN}'.")

cv2.imshow("albert-0007.jpg", img)
cv2.waitKey(0)
cv2.destroyAllWindows()

# Dimensiones de la imagen
print("Tipo de objeto:", type(img))  # <class 'numpy.ndarray'>
print("Dimensiones (alto, ancho, canales):", img.shape)
cv2.imwrite(str(CARPETA_SALIDA / "01_original_color.jpg"), img)

# 2. Separación y guardado de canales BGR
b, g, r = cv2.split(img)
zeros = np.zeros_like(b)

blue_img = cv2.merge([b, zeros, zeros])
green_img = cv2.merge([zeros, g, zeros])
red_img = cv2.merge([zeros, zeros, r])

cv2.imwrite(str(CARPETA_SALIDA / "02_canal_azul.jpg"), blue_img)
cv2.imwrite(str(CARPETA_SALIDA / "02_canal_verde.jpg"), green_img)
cv2.imwrite(str(CARPETA_SALIDA / "02_canal_rojo.jpg"), red_img)

cv2.imshow("Canal azul 0007", blue_img)
cv2.imshow("Canal verde 0007", green_img)
cv2.imshow("Canal rojo 0007", red_img)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 3. Versión en escala de grises
gray = cv2.imread(RUTA_IMAGEN, cv2.IMREAD_GRAYSCALE)
if gray is None:
  raise FileNotFoundError(
      f"No se pudo cargar '{RUTA_IMAGEN}' en escala de grises."
  )

cv2.imwrite(str(CARPETA_SALIDA / "03_escala_grises.jpg"), gray)
cv2.imshow("albert-0007.jpg (Grises)", gray)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 4. Detección de rostro y ojos + enderezado + recorte con padding
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
eyes_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)

faces_detected = face_cascade.detectMultiScale(
    gray, scaleFactor=1.1, minNeighbors=5
)
vis_img = img.copy()
rows, cols = gray.shape[:2]
p = 10  # padding del recorte
angulo_rotacion = 15.0  # ángulo de respaldo si no se detectan 2 ojos

if len(faces_detected) > 0:
  (x, y, w, h) = faces_detected[0]
  cv2.rectangle(vis_img, (x, y), (x + w, y + h), (0, 255, 0), 2)

  roi_gray = gray[y : y + h, x : x + w]
  eyes = eyes_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=5)
  for ex, ey, ew, eh in eyes:
    cv2.rectangle(
        vis_img, (x + ex, y + ey), (x + ex + ew, y + ey + eh), (255, 255, 255), 1
    )

  if len(eyes) >= 2:
    angulo_rotacion = calcular_angulo_ojos(eyes)
    print(f"Ángulo calculado entre ojos: {angulo_rotacion:.2f}°")
  else:
    print(
        "Menos de 2 ojos detectados; usando ángulo por defecto:"
        f" {angulo_rotacion}°"
    )

  # Enderezar/rotar la imagen original a color
  M = cv2.getRotationMatrix2D((cols / 2.0, rows / 2.0), angulo_rotacion, 1.0)
  img_rotated = cv2.warpAffine(img, M, (cols, rows))

  # Recorte con padding protegido dentro de los límites
  y1 = max(0, y - p + 1)
  y2 = min(rows, y + h + p)
  x1 = max(0, x - p + 1)
  x2 = min(cols, x + w + p)
  crop_img = img_rotated[y1:y2, x1:x2]
  cv2.imwrite(str(CARPETA_SALIDA / "05_crop.jpg"), crop_img)
else:
  print("No se detectaron rostros con haarcascade_frontalface_default.xml.")
  M = cv2.getRotationMatrix2D((cols / 2.0, rows / 2.0), angulo_rotacion, 1.0)
  img_rotated = cv2.warpAffine(img, M, (cols, rows))
  crop_img = img_rotated

cv2.imwrite(str(CARPETA_SALIDA / "04_deteccion_cara_ojos.jpg"), vis_img)
cv2.imwrite(str(CARPETA_SALIDA / "04_rotada.jpg"), img_rotated)

cv2.imshow("Deteccion cara y ojos", vis_img)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 5. Redimensionamiento comparando INTER_AREA, INTER_CUBIC e INTER_LINEAR
target_width, target_height = 300, 300
target_size = (target_width, target_height)

base_resize = crop_img if crop_img.size > 0 else img_rotated

img_area = cv2.resize(base_resize, target_size, interpolation=cv2.INTER_AREA)
img_cubic = cv2.resize(base_resize, target_size, interpolation=cv2.INTER_CUBIC)
img_linear = cv2.resize(base_resize, target_size, interpolation=cv2.INTER_LINEAR)

cv2.imwrite(str(CARPETA_SALIDA / "06_resize_area.jpg"), img_area)
cv2.imwrite(str(CARPETA_SALIDA / "06_resize_cubic.jpg"), img_cubic)
cv2.imwrite(str(CARPETA_SALIDA / "06_resize_linear.jpg"), img_linear)

cv2.imshow("INTER_AREA", img_area)
cv2.imshow("INTER_CUBIC", img_cubic)
cv2.imshow("INTER_LINEAR", img_linear)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 6. Normalización (rango 0-255 para guardar/visualizar + media 0 / std 1 para redes neuronales)
norm_uint8 = cv2.normalize(
    img_area, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U
)
cv2.imwrite(str(CARPETA_SALIDA / "07_normalizada_0_255.jpg"), norm_uint8)

tensor_norm = normalizar_por_canal(img_area)
np.save(str(CARPETA_SALIDA / "07_normalizada_media0_std1.npy"), tensor_norm)
print(
    "Tensor normalizado por canal listo para red neuronal -> shape:",
    tensor_norm.shape,
    "| media aprox:",
    round(float(np.mean(tensor_norm)), 4),
    "| std aprox:",
    round(float(np.std(tensor_norm)), 4),
)

cv2.imshow("Normalizada (0-255)", norm_uint8)
cv2.waitKey(0)
cv2.destroyAllWindows()

print(f"Proceso completado. Archivos guardados en '{CARPETA_SALIDA.resolve()}'.")
print("Alexandro Aguilar NC 0007")
