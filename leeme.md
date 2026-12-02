# UIII Act8 Preprocesamiento de Imágenes Faciales para Redes Neuronales usando OpenCV en Python
## Arath Valenzuela NC.0148
### El profesor pidio imagenes de artistas en vez de objetos para que todos los scripts funcionaran correctamente. 

## Gerard Way: vocalista principal de la banda 'My Chemical Romance'.

## 1. Imagen Original
![Gerard Way Original](gerard-way.jpg)

## 2. Separación de Canales de Color (BGR)
* **Canal Azul:**
![Canal Azul](resultados/gerard_canal_azul.jpg)

* **Canal Verde:**
![Canal Verde](resultados/gerard_canal_verde.jpg)

* **Canal Rojo:**
![Canal Rojo](resultados/gerard_canal_rojo.jpg)

## 3. Versión en Escala de Grises
![Escala de Grises](resultados/gerard_gris.jpg)

## 4. Detección de Rostro y Ojos
* **Detección de rostro:**
![Detección de rostro](resultados/gerard_rostro.jpg)

* **Detección de rostro y ojos:**
![Detección de rostro y ojos](resultados/gerard_rostro_ojos.jpg)

## 5. Enderezado de Imagen (Rotación)
![Imagen Enderezada](resultados/gerard_enderezada.jpg)

## 6. Recorte de la Cara (Sin Padding vs Con Padding)
* **Guías de recorte:**
![Guías de recorte](resultados/gerard_guias_recorte.jpg)

* **Recorte ajustado (sin padding):**
![Recorte sin padding](resultados/gerard_recorte_sin_padding.jpg)

* **Recorte amplio (con padding):**
![Recorte con padding](resultados/gerard_recorte_con_padding.jpg)

## 7. Redimensionamiento e Interpolación
* **Reducción (`INTER_AREA`):**

     ![Resize Area](resultados/gerard_resize_area.jpg)

* **Ampliación rápida (`INTER_LINEAR`):**
![Resize Linear](resultados/gerard_resize_linear.jpg)

* **Ampliación de alta calidad (`INTER_CUBIC`):**
![Resize Cubic](resultados/gerard_resize_cubic.jpg)

## 8. Normalización Visual (Min-Max)
![Imagen Normalizada](resultados/gerard_normalizada.jpg)

## 9. Resultados en terminal 
![alt text](image.png)