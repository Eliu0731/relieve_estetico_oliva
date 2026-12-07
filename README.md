# Relieve estético — provincias de RD (estilo pergamino)

Mapas de relieve de las 32 provincias sobre papel envejecido: rampa verde→ocre, ríos, pueblos, cimas, provincias vecinas, mar y Haití.

**Abrir en Colab:** https://colab.research.google.com/github/Eliu0731/relieve_estetico_oliva/blob/main/relieve_oliva_colab.ipynb

## Opciones
| Opción | Valores |
|---|---|
| `dem` (MDT) | `"cop30"` Copernicus GLO-30 30 m (defecto) · `"gem15"` GEM-15 de Google 15 m · `"terrarium"` AWS/SRTM ~19 m · GeoTIFF propios separados por `;` |
| `etiquetas` | `"ninguna"` · `"pocas"` · `"normal"` · `"muchas"` · `"todas"` (pueblos + cimas + parajes) |
| `n_pueblos`, `n_cimas`, `n_parajes` | afinan la cantidad una a una (reemplazan al nivel) |
| `vecinas` | nombres de provincias vecinas sobre el papel (True/False) |
| `rotulos_mar` | Mar Caribe, Océano Atlántico y Haití (True/False) |

```python
from mapa_pergamino import generar_pergamino
generar_pergamino("San José de Ocoa", "ocoa.jpg", titulo="Ocoa",
                  limites=dict(archivo="provincias.gpkg", campo="TOPONIMIA"),
                  dem="gem15", etiquetas="muchas", vecinas=False)
```

## Instalación local
`pip install -r requirements.txt`

## Datos y créditos
MDT a elegir (Copernicus GLO-30 · GEM-15 © Google, CC BY 4.0 · AWS Terrain Tiles/SRTM) · Esri Land Cover 2024 · límites IGN DPA 2023 · pueblos GeoNames · tipografías Poppins y Gelasio (OFL, en `fuentes/`). El crédito del pie cambia según el MDT.

## Notas
- GEM-15 lee solo la ventana de la provincia; si no es posible, baja la celda completa (~220 MB).
- Cada provincia guarda caché en `trabajo*/` (ignorado por git).
