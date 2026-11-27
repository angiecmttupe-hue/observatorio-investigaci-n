# Internet Fijo y Homicidios en Nariño (2019-2023)

Dashboard interactivo de investigación sobre el efecto de la penetración de internet fijo en la tasa de homicidios de los municipios de Nariño, Colombia.

**Autoras:** Jimena Buesaquillo · Angie Cabezas · María Fernanda González
**Curso:** Seminario de Investigación Regional II

---

## Pregunta de investigación

¿Cuál es el efecto de la penetración de internet fijo sobre la tasa de homicidios a nivel municipal en Nariño (2019-2023), controlando por economía, seguridad y cultivos ilícitos, y considerando la dependencia espacial?

## Datos

| Elemento | Detalle |
|----------|---------|
| Unidad de análisis | 64 municipios de Nariño |
| Periodo | 2019-2023 (5 años) |
| Panel | Balanceado, N = 320 |
| Fuentes | `panel_narino.csv` y `municipios_narino.gpkg` (descargados desde Google Drive con `gdown`) |

### Variables principales

| Variable | Descripción |
|----------|-------------|
| `tasa_homicidios` | Variable dependiente |
| `internet_fijo_x1000` | Conexiones de internet fijo por 1000 habitantes |
| `ln_va_pc` | Logaritmo del valor agregado per cápita |
| `tasa_hurtos` | Tasa de hurtos |
| `ln_ha_coca` | Logaritmo de hectáreas de coca |
| `pct_rural` | Porcentaje de población rural |

## Enfoque metodológico

Incorpora las correcciones del profesor:

1. **Modelo principal:** efectos fijos de municipio y año, con errores clusterizados por municipio. No se interpreta como identificación causal estricta.
2. **Ceros en la variable dependiente (26,6 %):** se complementa con PPML de efectos fijos.
3. **Heterogeneidad territorial:** interacciones de internet con ruralidad y presencia de coca.
4. **Complementos espaciales:** modelos SAR y SDM (máxima verosimilitud sobre datos transformados *within* de dos vías), efectos directos, indirectos y totales (LeSage-Pace) e índice de Moran global con matriz de pesos Queen.
5. **Robustez:** exclusión del outlier de Belén, winsorización, internet rezagado (t-1), logaritmo de internet. IV y Anderson-Hsiao solo como anexo exploratorio.

## Secciones del dashboard

| Pestaña | Contenido |
|---------|-----------|
| 🏠 Inicio | Pregunta de investigación y enfoque metodológico |
| 🗺️ Mapas | Mapas de homicidios e internet, y exploración por variable y año |
| 📍 Municipio | Serie de tiempo por municipio |
| 📊 Datos | Estadísticas descriptivas y correlaciones |
| 📈 Modelo FE | Resultado principal y comparación de especificaciones anidadas |
| 🌐 Espacial | SAR, SDM, efectos LeSage-Pace y Moran global |
| 🛡️ Robustez | Estrategia de robustez |
| 🧩 Heterogeneidad | Interacciones con ruralidad y coca |

## Instalación y ejecución

```bash
# 1. Crear entorno (recomendado)
python -m venv venv
source venv/bin/activate        # En Windows: venv\Scripts\activate

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Ejecutar el dashboard
streamlit run app.py
```

### Notas importantes

- `app.py` ya está limpio: solo contiene la versión Streamlit y no tiene líneas `!pip`. Las dependencias se instalan con `requirements.txt`.
- La descarga de datos y la estimación de SAR/SDM (1-3 minutos) se hacen una sola vez gracias a `st.cache_resource`; después la app responde rápido.
- Se requiere conexión a internet la primera vez para descargar los datos desde Google Drive.

## Estructura sugerida

```
.
├── app.py
├── requirements.txt
├── README.md
├── panel_narino.csv          # se descarga automáticamente
└── municipios_narino.gpkg    # se descarga automáticamente
```
