# Proyecto 04 - Data Mining: NYC Taxi Trip Data Pipeline & ML

**Universidad San Francisco de Quito**  
**Curso**: Data Mining  
**Proyecto**: PSet-4


## Descripción

 Pipeline para ingesta, procesamiento y modelado de datos de taxis de NYC (soporte 2015-2025; corrida de entrega con OBT 2023-2025):

1. **Ingesta masiva** de Parquet (Yellow & Green) hacia PostgreSQL usando Spark
2. **Construcción de OBT** (One Big Table) en `analytics.obt_trips`
3. **Modelado ML** para predecir `total_amount` con:
  - 4 modelos **from-scratch** (NumPy): SGD, Ridge, Lasso, Elastic Net
  - 4 modelos **scikit-learn** equivalentes
  - Regularización L1/L2
  - Comparación exhaustiva de métricas

## Arquitectura

```mermaid
flowchart TD
  A[spark-notebook Jupyter + Spark - port 8888]
  B[(postgres - port 5432)]
  C[obt-builder CLI OBT - manual]
  D[pgAdmin Opcional UI - port 5050]

  A -->|Ingesta/SQL| B
  C <--> |ETL OBT| B
  B --> D
```

### Esquemas en PostgreSQL

- **`raw`**: Datos crudos desde Parquet
  - `raw.yellow_taxi_trip`
  - `raw.green_taxi_trip`
  - `raw.taxi_zone_lookup`

- **`analytics`**: Tablas analíticas
  - `analytics.obt_trips` (One Big Table)

## Setup y Ejecución

### 1. Prerrequisitos

- Docker & Docker Compose
- Git

### 2. Configuración Inicial

```bash
# Clonar repositorio
git clone <repositorio>
cd Pset4

# Copiar archivo de variables de ambiente
cp .env.example .env

# Editar .env con tus credenciales (opcional, los defaults funcionan)
nano .env
```

### 3. Levantar Servicios

```bash
# Levantar PostgreSQL y Jupyter+Spark
docker-compose up -d postgres spark-notebook

# Verificar que estén corriendo
docker-compose ps

# Ver logs
docker-compose logs -f
```

### 4. Acceder a Jupyter

Abre tu navegador en: **http://localhost:8888**

No requiere token

### 5. Ejecutar Ingesta de Datos

Dentro de Jupyter, abre y ejecuta:

**`notebooks/01_ingesta_parquet_raw.ipynb`**

Este notebook:
- Descarga datos Parquet 2015-2025 desde NYC TLC
- Carga Yellow & Green taxi trips a PostgreSQL
- Ingesta `taxi_zone_lookup`
- Añade metadatos de carga (run_id, timestamps)

**Tiempo estimado**: 4-6 horas (depende de conexión y recursos)

### 6. Construir la OBT (One Big Table)

Ejecuta el servicio `obt-builder` para crear `analytics.obt_trips`:

```bash
# Construcción completa (FULL) - Corrida de entrega (2023-2025)
docker-compose run --rm obt-builder \
  --mode full \
  --year-start 2023 \
  --year-end 2025 \
  --services yellow,green \
  --run-id inicial_2024 \
  --overwrite true

# O construcción por particiones específicas (útil para reintentos por meses)
docker-compose run --rm obt-builder \
  --mode by-partition \
  --year-start 2024 \
  --year-end 2024 \
  --services yellow \
  --months 10,11,12 \
  --run-id update_q1
```

**Logs**: Se guardan en `logs/obt_build_*.log`

### 7. Modelado ML

Abre y ejecuta:

**`notebooks/ml_total_amount_regression.ipynb`**

Este notebook implementa:

1. **Carga de datos** desde `analytics.obt_trips`
2. **EDA**: Distribución target, outliers, correlaciones
3. **Feature Engineering**:
  - Numéricas: trip_distance, passenger_count, hora, día, mes y flags (is_weekend, is_rush_hour_morning/evening, is_night, is_business_hours)
  - Categóricas agrupadas (Top-K + "Other"): service_type, vendor_id, rate_code_desc, payment_type, pu_borough, pu_zone
  - Variable derivada: time_of_day y distance_per_passenger
4. **Split temporal**: Train/Val/Test por año
5. **Modelos FROM-SCRATCH** (NumPy):
   - SGD Regressor
   - Ridge
   - Lasso
   - Elastic Net
6. **Modelos scikit-learn** equivalentes
7. **GridSearch** de hiperparámetros
8. **Comparación** de métricas (RMSE, MAE, R²)
9. **Diagnóstico** de errores y residuales
10. **Selección final** del mejor modelo

### 8. (Opcional) pgAdmin

Para UI web de PostgreSQL:

```bash
docker-compose --profile optional up -d pgadmin
```

Accede en: **http://localhost:5050**
- Email: `admin@admin.com`
- Password: `admin`

Conecta a PostgreSQL:
- Host: `postgres`
- Port: `5432`
- Database: `nyc_taxi`
- User/Password: según tu `.env`

## Estructura del Proyecto

```
Data_Mining/
|-- docker-compose.yml          # Orquestación de servicios
|-- Dockerfile.obt              # Imagen para obt-builder
|-- .env.example                # Template de variables de ambiente
|-- init_db.sql                 # Inicialización de esquemas en PostgreSQL
|-- README.md                   # Este archivo
|
|-- obt_builder/                # Script CLI para construir OBT
|   |-- build_obt.py           # Script principal
|   |-- requirements.txt
|   `-- __init__.py
|
|-- models/                     # Modelos from-scratch
|   |-- regression_from_scratch.py  # SGD, Ridge, Lasso, ElasticNet
|   `-- __init__.py
|
|-- notebooks/                  # Jupyter notebooks
|   |-- 01_ingesta_parquet_raw.ipynb
|   `-- ml_total_amount_regression.ipynb
|
`-- logs/                       # Logs de ejecución (generados)
```

## Dataset

### Fuente

**NYC Taxi & Limousine Commission (TLC) Trip Record Data**  
https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page

### Tablas RAW

#### `raw.yellow_taxi_trip`
- **tpep_pickup_datetime**: Timestamp de recogida
- **tpep_dropoff_datetime**: Timestamp de llegada
- **PULocationID**, **DOLocationID**: IDs de zona
- **passenger_count**: Número de pasajeros
- **trip_distance**: Distancia en millas
- **fare_amount**, **tip_amount**, **total_amount**: Montos
- **payment_type**, **RatecodeID**, **VendorID**: Códigos

#### `raw.green_taxi_trip`
Similares a yellow, con:
- **lpep_pickup_datetime**, **lpep_dropoff_datetime**
- **trip_type**: 1=street-hail, 2=dispatch

#### `raw.taxi_zone_lookup`
- **locationid**: ID de zona
- **borough**: Manhattan, Brooklyn, Queens, Bronx, Staten Island
- **zone**: Nombre de zona
- **service_zone**: Tipo de servicio

### OBT: `analytics.obt_trips`

Tabla desnormalizada con 1 fila = 1 viaje:

**Tiempo**:
- pickup_datetime, dropoff_datetime, pickup_hour, pickup_dow, month, year

**Ubicación**:
- pu_location_id, pu_zone, pu_borough
- do_location_id, do_zone, do_borough

**Servicio**:
- service_type (yellow/green)
- vendor_id, vendor_name
- rate_code_id, rate_code_desc
- payment_type, payment_type_desc
- trip_type (solo green)

**Viaje**:
- passenger_count, trip_distance
- fare_amount, tip_amount, tolls_amount, total_amount, etc.

**Derivadas**:
- trip_duration_min: Duración en minutos
- avg_speed_mph: Velocidad promedio
- tip_pct: Porcentaje de propina

**Metadatos**:
- run_id, source_year, source_month, ingested_at_utc

Cobertura de la OBT en esta entrega (según logs en `logs/`):
- Años cargados: 2023, 2024, 2025
- Servicios:
  - Yellow: 2023–2025 completos (varias corridas; 2024 por meses con reintentos)
  - Green: 2023 y 2025 completos; 2024 pendiente por discrepancia de esquema (columna airport_fee ausente en RAW green 2024)
- Totales por año (resúmenes de logs):
  - 2023: 37,934,744 registros insertados
  - 2025: 33,306,734 registros insertados
  - 2024: yellow cargado (enero–diciembre);

## Modelado ML

### Objetivo

Predecir **`total_amount`** (monto total del viaje) usando solo información disponible en **pickup time** (sin leakage).

### Features Utilizadas

**Numéricas**:
- trip_distance
- passenger_count
- pickup_hour
- pickup_dow (day of week)
- month, year
- flags: is_weekend, is_rush_hour

**Categóricas** (con Top-K + "Other"):
- service_type
- vendor_id_grouped
- rate_code_desc_grouped
- payment_type_grouped
- pu_borough_grouped
- pu_zone_grouped
- time_of_day
- distance_per_passenger

### Transformaciones

1. **Imputación**: Mediana para numéricos, "Unknown" para categóricos
2. **Escalado**: StandardScaler (crítico para L1/L2)
3. **One-Hot Encoding**: Para categóricas
4. **Reducción de cardinalidad**: Top-K + "Other" en categóricas de alta cardinalidad

### Split de Datos

**Temporal** (ordenado por pickup_datetime):
- **Train**: 60% más antiguo
- **Validation**: 20% intermedio
- **Test**: 20% más reciente

En la corrida del notebook se usó una muestra estratificada por año de ~1,000,000 registros (~333K por año 2023, 2024 y 2025).

### Modelos

#### FROM-SCRATCH (NumPy)
1. **SGD**: Gradiente Descendente Estocástico con MSE
2. **Ridge**: Regularización L2 (solución cerrada)
3. **Lasso**: Regularización L1 (coordinate descent)
4. **Elastic Net**: L1 + L2 combinados

#### SKLEARN
Los mismos 4 modelos con parámetros equivalentes.

### Hiperparámetros Tuneados

- **alpha**: [0.001, 0.01, 0.1, 1.0, 10.0]
- **l1_ratio** (Elastic): [0.1, 0.5, 0.9]
- **learning_rate** (SGD): [constant/optimal/adaptive con eta0 en {0.001, 0.01, 0.1}]
- **max_iter**: [1000, 2000] (Ridge usó solución cerrada en la versión from-scratch)

### Métricas

- **RMSE**: Root Mean Squared Error (principal)
- **MAE**: Mean Absolute Error
- **R²**: Coeficiente de determinación

## Resultados del Notebook

Configuración de la corrida (`notebooks/ml_total_amount_regression.ipynb`):

| Concepto        | Valor                                             |
|-----------------|---------------------------------------------------|
| Muestra         | ~1,000,000 filas (estratificada 2023–2025)        |
| Split temporal  | Train 60%, Validation 20%, Test 20%               |

Comparación de modelos (Validación y Test):

| Modelo                     | RMSE Val | MAE Val | R² Val  | RMSE Test | MAE Test | R² Test | N Coefs | Hiperparámetros |
|----------------------------|---------:|--------:|--------:|----------:|---------:|--------:|--------:|------------------|
| Ridge (Scikit-Learn)       |    13.32 |    8.36 |  0.6334 |     13.51 |     8.56 |  0.6513 |      45 | {'alpha': 0.001, 'max_iter': 1000} |
| Ridge (FROM-SCRATCH)       |    13.32 |    8.36 |  0.6334 |     13.51 |     8.56 |  0.6513 |      45 | {'alpha': 0.001} |
| SGD (Scikit-Learn)         |    13.32 |    8.38 |  0.6334 |     13.51 |     8.57 |  0.6512 |      45 | {'alpha': 0.01, 'eta0': 0.1, 'learning_rate': 'adaptive', 'max_iter': 2000} |
| Lasso (Scikit-Learn)       |    14.04 |    8.93 |  0.5930 |     14.22 |     9.09 |  0.6136 |       9 | {'alpha': 1.0, 'max_iter': 1000} |
| ElasticNet (Scikit-Learn)  |    14.08 |    8.99 |  0.5905 |     14.25 |     9.15 |  0.6122 |      13 | {'alpha': 1.0, 'l1_ratio': 0.9, 'max_iter': 1000} |
| Lasso (FROM-SCRATCH)       |    22.02 |   14.39 | -0.0013 |     22.88 |    14.72 | -0.0004 |      45 | {'alpha': 0.001, 'max_iter': 1000, 'tol': 0.0001} |
| ElasticNet (FROM-SCRATCH)  |    22.02 |   14.39 | -0.0013 |     22.88 |    14.72 | -0.0004 |      45 | {'alpha': 0.001, 'l1_ratio': 0.1, 'max_iter': 1000, 'tol': 0.0001} |
| SGD (FROM-SCRATCH)         | 4.43e+07 | 5.79e+06| -4.06e+12| 4.81e+07  | 5.65e+06 | -4.41e+12|      45 | {'learning_rate': 0.01, 'alpha': 0.0001, 'max_iter': 300, 'batch_size': 256} |

Ranking por RMSE (Validación):

| Rank | Modelo                    | RMSE Val |
|-----:|---------------------------|---------:|
| 1    | Ridge (Scikit-Learn)      |    13.32 |
| 2    | Ridge (FROM-SCRATCH)      |    13.32 |
| 3    | SGD (Scikit-Learn)        |    13.32 |
| 4    | Lasso (Scikit-Learn)      |    14.04 |
| 5    | ElasticNet (Scikit-Learn) |    14.08 |
| 6    | ElasticNet (FROM-SCRATCH) |    22.02 |
| 7    | Lasso (FROM-SCRATCH)      |    22.02 |
| 8    | SGD (FROM-SCRATCH)        | 4.43e+07 |

Modelo final (reentrenado con Train + Val):

| Campo                | Valor |
|----------------------|-------|
| Modelo               | Ridge (Scikit-Learn) |
| Hiperparámetros      | {'alpha': 0.001, 'max_iter': 1000} |
| Train+Val shape      | (799,999, 45) |
| Tiempo entrenamiento | 0.32 s |
| RMSE Test            | 13.48 |
| MAE Test             | 8.55 |
| R² Test              | 0.6528 |

Estadísticas de predicción vs real (Test):

| Métrica | Predicción | Real  |
|--------:|-----------:|------:|
| Min     |      -3.36 |  1.01 |
| Max     |     217.03 | 590.28 |
| Media   |      28.80 |  29.29 |
| Std     |      18.65 |  22.88 |

Artefactos exportados:

| Artefacto              | Ruta                         |
|------------------------|------------------------------|
| Modelo final           | models/final_model.pkl       |
| Scaler                 | models/scaler.pkl            |
| Nombres de features    | models/feature_names.pkl     |
| Métricas finales       | models/final_metrics.pkl     |

Observaciones operativas:

| Observación                                      | Recomendación                                     |
|--------------------------------------------------|---------------------------------------------------|
| Predicciones negativas detectadas (mín -3.36)    | Truncar predicciones a 0 en producción            |
| Paridad Ridge scratch vs scikit-learn            | Usar implementación scikit-learn en producción    |
| SGD (from-scratch) divergió con lr=0.01          | Usar learning rate conservador y early stopping   |

## Troubleshooting

### Error: "No module named 'psycopg2'"

En Jupyter:
```python
!pip install psycopg2-binary
```

### Error: "Could not connect to PostgreSQL"

Verifica que Postgres esté corriendo:
```bash
docker-compose ps postgres
docker-compose logs postgres
```

Asegúrate que las variables de ambiente sean correctas en `.env`.

### OBT Builder falla

Revisa los logs:
```bash
cat logs/obt_build_*.log
```

Verifica que las tablas RAW existan:
```sql
SELECT COUNT(*) FROM raw.yellow_taxi_trip;
SELECT COUNT(*) FROM raw.green_taxi_trip;
```

### Notebook ML muy lento

- Reduce el tamaño de muestra (usar `LIMIT` en SQL)
- Reduce el número de años
- Simplifica Polynomial Features (degree=1)
- Reduce el grid de hiperparámetros

### Puerto 8888 ya en uso

Cambia el puerto en `docker-compose.yml`:
```yaml
ports:
  - "8889:8888"  # Cambia 8888 a otro puerto
```

## Resultados Esperados

### Datos

- **Raw Yellow**: ~150M+ registros (2015-2025)
- **Raw Green**: ~50M+ registros (2015-2025)
- **OBT**: ~200M+ registros unificados

### Performance ML

- **RMSE** esperado: $3-6 (en escala original)
- **R²** esperado: 0.75-0.85
- **Mejor modelo**: Probablemente Ridge o Elastic Net

### Insights

1. **trip_distance** es el predictor más fuerte
2. **pickup_hour** y **day_of_week** capturan patrones de demanda
3. **borough** (Manhattan vs otros) tiene impacto significativo
4. **Regularización** ayuda con features polinomiales

## Checklist de Entrega

- [x] Docker Compose con 3 servicios (postgres, spark-notebook, obt-builder)
- [x] Script CLI `build_obt.py` con argumentos --mode, --year-start, etc.
- [x] Notebook `01_ingesta_parquet_raw.ipynb` funcional
- [x] Notebook `ml_total_amount_regression.ipynb` completo
- [x] Modelos from-scratch en `models/regression_from_scratch.py`
- [x] README con instrucciones claras
- [x] `.env.example` sin credenciales reales
- [x] Evidencias: Logs OBT, tablas de métricas, gráficos
- [x] Sin leakage de datos (no usar dropoff_*, derivadas post-viaje)
- [x] Seeds fijas (reproducibilidad)

## Comandos de Rapido de Ejecucción

```bash
# 1. Levantar servicios
docker-compose up -d postgres spark-notebook

# 2. Ejecutar ingesta (en Jupyter)
# Abrir http://localhost:8888
# Ejecutar notebooks/01_ingesta_parquet_raw.ipynb

# 3. Construir OBT
docker-compose run --rm obt-builder \
  --mode full \
  --year-start 2015 \
  --year-end 2025 \
  --services yellow,green \
  --run-id eval_run \
  --overwrite true

# 4. Ejecutar ML (en Jupyter)
# Ejecutar notebooks/ml_total_amount_regression.ipynb

# 5. Verificar resultados
# Revisar outputs en el notebook
# Revisar logs/obt_build_*.log
```

## Referencias

- [NYC TLC Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)
- [Scikit-learn Linear Models](https://scikit-learn.org/stable/modules/linear_model.html)
- [Docker Compose](https://docs.docker.com/compose/)
- [PySpark](https://spark.apache.org/docs/latest/api/python/)

## Autor

**Juan Diego Chicaiza Paucar**  
Universidad San Francisco de Quito  
Data Mining 2025-11-12
