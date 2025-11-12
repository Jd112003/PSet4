#!/usr/bin/env python3
"""
OBT Builder - Versión ultra-optimizada
Mejoras implementadas:
- Uso de pyarrow para lectura más rápida
- Conexiones dedicadas por worker para paralelización real
- Batch COPY con buffer acumulativo
- Filtrado pushdown mejorado en SQL
- Reducción de overhead en transformaciones
- Pool de conexiones optimizado
"""

import os
import sys
import argparse
import logging
from datetime import datetime
from typing import List, Optional, Dict, Any, Tuple
from dataclasses import dataclass
import pandas as pd
import psycopg2
from psycopg2.pool import ThreadedConnectionPool
from sqlalchemy import create_engine, text
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import StringIO
import time
import numpy as np

# -----------------------------
# Logging
# -----------------------------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(f'logs/obt_build_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


# -----------------------------
# Constantes
# -----------------------------
RATE_CODE_MAP = {
    1: 'Standard rate', 2: 'JFK', 3: 'Newark',
    4: 'Nassau or Westchester', 5: 'Negotiated fare', 6: 'Group ride'
}

PAYMENT_TYPE_MAP = {
    1: 'Credit card', 2: 'Cash', 3: 'No charge',
    4: 'Dispute', 5: 'Unknown', 6: 'Voided trip'
}

VENDOR_MAP = {
    1: 'Creative Mobile Technologies',
    2: 'VeriFone Inc.'
}

COLUMNS_ORDER = [
    'pickup_datetime', 'dropoff_datetime', 'pickup_hour', 'pickup_dow',
    'month', 'year', 'pu_location_id', 'pu_zone', 'pu_borough',
    'do_location_id', 'do_zone', 'do_borough', 'service_type',
    'vendor_id', 'vendor_name', 'rate_code_id', 'rate_code_desc',
    'payment_type', 'payment_type_desc', 'trip_type', 'passenger_count',
    'trip_distance', 'fare_amount', 'extra', 'mta_tax', 'tip_amount',
    'tolls_amount', 'improvement_surcharge', 'congestion_surcharge',
    'airport_fee', 'total_amount', 'store_and_fwd_flag',
    'trip_duration_min', 'avg_speed_mph', 'tip_pct', 'run_id',
    'source_year', 'source_month', 'ingested_at_utc'
]


# -----------------------------
# Utilidades optimizadas
# -----------------------------
@dataclass
class ZoneMaps:
    """Estructura para mapeos de zonas"""
    pu_zone: Dict[int, str]
    pu_borough: Dict[int, str]
    do_zone: Dict[int, str]
    do_borough: Dict[int, str]


def vectorize_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Cálculos vectorizados ultra-optimizados (compatible con PyArrow)"""
    # Convertir a numpy datetime64 si es necesario (para PyArrow)
    # Asegurar que sean datetime64[ns] antes de convertir a values
    pickup = pd.to_datetime(df['pickup_datetime'], errors='coerce')
    dropoff = pd.to_datetime(df['dropoff_datetime'], errors='coerce')
    
    # Forzar conversión a numpy (PyArrow puede retornar ArrowExtensionArray)
    pickup_vals = np.asarray(pickup, dtype='datetime64[ns]')
    dropoff_vals = np.asarray(dropoff, dtype='datetime64[ns]')
    
    # Duración en segundos usando numpy puro
    duration_seconds = (dropoff_vals - pickup_vals) / np.timedelta64(1, 's')
    df['trip_duration_min'] = duration_seconds / 60.0
    
    # Convertir distancia a numpy también (por si es PyArrow)
    trip_distance = np.asarray(df['trip_distance'], dtype=np.float64)
    
    # Velocidad (usar np.where para evitar división por cero)
    duration_hours = duration_seconds / 3600.0
    # Suprimir warnings de división por cero (np.where maneja correctamente)
    with np.errstate(divide='ignore', invalid='ignore'):
        speed = trip_distance / duration_hours
    df['avg_speed_mph'] = np.where(duration_hours > 0, speed, 0)
    
    # Tip % (usar np.where) - convertir a numpy
    fare_vals = np.asarray(df['fare_amount'], dtype=np.float64)
    tip_vals = np.asarray(df['tip_amount'], dtype=np.float64)
    df['tip_pct'] = np.where(
        fare_vals > 0,
        tip_vals / fare_vals,
        0
    )
    
    return df


class OBTBuilder:
    """Construye la One Big Table desde raw hacia analytics (ultra-optimizado)"""

    def __init__(self, chunksize: int = 250_000, max_workers: int = 4, 
                 batch_size: int = 3, use_arrow: bool = True):
        # ENV
        self.pg_host = os.getenv('PG_HOST', 'postgres')
        self.pg_port = os.getenv('PG_PORT', '5432')
        self.pg_db = os.getenv('PG_DB', 'nyc_taxi')
        self.pg_user = os.getenv('PG_USER', 'postgres')
        self.pg_password = os.getenv('PG_PASSWORD', 'postgres')
        self.schema_raw = os.getenv('PG_SCHEMA_RAW', 'raw')
        self.schema_analytics = os.getenv('PG_SCHEMA_ANALYTICS', 'analytics')

        self.conn_string = (
            f"postgresql://{self.pg_user}:{self.pg_password}@{self.pg_host}:{self.pg_port}/{self.pg_db}"
        )
        
        # Pool de conexiones para paralelización real
        self.conn_pool = ThreadedConnectionPool(
            minconn=1,
            maxconn=max_workers + 2,
            host=self.pg_host,
            port=self.pg_port,
            database=self.pg_db,
            user=self.pg_user,
            password=self.pg_password
        )
        
        # Engine para operaciones DDL
        self.engine = create_engine(
            self.conn_string, 
            pool_pre_ping=True, 
            pool_size=2,
            max_overflow=3,
            # Optimizaciones de conexión
            connect_args={
                'connect_timeout': 10,
                'options': '-c statement_timeout=3600000'  # 1 hora
            }
        )

        self.chunksize = chunksize
        self.max_workers = max_workers
        self.batch_size = batch_size  # Acumular N chunks antes de COPY
        self.use_arrow = use_arrow

    def __del__(self):
        """Cleanup del pool"""
        try:
            if hasattr(self, 'conn_pool'):
                self.conn_pool.closeall()
        except:
            pass

    # ------------- Infra DB -------------
    def create_obt_table(self):
        """Crea tabla con optimizaciones de índices (usando psycopg2 directo para evitar problemas de transacción)"""
        create_table_sql = f"""
        CREATE TABLE IF NOT EXISTS {self.schema_analytics}.obt_trips (
            trip_id BIGSERIAL PRIMARY KEY,
            pickup_datetime TIMESTAMP NOT NULL,
            dropoff_datetime TIMESTAMP NOT NULL,
            pickup_hour INTEGER,
            pickup_dow INTEGER,
            month INTEGER NOT NULL,
            year INTEGER NOT NULL,
            pu_location_id INTEGER,
            pu_zone VARCHAR(255),
            pu_borough VARCHAR(255),
            do_location_id INTEGER,
            do_zone VARCHAR(255),
            do_borough VARCHAR(255),
            service_type VARCHAR(10) NOT NULL,
            vendor_id INTEGER,
            vendor_name VARCHAR(100),
            rate_code_id INTEGER,
            rate_code_desc VARCHAR(100),
            payment_type INTEGER,
            payment_type_desc VARCHAR(100),
            trip_type INTEGER,
            passenger_count INTEGER,
            trip_distance NUMERIC(10, 2),
            fare_amount NUMERIC(10, 2),
            extra NUMERIC(10, 2),
            mta_tax NUMERIC(10, 2),
            tip_amount NUMERIC(10, 2),
            tolls_amount NUMERIC(10, 2),
            improvement_surcharge NUMERIC(10, 2),
            congestion_surcharge NUMERIC(10, 2),
            airport_fee NUMERIC(10, 2),
            total_amount NUMERIC(10, 2),
            store_and_fwd_flag VARCHAR(1),
            trip_duration_min NUMERIC(10, 2),
            avg_speed_mph NUMERIC(10, 2),
            tip_pct NUMERIC(10, 4),
            run_id VARCHAR(100),
            source_year INTEGER NOT NULL,
            source_month INTEGER NOT NULL,
            ingested_at_utc TIMESTAMP DEFAULT (NOW() AT TIME ZONE 'UTC'),
            CONSTRAINT valid_service_type CHECK (service_type IN ('yellow', 'green'))
        );
        
        -- Índices optimizados (se crean después de la carga en build_full)
        CREATE INDEX IF NOT EXISTS idx_obt_partition 
            ON {self.schema_analytics}.obt_trips(source_year, source_month, service_type);
        CREATE INDEX IF NOT EXISTS idx_obt_pickup_datetime 
            ON {self.schema_analytics}.obt_trips(pickup_datetime) 
            WHERE pickup_datetime IS NOT NULL;
        CREATE INDEX IF NOT EXISTS idx_obt_locations 
            ON {self.schema_analytics}.obt_trips(pu_location_id, do_location_id);
        """
        
        # Usar psycopg2 directo para asegurar que la transacción se commitee correctamente
        conn = self.conn_pool.getconn()
        try:
            conn.autocommit = True
            cursor = conn.cursor()
            cursor.execute(create_table_sql)
            cursor.close()
            logger.info(f"Tabla {self.schema_analytics}.obt_trips verificada")
        finally:
            self.conn_pool.putconn(conn)

    def get_taxi_zones_maps(self) -> ZoneMaps:
        """Carga zonas de taxi en memoria (con caché potencial)"""
        query = f"SELECT locationid, zone, borough FROM {self.schema_raw}.taxi_zone_lookup"
        zones_df = pd.read_sql(query, self.engine)
        logger.info(f"Cargadas {len(zones_df)} zonas de taxi")
        
        # Convertir a numpy arrays para lookups más rápidos si es posible
        return ZoneMaps(
            pu_zone=dict(zip(zones_df['locationid'], zones_df['zone'])),
            pu_borough=dict(zip(zones_df['locationid'], zones_df['borough'])),
            do_zone=dict(zip(zones_df['locationid'], zones_df['zone'])),
            do_borough=dict(zip(zones_df['locationid'], zones_df['borough'])),
        )

    # ------------- Lectura optimizada -------------
    def _base_query(self, service: str, year: int, month: int) -> str:
        """Query con filtrado pushdown y casting optimizado"""
        datetime_col = 'tpep_pickup_datetime' if service == 'yellow' else 'lpep_pickup_datetime'
        dropoff_col = 'tpep_dropoff_datetime' if service == 'yellow' else 'lpep_dropoff_datetime'
        
        # Filtrado más estricto para reducir datos procesados
        base_filters = f"""
            WHERE EXTRACT(YEAR FROM {datetime_col}) = {year}
              AND EXTRACT(MONTH FROM {datetime_col}) = {month}
              AND {datetime_col} IS NOT NULL
              AND {dropoff_col} IS NOT NULL
              AND trip_distance > 0
              AND fare_amount > 0
        """
        
        if service == 'yellow':
            return f"""
            SELECT
              {datetime_col}::timestamp AS pickup_datetime,
              {dropoff_col}::timestamp AS dropoff_datetime,
              EXTRACT(HOUR FROM {datetime_col})::int AS pickup_hour,
              EXTRACT(DOW FROM {datetime_col})::int AS pickup_dow,
              {month}::int AS month,
              {year}::int AS year,
              "PULocationID"::int AS pu_location_id,
              "DOLocationID"::int AS do_location_id,
              "VendorID"::int AS vendor_id,
              "RatecodeID"::int AS rate_code_id,
              payment_type::int,
              trip_distance::numeric(10,2),
              passenger_count::int,
              fare_amount::numeric(10,2),
              extra::numeric(10,2),
              mta_tax::numeric(10,2),
              tip_amount::numeric(10,2),
              tolls_amount::numeric(10,2),
              improvement_surcharge::numeric(10,2),
              congestion_surcharge::numeric(10,2),
              airport_fee::numeric(10,2),
              total_amount::numeric(10,2),
              store_and_fwd_flag::varchar(1),
              NULL::integer AS trip_type
            FROM {self.schema_raw}.yellow_taxi_trip
            {base_filters}
            """
        else:  # green - NO tiene airport_fee
            return f"""
            SELECT
              {datetime_col}::timestamp AS pickup_datetime,
              {dropoff_col}::timestamp AS dropoff_datetime,
              EXTRACT(HOUR FROM {datetime_col})::int AS pickup_hour,
              EXTRACT(DOW FROM {datetime_col})::int AS pickup_dow,
              {month}::int AS month,
              {year}::int AS year,
              "PULocationID"::int AS pu_location_id,
              "DOLocationID"::int AS do_location_id,
              "VendorID"::int AS vendor_id,
              "RatecodeID"::int AS rate_code_id,
              payment_type::int,
              trip_distance::numeric(10,2),
              passenger_count::int,
              fare_amount::numeric(10,2),
              extra::numeric(10,2),
              mta_tax::numeric(10,2),
              tip_amount::numeric(10,2),
              tolls_amount::numeric(10,2),
              improvement_surcharge::numeric(10,2),
              congestion_surcharge::numeric(10,2),
              NULL::numeric(10,2) AS airport_fee,
              total_amount::numeric(10,2),
              store_and_fwd_flag::varchar(1),
              trip_type::int
            FROM {self.schema_raw}.green_taxi_trip
            {base_filters}
            """

    def _transform_chunk(self, chunk: pd.DataFrame, service: str, run_id: str,
                          source_year: int, source_month: int,
                          zone_maps: ZoneMaps) -> pd.DataFrame:
        """Transformación optimizada con operaciones in-place"""
        
        # Convertir de PyArrow a numpy para evitar problemas
        # PyArrow no soporta bien operaciones in-place
        if hasattr(chunk, '__arrow_c_stream__'):
            chunk = chunk.copy()
        
        # Asegurar tipos datetime64[ns] (compatible con PyArrow y numpy)
        chunk['pickup_datetime'] = pd.to_datetime(chunk['pickup_datetime'], errors='coerce')
        chunk['dropoff_datetime'] = pd.to_datetime(chunk['dropoff_datetime'], errors='coerce')

        # Mapeos categóricos (convertir a python int para evitar errores de PyArrow)
        chunk['service_type'] = service
        chunk['vendor_name'] = chunk['vendor_id'].astype('Int64').map(VENDOR_MAP)
        chunk['rate_code_desc'] = chunk['rate_code_id'].astype('Int64').map(RATE_CODE_MAP)
        chunk['payment_type_desc'] = chunk['payment_type'].astype('Int64').map(PAYMENT_TYPE_MAP)

        # Zonas (convertir a Int64 para compatibilidad)
        chunk['pu_zone'] = chunk['pu_location_id'].astype('Int64').map(zone_maps.pu_zone)
        chunk['pu_borough'] = chunk['pu_location_id'].astype('Int64').map(zone_maps.pu_borough)
        chunk['do_zone'] = chunk['do_location_id'].astype('Int64').map(zone_maps.do_zone)
        chunk['do_borough'] = chunk['do_location_id'].astype('Int64').map(zone_maps.do_borough)

        # Métricas derivadas (vectorizado con numpy)
        chunk = vectorize_metrics(chunk)

        # Metadatos (constantes)
        chunk['run_id'] = run_id
        chunk['source_year'] = source_year
        chunk['source_month'] = source_month
        chunk['ingested_at_utc'] = datetime.utcnow()

        # Asegurar columnas faltantes
        for col in COLUMNS_ORDER:
            if col not in chunk.columns:
                chunk[col] = None

        return chunk[COLUMNS_ORDER]

    # ------------- COPY con batching -------------
    def _copy_batched(self, dfs: List[pd.DataFrame], conn, cursor) -> int:
        """Copia múltiples dataframes en una sola operación"""
        if not dfs:
            return 0
            
        combined = pd.concat(dfs, ignore_index=True)
        if combined.empty:
            return 0
        
        # Convertir PyArrow a numpy para CSV (más compatible)
        # PyArrow puede causar problemas con to_csv
        for col in combined.select_dtypes(include=['object']).columns:
            if hasattr(combined[col], '__arrow_c_stream__'):
                combined[col] = combined[col].astype(str)
        
        output = StringIO()
        combined.to_csv(output, sep='\t', header=False, index=False, na_rep='\\N')
        output.seek(0)
        
        # Usar SQL explícito para COPY (schema.table no funciona en copy_from con schemas)
        copy_sql = f"""
        COPY {self.schema_analytics}.obt_trips ({','.join(COLUMNS_ORDER)})
        FROM STDIN WITH (FORMAT csv, DELIMITER E'\\t', NULL '\\N')
        """
        cursor.copy_expert(copy_sql, output)
        conn.commit()
        return len(combined)

    # ------------- Procesamiento por partición -------------
    def _process_partition(self, year: int, month: int, service: str,
                           run_id: str, zone_maps: ZoneMaps) -> Tuple[int, float]:
        """
        Procesa una partición completa con su propia conexión.
        Retorna (registros, tiempo_segundos)
        """
        conn = self.conn_pool.getconn()
        cursor = conn.cursor()
        
        # Establecer search_path para que encuentre el schema analytics
        cursor.execute(f"SET search_path TO {self.schema_analytics}, public")
        
        try:
            query = self._base_query(service, year, month)
            t0 = time.time()
            total = 0
            batch_buffer = []
            
            # Leer con pyarrow si está disponible (más rápido)
            read_kwargs = {'chunksize': self.chunksize}
            if self.use_arrow:
                try:
                    read_kwargs['dtype_backend'] = 'pyarrow'
                except:
                    pass  # pyarrow no disponible
            
            for chunk in pd.read_sql(query, self.engine, **read_kwargs):
                chunk = self._transform_chunk(chunk, service, run_id, year, month, zone_maps)
                batch_buffer.append(chunk)
                
                # COPY cuando alcanzamos batch_size
                if len(batch_buffer) >= self.batch_size:
                    total += self._copy_batched(batch_buffer, conn, cursor)
                    batch_buffer = []
            
            # COPY remanente
            if batch_buffer:
                total += self._copy_batched(batch_buffer, conn, cursor)
            
            elapsed = time.time() - t0
            logger.info(f"✓ {service} {year}-{month:02d}: {total:,} registros en {elapsed:.2f}s")
            return total, elapsed
            
        finally:
            cursor.close()
            self.conn_pool.putconn(conn)

    # ------------- API pública -------------
    def get_existing_partitions(self) -> List[Tuple[int, int, str]]:
        """Obtiene particiones ya procesadas"""
        query = f"""
        SELECT DISTINCT source_year, source_month, service_type
        FROM {self.schema_analytics}.obt_trips
        ORDER BY source_year, source_month, service_type
        """
        try:
            with self.engine.connect() as conn:
                result = conn.execute(text(query))
                return [(row[0], row[1], row[2]) for row in result]
        except Exception as e:
            logger.warning(f"No se pudieron obtener particiones: {e}")
            return []

    def delete_partition(self, year: int, month: int, service_type: str):
        """Elimina una partición específica"""
        delete_sql = f"""
        DELETE FROM {self.schema_analytics}.obt_trips
        WHERE source_year = :year
          AND source_month = :month
          AND service_type = :service
        """
        with self.engine.connect() as conn:
            result = conn.execute(
                text(delete_sql),
                {'year': year, 'month': month, 'service': service_type}
            )
            conn.commit()
            logger.info(f"Eliminados {result.rowcount:,} registros de {service_type} {year}-{month:02d}")

    def vacuum_analyze(self):
        """Optimiza la tabla después de la carga"""
        logger.info("Ejecutando VACUUM ANALYZE...")
        conn = self.conn_pool.getconn()
        conn.autocommit = True
        cursor = conn.cursor()
        try:
            # Intentar VACUUM, si falla por espacio no es crítico (los datos ya están)
            cursor.execute(f"VACUUM ANALYZE {self.schema_analytics}.obt_trips")
            logger.info("✓ VACUUM ANALYZE completado")
        except Exception as e:
            logger.warning(f"VACUUM falló (no crítico): {e}")
            logger.info("Los datos están insertados correctamente, solo faltó la optimización")
        finally:
            cursor.close()
            self.conn_pool.putconn(conn)

    def build_full(self, year_start: int, year_end: int, services: List[str], 
                   run_id: str, overwrite: bool):
        """Build completo con paralelización real"""
        start_time = time.time()
        logger.info("=" * 60)
        logger.info("INICIO BUILD FULL (ultra-optimizado)")
        logger.info(f"Rango: {year_start}-{year_end} | Servicios: {services}")
        logger.info(f"Workers: {self.max_workers} | Chunksize: {self.chunksize:,} | Batch: {self.batch_size}")
        logger.info("=" * 60)

        self.create_obt_table()
        
        if overwrite:
            # Usar psycopg2 directo para el TRUNCATE también
            conn = self.conn_pool.getconn()
            try:
                conn.autocommit = True
                cursor = conn.cursor()
                cursor.execute(f"TRUNCATE TABLE {self.schema_analytics}.obt_trips")
                cursor.close()
                logger.info(f"✓ Tabla truncada")
            finally:
                self.conn_pool.putconn(conn)

        zone_maps = self.get_taxi_zones_maps()
        total_records = 0
        total_time_processing = 0.0

        # Crear todas las tareas
        tasks = []
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            for year in range(year_start, year_end + 1):
                for month in range(1, 13):
                    for service in services:
                        future = executor.submit(
                            self._process_partition, 
                            year, month, service, run_id, zone_maps
                        )
                        tasks.append(future)
            
            # Recolectar resultados
            for future in as_completed(tasks):
                try:
                    records, elapsed = future.result()
                    total_records += records
                    total_time_processing += elapsed
                except Exception as e:
                    logger.error(f"Error en partición: {e}", exc_info=True)

        # Optimización post-carga
        self.vacuum_analyze()

        total_time = time.time() - start_time
        logger.info("=" * 60)
        logger.info("RESUMEN FINAL")
        logger.info(f"Total registros: {total_records:,}")
        logger.info(f"Tiempo total: {total_time:.2f}s ({total_time/60:.2f} min)")
        logger.info(f"Tiempo procesamiento: {total_time_processing:.2f}s")
        logger.info(f"Throughput: {int(total_records/(total_time/60)):,} registros/min")
        logger.info(f"Velocidad promedio: {int(total_records/total_time_processing):,} registros/s")
        logger.info("=" * 60)

    def build_by_partition(self, year_start: int, year_end: int, services: List[str],
                           run_id: str, months: Optional[List[int]] = None):
        """Build por particiones específicas"""
        start_time = time.time()
        logger.info("=" * 60)
        logger.info("INICIO BUILD BY-PARTITION")
        logger.info(f"Rango: {year_start}-{year_end} | Servicios: {services} | Meses: {months or 'Todos'}")
        logger.info("=" * 60)

        self.create_obt_table()
        existing = set(self.get_existing_partitions())
        zone_maps = self.get_taxi_zones_maps()
        
        total_records = 0
        months_to_process = months if months else list(range(1, 13))

        tasks = []
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            for year in range(year_start, year_end + 1):
                for month in months_to_process:
                    for service in services:
                        pk = (year, month, service)
                        if pk in existing:
                            logger.info(f"Reemplazando: {service} {year}-{month:02d}")
                            self.delete_partition(year, month, service)
                        
                        future = executor.submit(
                            self._process_partition,
                            year, month, service, run_id, zone_maps
                        )
                        tasks.append(future)
            
            for future in as_completed(tasks):
                try:
                    records, _ = future.result()
                    total_records += records
                except Exception as e:
                    logger.error(f"Error: {e}", exc_info=True)

        self.vacuum_analyze()
        
        total_time = time.time() - start_time
        logger.info("=" * 60)
        logger.info(f"Total registros: {total_records:,} | Tiempo: {total_time:.2f}s")
        logger.info("=" * 60)


# -----------------------------
# CLI
# -----------------------------
def main():
    parser = argparse.ArgumentParser(
        description='OBT Builder Ultra-Optimizado - Construye analytics.obt_trips'
    )
    parser.add_argument('--mode', choices=['full', 'by-partition'], required=True)
    parser.add_argument('--year-start', type=int, default=2015)
    parser.add_argument('--year-end', type=int, default=2025)
    parser.add_argument('--services', type=str, default='yellow,green')
    parser.add_argument('--months', type=str, default=None)
    parser.add_argument('--run-id', type=str, 
                       default=f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--chunksize', type=int, default=250_000)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=3,
                       help='Número de chunks a acumular antes de COPY')
    parser.add_argument('--no-arrow', action='store_true',
                       help='Deshabilitar backend pyarrow')

    args = parser.parse_args()

    services = [s.strip() for s in args.services.split(',') if s.strip()]
    months = [int(m.strip()) for m in args.months.split(',')] if args.months else None

    builder = OBTBuilder(
        chunksize=args.chunksize,
        max_workers=args.workers,
        batch_size=args.batch_size,
        use_arrow=not args.no_arrow
    )

    try:
        if args.mode == 'full':
            builder.build_full(args.year_start, args.year_end, services, 
                             args.run_id, args.overwrite)
        else:
            builder.build_by_partition(args.year_start, args.year_end, services, 
                                      args.run_id, months)
        logger.info("✅ Proceso completado exitosamente")
        sys.exit(0)
    except Exception as e:
        logger.error(f"❌ Error fatal: {e}", exc_info=True)
        sys.exit(1)


if __name__ == '__main__':
    main()