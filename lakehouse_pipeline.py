import os
import time
import matplotlib.pyplot as plt
os.environ["HADOOP_HOME"] = r"C:\hadoop"
os.environ["PATH"] = r"C:\hadoop\bin;" + os.environ.get("PATH", "")
from pyspark import StorageLevel
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DoubleType,
    LongType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

# ==============================================================================
# 0. KONFIGURASI PATH & FUNGSI BANTU
# ==============================================================================
RAW_CSV_PATH = "2019-Nov.csv"  # ~9,01 GB desimal (8,39 GiB)
BASE_DIR = "data_lakehouse"
BRONZE_PATH = os.path.join(BASE_DIR, "bronze")
SILVER_PATH = os.path.join(BASE_DIR, "silver")
GOLD_PATH = os.path.join(BASE_DIR, "gold")
BENCHMARK_IMG = "benchmark_csv_vs_parquet.png"


def get_size_mb(path):
    """Menghitung ukuran file tunggal atau seluruh isi folder dalam MB."""
    if os.path.isfile(path):
        return os.path.getsize(path) / (1024 * 1024)
    total_size = 0
    for dirpath, _, filenames in os.walk(path):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            if not os.path.islink(fp):
                total_size += os.path.getsize(fp)
    return total_size / (1024 * 1024)


# ==============================================================================
# 1. INISIALISASI SPARK SESSION (OPTIMAL UNTUK NITRO V 15: RAM 16 GB DDR5)
# ==============================================================================
spark = (
    SparkSession.builder.appName("Lakehouse_Ecommerce_NitroV15")
    .master("local[*]")  # Gunakan semua core/thread Core 5 210H
    .config("spark.driver.memory", "8g")  # Sisakan ~8 GB untuk Windows/OS
    .config("spark.sql.shuffle.partitions", "48")  # 4x 12 thread, seimbang untuk data ~9,01 GB (8,39 GiB)
    .config("spark.sql.adaptive.enabled", "true")  # AQE otomatis optimasi partisi shuffle
    .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
    .config("spark.memory.fraction", "0.65")
    .config("spark.sql.files.maxPartitionBytes", "134217728")  # Baca per blok 128 MB
    .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
    .config("spark.sql.parquet.compression.codec", "snappy")
    # Flag kompatibilitas jika menggunakan Java JDK 21 dengan PySpark 3.5.x
    .config(
        "spark.driver.extraJavaOptions",
        "--add-opens=java.base/java.lang=ALL-UNNAMED "
        "--add-opens=java.base/java.lang.invoke=ALL-UNNAMED "
        "--add-opens=java.base/java.lang.reflect=ALL-UNNAMED "
        "--add-opens=java.base/java.io=ALL-UNNAMED "
        "--add-opens=java.base/java.net=ALL-UNNAMED "
        "--add-opens=java.base/java.nio=ALL-UNNAMED "
        "--add-opens=java.base/java.util=ALL-UNNAMED "
        "--add-opens=java.base/java.util.concurrent=ALL-UNNAMED "
        "--add-opens=java.base/sun.nio.ch=ALL-UNNAMED "
        "--add-opens=java.base/sun.security.action=ALL-UNNAMED",
    )
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")
print(f"SparkSession aktif! UI dapat dipantau di: {spark.sparkContext.uiWebUrl}")

# Skema eksplisit 2019-Nov.csv (menghindari inferSchema agar jauh lebih cepat)
ecommerce_schema = StructType([
    StructField("event_time", TimestampType(), True),
    StructField("event_type", StringType(), True),
    StructField("product_id", LongType(), True),
    StructField("category_id", LongType(), True),
    StructField("category_code", StringType(), True),
    StructField("brand", StringType(), True),
    StructField("price", DoubleType(), True),
    StructField("user_id", LongType(), True),
    StructField("user_session", StringType(), True),
])

# ==============================================================================
# 2. BRONZE LAYER: INGESTION & EDA AWAL (PURE PYSPARK - NO toPandas)
# ==============================================================================
print("\n=== [STAGE 1] BRONZE LAYER: INGESTION & EDA ===")
t0 = time.time()

df_bronze = (
    spark.read.option("header", "true")
    .schema(ecommerce_schema)
    .csv(RAW_CSV_PATH)
    .withColumn("ingestion_timestamp", F.current_timestamp())
)

# Simpan ke Bronze Layer dalam format Parquet
df_bronze.write.mode("overwrite").parquet(BRONZE_PATH)
t_bronze = time.time() - t0
print(f"Ingestion CSV -> Bronze selesai dalam: {t_bronze:.2f} detik")

# EDA awal langsung dari Bronze Layer (tanpa menarik data ke Pandas)
df_b = spark.read.parquet(BRONZE_PATH)
print("\nSkema Data Bronze:")
df_b.printSchema()

total_rows_bronze = df_b.count()
print(f"Total baris data mentah: {total_rows_bronze:,}")

# Hitung missing value pada kolom penting
print("Ringkasan Missing Value (Null):")
df_b.select([
    F.sum(F.when(F.col(c).isNull(), 1).otherwise(0)).alias(c)
    for c in ["event_time", "event_type", "category_code", "brand", "price", "user_id"]
]).show()

# ==============================================================================
# 3. SILVER LAYER: CLEANING, TRANSFORMASI, & PARTITIONED PARQUET
# ==============================================================================
print("\n=== [STAGE 2] SILVER LAYER: CLEANING & PARTITIONING ===")
t0 = time.time()

df_silver = (
    spark.read.parquet(BRONZE_PATH)
    # 1. Hapus record tidak valid (harga <= 0 atau event_time/user_id kosong)
    .filter(
        (F.col("price") > 0)
        & F.col("event_time").isNotNull()
        & F.col("user_id").isNotNull()
        & F.col("event_type").isNotNull()
    )
    # 2. Imputasi nilai null pada kolom kategorikal
    .fillna({"category_code": "unknown", "brand": "unknown"})
    # 3. Ekstrak kolom bantu (kategori utama & tanggal) untuk analisis & partisi
    .withColumn("main_category", F.split(F.col("category_code"), r"\.").getItem(0))
    .withColumn("event_date", F.to_date(F.col("event_time")))
    # 4. Hapus baris duplikat
    .dropDuplicates(["event_time", "event_type", "product_id", "user_id", "user_session"])
)

# Simpan ke Silver Layer terpartisi berdasarkan event_type (view, cart, purchase)
df_silver.write.mode("overwrite").partitionBy("event_type").parquet(SILVER_PATH)
t_silver = time.time() - t0
print(f"Transformasi Bronze -> Silver (Partitioned Parquet) selesai: {t_silver:.2f} detik")

total_rows_silver = spark.read.parquet(SILVER_PATH).count()
print(f"Total baris data bersih (Silver): {total_rows_silver:,}")

# ==============================================================================
# 4. GOLD LAYER: TABEL AGREGASI BISNIS (SPARK DATAFRAME API)
# ==============================================================================
print("\n=== [STAGE 3] GOLD LAYER: BUSINESS AGGREGATION ===")
t0 = time.time()

df_s = spark.read.parquet(SILVER_PATH)

# Tabel Gold 1: Ringkasan Pendapatan & Pembelian Harian
df_gold_daily = (
    df_s.filter(F.col("event_type") == "purchase")
    .groupBy("event_date")
    .agg(
        F.count("*").alias("total_transactions"),
        F.countDistinct("user_id").alias("unique_buyers"),
        F.round(F.sum("price"), 2).alias("total_revenue"),
        F.round(F.avg("price"), 2).alias("avg_order_value"),
    )
    .orderBy("event_date")
)
df_gold_daily.write.mode("overwrite").parquet(os.path.join(GOLD_PATH, "daily_revenue"))

# Tabel Gold 2: Funnel Konversi & Performa per Kategori Utama
df_gold_category = (
    df_s.groupBy("main_category", "event_type")
    .agg(F.count("*").alias("event_count"), F.round(F.sum("price"), 2).alias("total_value"))
    .orderBy("main_category", "event_type")
)
df_gold_category.write.mode("overwrite").parquet(os.path.join(GOLD_PATH, "category_funnel"))

t_gold = time.time() - t0
print(f"Agregasi Silver -> Gold selesai dalam: {t_gold:.2f} detik")

print("\nPreview Gold Layer - Daily Revenue (Top 5):")
spark.read.parquet(os.path.join(GOLD_PATH, "daily_revenue")).show(5)

# ==============================================================================
# 5. BENCHMARKING: CSV MENTAH VS PARQUET VS PARQUET IN-MEMORY
# ==============================================================================
print("\n=== [STAGE 4] BENCHMARKING PERFORMA ===")

# --- Benchmark A: Efisiensi Ukuran Penyimpanan (Storage Footprint) ---
csv_size_mb = get_size_mb(RAW_CSV_PATH)
parquet_size_mb = get_size_mb(SILVER_PATH)
saving_pct = ((csv_size_mb - parquet_size_mb) / csv_size_mb) * 100

print(f"Ukuran File Mentah (CSV)        : {csv_size_mb:,.2f} MB")
print(f"Ukuran Silver Lakehouse (Parquet): {parquet_size_mb:,.2f} MB")
print(f"Penghematan Ruang Penyimpanan   : {saving_pct:.2f}%\n")

# --- Benchmark B: Query Filtered Aggregation (Partition Pruning) ---
# Skenario: Hitung 10 brand dengan total pendapatan pembelian (purchase) tertinggi

# 1) Uji pada CSV Mentah
t0 = time.time()
_ = (
    spark.read.option("header", "true")
    .schema(ecommerce_schema)
    .csv(RAW_CSV_PATH)
    .filter((F.col("event_type") == "purchase") & (F.col("price") > 0))
    .groupBy("brand")
    .agg(F.sum("price").alias("revenue"))
    .orderBy(F.desc("revenue"))
    .count()  # Memicu eksekusi penuh tanpa menarik semua baris ke RAM driver
)
t_query_csv = time.time() - t0

# 2) Uji pada Parquet Terpartisi (dari disk)
t0 = time.time()
_ = (
    spark.read.parquet(SILVER_PATH)
    .filter(F.col("event_type") == "purchase")
    .groupBy("brand")
    .agg(F.sum("price").alias("revenue"))
    .orderBy(F.desc("revenue"))
    .count()
)
t_query_parquet = time.time() - t0

# 3) Uji In-Memory Processing (MEMORY_AND_DISK agar tetap aman anti-crash)
df_mem = spark.read.parquet(SILVER_PATH).filter(F.col("event_type") == "purchase")
df_mem.persist(StorageLevel.MEMORY_AND_DISK)
_ = df_mem.count()  # Pemanasan: memuat partisi purchase ke dalam RAM

t0 = time.time()
_ = (
    df_mem.groupBy("brand")
    .agg(F.sum("price").alias("revenue"))
    .orderBy(F.desc("revenue"))
    .count()
)
t_query_in_memory = time.time() - t0
df_mem.unpersist()  # Bersihkan RAM setelah pengujian

speedup_parquet = t_query_csv / t_query_parquet if t_query_parquet > 0 else 0
speedup_mem = t_query_csv / t_query_in_memory if t_query_in_memory > 0 else 0

print(f"Waktu Query - CSV Mentah                : {t_query_csv:.2f} detik")
print(f"Waktu Query - Parquet Partitioned       : {t_query_parquet:.2f} detik ({speedup_parquet:.2f}x lebih cepat)")
print(f"Waktu Query - Parquet In-Memory (Cached): {t_query_in_memory:.2f} detik ({speedup_mem:.2f}x lebih cepat)")

# ==============================================================================
# 6. VISUALISASI HASIL BENCHMARK (MATPLOTLIB)
# ==============================================================================
print("\n=== [STAGE 5] MEMBUAT GRAFIK BENCHMARK ===")
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Grafik 1: Perbandingan Ukuran File
formats = ["Raw CSV\n(2019-Nov)", "Silver Parquet\n(Snappy + Partitioned)"]
sizes = [csv_size_mb, parquet_size_mb]
bars1 = axes[0].bar(formats, sizes, color=["#e74c3c", "#2ecc71"], width=0.55)
axes[0].set_title("Perbandingan Ukuran Penyimpanan (MB) - 2019-Nov")
axes[0].set_ylabel("Ukuran (MB)")
axes[0].set_ylim(0, max(sizes) * 1.15)
axes[0].grid(axis="y", linestyle="--", alpha=0.5)
for bar in bars1:
    y = bar.get_height()
    axes[0].text(bar.get_x() + bar.get_width() / 2, y + max(sizes) * 0.02, f"{y:,.0f} MB", ha="center", fontweight="bold")

# Grafik 2: Perbandingan Waktu Eksekusi Query
modes = ["Raw CSV", "Parquet\n(Partitioned)", "Parquet\n(In-Memory)"]
times = [t_query_csv, t_query_parquet, t_query_in_memory]
bars2 = axes[1].bar(modes, times, color=["#e74c3c", "#3498db", "#9b59b6"], width=0.55)
axes[1].set_title("Waktu Eksekusi Query (Detik - Lebih Kecil Lebih Baik)")
axes[1].set_ylabel("Waktu Eksekusi (Detik)")
axes[1].set_ylim(0, max(times) * 1.15)
axes[1].grid(axis="y", linestyle="--", alpha=0.5)
for bar in bars2:
    y = bar.get_height()
    axes[1].text(bar.get_x() + bar.get_width() / 2, y + max(times) * 0.02, f"{y:.2f} dtk", ha="center", fontweight="bold")

plt.tight_layout()
plt.savefig(BENCHMARK_IMG, dpi=150)
print(f"Grafik hasil benchmark disimpan ke: {BENCHMARK_IMG}")

spark.stop()
print("\nPipeline selesai dengan sukses!")