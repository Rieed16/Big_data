import os
import matplotlib.pyplot as plt
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# Path HADOOP_HOME agar aman di Windows
os.environ["HADOOP_HOME"] = r"C:\hadoop"
os.environ["PATH"] = r"C:\hadoop\bin;" + os.environ.get("PATH", "")

# Inisialisasi SparkSession ringan untuk membaca Parquet
spark = (
    SparkSession.builder.appName("Visualize_Lakehouse_Layers")
    .master("local[*]")
    .config("spark.driver.memory", "6g")
    .config("spark.sql.shuffle.partitions", "24")  # Cukup untuk membaca & agregasi Parquet
    .config("spark.sql.adaptive.enabled", "true")
    .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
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

DATASET_LABEL = "2019-Nov"
BASE_DIR = "data_lakehouse"
BRONZE_PATH = os.path.join(BASE_DIR, "bronze")
SILVER_PATH = os.path.join(BASE_DIR, "silver")
GOLD_DAILY_PATH = os.path.join(BASE_DIR, "gold", "daily_revenue")
GOLD_CAT_PATH = os.path.join(BASE_DIR, "gold", "category_funnel")

# ==============================================================================
# 1. VISUALISASI BRONZE LAYER: AUDIT MISSING VALUES (DATA MENTAH)
# ==============================================================================
print("Memproses visualisasi Bronze Layer...")
df_bronze = spark.read.parquet(BRONZE_PATH)
total_bronze = df_bronze.count()

cols_check = ["event_time", "event_type", "category_code", "brand", "price", "user_id"]
null_row = df_bronze.select([
    F.sum(F.when(F.col(c).isNull(), 1).otherwise(0)).alias(c) for c in cols_check
]).collect()[0].asDict()

null_vals_m = [v / 1_000_000 for v in null_row.values()]
max_null_m = max(null_vals_m) if null_vals_m else 1

plt.figure(figsize=(9, 4.5))
bars = plt.bar(
    list(null_row.keys()),
    null_vals_m,
    color="#cd7f32",  # Warna Bronze
)
plt.title(f"Bronze Layer ({DATASET_LABEL}): Jumlah Missing Values per Kolom (Juta Baris)")
plt.ylabel("Jumlah Null (Juta)")
plt.ylim(0, max_null_m * 1.15 if max_null_m > 0 else 1)
plt.xticks(rotation=20)
plt.grid(axis="y", linestyle="--", alpha=0.5)
for bar in bars:
    y = bar.get_height()
    if y > 0:
        plt.text(bar.get_x() + bar.get_width() / 2, y + max_null_m * 0.02, f"{y:.2f}M", ha="center", fontsize=9)
plt.tight_layout()
plt.savefig("viz_1_bronze_nulls.png", dpi=150)
plt.close()

# ==============================================================================
# 2. VISUALISASI SILVER LAYER: HASIL CLEANING & DISTRIBUSI PARTISI
# ==============================================================================
print("Memproses visualisasi Silver Layer...")
df_silver = spark.read.parquet(SILVER_PATH)
total_silver = df_silver.count()

# Hitung jumlah baris per partisi event_type di PySpark (hasil hanya 3 baris)
pdf_events = (
    df_silver.groupBy("event_type")
    .count()
    .orderBy(F.desc("count"))
    .toPandas()
)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

# Subplot kiri: Perbandingan Jumlah Baris Bronze vs Silver
labels_clean = ["Bronze\n(Mentah)", "Silver\n(Bersih)"]
counts_clean = [total_bronze / 1_000_000, total_silver / 1_000_000]
b1 = axes[0].bar(labels_clean, counts_clean, color=["#cd7f32", "#95a5a6"], width=0.5)
axes[0].set_title(f"Perbandingan Baris ({DATASET_LABEL}): Bronze vs Silver (Juta)")
axes[0].set_ylabel("Jumlah Baris (Juta)")
axes[0].set_ylim(0, max(counts_clean) * 1.15)
axes[0].grid(axis="y", linestyle="--", alpha=0.5)
for bar in b1:
    y = bar.get_height()
    axes[0].text(bar.get_x() + bar.get_width() / 2, y + max(counts_clean) * 0.02, f"{y:.2f}M", ha="center", fontweight="bold")

# Subplot kanan: Distribusi Data per Partisi event_type
event_counts_m = pdf_events["count"] / 1_000_000
max_event_m = event_counts_m.max()
b2 = axes[1].bar(
    pdf_events["event_type"],
    event_counts_m,
    color=["#3498db", "#f39c12", "#2ecc71"],
    width=0.55,
)
axes[1].set_title(f"Silver Layer ({DATASET_LABEL}): Distribusi per Partisi event_type")
axes[1].set_ylabel("Jumlah Event (Juta)")
axes[1].set_ylim(0, max_event_m * 1.15)
axes[1].grid(axis="y", linestyle="--", alpha=0.5)
for bar in b2:
    y = bar.get_height()
    axes[1].text(bar.get_x() + bar.get_width() / 2, y + max_event_m * 0.02, f"{y:.2f}M", ha="center", fontweight="bold")

plt.tight_layout()
plt.savefig("viz_2_silver_overview.png", dpi=150)
plt.close()

# ==============================================================================
# 3. VISUALISASI GOLD LAYER: TREN PENDAPATAN & TOP KATEGORI
# ==============================================================================
print("Memproses visualisasi Gold Layer...")
# Gold sudah kecil, aman langsung .toPandas()
pdf_daily = spark.read.parquet(GOLD_DAILY_PATH).orderBy("event_date").toPandas()
pdf_cat = (
    spark.read.parquet(GOLD_CAT_PATH)
    .filter(F.col("event_type") == "purchase")
    .orderBy(F.desc("total_value"))
    .limit(8)
    .toPandas()
)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

# Subplot kiri: Tren Pendapatan Harian
axes[0].plot(
    pdf_daily["event_date"],
    pdf_daily["total_revenue"] / 1_000_000,
    marker="o",
    linewidth=2,
    color="#d4af37",  # Warna Gold
)
axes[0].set_title(f"Gold Layer ({DATASET_LABEL}): Tren Pendapatan Harian (Juta)")
axes[0].set_ylabel("Total Revenue (Juta)")
axes[0].tick_params(axis="x", rotation=45)
plt.setp(axes[0].get_xticklabels(), ha="right")
axes[0].grid(True, linestyle="--", alpha=0.5)

# Subplot kanan: Top 8 Kategori Utama berdasarkan Nilai Pembelian
axes[1].barh(
    pdf_cat["main_category"][::-1],
    pdf_cat["total_value"][::-1] / 1_000_000,
    color="#2ecc71",
)
axes[1].set_title(f"Gold Layer ({DATASET_LABEL}): Top 8 Kategori (Purchase Revenue)")
axes[1].set_xlabel("Total Nilai Pembelian (Juta)")
axes[1].grid(axis="x", linestyle="--", alpha=0.5)

plt.tight_layout()
plt.savefig("viz_3_gold_insights.png", dpi=150)
plt.close()

spark.stop()
print("Selesai! 3 gambar visualisasi berhasil dibuat:")
print("- viz_1_bronze_nulls.png")
print("- viz_2_silver_overview.png")
print("- viz_3_gold_insights.png")