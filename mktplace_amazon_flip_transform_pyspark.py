from pyspark.sql import SparkSession
from pyspark.sql.functions import lit, col, when, to_date, year, month, weekofyear,regexp_extract,concat_ws,expr
# Trigger S3 upload - testing commit 2


# Initialize Spark
spark = SparkSession.builder.appName("Marketplace Orders ETL").getOrCreate()

# =============================
# 🛒 Amazon Input
# =============================
# Format: '2025-08'
current_month = (datetime.today() - relativedelta(months=1)).strftime('%Y-%m')
amazon_path = f"s3://test-gds-bootcamp-de/acefour_project/amazon_sales/AMAZON_sales_{current_month}.csv"

required_columns_amazon = [
    'order id', 'date/time', 'sku', 'type', 'quantity', 'product sales',
    'total sales tax liable(gst before adjusting tcs)', 'settlement id',
    'shipping credits', 'gift wrap credits', 'promotional rebates'
]

amazon_df = spark.read.option("header", True).option("skipRows", 11).csv(amazon_path)
amazon_df = amazon_df.select([col(c).alias(c.lower().strip().replace(" ", "_")) for c in required_columns_amazon])

# Convert 'date/time' to timestamp
amazon_df = amazon_df.withColumn( "order_date",to_timestamp(col("date/time"), "dd MMM yyyy hh:mm:ss a 'UTC'"))

# 1. Extract category from SKU
amazon_df = amazon_df.withColumn("category",regexp_extract(col("sku"), "(EBP|EST|EHT|EDB|EMB|EBY|ELS)", 0))

# 2. Add 'source' column
amazon_df = amazon_df.withColumn("source", lit("AMAZON"))

# 3. Create 'primary_key' by concatenating columns
amazon_df = amazon_df.withColumn("primary_key", concat_ws("", col("order_id").cast("string"), col("sku").cast("string"), col("type").cast("string")))

# Rename for consistency
amazon_df = amazon_df.withColumnRenamed("date/time", "order_date") \
                     .withColumnRenamed("order_id", "order_id") \
                     .withColumn("source", lit("amazon")) \
                     .withColumn("category", lit("marketplace")) \
                     .withColumn("primary_key", col("order_id"))

# =============================
# 🛍️ Flipkart Input
# =============================
flipkart_path = f"s3://test-gds-bootcamp-de/acefour_project/flipkart_sales/FLIPKART_sales_{current_month}.csv"

required_columns_flipkart = [
    'Order ID', 'Buyer Invoice Date', 'Event Sub Type', 'Item Quantity',
    'Taxable Value (Final Invoice Amount -Taxes)', 'CST Amount', 'VAT Amount',
    'Luxury Cess Amount', 'IGST Amount', 'CGST Amount', 'SGST Amount (Or UTGST as applicable)',
    'SKU', 'Buyer Invoice ID', 'Seller GSTIN', 'total_amount', 'source', 'category', 'primary_key'
]

flipkart_df = spark.read.option("header", True).csv(flipkart_path)
flipkart_df = flipkart_df.select([col(c).alias(c.lower().strip().replace(" ", "_")) for c in required_columns_flipkart])
flipkart_df = flipkart_df.withColumn("category", regexp_extract(col("sku"), "(EBP|EST|EHT|EDB|EMB|EBY|ELS)", 0))
flipkart_df = flipkart_df.withColumn("sku", expr("substring(sku, 8, length(sku) - 10)"))
flipkart_df = flipkart_df.withColumn("source", lit("FLIPKART"))
flipkart_df = flipkart_df.withColumn("primary_key", concat_ws("", col("order_id").cast("string"), col("sku").cast("string"), col("event_sub_type").cast("string")))
flipkart_df = flipkart_df.withColumn("channel_ledger", lit("Flipkart_portal"))

# =============================
# 🧪 Harmonize Schema
# =============================
# Add missing columns to Amazon to match Flipkart schema
for col_name in flipkart_df.columns:
    if col_name not in amazon_df.columns:
        amazon_df = amazon_df.withColumn(col_name, lit(None))

# Align column order
amazon_df = amazon_df.select(flipkart_df.columns)

# Union
combined_df = amazon_df.unionByName(flipkart_df)

# =============================
# 🧹 Transformations
# =============================

# Convert order_date to date
combined_df = combined_df.withColumn("order_date", to_date(col("order_date"), "yyyy-MM-dd"))

# Cast numeric columns
combined_df = combined_df.withColumn("item_quantity", col("item_quantity").cast("int")) \
                         .withColumn("total_amount", col("total_amount").cast("double")) \
                         .withColumn("product_sales", col("product_sales").cast("double")) \
                         .withColumn("shipping_credits", col("shipping_credits").cast("double")) \
                         .withColumn("gift_wrap_credits", col("gift_wrap_credits").cast("double")) \
                         .withColumn("promotional_rebates", col("promotional_rebates").cast("double"))

# Derived: Net Sales
combined_df = combined_df.withColumn(
    "net_sales",
    (col("product_sales") + col("shipping_credits") + col("gift_wrap_credits")) - col("promotional_rebates")
)

# Flag high-value orders
combined_df = combined_df.withColumn("is_high_value", when(col("net_sales") > 5000, lit(True)).otherwise(lit(False)))

# Add date features
combined_df = combined_df.withColumn("year", year("order_date")) \
                         .withColumn("month", month("order_date")) \
                         .withColumn("week", weekofyear("order_date"))

# Drop duplicates
combined_df = combined_df.dropDuplicates(["primary_key"])

# Drop rows with null critical fields
combined_df = combined_df.na.drop(subset=["primary_key", "order_date", "sku"])

# =============================
# 💾 Write to Parquet
# =============================
#combined_df.write.mode("overwrite").parquet("output/processed_marketplace_orders/")
combined_df.write.mode("overwrite").parquet(rf"s3://test-gds-bootcamp-de/acefour_project/")


print("✅ Enhanced ETL complete with transformations.")
