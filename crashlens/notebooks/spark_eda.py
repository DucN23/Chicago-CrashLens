{
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {
    "application/vnd.databricks.v1+cell": {
     "cellMetadata": {
      "byteLimit": 2048000,
      "rowLimit": 10000
     },
     "inputWidgets": {},
     "nuid": "aca3cdac-ff58-4a4f-920d-39b571b7d055",
     "showTitle": false,
     "tableResultSettingsMap": {},
     "title": ""
    }
   },
   "source": [
    "# Chicago CrashLens: Exploratory Data Analysis\n",
    "Run on the raw snapshots before cleaning.\n",
    "All reported findings must come from the executed outputs."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 0,
   "metadata": {
    "application/vnd.databricks.v1+cell": {
     "cellMetadata": {
      "byteLimit": 2048000,
      "rowLimit": 10000
     },
     "finishTime": 1796124942328,
     "inputWidgets": {},
     "nuid": "07799a6f-df75-4987-81fe-f0be75617aa5",
     "showTitle": false,
     "startTime": 1796124938105,
     "submitTime": 1796124937952,
     "tableResultSettingsMap": {},
     "title": ""
    }
   },
   "outputs": [],
   "source": [
    "from pyspark.sql import functions as F\n",
    "import matplotlib.pyplot as plt\n",
    "\n",
    "DB = \"chicago_crashlens.duc_spark\"\n",
    "\n",
    "spark.sql(f\"CREATE SCHEMA IF NOT EXISTS {DB}\")\n",
    "\n",
    "SOURCES = {\n",
    "    \"crashes\": \"crash_record_id\",\n",
    "    \"vehicles\": \"crash_unit_id\",\n",
    "    \"people\": \"person_id\",\n",
    "}\n",
    "\n",
    "NUMERIC = {\n",
    "    \"crashes\": [\n",
    "        \"posted_speed_limit\", \"injuries_total\",\n",
    "        \"latitude\", \"longitude\"\n",
    "    ],\n",
    "    \"vehicles\": [\"vehicle_year\", \"num_passengers\"],\n",
    "    \"people\": [\"age\"],\n",
    "}\n",
    "\n",
    "CATEGORICAL = {\n",
    "    \"crashes\": [\n",
    "        \"weather_condition\", \"lighting_condition\",\n",
    "        \"roadway_surface_cond\", \"intersection_related_i\"\n",
    "    ],\n",
    "    \"vehicles\": [\"vehicle_type\", \"make\"],\n",
    "    \"people\": [\"person_type\", \"sex\", \"injury_classification\"],\n",
    "}\n",
    "\n",
    "def read_source(name):\n",
    "    df = spark.table(f\"chicago_crashlens.raw.{name}\")\n",
    "\n",
    "    names = [\n",
    "        c.strip().lower().replace(\" \", \"_\")\n",
    "        for c in df.columns\n",
    "    ]\n",
    "\n",
    "    if len(names) != len(set(names)):\n",
    "        raise ValueError(\"Duplicate normalized column names\")\n",
    "\n",
    "    df = df.toDF(*names)\n",
    "\n",
    "    # The existing EDA/cleaning code expects raw string columns.\n",
    "    return df.selectExpr([\n",
    "        f\"cast(`{c}` as string) as `{c}`\"\n",
    "        for c in df.columns\n",
    "    ])"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 0,
   "metadata": {
    "application/vnd.databricks.v1+cell": {
     "cellMetadata": {
      "byteLimit": 2048000,
      "rowLimit": 10000
     },
     "finishTime": 1796124942654,
     "inputWidgets": {},
     "nuid": "0c264912-0c70-46f7-831c-6941a57ee3ed",
     "showTitle": false,
     "startTime": 1796124942361,
     "submitTime": 1796124937966,
     "tableResultSettingsMap": {},
     "title": ""
    }
   },
   "outputs": [],
   "source": [
    "def profile_source(name, id_column):\n",
    "    df = read_source(name)\n",
    "    required = {id_column, \"crash_record_id\", \"crash_date\"}\n",
    "\n",
    "    missing_columns = required - set(df.columns)\n",
    "    if missing_columns:\n",
    "        raise ValueError(f\"{name}: missing {missing_columns}\")\n",
    "\n",
    "    print(f\"\\nSOURCE: {name}\")\n",
    "    print(\"Rows:\", df.count())\n",
    "    df.printSchema()\n",
    "\n",
    "    # Missing values and inconsistent whitespace in every column.\n",
    "    diagnostics = []\n",
    "\n",
    "    for column in df.columns:\n",
    "        value = F.col(column)\n",
    "        diagnostics.extend([\n",
    "            F.sum(\n",
    "                F.when(\n",
    "                    value.isNull() | (F.trim(value) == \"\"), 1\n",
    "                ).otherwise(0)\n",
    "            ).alias(f\"{column}__missing\"),\n",
    "            F.sum(\n",
    "                F.when(value != F.trim(value), 1).otherwise(0)\n",
    "            ).alias(f\"{column}__whitespace\"),\n",
    "        ])\n",
    "\n",
    "    display(df.agg(*diagnostics))\n",
    "\n",
    "    # Whole-row duplicates and duplicate record identifiers.\n",
    "    print(\"Exact duplicate rows:\",\n",
    "          df.count() - df.dropDuplicates().count())\n",
    "\n",
    "    duplicate_ids = (\n",
    "        df.withColumn(\"_id\", F.trim(F.col(id_column)))\n",
    "        .filter(F.col(\"_id\").isNotNull() & (F.col(\"_id\") != \"\"))\n",
    "        .groupBy(\"_id\")\n",
    "        .count()\n",
    "        .filter(F.col(\"count\") > 1)\n",
    "    )\n",
    "\n",
    "    print(\"Repeated identifier groups:\", duplicate_ids.count())\n",
    "    display(duplicate_ids.orderBy(F.desc(\"count\")).limit(20))\n",
    "\n",
    "    # CSV columns are strings. Check conversion failures explicitly.\n",
    "    timestamp = F.expr(\"try_cast(crash_date as timestamp)\")\n",
    "\n",
    "    invalid_dates = df.filter(\n",
    "        F.col(\"crash_date\").isNotNull()\n",
    "        & (F.trim(\"crash_date\") != \"\")\n",
    "        & timestamp.isNull()\n",
    "    )\n",
    "\n",
    "    print(\"Nonblank invalid dates:\", invalid_dates.count())\n",
    "\n",
    "    parsed = df.withColumn(\"_date\", timestamp)\n",
    "\n",
    "    display(parsed.agg(\n",
    "        F.min(\"_date\").alias(\"earliest_date\"),\n",
    "        F.max(\"_date\").alias(\"latest_date\")\n",
    "    ))\n",
    "\n",
    "    yearly = (\n",
    "        parsed.filter(F.col(\"_date\").isNotNull())\n",
    "        .groupBy(F.year(\"_date\").alias(\"year\"))\n",
    "        .count()\n",
    "        .orderBy(\"year\")\n",
    "    )\n",
    "\n",
    "    display(yearly)\n",
    "\n",
    "    # Numeric descriptive statistics, conversion checks, and IQR tests.\n",
    "    for column in NUMERIC[name]:\n",
    "        if column not in df.columns:\n",
    "            print(f\"Not downloaded: {column}\")\n",
    "            continue\n",
    "\n",
    "        converted = df.select(\n",
    "            F.col(column).alias(\"original\"),\n",
    "            F.expr(f\"try_cast(`{column}` as double)\").alias(\"value\")\n",
    "        )\n",
    "\n",
    "        invalid = converted.filter(\n",
    "            F.col(\"original\").isNotNull()\n",
    "            & (F.trim(\"original\") != \"\")\n",
    "            & (\n",
    "                F.col(\"value\").isNull()\n",
    "                | F.isnan(\"value\")\n",
    "                | (F.abs(F.col(\"value\")) == float(\"inf\"))\n",
    "            )\n",
    "        )\n",
    "\n",
    "        print(f\"\\n{column}: invalid numeric values =\", invalid.count())\n",
    "\n",
    "        valid = converted.filter(\n",
    "            F.col(\"value\").isNotNull()\n",
    "            & ~F.isnan(\"value\")\n",
    "            & (F.abs(F.col(\"value\")) != float(\"inf\"))\n",
    "        )\n",
    "\n",
    "        display(valid.select(\"value\").summary(\n",
    "            \"count\", \"mean\", \"stddev\", \"min\",\n",
    "            \"25%\", \"50%\", \"75%\", \"max\"\n",
    "        ))\n",
    "\n",
    "        quartiles = valid.approxQuantile(\n",
    "            \"value\", [0.25, 0.75], 0.01\n",
    "        )\n",
    "\n",
    "        if len(quartiles) == 2:\n",
    "            q1, q3 = quartiles\n",
    "            iqr = q3 - q1\n",
    "            lower = q1 - 1.5 * iqr\n",
    "            upper = q3 + 1.5 * iqr\n",
    "\n",
    "            outliers = valid.filter(\n",
    "                (F.col(\"value\") < lower)\n",
    "                | (F.col(\"value\") > upper)\n",
    "            )\n",
    "\n",
    "            print(\"IQR bounds:\", lower, upper)\n",
    "            print(\"Flagged values:\", outliers.count())\n",
    "\n",
    "            display(\n",
    "                outliers.groupBy(\"value\").count()\n",
    "                .orderBy(F.desc(\"count\")).limit(20)\n",
    "            )\n",
    "        else:\n",
    "            print(\"No valid data for IQR calculation\")\n",
    "\n",
    "        # Aggregate in Spark before collecting for visualization.\n",
    "        distribution = (\n",
    "            valid.groupBy(\"value\").count()\n",
    "            .orderBy(F.desc(\"count\")).limit(50)\n",
    "            .orderBy(\"value\").collect()\n",
    "        )\n",
    "\n",
    "        if distribution:\n",
    "            fig, ax = plt.subplots(figsize=(9, 4))\n",
    "            ax.bar(\n",
    "                [str(row[\"value\"]) for row in distribution],\n",
    "                [row[\"count\"] for row in distribution]\n",
    "            )\n",
    "            ax.set_title(f\"{name}: {column} — up to 50 most frequent values\")\n",
    "            ax.set_xlabel(column)\n",
    "            ax.set_ylabel(\"Records\")\n",
    "            ax.tick_params(axis=\"x\", labelrotation=90)\n",
    "            plt.tight_layout()\n",
    "            plt.show()\n",
    "            plt.close(fig)\n",
    "\n",
    "    # Standardized categories and their frequencies.\n",
    "    for column in CATEGORICAL[name]:\n",
    "        if column not in df.columns:\n",
    "            print(f\"Not downloaded: {column}\")\n",
    "            continue\n",
    "\n",
    "        normalized = df.select(\n",
    "            F.col(column).alias(\"original\"),\n",
    "            F.upper(F.trim(F.col(column))).alias(\"standardized\")\n",
    "        )\n",
    "\n",
    "        display(\n",
    "            normalized.groupBy(\"original\", \"standardized\")\n",
    "            .count().orderBy(F.desc(\"count\")).limit(30)\n",
    "        )\n",
    "\n",
    "        top = (\n",
    "            normalized.groupBy(\"standardized\").count()\n",
    "            .orderBy(F.desc(\"count\")).limit(12).collect()\n",
    "        )\n",
    "\n",
    "        if top:\n",
    "            fig, ax = plt.subplots(figsize=(9, 4))\n",
    "            ax.bar(\n",
    "                [str(row[\"standardized\"]) for row in top],\n",
    "                [row[\"count\"] for row in top]\n",
    "            )\n",
    "            ax.set_title(f\"{name}: most frequent {column} categories\")\n",
    "            ax.set_xlabel(column)\n",
    "            ax.set_ylabel(\"Records\")\n",
    "            ax.tick_params(axis=\"x\", labelrotation=60)\n",
    "            plt.tight_layout()\n",
    "            plt.show()\n",
    "            plt.close(fig)\n",
    "\n",
    "    # Action triggers execution; inspect its real execution graph in Databricks.\n",
    "    print(\"Query plan for yearly aggregation:\")\n",
    "    yearly.explain(mode=\"formatted\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 0,
   "metadata": {
    "application/vnd.databricks.v1+cell": {
     "cellMetadata": {
      "byteLimit": 2048000,
      "rowLimit": 10000
     },
     "finishTime": 1796125004764,
     "inputWidgets": {},
     "nuid": "35e3976d-e780-4957-90a0-6bd8f323088b",
     "showTitle": false,
     "startTime": 1796124942672,
     "submitTime": 1796124937981,
     "tableResultSettingsMap": {},
     "title": ""
    }
   },
   "outputs": [
    {
     "output_type": "stream",
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "\nSOURCE: crashes\nRows: 877922\nroot\n |-- crash_record_id: string (nullable = true)\n |-- crash_date: string (nullable = true)\n |-- posted_speed_limit: string (nullable = true)\n |-- weather_condition: string (nullable = true)\n |-- lighting_condition: string (nullable = true)\n |-- roadway_surface_cond: string (nullable = true)\n |-- intersection_related_i: string (nullable = true)\n |-- injuries_total: string (nullable = true)\n |-- latitude: string (nullable = true)\n |-- longitude: string (nullable = true)\n\n"
     ]
    },
    {
     "output_type": "display_data",
     "data": {
      "text/html": [
       "<style scoped>\n",
       "  .table-result-container {\n",
       "    max-height: 300px;\n",
       "    overflow: auto;\n",
       "  }\n",
       "  table, th, td {\n",
       "    border: 1px solid black;\n",
       "    border-collapse: collapse;\n",
       "  }\n",
       "  th, td {\n",
       "    padding: 5px;\n",
       "  }\n",
       "  th {\n",
       "    text-align: left;\n",
       "  }\n",
       "</style><div class='table-result-container'><table class='table-result'><thead style='background-color: white'><tr><th>crash_record_id__missing</th><th>crash_record_id__whitespace</th><th>crash_date__missing</th><th>crash_date__whitespace</th><th>posted_speed_limit__missing</th><th>posted_speed_limit__whitespace</th><th>weather_condition__missing</th><th>weather_condition__whitespace</th><th>lighting_condition__missing</th><th>lighting_condition__whitespace</th><th>roadway_surface_cond__missing</th><th>roadway_surface_cond__whitespace</th><th>intersection_related_i__missing</th><th>intersection_related_i__whitespace</th><th>injuries_total__missing</th><th>injuries_total__whitespace</th><th>latitude__missing</th><th>latitude__whitespace</th><th>longitude__missing</th><th>longitude__whitespace</th></tr></thead><tbody><tr><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td><td>671642</td><td>0</td><td>1987</td><td>0</td><td>7075</td><td>0</td><td>7075</td><td>0</td></tr></tbody></table></div>"
      ]
     },
     "metadata": {
      "application/vnd.databricks.v1+output": {
       "addedWidgets": {},
       "aggData": [],
       "aggError": "",
       "aggOverflow": false,
       "aggSchema": [],
       "aggSeriesLimitReached": false,
       "aggType": "",
       "arguments": {},
       "columnCustomDisplayInfos": {},
       "data": [
        [
         0,
         0,
         0,
         0,
         0,
         0,
         0,
         0,
         0,
         0,
         0,
         0,
         671642,
         0,
         1987,
         0,
         7075,
         0,
         7075,
         0
        ]
       ],
       "datasetInfos": [],
       "dbfsResultPath": null,
       "isJsonSchema": true,
       "metadata": {},
       "overflow": false,
       "plotOptions": {
        "customPlotOptions": {},
        "displayType": "table",
        "pivotAggregation": null,
        "pivotColumns": null,
        "xColumns": null,
        "yColumns": null
       },
       "removedWidgets": [],
       "schema": [
        {
         "metadata": "{}",
         "name": "crash_record_id__missing",
         "type": "\"long\""
        },
        {
         "metadata": "{}",
         "name": "crash_record_id__whitespace",
         "type": "\"long\""
        },
        {
         "metadata": "{}",
         "name": "crash_date__missing",
         "type": "\"long\""
        },
        {
         "metadata": "{}",
         "name": "crash_date__whitespace",
         "type": "\"long\""
        },
        {
         "metadata": "{}",
         "name": "posted_speed_limit__missing",
         "type": "\"long\""
        },
        {
         "metadata": "{}",
         "name": "posted_speed_limit__whitespace",
         "type": "\"long\""
        },
        {
         "metadata": "{}",
         "name": "weather_condition__missing",
         "type": "\"long\""
        },
        {
         "metadata": "{}",
         "name": "weather_condition__whitespace",
         "type": "\"long\""
        },
        {
         "metadata": "{}",
         "name": "lighting_condition__missing",
         "type": "\"long\""
        },
        {
         "metadata": "{}",
         "name": "lighting_condition__whitespace",
         "type": "\"long\""
        },
        {
         "metadata": "{}",
         "name": "roadway_surface_cond__missing",
         "type": "\"long\""
        },
        {
         "metadata": "{}",
         "name": "roadway_surface_cond__whitespace",
         "type": "\"long\""
        },
        {
         "metadata": "{}",
         "name": "intersection_related_i__missing",
         "type": "\"long\""
        },
        {
         "metadata": "{}",
         "name": "intersection_related_i__whitespace",
         "type": "\"long\""
        },
        {
         "metadata": "{}",
         "name": "injuries_total__missing",
         "type": "\"long\""
        },
        {
         "metadata": "{}",
         "name": "injuries_total__whitespace",
         "type": "\"long\""
        },
        {
         "metadata": "{}",
         "name": "latitude__missing",
         "type": "\"long\""
        },
        {
         "metadata": "{}",
         "name": "latitude__whitespace",
         "type": "\"long\""
        },
        {
         "metadata": "{}",
         "name": "longitude__missing",
         "type": "\"long\""
        },
        {
         "metadata": "{}",
         "name": "longitude__whitespace",
         "type": "\"long\""
        }
       ],
       "type": "table"
      }
     },
     "output_type": "display_data"
    },
    {
     "output_type": "stream",
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Exact duplicate rows: 0\nRepeated identifier groups: 0\n"
     ]
    },
    {
     "output_type": "display_data",
     "data": {
      "text/html": [
       "<style scoped>\n",
       "  .table-result-container {\n",
       "    max-height: 300px;\n",
       "    overflow: auto;\n",
       "  }\n",
       "  table, th, td {\n",
       "    border: 1px solid black;\n",
       "    border-collapse: collapse;\n",
       "  }\n",
       "  th, td {\n",
       "    padding: 5px;\n",
       "  }\n",
       "  th {\n",
       "    text-align: left;\n",
       "  }\n",
       "</style><div class='table-result-container'><table class='table-result'><thead style='background-color: white'><tr><th>_id</th><th>count</th></tr></thead><tbody></tbody></table></div>"
      ]
     },
     "metadata": {
      "application/vnd.databricks.v1+output": {
       "addedWidgets": {},
       "aggData": [],
       "aggError": "",
       "aggOverflow": false,
       "aggSchema": [],
       "aggSeriesLimitReached": false,
       "aggType": "",
       "arguments": {},
       "columnCustomDisplayInfos": {},
       "data": [],
       "datasetInfos": [],
       "dbfsResultPath": null,
       "isJsonSchema": true,
       "metadata": {},
       "overflow": false,
       "plotOptions": {
        "customPlotOptions": {},
        "displayType": "table",
        "pivotAggregation": null,
        "pivotColumns": null,
        "xColumns": null,
        "yColumns": null
       },
       "removedWidgets": [],
       "schema": [
        {
         "metadata": "{}",
         "name": "_id",
         "type": "\"string\""
        },
        {
         "metadata": "{}",
         "name": "count",
         "type": "\"long\""
        }
       ],
       "type": "table"
      }
     },
     "output_type": "display_data"
    },
    {
     "output_type": "stream",
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Nonblank invalid dates: 0\n"
     ]
    },
    {
     "output_type": "display_data",
     "data": {
      "text/html": [
       "<style scoped>\n",
       "  .table-result-container {\n",
       "    max-height: 300px;\n",
       "    overflow: auto;\n",
       "  }\n",
       "  table, th, td {\n",
       "    border: 1px solid black;\n",
       "    border-collapse: collapse;\n",
       "  }\n",
       "  th, td {\n",
       "    padding: 5px;\n",
       "  }\n",
       "  th {\n",
       "    text-align: left;\n",
       "  }\n",
       "</style><div class='table-result-container'><table class='table-result'><thead style='background-color: white'><tr><th>earliest_date</th><th>latest_date</th></tr></thead><tbody><tr><td>2018-01-01T00:00:00.000Z</td><td>2025-12-31T23:52:00.000Z</td></tr></tbody></table></div>"
      ]
     },
     "metadata": {
      "application/vnd.databricks.v1+output": {
       "addedWidgets": {},
       "aggData": [],
       "aggError": "",
       "aggOverflow": false,
       "aggSchema": [],
       "aggSeriesLimitReached": false,
       "aggType": "",
       "arguments": {},
       "columnCustomDisplayInfos": {},
       "data": [
        [
         "2018-01-01T00:00:00.000Z",
         "2025-12-31T23:52:00.000Z"
        ]
       ],
       "datasetInfos": [],
       "dbfsResultPath": null,
       "isJsonSchema": true,
       "metadata": {},
       "overflow": false,
       "plotOptions": {
        "customPlotOptions": {},
        "displayType": "table",
        "pivotAggregation": null,
        "pivotColumns": null,
        "xColumns": null,
        "yColumns": null
       },
       "removedWidgets": [],
       "schema": [
        {
         "metadata": "{}",
         "name": "earliest_date",
         "type": "\"timestamp\""
        },
        {
         "metadata": "{}",
         "name": "latest_date",
         "type": "\"timestamp\""
        }
       ],
       "type": "table"
      }
     },
     "output_type": "display_data"
    },
    {
     "output_type": "display_data",
     "data": {
      "text/html": [
       "<style scoped>\n",
       "  .table-result-container {\n",
       "    max-height: 300px;\n",
       "    overflow: auto;\n",
       "  }\n",
       "  table, th, td {\n",
       "    border: 1px solid black;\n",
       "    border-collapse: collapse;\n",
       "  }\n",
       "  th, td {\n",
       "    padding: 5px;\n",
       "  }\n",
       "  th {\n",
       "    text-align: left;\n",
       "  }\n",
       "</style><div class='table-result-container'><table class='table-result'><thead style='background-color: white'><tr><th>year</th><th>count</th></tr></thead><tbody><tr><td>2018</td><td>118952</td></tr><tr><td>2019</td><td>117764</td></tr><tr><td>2020</td><td>92096</td></tr><tr><td>2021</td><td>108767</td></tr><tr><td>2022</td><td>108413</td></tr><tr><td>2023</td><td>110754</td></tr><tr><td>2024</td><td>112056</td></tr><tr><td>2025</td><td>109120</td></tr></tbody></table></div>"
      ]
     },
     "metadata": {
      "application/vnd.databricks.v1+output": {
       "addedWidgets": {},
       "aggData": [],
       "aggError": "",
       "aggOverflow": false,
       "aggSchema": [],
       "aggSeriesLimitReached": false,
       "aggType": "",
       "arguments": {},
       "columnCustomDisplayInfos": {},
       "data": [
        [
         2018,
         118952
        ],
        [
         2019,
         117764
        ],
        [
         2020,
         92096
        ],
        [
         2021,
         108767
        ],
        [
         2022,
         108413
        ],
        [
         2023,
         110754
        ],
        [
         2024,
         112056
        ],
        [
         2025,
         109120
        ]
       ],
       "datasetInfos": [],
       "dbfsResultPath": null,
       "isJsonSchema": true,
       "metadata": {},
       "overflow": false,
       "plotOptions": {
        "customPlotOptions": {},
        "displayType": "table",
        "pivotAggregation": null,
        "pivotColumns": null,
        "xColumns": null,
        "yColumns": null
       },
       "removedWidgets": [],
       "schema": [
        {
         "metadata": "{}",
         "name": "year",
         "type": "\"integer\""
        },
        {
         "metadata": "{}",
         "name": "count",
         "type": "\"long\""
        }
       ],
       "type": "table"
      }
     },
     "output_type": "display_data"
    },
    {
     "output_type": "stream",
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "\nposted_speed_limit: invalid numeric values = 0\n"
     ]
    },
    {
     "output_type": "display_data",
     "data": {
      "text/html": [
       "<style scoped>\n",
       "  .table-result-container {\n",
       "    max-height: 300px;\n",
       "    overflow: auto;\n",
       "  }\n",
       "  table, th, td {\n",
       "    border: 1px solid black;\n",
       "    border-collapse: collapse;\n",
       "  }\n",
       "  th, td {\n",
       "    padding: 5px;\n",
       "  }\n",
       "  th {\n",
       "    text-align: left;\n",
       "  }\n",
       "</style><div class='table-result-container'><table class='table-result'><thead style='background-color: white'><tr><th>summary</th><th>value</th></tr></thead><tbody><tr><td>count</td><td>877922</td></tr><tr><td>mean</td><td>28.478809051373585</td></tr><tr><td>stddev</td><td>5.837562597638272</td></tr><tr><td>min</td><td>0.0</td></tr><tr><td>25%</td><td>30.0</td></tr><tr><td>50%</td><td>30.0</td></tr><tr><td>75%</td><td>30.0</td></tr><tr><td>max</td><td>70.0</td></tr></tbody></table></div>"
      ]
     },
     "metadata": {
      "application/vnd.databricks.v1+output": {
       "addedWidgets": {},
       "aggData": [],
       "aggError": "",
       "aggOverflow": false,
       "aggSchema": [],
       "aggSeriesLimitReached": false,
       "aggType": "",
       "arguments": {},
       "columnCustomDisplayInfos": {},
       "data": [
        [
         "count",
         "877922"
        ],
        [
         "mean",
         "28.478809051373585"
        ],
        [
         "stddev",
         "5.837562597638272"
        ],
        [
         "min",
         "0.0"
        ],
        [
         "25%",
         "30.0"
        ],
        [
         "50%",
         "30.0"
        ],
        [
         "75%",
         "30.0"
        ],
        [
         "max",
         "70.0"
        ]
       ],
       "datasetInfos": [],
       "dbfsResultPath": null,
       "isJsonSchema": true,
       "metadata": {},
       "overflow": false,
       "plotOptions": {
        "customPlotOptions": {},
        "displayType": "table",
        "pivotAggregation": null,
        "pivotColumns": null,
        "xColumns": null,
        "yColumns": null
       },
       "removedWidgets": [],
       "schema": [
        {
         "metadata": "{}",
         "name": "summary",
         "type": "\"string\""
        },
        {
         "metadata": "{}",
         "name": "value",
         "type": "\"string\""
        }
       ],
       "type": "table"
      }
     },
     "output_type": "display_data"
    },
    {
     "output_type": "stream",
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "IQR bounds: 30.0 30.0\nFlagged values: 230860\n"
     ]
    },
    {
     "output_type": "display_data",
     "data": {
      "text/html": [
       "<style scoped>\n",
       "  .table-result-container {\n",
       "    max-height: 300px;\n",
       "    overflow: auto;\n",
       "  }\n",
       "  table, th, td {\n",
       "    border: 1px solid black;\n",
       "    border-collapse: collapse;\n",
       "  }\n",
       "  th, td {\n",
       "    padding: 5px;\n",
       "  }\n",
       "  th {\n",
       "    text-align: left;\n",
       "  }\n",
       "</style><div class='table-result-container'><table class='table-result'><thead style='background-color: white'><tr><th>value</th><th>count</th></tr></thead><tbody><tr><td>25.0</td><td>58814</td></tr><tr><td>35.0</td><td>56215</td></tr><tr><td>20.0</td><td>37936</td></tr><tr><td>15.0</td><td>31764</td></tr><tr><td>10.0</td><td>21735</td></tr><tr><td>40.0</td><td>8654</td></tr><tr><td>45.0</td><td>5759</td></tr><tr><td>0.0</td><td>4272</td></tr><tr><td>5.0</td><td>3941</td></tr><tr><td>55.0</td><td>867</td></tr><tr><td>50.0</td><td>286</td></tr><tr><td>3.0</td><td>216</td></tr><tr><td>39.0</td><td>88</td></tr><tr><td>60.0</td><td>48</td></tr><tr><td>24.0</td><td>39</td></tr><tr><td>9.0</td><td>30</td></tr><tr><td>2.0</td><td>25</td></tr><tr><td>1.0</td><td>23</td></tr><tr><td>32.0</td><td>19</td></tr><tr><td>65.0</td><td>16</td></tr></tbody></table></div>"
      ]
     },
     "metadata": {
      "application/vnd.databricks.v1+output": {
       "addedWidgets": {},
       "aggData": [],
       "aggError": "",
       "aggOverflow": false,
       "aggSchema": [],
       "aggSeriesLimitReached": false,
       "aggType": "",
       "arguments": {},
       "columnCustomDisplayInfos": {},
       "data": [
        [
         25.0,
         58814
        ],
        [
         35.0,
         56215
        ],
        [
         20.0,
         37936
        ],
        [
         15.0,
         31764
        ],
        [
         10.0,
         21735
        ],
        [
         40.0,
         8654
        ],
        [
         45.0,
         5759
        ],
        [
         0.0,
         4272
        ],
        [
         5.0,
         3941
        ],
        [
         55.0,
         867
        ],
        [
         50.0,
         286
        ],
        [
         3.0,
         216
        ],
        [
         39.0,
         88
        ],
        [
         60.0,
         48
        ],
        [
         24.0,
         39
        ],
        [
         9.0,
         30
        ],
        [
         2.0,
         25
        ],
        [
         1.0,
         23
        ],
        [
         32.0,
         19
        ],
        [
         65.0,
         16
        ]
       ],
       "datasetInfos": [],
       "dbfsResultPath": null,
       "isJsonSchema": true,
       "metadata": {},
       "overflow": false,
       "plotOptions": {
        "customPlotOptions": {},
        "displayType": "table",
        "pivotAggregation": null,
        "pivotColumns": null,
        "xColumns": null,
        "yColumns": null
       },
       "removedWidgets": [],
       "schema": [
        {
         "metadata": "{}",
         "name": "value",
         "type": "\"double\""
        },
        {
         "metadata": "{}",
         "name": "count",
         "type": "\"long\""
        }
       ],
       "type": "table"
      }
     },
     "output_type": "display_data"
    },
    {
     "output_type": "display_data",
     "data": {
      "image/png": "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kzwiIiIiIiITwiSPiIiIiIjIhDDJIyIiIiIiMiFM8oiIiIiIiEwIkzwiIiIiIiITYvAk759//kHXrl3h4uICW1tbVKlSBYcOHVLKRQQTJkyAl5cXbG1tERoainPnzmn0ce/ePXTp0gWOjo5wdnZGz5498fDhQ406x48fx5tvvgkbGxv4+PhgxowZ2WJZtWoVKlasCBsbG1SpUgV//vmnRrk2sRARERERERmSQZO8+/fvo379+rC0tMSGDRtw+vRpzJw5E8WLF1fqzJgxA19//TUWLFiA/fv3w87ODmFhYXj69KlSp0uXLjh16hQ2b96M9evXY9euXejTp49SnpaWhubNm8PPzw8JCQn44osvEB0dje+//16ps3fvXnTu3Bk9e/bEkSNH0LZtW7Rt2xYnT54sUCxERERERESGpBIRMdTMx4wZgz179uCvv/7KsVxE4O3tjeHDh2PEiBEAgNTUVHh4eGDx4sXo1KkTzpw5g8DAQBw8eBC1atUCAMTFxaFly5a4fv06vL29MX/+fHz88cdITk6GlZWVMu81a9YgMTERANCxY0c8evQI69evV+Zft25dVK9eHQsWLNAqlvykpaXByckJqampcHR0LPyKIyIiKmL+Y2IL3Oby9PAiiISIiNS0zScMeibvjz/+QK1atfD+++/D3d0dNWrUwMKFC5XyS5cuITk5GaGhoco0JycnBAcHIz4+HgAQHx8PZ2dnJcEDgNDQUJiZmWH//v1KnYYNGyoJHgCEhYXh7NmzuH//vlLn5fmo66jno00sREREREREhmbQJO/ixYuYP38+ypUrh40bN6J///4YPHgwlixZAgBITk4GAHh4eGi08/DwUMqSk5Ph7u6uUW5hYYESJUpo1Mmpj5fnkVudl8vzi+VV6enpSEtL03gREREREREVJQtDzjwrKwu1atXC1KlTAQA1atTAyZMnsWDBAnTr1s2QoenFtGnTMGnSJEOHQURERERE/yEGPZPn5eWFwMBAjWmVKlXC1atXAQCenp4AgJs3b2rUuXnzplLm6emJW7duaZQ/f/4c9+7d06iTUx8vzyO3Oi+X5xfLq8aOHYvU1FTlde3atRzrERERERER6YtBk7z69evj7NmzGtP+/vtv+Pn5AQACAgLg6emJrVu3KuVpaWnYv38/QkJCAAAhISFISUlBQkKCUmfbtm3IyspCcHCwUmfXrl149uyZUmfz5s2oUKGCMpJnSEiIxnzUddTz0SaWV1lbW8PR0VHjRUREREREVJQMmuQNGzYM+/btw9SpU3H+/HksX74c33//PSIjIwEAKpUKQ4cOxZQpU/DHH3/gxIkTiIiIgLe3N9q2bQvgxZm/t99+G71798aBAwewZ88eDBw4EJ06dYK3tzcA4IMPPoCVlRV69uyJU6dOISYmBnPmzEFUVJQSy5AhQxAXF4eZM2ciMTER0dHROHToEAYOHKh1LERERERERIZm0Hvyateujd9//x1jx47F5MmTERAQgNmzZ6NLly5KnVGjRuHRo0fo06cPUlJS0KBBA8TFxcHGxkaps2zZMgwcOBDNmjWDmZkZ2rVrh6+//lopd3JywqZNmxAZGYmgoCC4urpiwoQJGs/Sq1evHpYvX47x48dj3LhxKFeuHNasWYPKlSsXKBYiIiIiIiJDMuhz8v5r+Jw8IiJ6XfA5eURExue1eE4eERERERER6ReTPCIiIiIiIhPCJI+IiIiIiMiEMMkjIiIiIiIyIUzyiIiIiIiITAiTPCIiIiIiIhPCJI+IiIiIiMiEMMkjIiIiIiIyIUzyiIiIiIiITAiTPCIiIiIiIhPCJI+IiIiIiMiEMMkjIiIiIiIyIUzyiIiIiIiITAiTPCIiIiIiIhPCJI+IiIiIiMiEMMkjIiIiIiIyIUzyiIiIiIiITAiTPCIiIiIiIhPCJI+IiIiIiMiEMMkjIiIiIiIyIUzyiIiIiIiITAiTPCIiIiIiIhPCJI+IiIiIiMiEMMkjIiIiIiIyIUzyiIiIiIiITAiTPCIiIiIiIhPCJI+IiIiIiMiEMMkjIiIiIiIyIUzyiIiIiIiITAiTPCIiIiIiIhPCJI+IiIiIiMiEMMkjIiIiIiIyIQZN8qKjo6FSqTReFStWVMqfPn2KyMhIuLi4wN7eHu3atcPNmzc1+rh69SrCw8NRrFgxuLu7Y+TIkXj+/LlGnR07dqBmzZqwtrZG2bJlsXjx4myxfPvtt/D394eNjQ2Cg4Nx4MABjXJtYiEiIiIiIjI0g5/Je+ONN3Djxg3ltXv3bqVs2LBhWLduHVatWoWdO3ciKSkJ7733nlKemZmJ8PBwZGRkYO/evViyZAkWL16MCRMmKHUuXbqE8PBwNGnSBEePHsXQoUPRq1cvbNy4UakTExODqKgoTJw4EYcPH0a1atUQFhaGW7duaR0LERERERGRMVCJiBhq5tHR0VizZg2OHj2arSw1NRVubm5Yvnw52rdvDwBITExEpUqVEB8fj7p162LDhg145513kJSUBA8PDwDAggULMHr0aNy+fRtWVlYYPXo0YmNjcfLkSaXvTp06ISUlBXFxcQCA4OBg1K5dG3PnzgUAZGVlwcfHB4MGDcKYMWO0ikUbaWlpcHJyQmpqKhwdHQu93oiIiIqa/5jYAre5PD28CCIhIiI1bfMJg5/JO3fuHLy9vVG6dGl06dIFV69eBQAkJCTg2bNnCA0NVepWrFgRvr6+iI+PBwDEx8ejSpUqSoIHAGFhYUhLS8OpU6eUOi/3oa6j7iMjIwMJCQkadczMzBAaGqrU0SaWnKSnpyMtLU3jRUREREREVJQMmuQFBwdj8eLFiIuLw/z583Hp0iW8+eabePDgAZKTk2FlZQVnZ2eNNh4eHkhOTgYAJCcnayR46nJ1WV510tLS8OTJE9y5cweZmZk51nm5j/xiycm0adPg5OSkvHx8fLRbMURERERERIVkYciZt2jRQvl/1apVERwcDD8/P6xcuRK2trYGjEw/xo4di6ioKOV9WloaEz0iIiIiIipSBr9c82XOzs4oX748zp8/D09PT2RkZCAlJUWjzs2bN+Hp6QkA8PT0zDbCpfp9fnUcHR1ha2sLV1dXmJub51jn5T7yiyUn1tbWcHR01HgREREREREVJaNK8h4+fIgLFy7Ay8sLQUFBsLS0xNatW5Xys2fP4urVqwgJCQEAhISE4MSJExqjYG7evBmOjo4IDAxU6rzch7qOug8rKysEBQVp1MnKysLWrVuVOtrEQkREREREZAwMernmiBEj0KpVK/j5+SEpKQkTJ06Eubk5OnfuDCcnJ/Ts2RNRUVEoUaIEHB0dMWjQIISEhCijWTZv3hyBgYH48MMPMWPGDCQnJ2P8+PGIjIyEtbU1AKBfv36YO3cuRo0ahY8++gjbtm3DypUrERv7v1HDoqKi0K1bN9SqVQt16tTB7Nmz8ejRI/To0QMAtIqFiIiIiIjIGBg0ybt+/To6d+6Mu3fvws3NDQ0aNMC+ffvg5uYGAJg1axbMzMzQrl07pKenIywsDPPmzVPam5ubY/369ejfvz9CQkJgZ2eHbt26YfLkyUqdgIAAxMbGYtiwYZgzZw5KlSqFH374AWFhYUqdjh074vbt25gwYQKSk5NRvXp1xMXFaQzGkl8sRERERERExsCgz8n7r+Fz8oiI6HXB5+QRERmf1+Y5eURERERERKQ/TPKIiIiIiIhMCJM8IiIiIiIiE8Ikj4iIiIiIyIQwySMiIiIiIjIhTPKIiIiIiIhMCJM8IiIiIiIiE8Ikj4iIiIiIyIQwySMiIiIiIjIhTPKIiIiIiIhMCJM8IiIiIiIiE8Ikj4iIiIiIyIQwySMiIiIiIjIhTPKIiIiIiIhMCJM8IiIiIiIiE8Ikj4iIiIiIyIQwySMiIiIiIjIhTPKIiIiIiIhMCJM8IiIiIiIiE8Ikj4iIiIiIyIQwySMiIiIiIjIhTPKIiIiIiIhMCJM8IiIiIiIiE8Ikj4iIiIiIyIQwySMiIiIiIjIhTPKIiIiIiIhMCJM8IiIiIiIiE8Ikj4iIiIiIyIQwySMiIiIiIjIhTPKIiIiIiIhMCJM8IiIiIiIiE2I0Sd706dOhUqkwdOhQZdrTp08RGRkJFxcX2Nvbo127drh586ZGu6tXryI8PBzFihWDu7s7Ro4ciefPn2vU2bFjB2rWrAlra2uULVsWixcvzjb/b7/9Fv7+/rCxsUFwcDAOHDigUa5NLERERERERIZmFEnewYMH8d1336Fq1aoa04cNG4Z169Zh1apV2LlzJ5KSkvDee+8p5ZmZmQgPD0dGRgb27t2LJUuWYPHixZgwYYJS59KlSwgPD0eTJk1w9OhRDB06FL169cLGjRuVOjExMYiKisLEiRNx+PBhVKtWDWFhYbh165bWsRARERERERkDlYiIIQN4+PAhatasiXnz5mHKlCmoXr06Zs+ejdTUVLi5uWH58uVo3749ACAxMRGVKlVCfHw86tatiw0bNuCdd95BUlISPDw8AAALFizA6NGjcfv2bVhZWWH06NGIjY3FyZMnlXl26tQJKSkpiIuLAwAEBwejdu3amDt3LgAgKysLPj4+GDRoEMaMGaNVLNpIS0uDk5MTUlNT4ejoqLd1SEREpG/+Y2IL3Oby9PAiiISIiNS0zScMfiYvMjIS4eHhCA0N1ZiekJCAZ8+eaUyvWLEifH19ER8fDwCIj49HlSpVlAQPAMLCwpCWloZTp04pdV7tOywsTOkjIyMDCQkJGnXMzMwQGhqq1NEmFiIiIiIiImNgYciZr1ixAocPH8bBgwezlSUnJ8PKygrOzs4a0z08PJCcnKzUeTnBU5ery/Kqk5aWhidPnuD+/fvIzMzMsU5iYqLWseQkPT0d6enpyvu0tLRc6xIREREREemDwc7kXbt2DUOGDMGyZctgY2NjqDCK1LRp0+Dk5KS8fHx8DB0SERERERGZuEIleU+ePMHjx4+V91euXMHs2bOxadMmrftISEjArVu3ULNmTVhYWMDCwgI7d+7E119/DQsLC3h4eCAjIwMpKSka7W7evAlPT08AgKenZ7YRLtXv86vj6OgIW1tbuLq6wtzcPMc6L/eRXyw5GTt2LFJTU5XXtWvXtFs5REREREREhVSoJK9Nmzb4+eefAQApKSkIDg7GzJkz0aZNG8yfP1+rPpo1a4YTJ07g6NGjyqtWrVro0qWL8n9LS0ts3bpVaXP27FlcvXoVISEhAICQkBCcOHFCYxTMzZs3w9HREYGBgUqdl/tQ11H3YWVlhaCgII06WVlZ2Lp1q1InKCgo31hyYm1tDUdHR40XERERERFRUSrUPXmHDx/GrFmzAACrV6+Gh4cHjhw5gl9//RUTJkxA//798+3DwcEBlStX1phmZ2cHFxcXZXrPnj0RFRWFEiVKwNHREYMGDUJISIgymmXz5s0RGBiIDz/8EDNmzEBycjLGjx+PyMhIWFtbAwD69euHuXPnYtSoUfjoo4+wbds2rFy5ErGx/xs1LCoqCt26dUOtWrVQp04dzJ49G48ePUKPHj0AAE5OTvnGQkREREREZAwKleQ9fvwYDg4OAIBNmzbhvffeg5mZGerWrYsrV67oLbhZs2bBzMwM7dq1Q3p6OsLCwjBv3jyl3NzcHOvXr0f//v0REhICOzs7dOvWDZMnT1bqBAQEIDY2FsOGDcOcOXNQqlQp/PDDDwgLC1PqdOzYEbdv38aECROQnJyM6tWrIy4uTmMwlvxiISIiIiIiMgaFek5e1apV0atXL7z77ruoXLky4uLiEBISgoSEBISHh+c54uR/GZ+TR0RErws+J4+IyPgU6XPyJkyYgBEjRsDf3x/BwcHKfWmbNm1CjRo1ChcxERERERER6axQl2u2b98eDRo0wI0bN1CtWjVlerNmzfDuu+/qLTgiIiIiIiIqmEI/DN3T0zPb4wPq1Kmjc0BERERERERUeFonee+9957Wnf7222+FCoaIiIiIiIh0o/U9eU5OTsrL0dERW7duxaFDh5TyhIQEbN26FU5OTkUSKBEREREREeVP6zN5ixYtUv4/evRodOjQAQsWLIC5uTkAIDMzEwMGDOCokURERERERAZUqNE1f/rpJ4wYMUJJ8IAXz6yLiorCTz/9pLfgiIiIiIiIqGAKleQ9f/4ciYmJ2aYnJiYiKytL56CIiIiIiIiocAo1umaPHj3Qs2dPXLhwQRlRc//+/Zg+fTp69Oih1wCJiIiIiIhIe4VK8r788kt4enpi5syZuHHjBgDAy8sLI0eOxPDhw/UaIBEREREREWmvwEne8+fPsXz5cnTr1g2jRo1CWloaAHDAFSIiIiIiIiNQ4HvyLCws0K9fPzx9+hTAi+SOCR4REREREZFxKNTAK3Xq1MGRI0f0HQsRERERERHpqFD35A0YMADDhw/H9evXERQUBDs7O43yqlWr6iU4IiIiIiIiKphCJXmdOnUCAAwePFiZplKpICJQqVTIzMzUT3RERERERERUIIVK8i5duqTvOIiIiIiIiEgPCpXk+fn56TsOIiIiIiIi0oNCJXkAcOHCBcyePRtnzpwBAAQGBmLIkCEoU6aM3oIjIiIiIiKiginU6JobN25EYGAgDhw4gKpVq6Jq1arYv38/3njjDWzevFnfMRIREREREZGWCnUmb8yYMRg2bBimT5+ebfro0aPx1ltv6SU4IiIiIiIiKphCnck7c+YMevbsmW36Rx99hNOnT+scFBERERERERVOoZI8Nzc3HD16NNv0o0ePwt3dXdeYiIiIiIiIqJAKdblm79690adPH1y8eBH16tUDAOzZsweff/45oqKi9BogERERERERaa9QSd4nn3wCBwcHzJw5E2PHjgUAeHt7Izo6WuMB6URERERERPTvKlSSp1KpMGzYMAwbNgwPHjwAADg4OOg1MCIiIiIiIiq4QiV5ly5dwvPnz1GuXDmN5O7cuXOwtLSEv7+/vuIjIiIiIiKiAijUwCvdu3fH3r17s03fv38/unfvrmtMREREREREVEiFSvKOHDmC+vXrZ5tet27dHEfdJCIiIiIion9HoZI8lUql3Iv3stTUVGRmZuocFBERERERERVOoZK8hg0bYtq0aRoJXWZmJqZNm4YGDRroLTgiIiIiIiIqmEINvPL555+jYcOGqFChAt58800AwF9//YW0tDRs27ZNrwESERERERGR9gp1Ji8wMBDHjx9Hhw4dcOvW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tra2MDc3h7m5eY51Xu4jv1heZW1tDWtr6wKsCSIiIiIiIt0Y9EyeiGDgwIH4/fffsW3bNgQEBGiUBwUFwdLSElu3blWmnT17FlevXkVISAgAICQkBCdOnNAYBXPz5s1wdHREYGCgUuflPtR11H1YWVkhKChIo05WVha2bt2q1NEmFiIiIiIiIkMz6Jm8yMhILF++HGvXroWDg4Nyb5uTkxNsbW3h5OSEnj17IioqCiVKlICjoyMGDRqEkJAQZTTL5s2bIzAwEB9++CFmzJiB5ORkjB8/HpGRkcpZtH79+mHu3LkYNWoUPvroI2zbtg0rV65EbOz/Rg6LiopCt27dUKtWLdSpUwezZ8/Go0eP0KNHDyWm/GIhIiIiIiIyNIMmefPnzwcANG7cWGP6okWL0L17dwDArFmzYGZmhnbt2iE9PR1hYWGYN2+eUtfc3Bzr169H//79ERISAjs7O3Tr1g2TJ09W6gQEBCA2NhbDhg3DnDlzUKpUKfzwww8ICwtT6nTs2BG3b9/GhAkTkJycjOrVqyMuLk5jMJb8YiEiIiIiIjI0o3pOnqnjc/KIiOh1wefkEREZn9fyOXlERERERESkGyZ5REREREREJoRJHhERERERkQlhkkdERERERGRCmOQRERERERGZECZ5REREREREJoRJHhERERERkQlhkkdERERERGRCmOQRERERERGZECZ5REREREREJoRJHhERERERkQlhkkdERERERGRCmOQRERERERGZECZ5REREREREJoRJHhERERERkQlhkkdERERERGRCmOQRERERERGZECZ5REREREREJoRJHhERERERkQlhkkdERERERGRCmOQRERERERGZECZ5REREREREJoRJHhERERERkQlhkkdERERERGRCmOQRERERERGZECZ5REREREREJoRJHhERERERkQlhkkdERERERGRCmOQRERERERGZECZ5REREREREJoRJHhERERERkQkxaJK3a9cutGrVCt7e3lCpVFizZo1GuYhgwoQJ8PLygq2tLUJDQ3Hu3DmNOvfu3UOXLl3g6OgIZ2dn9OzZEw8fPtSoc/z4cbz55puwsbGBj48PZsyYkS2WVatWoWLFirCxsUGVKlXw559/FjgWIiIiIiIiQzNokvfo0SNUq1YN3377bY7lM2bMwNdff40FCxZg//79sLOzQ1hYGJ4+farU6dKlC06dOoXNmzdj/fr12LVrF/r06aOUp6WloXnz5vDz80NCQgK++OILREdH4/vvv1fq7N27F507d0bPnj1x5MgRtG3bFm3btsXJkycLFAsREREREZGhqUREDB0EAKhUKvz+++9o27YtgBdnzry9vTF8+HCMGDECAJCamgoPDw8sXrwYnTp1wpkzZxAYGIiDBw+iVq1aAIC4uDi0bNkS169fh7e3N+bPn4+PP/4YycnJsLKyAgCMGTMGa9asQWJiIgCgY8eOePToEdavX6/EU7duXVSvXh0LFizQKhZtpKWlwcnJCampqXB0dNTLeiMiIioK/mNiC9zm8vTwIoiEiIjUtM0njPaevEuXLiE5ORmhoaHKNCcnJwQHByM+Ph4AEB8fD2dnZyXBA4DQ0FCYmZlh//79Sp2GDRsqCR4AhIWF4ezZs7h//75S5+X5qOuo56NNLDlJT09HWlqaxouIiIiIiKgoGW2Sl5ycDADw8PDQmO7h4aGUJScnw93dXaPcwsICJUqU0KiTUx8vzyO3Oi+X5xdLTqZNmwYnJyfl5ePjk89SExERERER6cZokzxTMHbsWKSmpiqva9euGTokIiIiIiIycUab5Hl6egIAbt68qTH95s2bSpmnpydu3bqlUf78+XPcu3dPo05Ofbw8j9zqvFyeXyw5sba2hqOjo8aLiIiIiIioKBltkhcQEABPT09s3bpVmZaWlob9+/cjJCQEABASEoKUlBQkJCQodbZt24asrCwEBwcrdXbt2oVnz54pdTZv3owKFSqgePHiSp2X56Ouo56PNrEQEREREREZA4MmeQ8fPsTRo0dx9OhRAC8GODl69CiuXr0KlUqFoUOHYsqUKfjjjz9w4sQJREREwNvbWxmBs1KlSnj77bfRu3dvHDhwAHv27MHAgQPRqVMneHt7AwA++OADWFlZoWfPnjh16hRiYmIwZ84cREVFKXEMGTIEcXFxmDlzJhITExEdHY1Dhw5h4MCBAKBVLERERERERMbAwpAzP3ToEJo0aaK8Vyde3bp1w+LFizFq1Cg8evQIffr0QUpKCho0aIC4uDjY2NgobZYtW4aBAweiWbNmMDMzQ7t27fD1118r5U5OTti0aRMiIyMRFBQEV1dXTJgwQeNZevXq1cPy5csxfvx4jBs3DuXKlcOaNWtQuXJlpY42sRARERERERma0Twn77+Az8kjIqLXBZ+TR0RkfF775+QRERERERFRwTHJIyIiIiIiMiFM8oiIiIiIiEwIkzwiIiIiIiITwiSPiIiIiIjIhDDJIyIiIiIiMiFM8oiIiIiIiEwIkzwiIiIiIiITwiSPiIiIiIjIhDDJIyIiIiIiMiFM8oiIiIiIiEyIhaEDICIiMjX+Y2IL3Oby9PAiiISIiP6LmOQRERERFREm/ERkCLxck4iIiIiIyIQwySMiIiIiIjIhTPKIiIiIiIhMCJM8IiIiIiIiE8Ikj4iIiIiIyIQwySMiIiIiIjIhTPKIiIiIiIhMCJ+TR0REesXnghERERkWz+QRERERERGZEJ7JIyIyIjwLRkRERLrimTwiIiIiIiITwiSPiIiIiIjIhDDJIyIiIiIiMiFM8oiIiIiIiEwIB14hIqPAAUeIiIiI9INn8oiIiIiIiEwIkzwiIiIiIiITwiSPiIiIiIjIhDDJK6Bvv/0W/v7+sLGxQXBwMA4cOGDokIiIiIiIiBQceKUAYmJiEBUVhQULFiA4OBizZ89GWFgYzp49C3d3d0OHR0RERGSUOLgW0b+LSV4BfPXVV+jduzd69OgBAFiwYAFiY2Px008/YcyYMQaOjoiIiIhywiST/muY5GkpIyMDCQkJGDt2rDLNzMwMoaGhiI+PN2BkuuFBTz+4HomIiIjIWDDJ09KdO3eQmZkJDw8PjekeHh5ITEzMsU16ejrS09OV96mpqQCAtLS0ogu0gLLSHxe4jTHFbyy4HnXHdfiCKawHU1gGXZnCOjCFZTAGXI8vGHo9GHr+xqLyxI0FbnNyUlgRREKFpd4uRSTPeirJrwYBAJKSklCyZEns3bsXISEhyvRRo0Zh586d2L9/f7Y20dHRmDRp0r8ZJhERERERmbhr166hVKlSuZbzTJ6WXF1dYW5ujps3b2pMv3nzJjw9PXNsM3bsWERFRSnvs7KycO/ePbi4uEClUhVpvLpIS0uDj48Prl27BkdHR4P0Yej2xhADl4Ex6Ku9McTAZTCOGExhGYwhBi6DccTAZWAM+mqvrz7+DSKCBw8ewNvbO896TPK0ZGVlhaCgIGzduhVt27YF8CJp27p1KwYOHJhjG2tra1hbW2tMc3Z2LuJI9cfR0VHnjVzXPgzd3hhi4DIwBn21N4YYuAzGEYMpLIMxxMBlMI4YuAyMQV/t9dVHUXNycsq3DpO8AoiKikK3bt1Qq1Yt1KlTB7Nnz8ajR4+U0TaJiIiIiIgMjUleAXTs2BG3b9/GhAkTkJycjOrVqyMuLi7bYCxERERERESGwiSvgAYOHJjr5ZmmwtraGhMnTsx2qem/2Yeh2xtDDFwGxqCv9sYQA5fBOGIwhWUwhhi4DMYRA5eBMeirvb76MCYcXZOIiIiIiMiEmBk6ACIiIiIiItIfJnlEREREREQmhEkeERERERGRCWGSR0REREREZEKY5BEZofT0dKSnp7/WMRjDMhARERH9F/ERCoTTp09j7ty5iI+PR3JyMgDA09MTISEhGDhwIAIDAwvUn/qLfUGGoNV3DAVl6PkDwObNmzFr1izEx8cjLS0NAODo6IiQkBBERUUhNDTU6GMwhmUg45CRkYE1a9Zk26fq1auHNm3awMrKqsj7MHR7ffRx584d/PTTTzm27969O9zc3Iq0PZE+GXqf1Mc+zX3yBUOvB1NZj0WJj1D4j9uwYQPatm2LmjVrIiwsTHmw+82bN7F582YkJCRg7dq1CAsLy7MfXb7c6yMGXZI0fa0DXWJYsmQJevXqhfbt22eLYdOmTVi9ejV+/PFHfPjhh0Ybg76WQR8Hbl2TdmP48NG1D338cFHYPs6fP4+wsDAkJSUhODhYY1vYv38/SpUqhQ0bNqBs2bK5zlvXPgzdXh99HDx4EGFhYShWrBhCQ0M12m/duhWPHz/Gxo0bUatWrSJpr2boRFUfMRi6vT76eN2PS4beJ/WxT5vKPqlre0OvB2NZj8aOSd5/XLVq1dCmTRtMnjw5x/Lo6Gj89ttvOH78eK596PrlXtcYdE3S9LEOdI2hfPnyGDJkCCIjI3MsnzdvHmbNmoVz584ZbQz6WAZ9HLh1XQ/G8OGjax/6+OFClz7eeust2NnZ4eeff4ajo6NGWVpaGiIiIvDkyRNs3Lgx1/nr2oeh2+ujj7p166JatWpYsGABVCqVRpmIoF+/fjh+/Dji4+OLpD1g+ERVHzEYur0xrEdjOC4Zep/Uxz5tCvukPrZnQ68HY1iPrwWh/zQbGxtJTEzMtTwxMVFsbGzy7KNcuXIyd+7cXMu//fZbKVu2bJHFULVqVfnkk09yLZ84caJUqVKlyOavjxisra1f+xj0sQzBwcHSp08fycrKylaWlZUlffr0kbp16+bZh67rQdcY9LEMuvah6zrQtQ9bW1s5ceJErm2PHz8utra2ec5f1z4M3V4ffdjY2MiZM2dyLT9z5kye+5Su7UVEQkNDpU2bNpKampqtLDU1Vdq0aSPNmzfPtb0+9gddYzB0e330YQrHJUPvk/rYp01hn9TH9mzo9WAM6/F1wCTvP65ixYoyc+bMXMtnzpwpFSpUyLMPXb/c6xqDrkmaPtaBrjHUrFlTRo4cmWv5qFGjpGbNmkYdg76WQdcDt67rwRg+fPQRg64Jty59eHl5ybp163Jt+8cff4iXl1ee89e1D0O310cf/v7+smTJklzLlyxZIn5+fkXWXsTwiao+YjB0e330YQrHJUPvk/rYp01hn9TH9mzo9WAM6/F1wIFX/uMmT56MDz74ADt27Mjx8ou4uDgsX748zz7eeOMN/Pjjj5gxY0aO5T/99FOe9//oGoO/vz9iY2NRoUKFHMtjY2Ph5+dXZPPXRwwzZ87EO++8g7i4uBxjuHjxImJjY406Bn0sg6enJw4cOICKFSvmWH7gwAGl39zouh50jUEfy6BrH7quA1376NWrFyIiIvDJJ5+gWbNm2baFKVOmYNCgQXnOX9c+DN1eH32MGDECffr0QUJCQo7tFy5ciC+//LLI2gOAs7MzLl++jMqVK+dYfvnyZTg7O+faXh/7g64xGLq9PvowheOSofdJfezTprBP6mN7NvR6MIb1+FowdJZJhrdnzx7p2LGj+Pr6ipWVlVhZWYmvr6907NhR9u7dm2/77du3i52dnVSpUkWGDRsm06dPl+nTp8uwYcOkatWqYm9vLzt37iyyGFauXCkWFhbSqlUrmTNnjqxYsUJWrFghc+bMkdatW4uVlZWsXr26SNeBPmK4dOmSjBo1Sho2bCjly5eX8uXLS8OGDWX06NFy6dKl1yIGXdvPnTtXrK2tZfDgwbJ27VrZt2+f7Nu3T9auXSuDBw8WW1tb+fbbb4t0Pegagz6WQdc+9LEt6NrH9OnTxcvLS1QqlZiZmYmZmZmoVCrx8vKSzz//PM9566sPQ7fXRx8rVqyQ4OBgsbCwEJVKJSqVSiwsLCQ4OFhiYmKKvP0nn3wixYsXl6+++kqOHTsmycnJkpycLMeOHZOvvvpKSpQoIRMnTsy1vT72B11jMHR7Y1iPxnBcEjH8PqmPffp13yf1sT0bw3ow9Hp8HTDJI73Q9cu9rnRN0hiD8dD1wC2i+3ow9IePPvrQx7agjz4uXrwoe/fulb1798rFixe1aqPvPgzdXh99ZGRkSFJSkiQlJUlGRsa/2t7Qiao+YjB0e330YQrHJTVD75P62Kdf531SH9uzPpbD0O31uR6MEUfXJCKj9OzZM9y5cwcA4OrqCktLy9cuBn0sgzGsByIAuHTpksYw4wEBAQVqr49tWdcYDN1eH33wuERqxrA9mwJTXQ9M8ihP48aNQ3JyMn766af/bAyGnj8AdOvWDdeuXcO2bdte2xiMYRnIOKxduxapqamIiIgwWB+Gbq+PPubNm4c7d+5gwoQJBmlPpE+G3if1sU9zn3zB0OvBVNajzgx7IpGM3YcffihNmjTRqY+IiAid+tC1/dixY6VHjx4Gm78+Yhg7dqx07979tY5BH8vw7bffyqRJk3TqQ9f1oGsM+lgGXfvQdR3o2keFChXEzMxMp/nr2oeh2+ujj6ZNm0pAQIDB2ouIrFmzJs9R7vKjj/1B1xgM3V4ffZjCccnQ+6Q+9mlT2Cf1sT0bej0Yw3o0BjyTR0Vu7NixSE5OxqJFiwwy/4iICFy/fr3AZ5BEJNtDNv/tGPTJFM6kNWvWDJcuXcLFixcL3Yeu60HXGPSxDLr2oY9twRS2J9JdxYoVce7cOWRmZhaqvT72B11jMHR7ffRhCscl0g9j2J5NgSmsByZ5hDt37uCnn35CfHy8xjXJ9erVQ/fu3eHm5mbgCA3DysoKx44dQ6VKlQwdymvjxo0bmD9/Pnbv3o0bN27AzMwMpUuXRtu2bdG9e3eYm5sbOkQiIiIik8ck7z/u4MGDCAsLQ7FixXJ8ttnjx4+xceNG1KpVq9DzuHbtGiZOnJjnPW1PnjxBQkICSpQoke2Zek+fPsXKlSvzvE7+zJkz2LdvH0JCQlCxYkUkJiZizpw5SE9PR9euXdG0adNc20ZFReU4fc6cOejatStcXFwAAF999VVei6nh0aNHWLlyJc6fPw8vLy907txZ6Scnhw8fRvHixZWbfZcuXYoFCxbg6tWr8PPzw8CBA9GpU6c85zlo0CB06NABb775ptZxvmru3Lk4cOAAWrZsiU6dOmHp0qWYNm0asrKy8N5772Hy5MmwsMj58ZqHDh1CaGgoypYtC1tbW8THx+ODDz5ARkYGNm7ciMDAQMTFxcHBwaHQ8dHr5cCBA9l+PAoJCUGdOnW07iMrKwtmZmY5Tr9+/Tp8fX1zbSsiuHz5Mnx8fGBhYYGMjAz8/vvvSE9PR8uWLeHq6lrgZWratCkWLVqU73MGc3Pp0iXluJDb85nU0tPTYWZmpgxqceHCBfz000/KcaFnz55aDRCwbdu2bD+8tG7dGuXKlSvUMhDpQh/HhZfpsk8WZH8EuE++LCMjA2vWrMnxBEGbNm1gZWWVbx/Xr1+Hs7Mz7O3tNaY/e/YM8fHxaNiwoVaxiAh27Nih/C3DwsI4GBDAe/L+64KDg6VPnz6SlZWVrSwrK0v69OkjdevW1WkeR48ezfM697Nnz4qfn58yhG3Dhg0lKSlJKU9OTs6z/YYNG8TKykpKlCghNjY2smHDBnFzc5PQ0FBp2rSpmJuby9atW3Ntr1KppHr16tK4cWONl0qlktq1a0vjxo3zvSevUqVKcvfuXRERuXr1qvj7+4uTk5PUrl1bSpQoIe7u7nkO01y1alXZvHmziIgsXLhQbG1tZfDgwTJ//nwZOnSo2Nvby48//phnDOr1V65cOZk+fbrcuHEjz/qv+vTTT8XBwUHatWsnnp6eMn36dHFxcZEpU6bI1KlTxc3NTSZMmJBr+/r160t0dLTyfunSpRIcHCwiIvfu3ZPq1avL4MGD840jPT1dYmJiZOjQodKpUyfp1KmTDB06VFauXCnp6ekFWqacJCcna3XfyLVr1+TBgwfZpmdkZOT73MecBAQEyN9//13gdiIv9sVt27bJ999/L+vWrct3mOhr167J7du3lfe7du2SDz74QBo0aCBdunTR+vEH69atk08++UR2794tIiJbt26VFi1aSFhYmHz33Xe5trt586Y0aNBAVCqV+Pn5SZ06daROnTrKft6gQQO5efNmnvNOTU2V999/X2xsbMTd3V0++eQTef78uVKe33EhMTFR/Pz8xMzMTMqWLSsXL16UoKAgsbOzk2LFiomrq2uef4+1a9fm+DI3N5e5c+cq7/PSv39/ZRt6/PixtGvXThmi28zMTJo0aZLjNqbWqFEjWbVqlYiI7N69W6ytraVq1arSsWNHqVGjhhQrVizPv+XNmzelTp06YmZmJhYWFmJmZiZBQUHi6ekp5ubmMnLkyDzjf9n+/ftl9uzZMmbMGBkzZozMnj1b9u/fr3X73Ny7d0/r+14yMzNznX7lypU822ZlZcnFixfl2bNnIvLiOLNixQpZsmSJxr5SEE2aNJHLly8Xqq3Ii2H8N23aJCdOnMi37tOnTzX2+/Pnz8u4ceOka9eu8vHHH2v1GICjR4/Kjz/+KBcuXBARkZMnT0r//v2lb9++EhcXp3XcW7dulUmTJkm/fv1kwIAB8uWXX2p1bNP1uKDrPqnr/ihiuvtkQbZFEZFz585J6dKlxcbGRho1aiQdOnSQDh06SKNGjcTGxkbKli0r586dy7V9UlKS1K5dW8zMzMTc3Fw+/PBDjXWf3/G9RYsWkpKSIiIid+/eleDgYFGpVOLm5iZmZmZSsWJFuXXrllbLUlTHNmPAJO8/zsbGRs6cOZNr+ZkzZ8TGxibPPnI78Kpfs2bNynNnbdu2rYSHh8vt27fl3LlzEh4eLgEBAcqHdn47e0hIiHz88cciIvLLL79I8eLFZdy4cUr5mDFj5K233sq1/bRp0yQgICBbImhhYSGnTp3Kc9nVVCqV8uHUpUsXqVevnnIAevDggYSGhkrnzp1zbW9ra6t8WahRo4Z8//33GuXLli2TwMDAfGPYsmWLDBkyRFxdXcXS0lJat24t69aty/XL0cvKlCkjv/76q4i8+DJgbm4u//d//6eU//bbb1K2bNk8l0H95UHkxRcvS0tLSU5OFhGRTZs2ibe3d54x6PrBoY38fnTQ9cNnzpw5Ob7Mzc1l7Nixyvu86PoBVqdOHVm3bp2IvLh53MzMTFq3bi2jR4+Wd999VywtLZXy3CxYsEAsLCwkKChIHB0dZenSpeLg4CC9evWSvn37iq2trcyePTvHtu3atZOQkBBJTEzMVpaYmCj16tWT9u3b5zn/wYMHS/ny5WXVqlWycOFC8fPzk/DwcCXRT05OFpVKlWv7Nm3aSOvWreX48eMydOhQqVSpkrRp00YyMjLk6dOn0qpVK+natWuu7dVf/NTPAsvpld8gDWZmZspxYezYsVKqVCnZtm2bPHr0SHbv3i1lypSRMWPG5Nre0dFR+fLcqFEjGTZsmEb5+PHjpX79+rm279ixo7Rt21ZSU1Pl6dOnMnDgQImIiBCRF1/UXVxccv0bqukjYc9LfvujCBN+Ed2Ti19//VXMzc3FxcVF7O3tZfPmzeLs7CyhoaESFhYm5ubmsmzZsjyXQdcERdfjgq77pK77o4hp7JP6SHZDQ0OlTZs2kpqamq0sNTVV2rRpI82bN8+1fUREhAQHB8vBgwdl8+bNEhQUJLVq1ZJ79+6JSP7H95e/c/Xv318CAwOVHzquXbsmQUFB0q9fvzyXoaiPbcaASd5/nL+/f56/oi5ZskT8/Pzy7EPXA6+7u7scP35ceZ+VlSX9+vUTX19fuXDhQr4f4I6OjsoX/8zMTLGwsJDDhw8r5SdOnBAPD488l+HAgQNSvnx5GT58uPJraWGTvNKlS8umTZs0yvfs2SM+Pj65tndxcZFDhw6JyIv1cfToUY3y8+fPi62trdYxZGRkSExMjPLh7e3tLePGjcszQbK1tdX4NdzS0lJOnjypvL98+bIUK1Ys1/Z+fn7KGR+RF8mSSqWSx48fi4jIpUuX8v3BQNcPDhGRY8eO5fmKiYnJc3vSx4dPqVKlxN/fX+OlUqmkZMmS4u/vn++oX7p+gNnZ2Sn1g4ODZfr06Rrl33zzjdSoUSPPGAIDA5UfG7Zt2yY2Njby7bffKuWLFi2SSpUq5djW3t5eYx981aFDh8Te3j7P+fv6+sr27duV97dv35Y6depI8+bN5enTp/keF9zc3OTIkSMiIvLw4UNRqVTy119/KeV79uwRX1/fXNu//fbbEh4enu1DvrDHhcqVK8vy5cs1yteuXSvly5fPtb2dnZ3yI5yHh0eOx4W81qOjo6PGPvzw4UOxtLRU9q+lS5dKhQoV8lwGXb+Yp6am5vn666+/8k3ymPDrnlzUrFlTpkyZIiIvfgx1dnaWyZMnK+VffvmlVK9ePc9l0DVB0fW4oOs+qev+KGIa+6Q+kl1bW9s8z/odP348z+8s3t7eGmfL1Pth9erV5e7du/ke31/+W1aoUCHbjyxbtmzJ93NWHz9GGjsmef9xc+fOFWtraxk8eLCsXbtW9u3bJ/v27ZO1a9fK4MGDxdbWVuOLXU68vb1lzZo1uZYfOXIkz53VwcFBTp8+nW16ZGSklCpVSnbt2pVvknf+/Hnlvb29vcYZpcuXL+ebXIi8OOMWEREhVatWlRMnToilpWWBvsypz6x4e3tnO/jlF0PXrl2lZ8+eIiLy/vvvy/jx4zXKp06dKlWqVMk3hpx+dbpy5YpMnDhR+SU7NwEBAbJhwwYREfn777/FzMxMVq5cqZTHxsaKv79/ru2HDBkilStXlg0bNsi2bdukSZMm0rhxY6U8Li5OypQpk+cy6PrBIZL3F7KXf63Mja4fPn379pXq1atn26YLmxwU5gPMyclJjh07JiIvfjRQ/1/t/PnzeSbsIjkn/S//bS5dupRrHy4uLrJjx45c+96+fbu4uLjkO/9XL0FLS0uTkJAQadq0qVy8eDHPv8Or8dvb22scJ65evSrW1tZ5xvDVV1+Jj4+PxlnPgv4d1ccFV1dXjS93Ii+OC3ltz02bNpUZM2aIiEi9evWy/SC3evXqPBNVNzc3jVgfP34sZmZmyqXlFy5cyHcd6PrFXL2/5fbSJkFiwq97cmFnZyeXLl0SkRc/pFpaWmr8uHrhwoV8f3jRNUHRx3FBl31S1/1RxHT2SV2TXS8vrzyvBvnjjz/Ey8sr13I7O7tsZ8+fPXsmbdu2lapVq8rx48fzTfLUf0t3d/cc/5ZFvR5fB0zySFasWCHBwcFiYWGhfBm2sLCQ4OBgiYmJybd9q1at5JNPPsm1/OjRo3n+ylq7dm35+eefcyyLjIwUZ2fnPHf2qlWrKsmJyIszd+r7LkRe3I9UkOel/PLLL+Lh4SFmZmYF+gCvUqWK1KhRQ+zt7WX16tUa5Tt37pSSJUvm2v6ff/4Rf39/adiwoURFRYmtra00aNBAevfuLQ0bNhQrKyuJjY3NN4a8Li3IysrKdobxZePHjxc3Nzfp1auXBAQEyJgxY8TX11fmz58vCxYsEB8fn2y/Hr/swYMH0qFDB2U7qlevnsaX9I0bN2okjTnR9YND5MUXiR9//FEuX76c4ys2NjbP7UnXDx+RF5e2+vj4yDfffKNMK2xyUJgPsNatWyu/xIaFhWW7PHThwoVSrly5PGNQ/8Ai8mL7VKlUGtvgjh07pFSpUjm2HTBggPj5+clvv/2mcVY2NTVVfvvtN/H395eBAwfmOf8KFSrkuM0/ePBAQkJCpFq1ann+HcqUKaPxRX7evHmSlpamvE9ISBBPT888YxB58SNVYGCg9OnTRx49elTgv2Pfvn1l2LBh4u7unm3/S0hIEFdX11zb7927V5ycnGTixInyzTffiKurq4wfP16WLVsmEyZMEGdnZ/n8889zbf/uu+9Ku3bt5OHDh5KRkSFDhw7VuOR63759+a4DXb+YOzo6yueffy47duzI8bVw4cJ89ycm/LonF56ensrVIvfu3ROVSqWROB84cCDfbUHXBEUfxwWRwu+Tuu6PIqaxT+oj2f3kk0+kePHi8tVXX8mxY8ckOTlZkpOT5dixY/LVV19JiRIlZOLEibm2r1KlSrbvSSL/+6z19fXNN8lr2bKlvPvuu1K8ePFs3xv27duX7xVc+vjRwdgxySNFRkaGJCUlSVJSUr4DO7xs165dGknWqx4+fJjnjjR16lRp0aJFruX9+/fPM0mcP3++rF+/PtfysWPHKmfJtHXt2jVZs2aNPHz4UKv60dHRGq9Xb2IfMWKEdOrUKc8+7t+/L6NHj5bAwECxsbERKysr8fPzkw8++EAOHjyYbwz+/v5y584dreLNSWZmpnz22WfyzjvvyNSpUyUrK0t++eUX8fHxERcXF+nevbtW6+PJkyf5Xs+fG10/OEREmjdvLp9++mmu5fn96KDrh4/a9evXpWnTpvL222/LjRs3CvyFUJcPsNOnT4uLi4tERETIp59+Kvb29tK1a1f57LPPJCIiQqytrWXRokV5xhAZGSnlypWTKVOmSJ06daRbt25SsWJF2bBhg8TFxUmVKlXko48+yrHt06dPpV+/fmJlZSVmZmZiY2MjNjY2YmZmJlZWVtK/f395+vRpnvMfNGhQrpfKpKWlSXBwcL5nVBcuXJhr+bRp06Rly5Z5xqD2+PFj6du3r5QrV07Mzc21/js2atRIYzCnV+P59NNPpVGjRnn2sXfvXqlbt262s9IlS5bM996dCxcuSJkyZcTCwkIsLS3F2dlZGeBJ5MUlt/ldlqXrF/PGjRvn+aU3v/1RhAm/iO7JRdeuXSU4OFj+7//+T1q1aiVhYWFSt25dOXPmjCQmJkqjRo3yvTRN1wQlt+OCSqXS+rigVph9Uh/7o8jrv0/qI9kVEZk+fbp4eXlpnK1XqVTi5eWV57YoIjJq1Khcb7149uyZtG7dOs99unv37hqvV09IjBw5UsLCwvKMQV8/OhgzJnlEZFR0+eAQeXEWbenSpbmW37t3TxYvXpxruTYfPvl9KVXLysqSqVOnKgMTaPuFUB8fYOfPn5dOnTqJg4OD8iXE0tJS6tWrJ7///nu+MTx8+FB69+4tlStXlj59+kh6erp88cUXYmVlJSqVSho3bqzVCJnbtm2T5cuXy/Lly2Xbtm053m+Zk3v37mX7hfllaWlpef54lJ+LFy9qjOKrjbVr18rQoUP1djP+hQsX5Nq1a1rVvXXrluzbt0/27t2rXHanjUePHsnGjRtl3bp1hRpFUteE/fvvv8/zi29ycrLGqLw5YcL/gi7JRXJysrz11ltib28vYWFhkpKSIgMHDlT6KFeunMbZzZzoI0EReXFc2Lp1q3Jc2Lp1q9bHhVepby3RZZ9Ujy5ekP1RRHOf1GZ0U7Wc9smcRjjPja77pL6SXbWLFy/K3r17C7Qenj17luff/NmzZzqNXPvw4UN58uRJnnX08WOkseNz8ojIKF26dEnj2TvaPHtIH54/f47Hjx/D0dEx1/J//vmnQM9kSkhIwO7duxEREYHixYvrHOOjR49gbm4OGxubfOuKCG7duoWsrCy4urrq/Oygp0+f4tmzZ3ze4X9MWloaEhISNPbJoKCgXPcTfbp//z6SkpLwxhtv5Fj+4MEDHD58GI0aNSpU/5cuXYKNjQ28vLy0bvPHH39g+/btGDt2LNzd3Qs135ddvHgRVlZWKFWqVL51b9++jYsXLyIrKwteXl7w9/fXab6PHz9GxYoVc30G6sseP36MPXv2ID09HXXr1i3UsyZfZWVlhWPHjqFSpUqvZXtDxVBU+2RBtkVTkJaWhkOHDuHmzZsA/t1jW1FjkkdEr41r165h4sSJ+OmnnwzWh6Hbvy4xPHnyBAkJCShRogQCAwM1yp4+fYqVK1ciIiIiz3no2oeh2xtDDPpYhjNnzmDfvn0ICQlBxYoVkZiYiDlz5iA9PR1du3ZF06ZNi7S9McSQU/vZs2cjIyOjwMtQr149VKhQodAxGKp9butB2z6ioqJynD5nzhx07doVLi4uAICvvvrKKNsbSwyvevToEVauXInz58/D29sbnTp1UvopaHsvLy907tw53/aHDx9G8eLFlR9fly5digULFigPhR84cCA6depktO0BYNCgQejQoQPefPPNPOu91gx6HpGIqAC0eaZWUfdh6PavQwxnz55VnjVkZmYmDRs2lH/++Ucpz280xNz6ePnyyvz6MHR7Y4hBH8uwYcMGsbKykhIlSoiNjY1s2LBB3NzcJDQ0VJo2bSrm5ubZnjGqz/bGEAOXQT99qFQqqV69usalgo0bNxaVSiW1a9eWxo0bS5MmTYy2vbHEUKlSJWWwm6tXr4q/v784OTlJ7dq1pUSJEuLu7p7nZZOvtvfz8ytQe5EXA96pL9VduHCh2NrayuDBg2X+/PkydOhQsbe3lx9//NFo24v8b+TfcuXKyfTp0+XGjRt51n8dMckjIqOR20OH1a9Zs2bl+6VU1z4M3d4UYmjbtq2Eh4fL7du35dy5cxIeHi4BAQHKCIfaJBe69mHo9sYQgz6WISQkRD7++GMReTHycPHixWXcuHFK+ZgxY+Stt94qsvbGEAOXQT99TJs2TQICArIlgtoOYGPo9sYSw8sjaXfp0kXq1asnKSkpIvJiMKLQ0FDp3LlzkbUXeTFirfqeuRo1aijPVFVbtmyZBAYGGm17kRfrYcuWLTJkyBBxdXUVS0tLad26taxbt04yMzPzbPu6YJJHREZDHw8d1rUPQ7c3hRjc3d01nsGVlZUl/fr1E19fX7lw4YJWyYWufRi6vTHEoI9lcHR0lHPnzonIixF4LSwsNJ4tdeLEiTxHetW1vTHEwGXQXx8HDhyQ8uXLy/Dhw5VRvAuS4Bi6vTHE8HKSVrp06WyjY+7Zs0d8fHyKrL3Ii8cPqB/J4e7unuNzG/N6DIOh24toroeMjAyJiYmRsLAwMTc3F29vbxk3bpyyvb+uzAx9uSgRkZqXlxd+++03ZGVl5fg6fPhwkfdh6PamEMOTJ080BnFQqVSYP38+WrVqhUaNGuHvv//Od/669mHo9sYQgz6WQd0OAMzMzGBjYwMnJyelzMHBAampqUXa3hhi4DLop4/atWsjISEBt2/fRq1atXDy5EmlT20Yur2xxKCu//Tp02wDBpUsWRK3b98u0vYtWrTA/PnzAQCNGjXC6tWrNcpXrlyJsmXLGm37V1laWqJDhw6Ii4vDxYsX0bt3byxbtgwVKlTQug9jlP9QSkRE/5KgoCAkJCSgTZs2OZarVCpIPmNF6dqHodubQgwVK1bEoUOHso0UN3fuXABA69at85y3PvowdHtjiEEfy+Dv749z586hTJkyAID4+Hj4+voq5VevXs1zVEpd2xtDDFwG/fUBAPb29liyZAlWrFiB0NBQZGZm5tvGmNobQwzNmjWDhYUF0tLScPbsWVSuXFkpu3LlSr4Dp+ja/vPPP0f9+vXRqFEj1KpVCzNnzsSOHTtQqVIlnD17Fvv27cPvv/9utO3z4uvri+joaEycOBFbtmwpVB/GgkkeERmNkSNH4tGjR7mWly1bFtu3by/SPgzd3hRiePfdd/HLL7/gww8/zFY2d+5cZGVlYcGCBXnOX9c+DN3eGGLQxzL0799f4wvoy18GAWDDhg15jqioa3tjiIHLoL8+XtapUyc0aNAACQkJBXokjbG0N1QMEydO1Hhvb2+v8X7dunV5jhipa3sA8Pb2xpEjRzB9+nSsW7cOIoIDBw7g2rVrqF+/Pvbs2YNatWoZbXsA8PPzg7m5ea7lKpUKb731Vp59GDs+QoGIiIiIiMiE8J48IiIiIiIiE8Ikj4iIiIiIyIQwySMiIiIiIjIhTPKIiIiIiIhMCJM8IiKiAtixYwdUKhVSUlIMHUqhLV68GM7OzlrVjY6ORvXq1ZX33bt3R9u2bXWavymsQyIiY8Ykj4iITB6TCv2ZM2cOFi9erFMf9erVw40bN5SHaRck6SQiovzxOXlERESkNXVipgsrKyt4enrqIRoiIsoJz+QREZFRaNy4MQYOHIiBAwfCyckJrq6u+OSTT6B+nOv9+/cRERGB4sWLo1ixYmjRogXOnTuntL9y5QpatWqF4sWLw87ODm+88Qb+/PNPXL58GU2aNAEAFC9eHCqVCt27dwcAZGVlYdq0aQgICICtrS2qVauG1atXa8T1559/onz58rC1tUWTJk1w+fJlrZcpt5iA/51djI2NRdWqVWFjY4O6devi5MmTGn3s3r0bb775JmxtbeHj44PBgwdrPKg+PT0dI0aMQMmSJWFnZ4fg4GDs2LFDo4/FixfD19cXxYoVw7vvvou7d+9qvQyvevVyzcaNG2PQoEEYOnQoihcvDg8PDyxcuBCPHj1Cjx494ODggLJly2LDhg1Km5fPrO7YsQM9evRAamoqVCoVVCoVoqOjCx0fERExySMiIiOyZMkSWFhY4MCBA5gzZw6++uor/PDDDwBeJBeHDh3CH3/8gfj4eIgIWrZsiWfPngEAIiMjkZ6ejl27duHEiRP4/PPPYW9vDx8fH/z6668AgLNnz+LGjRuYM2cOAGDatGn4+eefsWDBApw6dQrDhg1D165dsXPnTgDAtWvX8N5776FVq1Y4evQoevXqhTFjxmi9PLnF9LKRI0di5syZOHjwINzc3NCqVStlmS5cuIC3334b7dq1w/HjxxETE4Pdu3dj4MCBSvuBAwciPj4eK1aswPHjx/H+++/j7bffVhLg/fv3o2fPnhg4cCCOHj2KJk2aYMqUKYX58+RqyZIlcHV1xYEDBzBo0CD0798f77//PurVq4fDhw+jefPm+PDDD/H48eNsbevVq4fZs2fD0dERN27cwI0bNzBixAi9xkdE9J8jRERERqBRo0ZSqVIlycrKUqaNHj1aKlWqJH///bcAkD179ihld+7cEVtbW1m5cqWIiFSpUkWio6Nz7Hv79u0CQO7fv69Me/r0qRQrVkz27t2rUbdnz57SuXNnEREZO3asBAYGapSPHj06W1+50SamFStWKNPu3r0rtra2EhMTo8TSp08fjXZ//fWXmJmZyZMnT+TKlStibm4u//zzj0adZs2aydixY0VEpHPnztKyZUuN8o4dO4qTk1O+8YuITJw4UapVq6a879atm7Rp00Z536hRI2nQoIHy/vnz52JnZycffvihMu3GjRsCQOLj4zWWXb0OFy1apHU8RESUP96TR0RERqNu3bpQqVTK+5CQEMycOROnT5+GhYUFgoODlTIXFxdUqFABZ86cAQAMHjwY/fv3x6ZNmxAaGop27dqhatWquc7r/PnzePz4Md566y2N6RkZGahRowYA4MyZMxrzVMekLW1ierm/EiVKaCzTsWPHcPz4cSxbtkypIyLIysrCpUuXcPHiRWRmZqJ8+fIafaanp8PFxUVZhnfffTfbPOPi4rRejvy8vEzm5uZwcXFBlSpVlGkeHh4AgFu3bultnkRElDsmeUREZBJ69eqFsLAwxMbGYtOmTZg2bRpmzpyJQYMG5Vj/4cOHAIDY2FiULFlSo8za2togMeUUY9++fTF48OBsZb6+vjh+/DjMzc2RkJAAc3NzjfJXLwstSpaWlhrvVSqVxjR14p6VlfWvxURE9F/Ge/KIiMho7N+/X+P9vn37UK5cOQQGBuL58+ca5Xfv3sXZs2cRGBioTPPx8UG/fv3w22+/Yfjw4Vi4cCGAF6M5AkBmZqZSNzAwENbW1rh69SrKli2r8fLx8QEAVKpUCQcOHMgWU0HkFlNO/d2/fx9///03KlWqBACoWbMmTp8+nS2+smXLwsrKCjVq1EBmZiZu3bqVrVw9emWlSpVyXK/GxMrKSuNvQ0REumGSR0RERuPq1auIiorC2bNn8csvv+Cbb77BkCFDUK5cObRp0wa9e/fG7t27cezYMXTt2hUlS5ZEmzZtAABDhw7Fxo0bcenSJRw+fBjbt29XkiU/Pz+oVCqsX78et2/fxsOHD+Hg4IARI0Zg2LBhWLJkCS5cuIDDhw/jm2++wZIlSwAA/fr1w7lz5zBy5EicPXsWy5cvL9Az4vKKSW3y5MnYunUrTp48ie7du8PV1VUZvXL06NHYu3evMmjKuXPnsHbtWmXglfLly6NLly6IiIjAb7/9hkuXLuHAgQOYNm0aYmNjAby4ZDQuLg5ffvklzp07h7lz5+r1Uk198Pf3x8OHD7F161bcuXMnxwFaiIhIe0zyiIjIaERERODJkyeoU6cOIiMjMWTIEPTp0wcAsGjRIgQFBeGdd95BSEgIRAR//vmncllgZmYmIiMjUalSJbz99tsoX7485s2bBwAoWbIkJk2ahDFjxsDDw0NJkj799FN88sknmDZtmtIuNjYWAQEBAF5cEvnrr79izZo1qFatGhYsWICpU6dqvTx5xaQ2ffp0DBkyBEFBQUhOTsa6deuUM49Vq1bFzp078ffff+PNN99EjRo1MGHCBHh7eyvtFy1ahIiICAwfPhwVKlRA27ZtcfDgQfj6+gJ4cZ/jwoULMWfOHFSrVg2bNm3C+PHjC/PnKTL16tVDv3790LFjR7i5uWHGjBmGDomI6LWmEvn/DyAiIiIyoMaNG6N69eqYPXu2oUP5V+zYsQNNmjTB/fv34ezsbOhwiIjIhPBMHhERERERkQlhkkdERFRILVq0gL29fY6vglzWaUhvvPFGrsvw8qMbiIjo9cHLNYmIiArpn3/+wZMnT3IsK1GiBEqUKPEvR1RwV65cwbNnz3Is8/DwgIODw78cERER6YpJHhERERERkQnh5ZpEREREREQmhEkeERERERGRCWGSR0REREREZEKY5BEREREREZkQJnlEREREREQmhEkeERERERGRCWGSR0REREREZEKY5BEREREREZmQ/wdiuaFt7Wpf5wAAAABJRU5ErkJggg==",
      "text/plain": [
       "<Figure size 900x400 with 1 Axes>"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    },
    {
     "output_type": "stream",
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "\ninjuries_total: invalid numeric values = 0\n"
     ]
    },
    {
     "output_type": "display_data",
     "data": {
      "text/html": [
       "<style scoped>\n",
       "  .table-result-container {\n",
       "    max-height: 300px;\n",
       "    overflow: auto;\n",
       "  }\n",
       "  table, th, td {\n",
       "    border: 1px solid black;\n",
       "    border-collapse: collapse;\n",
       "  }\n",
       "  th, td {\n",
       "    padding: 5px;\n",
       "  }\n",
       "  th {\n",
       "    text-align: left;\n",
       "  }\n",
       "</style><div class='table-result-container'><table class='table-result'><thead style='background-color: white'><tr><th>summary</th><th>value</th></tr></thead><tbody><tr><td>count</td><td>875935</td></tr><tr><td>mean</td><td>0.20933516756380324</td></tr><tr><td>stddev</td><td>0.592724779271064</td></tr><tr><td>min</td><td>0.0</td></tr><tr><td>25%</td><td>0.0</td></tr><tr><td>50%</td><td>0.0</td></tr><tr><td>75%</td><td>0.0</td></tr><tr><td>max</td><td>21.0</td></tr></tbody></table></div>"
      ]
     },
     "metadata": {
      "application/vnd.databricks.v1+output": {
       "addedWidgets": {},
       "aggData": [],
       "aggError": "",
       "aggOverflow": false,
       "aggSchema": [],
       "aggSeriesLimitReached": false,
       "aggType": "",
       "arguments": {},
       "columnCustomDisplayInfos": {},
       "data": [
        [
         "count",
         "875935"
        ],
        [
         "mean",
         "0.20933516756380324"
        ],
        [
         "stddev",
         "0.592724779271064"
        ],
        [
         "min",
         "0.0"
        ],
        [
         "25%",
         "0.0"
        ],
        [
         "50%",
         "0.0"
        ],
        [
         "75%",
         "0.0"
        ],
        [
         "max",
         "21.0"
        ]
       ],
       "datasetInfos": [],
       "dbfsResultPath": null,
       "isJsonSchema": true,
       "metadata": {},
       "overflow": false,
       "plotOptions": {
        "customPlotOptions": {},
        "displayType": "table",
        "pivotAggregation": null,
        "pivotColumns": null,
        "xColumns": null,
        "yColumns": null
       },
       "removedWidgets": [],
       "schema": [
        {
         "metadata": "{}",
         "name": "summary",
         "type": "\"string\""
        },
        {
         "metadata": "{}",
         "name": "value",
         "type": "\"string\""
        }
       ],
       "type": "table"
      }
     },
     "output_type": "display_data"
    },
    {
     "output_type": "stream",
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "IQR bounds: 0.0 0.0\nFlagged values: 132545\n"
     ]
    },
    {
     "output_type": "display_data",
     "data": {
      "text/html": [
       "<style scoped>\n",
       "  .table-result-container {\n",
       "    max-height: 300px;\n",
       "    overflow: auto;\n",
       "  }\n",
       "  table, th, td {\n",
       "    border: 1px solid black;\n",
       "    border-collapse: collapse;\n",
       "  }\n",
       "  th, td {\n",
       "    padding: 5px;\n",
       "  }\n",
       "  th {\n",
       "    text-align: left;\n",
       "  }\n",
       "</style><div class='table-result-container'><table class='table-result'><thead style='background-color: white'><tr><th>value</th><th>count</th></tr></thead><tbody><tr><td>1.0</td><td>99227</td></tr><tr><td>2.0</td><td>22548</td></tr><tr><td>3.0</td><td>6849</td></tr><tr><td>4.0</td><td>2434</td></tr><tr><td>5.0</td><td>864</td></tr><tr><td>6.0</td><td>339</td></tr><tr><td>7.0</td><td>149</td></tr><tr><td>8.0</td><td>56</td></tr><tr><td>9.0</td><td>30</td></tr><tr><td>10.0</td><td>14</td></tr><tr><td>15.0</td><td>8</td></tr><tr><td>11.0</td><td>8</td></tr><tr><td>12.0</td><td>7</td></tr><tr><td>21.0</td><td>4</td></tr><tr><td>19.0</td><td>2</td></tr><tr><td>16.0</td><td>2</td></tr><tr><td>13.0</td><td>2</td></tr><tr><td>14.0</td><td>1</td></tr><tr><td>17.0</td><td>1</td></tr></tbody></table></div>"
      ]
     },
     "metadata": {
      "application/vnd.databricks.v1+output": {
       "addedWidgets": {},
       "aggData": [],
       "aggError": "",
       "aggOverflow": false,
       "aggSchema": [],
       "aggSeriesLimitReached": false,
       "aggType": "",
       "arguments": {},
       "columnCustomDisplayInfos": {},
       "data": [
        [
         1.0,
         99227
        ],
        [
         2.0,
         22548
        ],
        [
         3.0,
         6849
        ],
        [
         4.0,
         2434
        ],
        [
         5.0,
         864
        ],
        [
         6.0,
         339
        ],
        [
         7.0,
         149
        ],
        [
         8.0,
         56
        ],
        [
         9.0,
         30
        ],
        [
         10.0,
         14
        ],
        [
         15.0,
         8
        ],
        [
         11.0,
         8
        ],
        [
         12.0,
         7
        ],
        [
         21.0,
         4
        ],
        [
         19.0,
         2
        ],
        [
         16.0,
         2
        ],
        [
         13.0,
         2
        ],
        [
         14.0,
         1
        ],
        [
         17.0,
         1
        ]
       ],
       "datasetInfos": [],
       "dbfsResultPath": null,
       "isJsonSchema": true,
       "metadata": {},
       "overflow": false,
       "plotOptions": {
        "customPlotOptions": {},
        "displayType": "table",
        "pivotAggregation": null,
        "pivotColumns": null,
        "xColumns": null,
        "yColumns": null
       },
       "removedWidgets": [],
       "schema": [
        {
         "metadata": "{}",
         "name": "value",
         "type": "\"double\""
        },
        {
         "metadata": "{}",
         "name": "count",
         "type": "\"long\""
        }
       ],
       "type": "table"
      }
     },
     "output_type": "display_data"
    },
    {
     "output_type": "display_data",
     "data": {
      "image/png": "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Scu2bt0qAIjff/893zoK2r/eeecdUb58efH48WNpWUBAgHB1dX2hn6O0EhISBACxfv36fG2F7S9vvfWWVr+JEycKAOLPP/8sclv+/v4F/pxLly4VAMT3338vLcvOzhY+Pj7C1tZWqNXqItcbEhIigoODxebNm8WPP/4oHROtW7cWT5480dp+jRo18r0+IyNDABAhISFFbid3vfPmzZOW3b9/X1hbWwuZTCY2bdokLY+Pj883ftOmTRMAxB9//CEte/DggXB3dxdubm4iJydHCCFEz549Rb169YrM8tlnn+l83Avx/99damqq1vLCjk1dj8MdO3YIAGLRokVSn6dPn4q2bdvm26/at28v2rdvny/b8/u/ru+RefMfOnRIWpaSkiLkcrl49913pWVFHacF8fHx0XrfFkKIEydO5Pu3oaBjfP78+UImk4kbN25Iy55/vyzJcTd69GhRtWpVcefOHa1+AwcOFEqlUsqgy35D9Crh5ZpE/1EajQY7duxAjx490KxZs3ztz19KOHbs2Hzft8n7vZMnT57g7t27qFWrFuzs7HD69Gmpzc7ODhcvXsTVq1eLzTV+/Hit523btsU///wjPd+6dSuUSiU6d+6MO3fuSA8vLy/Y2tri999/l7YJALt37y7yUsyIiAgIIV5oMoGCMt+9e7fIS99Kyt3dHX5+fsX227p1K9q2bYuKFStqjY+vry9ycnJw6NAhAM/GJyMjo8BLZl9UTk4OfvvtN/Tq1Qs1atSQlletWhWDBw/G4cOHdRqbvPvXgwcPcOfOHbRt2xaZmZmIj48v89z6EhgYqPV88uTJAIBff/21VOv79ddf4eTkhEGDBknLLCwsMGXKFDx8+BAHDx4s8vXz58/HggUL0L9/fwwcOBARERH49NNPceTIEWzbtk3q9+jRowK/A5r7XdXiLrHLNWbMGOn/7ezsUKdOHdjY2KB///7S8jp16sDOzk7r2P/111/RokULrbOFtra2GDduHK5fv45Lly5J6/z3339x8uRJnfK8qIKOTV2Pw19//RXlypXTulLB3Nxc2idKQ9f3yFyenp5o27at9Nze3h516tTRGvuSGjBgAOLi4vD3339LyzZv3gy5XI6ePXtKy/Ie4xkZGbhz5w5atWoFIQTOnDlT6u3nEkLgp59+Qo8ePSCE0BoPPz8/pKenS/9W6Xu/IXrZWOQR/UelpqZCrVajfv36OvXPvWQqr0ePHiEsLEz6zkmVKlVgb2+PtLQ0pKenS/3mzp2LtLQ0vP7662jQoAFmzJiBc+fO5VuflZVVvkumKlasqPU9kqtXryI9PR0ODg6wt7fXejx8+FCaIKF9+/bo06cP5syZgypVqqBnz55Yv349srKydPp5S6J69er5MgPI9/2XF1HQ+Bfk6tWriIqKyjc2vr6+AP4/gcTEiRPx+uuvo2vXrqhWrRpGjRqFqKioMsmampqKzMzMAi8prVu3LjQaDW7evFnsei5evIjevXtDqVRCoVDA3t5emhwk7/6li/T0dKhUqlI9dC1edFW7dm2t5zVr1oSZmVmpp6e/ceMGateunW+W1dzL6Qr6blRxpk+fDjMzM+zdu1daZm1tXeDxk/t9Ql0mGynoGFcqlahWrVq+PywplUqtY+jGjRuF7lO57QAQHBwMW1tbtGjRArVr10ZgYCCOHDlSbLbSKujY1PU4vHHjBqpWrZrvHqGFXY6tC13fI3M9//4F5H/fLal+/frBzMwMmzdvBvCs2Nq6dav0Hd1ciYmJGDFiBCpVqiR9D7t9+/YASn6MFyQ1NRVpaWlYs2ZNvrEYOXIkgP//LvS93xC9bPxOHhHppKAPcJMnT8b69esxbdo0+Pj4QKlUSlOp551coF27dvj777+xc+dO/Pbbb1i3bh2WLFmC8PBwrb/q6zIzn0ajgYODA3744YcC23M/QMpkMmzbtg3Hjh3Drl27EB0djVGjRmHx4sU4duxYmd54vbDcQohCX1PYjX0Lm1RE19n6NBoNOnfujJkzZxbY/vrrrwMAHBwccPbsWURHR2PPnj3Ys2cP1q9fj+HDh5d4wo6XIS0tDe3bt4dCocDcuXNRs2ZNWFlZ4fTp0wgODs43eUVxpk6dWuqfa/369YXecL6kv8eSrMOQcidSunfvnrSsatWq+P333yGE0Mp8+/ZtAICzs3Ox6y3sWCnNMVSYunXr4sqVK9i9ezeioqLw008/YdWqVQgLC8OcOXNKvL7iFHRs6nocloRMJitwPAqamEqX98hcZTn2uZydndG2bVts2bIF77//Po4dO4bExESt7ynn5OSgc+fOuHfvHoKDg+Hh4QEbGxvcunULI0aMKPIY1/W4y13H0KFDC/2eY+73K/W93xC9bCzyiP6j7O3toVAocOHChVKvY9u2bQgICMDixYulZY8fPy7wBsOVKlXCyJEjMXLkSDx8+BDt2rXD7NmztYo8XdSsWRN79+5F69atdSp8WrZsiZYtW+LTTz/Fxo0bMWTIEGzatKnE2y1ruWf70tLStKZlL81Zl7xq1qyJhw8fSmcMimJpaYkePXqgR48e0Gg0mDhxIr766it89NFHOt8LrKAPW/b29ihfvjyuXLmSry0+Ph5mZmZwcXEp9PXAs/uS3b17F9u3b0e7du2k5QkJCTrlet7MmTOLvUVAYerVq1doW97fY15F/R6vXr2qdfbn2rVr0Gg0xV4yXNhYubq64ty5c9BoNFpn83IvaXV1dS1yvQXJvTw2b0HQuHFjrFu3DpcvX4anp6e0/Pjx41L7y+Tq6lroPpXbnsvGxgYDBgzAgAEDkJ2djbfffhuffvopQkNDYWVl9dILa12PQ1dXV+zbtw8PHz7U+sNTQT9nxYoVC7yE8vl9raTvkboozXgNGDAAEydOxJUrV7B582aUL18ePXr0kNrPnz+Pv/76Cxs2bMDw4cOl5bpcQq7rcWdvb48KFSogJydHp/fE4vYbolcJL9ck+o8yMzNDr169sGvXLpw6dSpfuy5/xTU3N8/X78svv8z319S7d+9qPbe1tUWtWrVKdelk//79kZOTg48//jhf29OnT6V/9O/fv58vW+6H0LzbLcktFMpS7iyUud/NASDdjuBF9O/fH7GxsYiOjs7XlpaWhqdPnwLI/zsxMzOT/qJdkt+LjY1Nvg9a5ubm6NKlC3bu3Kl1CWJycjI2btyINm3aSJds5d5vsaB1ANr7YXZ2NlatWqVztrw8PT3h6+tbqkfVqlULXa9CoUCVKlW0fo8AisyZe8uAXF9++SUAoGvXrkX+DDY2NgVewtatWzeoVCrp0jjg2bHw5ZdfwtbWVrr8rSCPHz/GgwcP8i3/+OOPIYTAm2++KS3r2bMnLCwstH42IQTCw8Px2muvoVWrVkXmf1HdunXDiRMntG7VkJGRgTVr1sDNzU0qPJ/fty0tLeHp6QkhhHScF7bflRVdj8Nu3brh6dOnWL16tdSek5Mj7RN51axZE/Hx8UhNTZWW/fnnn/kuKdT1PbIkSjNeffr0gbm5OX788Uds3boV3bt317q/akHHuBBCp9u46HrcmZubo0+fPvjpp58K/INm3rHUZb8hepXwTB7Rf9i8efPw22+/oX379hg3bhzq1q2L27dvY+vWrTh8+HCxN/7t3r07vvvuOyiVSnh6eiI2NhZ79+5F5cqVtfp5enqiQ4cO8PLyQqVKlXDq1Cls27YNkyZNKnHm9u3b45133sH8+fNx9uxZdOnSBRYWFrh69Sq2bt2KZcuWoW/fvtiwYQNWrVqF3r17o2bNmnjw4AHWrl0LhUKBbt26Sesri1solEaXLl1QvXp1jB49GjNmzIC5uTm++eYb2NvbIzExsdTrnTFjBn755Rd0795dmgY9IyMD58+fx7Zt23D9+nVUqVIFY8aMwb179/DGG2+gWrVquHHjBr788ks0bty40KnRC+Ll5YW9e/fiiy++gLOzM9zd3eHt7Y1PPvkEMTExaNOmDSZOnIhy5crhq6++QlZWFhYtWiS9vnHjxjA3N8fChQuRnp4OuVyON954A61atULFihUREBCAKVOmQCaT4bvvvnuhS8heljFjxmDBggUYM2YMmjVrhkOHDuGvv/4qtH9CQgLeeustvPnmm4iNjcX333+PwYMHo1GjRkVux8vLC5s3b0ZQUBCaN28OW1tb9OjRA+PGjcNXX32FESNGIC4uDm5ubti2bRuOHDmCpUuXokKFCoWuU6VSoUmTJhg0aBA8PDwAANHR0fj111/x5ptvak2SUa1aNUybNg2fffYZnjx5gubNm2PHjh34448/8MMPP7z0G6GHhITgxx9/RNeuXTFlyhRUqlRJOnZ/+ukn6Sxmly5d4OTkhNatW8PR0RGXL1/GihUr4O/vL42Fl5cXgGe3phg4cCAsLCzQo0cPrSLkReh6HPbo0QOtW7dGSEgIrl+/Dk9PT2zfvr3AYn7UqFH44osv4Ofnh9GjRyMlJQXh4eGoV6+e1kRGur5HlkRhx6mDg0Ohr3FwcEDHjh3xxRdf4MGDBxgwYIBWu4eHB2rWrIn33nsPt27dgkKhwE8//aTzdwF1Pe4WLFiA33//Hd7e3hg7diw8PT1x7949nD59Gnv37pUuSdZlvyF6peh1Lk8iMjo3btwQw4cPF/b29kIul4saNWqIwMBAkZWVJYT4/5T+Bd2K4P79+2LkyJGiSpUqwtbWVvj5+Yn4+Ph80/p/8sknokWLFsLOzk5YW1sLDw8P8emnn4rs7GypT0BAgLCxscm3jcJuNbBmzRrh5eUlrK2tRYUKFUSDBg3EzJkzRVJSkhBCiNOnT4tBgwaJ6tWrC7lcLhwcHET37t3FqVOntNZTFrdQeH5a9cJug/D8rQbi4uKEt7e3sLS0FNWrVxdffPFFoa8t7BYUBa33wYMHIjQ0VNSqVUtYWlqKKlWqiFatWonPP/9cGvNt27aJLl26CAcHB2n777zzjrh9+3ax45BXfHy8aNeunbC2thYAtLKcPn1a+Pn5CVtbW1G+fHnRsWNHcfTo0XzrWLt2rahRo4YwNzfXmqb9yJEjomXLlsLa2lo4OzuLmTNniujo6HxTuRvyFgpCPJsGfvTo0UKpVIoKFSqI/v37i5SUlEL3l0uXLom+ffuKChUqiIoVK4pJkyaJR48eFbudhw8fisGDBws7OzsBQOtnTk5Olo5FS0tL0aBBgwKnl3/e/fv3xdChQ0WtWrVE+fLlhVwuF/Xq1RPz5s3TOj5z5eTkiHnz5glXV1dhaWkp6tWrp3XrhqIUdoy3b9++wKnrC9rv//77b9G3b19hZ2cnrKysRIsWLcTu3bu1+nz11VeiXbt2onLlykIul4uaNWuKGTNmiPT0dK1+H3/8sXjttdeEmZlZse8BRd1CobBjU5fjUAgh7t69K4YNGyYUCoVQKpVi2LBh4syZMwXeIuD7778XNWrUEJaWlqJx48YiOjq60P2/uPfIovIXdLuGwo7Toqxdu1YAEBUqVChwH7906ZLw9fUVtra2okqVKmLs2LHizz//zPezF/TvgK7HnRDPjo/AwEDh4uIiLCwshJOTk+jUqZNYs2aN1EfX/YboVSETwgj/LEpEZGJcXFzg5+eHdevWGToKGcjs2bMxZ84cpKamSjfgJirI9evX4e7uXuSkP0REReF38oiIXrLcewjygz0RERHpA7+TR0T0EkVHR2PTpk149OgROnXqZOg4OlOpVEW2W1tbQ6lU6ikNERERlQSLPCKil2jBggW4du0aPv30U3Tu3NnQcXRW1IySABAQEICIiAj9hCEiIqIS4XfyiIgon7179xbZ7uzsrHWvNCIiIjIeLPKIiIiIiIhMCCdeISIiIiIiMiH8Tp4eaTQaJCUloUKFCpDJZIaOQ0RERERErxAhBB48eABnZ2eYmRV+vo5Fnh4lJSXBxcXF0DGIiIiIiOgVdvPmTVSrVq3QdhZ5elShQgUAz34pCoXCwGmIiIiIiOhVolar4eLiItUVhWGRp0e5l2gqFAoWeUREREREVCrFffWLE68QERERERGZEBZ5REREREREJoRFHhERERERkQlhkUdERERERGRCWOQRERERERGZEBZ5REREREREJoRFHhERERERkQlhkUdERERERGRCWOQRERERERGZEBZ5REREREREJoRFHhERERERkQkpZ+gAZFhuIZF63+b1Bf563yYRERER0X8Fz+QRERERERGZEBZ5REREREREJoRFHhERERERkQlhkUdERERERGRCWOQRERERERGZEBZ5REREREREJoRFHhERERERkQlhkUdERERERGRCWOQRERERERGZEBZ5REREREREJsSgRZ6bmxtkMlm+R2BgIADg8ePHCAwMROXKlWFra4s+ffogOTlZax2JiYnw9/dH+fLl4eDggBkzZuDp06dafQ4cOICmTZtCLpejVq1aiIiIyJdl5cqVcHNzg5WVFby9vXHixAmtdl2yEBERERERGZpBi7yTJ0/i9u3b0iMmJgYA0K9fPwDA9OnTsWvXLmzduhUHDx5EUlIS3n77ben1OTk58Pf3R3Z2No4ePYoNGzYgIiICYWFhUp+EhAT4+/ujY8eOOHv2LKZNm4YxY8YgOjpa6rN582YEBQVh1qxZOH36NBo1agQ/Pz+kpKRIfYrLQkREREREZAxkQghh6BC5pk2bht27d+Pq1atQq9Wwt7fHxo0b0bdvXwBAfHw86tati9jYWLRs2RJ79uxB9+7dkZSUBEdHRwBAeHg4goODkZqaCktLSwQHByMyMhIXLlyQtjNw4ECkpaUhKioKAODt7Y3mzZtjxYoVAACNRgMXFxdMnjwZISEhSE9PLzaLLtRqNZRKJdLT06FQKMps3F6EW0ik3rd5fYG/3rdJRERERPSq07WeMJrv5GVnZ+P777/HqFGjIJPJEBcXhydPnsDX11fq4+HhgerVqyM2NhYAEBsbiwYNGkgFHgD4+flBrVbj4sWLUp+868jtk7uO7OxsxMXFafUxMzODr6+v1EeXLERERERERMagnKED5NqxYwfS0tIwYsQIAIBKpYKlpSXs7Oy0+jk6OkKlUkl98hZ4ue25bUX1UavVePToEe7fv4+cnJwC+8THx+ucpSBZWVnIysqSnqvV6iJGgIiIiIiI6MUZzZm8r7/+Gl27doWzs7Oho5SZ+fPnQ6lUSg8XFxdDRyIiIiIiIhNnFEXejRs3sHfvXowZM0Za5uTkhOzsbKSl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lZWV1OeHH37ApEmT0KlTJ5iZmaFPnz5Yvny51K5UKvHbb78hMDAQXl5eqFKlCsLCwrTupdeqVSts3LgRH374Id5//33Url0bO3bsQP369UuUhYiIiIiIyJAMep+8/xreJ+8Z3iePiIiIiKjkXon75BEREREREVHZYpFHRERERERkQljkERERERERmRAWeURERERERCaERR4REREREZEJYZFHRERERERkQljkERERERERmRAWeURERERERCaERR4REREREZEJYZFHRERERERkQljkERERERERmRAWeURERERERCaERR4REREREZEJYZFHRERERERkQljkERERERERmRAWeURERERERCaERR4REREREZEJYZFHRERERERkQljkERERERERmRAWeURERERERCaERR4REREREZEJYZFHRERERERkQljkERERERERmRAWeURERERERCaERR4REREREZEJYZFHRERERERkQgxa5M2ePRsymUzr4eHhIbU/fvwYgYGBqFy5MmxtbdGnTx8kJydrrSMxMRH+/v4oX748HBwcMGPGDDx9+lSrz4EDB9C0aVPI5XLUqlULERER+bKsXLkSbm5usLKygre3N06cOKHVrksWIiIiIiIiQzP4mbx69erh9u3b0uPw4cNS2/Tp07Fr1y5s3boVBw8eRFJSEt5++22pPScnB/7+/sjOzsbRo0exYcMGREREICwsTOqTkJAAf39/dOzYEWfPnsW0adMwZswYREdHS302b96MoKAgzJo1C6dPn0ajRo3g5+eHlJQUnbMQEREREREZA5kQQhhq47Nnz8aOHTtw9uzZfG3p6emwt7fHxo0b0bdvXwBAfHw86tati9jYWLRs2RJ79uxB9+7dkZSUBEdHRwBAeHg4goODkZqaCktLSwQHByMyMhIXLlyQ1j1w4ECkpaUhKioKAODt7Y3mzZtjxYoVAACNRgMXFxdMnjwZISEhOmXRhVqthlKpRHp6OhQKRanHrSy5hUTqfZvXF/jrfZtERERERK86XesJg5/Ju3r1KpydnVGjRg0MGTIEiYmJAIC4uDg8efIEvr6+Ul8PDw9Ur14dsbGxAIDY2Fg0aNBAKvAAwM/PD2q1GhcvXpT65F1Hbp/cdWRnZyMuLk6rj5mZGXx9faU+umQhIiIiIiIyBuUMuXFvb29ERESgTp06uH37NubMmYO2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YsWKUp+828ntk7sdXbIURC6XQ6FQaD2IiIiIiIheJoMWeQ8fPsTZs2dx9uxZAM8mODl79iwSExMhk8kwbdo0fPLJJ/jll19w/vx5DB8+HM7OztIMnHXr1sWbb76JsWPH4sSJEzhy5AgmTZqEgQMHwtnZGQAwePBgWFpaYvTo0bh48SI2b96MZcuWISgoSMoxdepUREVFYfHixYiPj8fs2bNx6tQpTJo0CQB0ykJERERERGQMDPqdvFOnTqFjx47S89zCKyAgABEREZg5cyYyMjIwbtw4pKWloU2bNoiKioKVlZX0mh9++AGTJk1Cp06dYGZmhj59+mD58uVSu1KpxG+//YbAwEB4eXmhSpUqCAsL07qXXqtWrbBx40Z8+OGHeP/991G7dm3s2LED9evXl/rokoWIiIiIiMjQjOY+ef8FvE/eM0VNdGJseYiIiIiIjMUrf588IiIiIiIiKjkWeURERERERCaERR4REREREZEJYZFHRERERERkQljkERERERERmRAWeURERERERCaERR4REREREZEJYZFHRERERERkQljkERERERERmRAWeURERERERCaERR4REREREZEJYZFHRERERERkQljkERERERERmRAWeURERERERCaERR4REREREZEJYZFHRERERERkQljkERERERERmRAWeURERERERCaERR4REREREZEJYZFHRERERERkQljkERERERERmRAWeURERERERCaknKEDEBkzt5BIvW/z+gJ/vW+TiIiIiEwHz+QRERERERGZEBZ5REREREREJoRFHhERERERkQlhkVdCK1euhJubG6ysrODt7Y0TJ04YOhIREREREZGERV4JbN68GUFBQZg1axZOnz6NRo0awc/PDykpKYaORkREREREBICza5bIF198gbFjx2LkyJEAgPDwcERGRuKbb75BSEiIgdPRfwFn+yQiIiKi4vBMno6ys7MRFxcHX19faZmZmRl8fX0RGxtrwGRERERERET/xzN5Orpz5w5ycnLg6OiotdzR0RHx8fEFviYrKwtZWVnS8/T0dACAWq1+eUFLSJOVqfdtFvXzM8+rlaf+rGg9Jnnmwhy/ItuNMRMRERFRWcj9XCaEKLIfi7yXaP78+ZgzZ06+5S4uLgZIYzyUSw2dQBvzFI15imeMmYiIiMh0PXjwAEqlstB2Fnk6qlKlCszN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lunvv//Ghx9+iMjISDx8+BDAsz8WNG/eHDNmzECvXr30lsXMzAwqlUqvhVNRUlJS0LNnTxw/fhwymQwuLi74+eef0aRJEwDAtm3bcPv2bb3+sem/jkUeERGRCUlISIBKpQLw7K/Vufdg/C97+vQpMjMzoVAoCm2/deuWQa4uKEhmZibMzc0hl8sNliEuLg6HDx/G8OHDUbFiRYPlKExGRgbMzc1hZWWl920LIZCSkgKNRmPQK5uM0dWrV5GVlQUPDw+93buUCmZm6ABERERUdtzd3eHj4wMfHx+pwLt58yZGjRpl4GT/p+885cqVK7TAA55dHjlnzhy95SnO3bt3MWHCBINm8PLywtSpU1GxYkWj238A4N69e5g4caJBti2TyeDo6IiqVatKBZ6xjZGh8tSuXRv169fPV+AZIs+jR49w+PBhXLp0KV/b48eP8e233+o1j77xTB4REZGJ+/PPP9G0aVOt7+saEvMUjXmKZ2yZmKdo+s7z119/oUuXLkhMTIRMJkObNm20vvuanJwMZ2dnoxmfl4HnUYmIiF5xv/zyS5Ht//zzj56SPMM8RWOe4hlbJuYpmrHlCQ4ORv369XHq1CmkpaVh2rRpaN26NQ4cOIDq1avrNYuh8EweERHRK87MzAwymazIGStlMpne/mrNPMxjapmY59XK4+joiL1796JBgwYAnn2PcuLEifj111/x+++/w8bGxuTP5PE7eURERK+4qlWrYvv27dBoNAU+Tp8+zTzM88rkMcZMzPNq5Xn06JHW9wJlMhlWr16NHj16oH379vjrr7/0mscQWOQRERG94ry8vBAXF1doe3F/YWce5jGmPIDxZWKeVyuPh4cHTp06lW/5ihUr0LNnT7z11lt6y2Io/E4eERHRK27GjBnIyMgotL1WrVr4/fffmYd5Xok8gPFlYp5XK0/v3r3x448/YtiwYfnaVqxYAY1Go9eb1xsCv5NHRERERERkQni5JhERERERkQlhkUdERERERGRCWOQRERERERGZEBZ5REREREREJoRFHhERmbQOHTpg2rRpOveXyWTYsWPHC293xIgR6NWr1wuvxxiV1RgREdHLwVsoEBGRSdu+fTssLCx07n/79m1UrFjxhbe7bNkyvdwX6vr163B3d8eZM2fQuHHjl/46IiIyfizyiIjIpFWqVKlE/Z2cnF5oezk5OZDJZFAqlS+0HiIiotLi5ZpERGTS8l6u6ebmhnnz5mHUqFGoUKECqlevjjVr1mj1z3sp4oEDByCTyZCWlia1nz17FjKZDNevXwcAREREwM7ODr/88gs8PT0hl8uRmJiY73JNjUaD+fPnw93dHdbW1mjUqBG2bdsmtd+/fx9DhgyBvb09rK2tUbt2baxfv77Yn8/d3R0A0KRJE8hkMnTo0EHa3ty5c1GtWjXI5XI0btwYUVFRxb7u5MmT6Ny5M6pUqQKlUon27dvj9OnTxeYgIiLjwSKPiIj+UxYvXoxmzZrhzJkzmDhxIiZMmIArV6680DozMzOxcOFCrFu3DhcvXoSDg0O+PvPnz8e3336L8PBwXLx4EdOnT8fQoUNx8OBBAMBHH32ES5cuYc+ePbh8+TJWr16NKlWqFLvtEydOAAD27t2L27dvY/v27QCeXS66ePFifP755zh37hz8/Pzw1ltv4erVq0W+7sGDBwgICMDhw4dx7Ngx1K5dG926dcODBw9eaIyIiEh/eLkmERH9p3Tr1g0TJ04EAAQHB2PJkiX4/fffUadOnVKv88mTJ1i1ahUaNWpUYHtWVhbmzZuHvXv3wsfHBwBQo0YNHD58GF999RXat2+PxMRENGnSBM2aNQPw7KyjLuzt7QEAlStX1rrU9PPPP0dwcDAGDhwIAFi4cCF+//13LF26FCtXriz0dW+88YbW+tesWQM7OzscPHgQ3bt31ykTEREZFos8IiL6T2nYsKH0/zKZDE5OTkhJSXmhdVpaWmqt93nXrl1DZmYmOnfurLU8OzsbTZo0AQBMmDABffr0wenTp9GlSxf06tULrVq1KlUetVqNpKQktG7dWmt569at8eeffxb52uTkZHz44Yc4cOAAUlJSkJOTg8zMTCQmJpYqCxER6R+LPCIi+k95fqZNmUwGjUZTYF8zs2ffasg7S+aTJ0/y9bO2toZMJit0mw8fPgQAREZG4rXXXtNqk8vlAICuXbvixo0b+PXXXxETE4NOnTohMDAQn3/+uQ4/VdkJCAjA3bt3sWzZMri6ukIul8PHxwfZ2dl6zUFERKXH7+QREREVIveSxtu3b0vLzp49W+L15J2QpVatWloPFxcXre0FBATg+++/x9KlS/NNClMQS0tLAM9m9cylUCjg7OyMI0eOaPU9cuQIPD09C31dbp8pU6agW7duqFevHuRyOe7cuVPin5mIiAyHZ/KIiIgKkVuEzZ49G59++in++usvLF68uMTrqVChAt577z1Mnz4dGo0Gbdq0QXp6Oo4cOQKFQoGAgACEhYXBy8sL9erVQ1ZWFnbv3o26desWu24HBwdYW1sjKioK1apVg5WVFZRKJWbMmIFZs2ahZs2aaNy4MdavX4+zZ8/ihx9+KPJ1tWvXxnfffYdmzZpBrVZjxowZsLa2LvHPTEREhsMzeURERIWwsLDAjz/+iPj4eDRs2BALFy7EJ598Uqp1ffzxx/joo48wf/581K1bF2+++SYiIyOlWxlYWloiNDQUDRs2RLt27WBubo5NmzYVu95y5cph+fLl+Oqrr+Ds7IyePXsCAKZMmYKgoCC8++67aNCgAaKiovDLL7+gdu3aRb7u66+/xv3799G0aVMMGzYMU6ZMKXC2UCIiMl4ykfeLBkRERP9hWVlZsLKyQkxMDHx9fQ0dh4iIqFR4uSYRERGezUi5fft2mJmZwcPDw9BxiIiISo2XaxIREQGYNWsWgoODsXDhQlSrVs3QcSTz5s2Dra1tgY+uXbsaOh4RERkhXq5JRERkxO7du4d79+4V2GZtbZ3vlgxEREQs8oiIiIiIiEwIL9ckIiIiIiIyISzyiIiIiIiITAiLPCIiIiIiIhPCIo+IiIiIiMiEsMgjIiIiIiIyISzyiIiIiIiITAiLPCIiIiIiIhPCIo+IiIiIiMiE/A8ANmSaKAph8QAAAABJRU5ErkJggg==",
      "text/plain": [
       "<Figure size 900x400 with 1 Axes>"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    },
    {
     "output_type": "stream",
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "\nlatitude: invalid numeric values = 0\n"
     ]
    },
    {
     "output_type": "display_data",
     "data": {
      "text/html": [
       "<style scoped>\n",
       "  .table-result-container {\n",
       "    max-height: 300px;\n",
       "    overflow: auto;\n",
       "  }\n",
       "  table, th, td {\n",
       "    border: 1px solid black;\n",
       "    border-collapse: collapse;\n",
       "  }\n",
       "  th, td {\n",
       "    padding: 5px;\n",
       "  }\n",
       "  th {\n",
       "    text-align: left;\n",
       "  }\n",
       "</style><div class='table-result-container'><table class='table-result'><thead style='background-color: white'><tr><th>summary</th><th>value</th></tr></thead><tbody><tr><td>count</td><td>870847</td></tr><tr><td>mean</td><td>41.85525558517596</td></tr><tr><td>stddev</td><td>0.3437026819534681</td></tr><tr><td>min</td><td>0.0</td></tr><tr><td>25%</td><td>41.7840844265</td></tr><tr><td>50%</td><td>41.874917987</td></tr><tr><td>75%</td><td>41.9250584957</td></tr><tr><td>max</td><td>42.0227798611</td></tr></tbody></table></div>"
      ]
     },
     "metadata": {
      "application/vnd.databricks.v1+output": {
       "addedWidgets": {},
       "aggData": [],
       "aggError": "",
       "aggOverflow": false,
       "aggSchema": [],
       "aggSeriesLimitReached": false,
       "aggType": "",
       "arguments": {},
       "columnCustomDisplayInfos": {},
       "data": [
        [
         "count",
         "870847"
        ],
        [
         "mean",
         "41.85525558517596"
        ],
        [
         "stddev",
         "0.3437026819534681"
        ],
        [
         "min",
         "0.0"
        ],
        [
         "25%",
         "41.7840844265"
        ],
        [
         "50%",
         "41.874917987"
        ],
        [
         "75%",
         "41.9250584957"
        ],
        [
         "max",
         "42.0227798611"
        ]
       ],
       "datasetInfos": [],
       "dbfsResultPath": null,
       "isJsonSchema": true,
       "metadata": {},
       "overflow": false,
       "plotOptions": {
        "customPlotOptions": {},
        "displayType": "table",
        "pivotAggregation": null,
        "pivotColumns": null,
        "xColumns": null,
        "yColumns": null
       },
       "removedWidgets": [],
       "schema": [
        {
         "metadata": "{}",
         "name": "summary",
         "type": "\"string\""
        },
        {
         "metadata": "{}",
         "name": "value",
         "type": "\"string\""
        }
       ],
       "type": "table"
      }
     },
     "output_type": "display_data"
    },
    {
     "output_type": "stream",
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "IQR bounds: 41.57156241899999 42.13647857420001\nFlagged values: 55\n"
     ]
    },
    {
     "output_type": "display_data",
     "data": {
      "text/html": [
       "<style scoped>\n",
       "  .table-result-container {\n",
       "    max-height: 300px;\n",
       "    overflow: auto;\n",
       "  }\n",
       "  table, th, td {\n",
       "    border: 1px solid black;\n",
       "    border-collapse: collapse;\n",
       "  }\n",
       "  th, td {\n",
       "    padding: 5px;\n",
       "  }\n",
       "  th {\n",
       "    text-align: left;\n",
       "  }\n",
       "</style><div class='table-result-container'><table class='table-result'><thead style='background-color: white'><tr><th>value</th><th>count</th></tr></thead><tbody><tr><td>0.0</td><td>55</td></tr></tbody></table></div>"
      ]
     },
     "metadata": {
      "application/vnd.databricks.v1+output": {
       "addedWidgets": {},
       "aggData": [],
       "aggError": "",
       "aggOverflow": false,
       "aggSchema": [],
       "aggSeriesLimitReached": false,
       "aggType": "",
       "arguments": {},
       "columnCustomDisplayInfos": {},
       "data": [
        [
         0.0,
         55
        ]
       ],
       "datasetInfos": [],
       "dbfsResultPath": null,
       "isJsonSchema": true,
       "metadata": {},
       "overflow": false,
       "plotOptions": {
        "customPlotOptions": {},
        "displayType": "table",
        "pivotAggregation": null,
        "pivotColumns": null,
        "xColumns": null,
        "yColumns": null
       },
       "removedWidgets": [],
       "schema": [
        {
         "metadata": "{}",
         "name": "value",
         "type": "\"double\""
        },
        {
         "metadata": "{}",
         "name": "count",
         "type": "\"long\""
        }
       ],
       "type": "table"
      }
     },
     "output_type": "display_data"
    },
    {
     "output_type": "display_data",
     "data": {
      "image/png": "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bcrvWr58efnyyy9N7kuSk5Old+/e4uLiIk5OTtKxY0e5ceOGydAa169fl0GDBomfn59YWVmJt7e3NGnSRL7++us8y28qXMP9+/elS5cu4urqKgDyHU6hbt26AkD69Oljcvq3334rFSpUULaFuLg4k8tuaj+V3+3OsKzR0dHi4uIitra2EhQUJK+99pqyj81vvSGivOlENLzRS0REVMwEBgaiSpUqWLVqVVEXhZ5x48ePx4QJEzR1fkJEVBT4Th4REREREVEJwkYeERERERFRCcJGHhERERERUQnCd/KIiIiIiIhKEN7JIyIiIiIiKkHYyCMiIiIiIipBGAw9HzIyMnD16lU4OTlBp9MVdXGIiIiIiOg/SERw7949+Pr6Qq83f7+Ojbx8uHr1Kvz8/Iq6GERERERERLh06RLKli1rdjobefng5OQEIHNlOjs7F3FpiIiIiIjovygpKQl+fn5K+8QcNvLywfCIprOzMxt5RERERERUpPJ6hYwdrxAREREREZUgbOQRERERERGVIGzkERERERERlSBs5BEREREREZUgbOQRERERERGVIGzkERERERERlSBs5BEREREREZUgjJNHRERERET/CYGjfi/Q/OenxjyhkjxZvJNHRERERERUghRpI2/79u1o1aoVfH19odPpsHLlSqPpr732GnQ6ndGnRYsWRvPcvn0bXbt2hbOzM1xdXdG7d2/cv3/faJ4jR46gfv36sLW1hZ+fHz766KMnvWhERERERERFokgbeQ8ePMBzzz2H2bNnm52nRYsWuHbtmvL5/vvvjaZ37doVx48fx4YNG7Bq1Sps374d/fr1U6YnJSWhefPmCAgIwIEDBzB9+nSMHz8eX3/99RNbLiIiIiIioqJSpO/ktWzZEi1btsx1HhsbG3h7e5ucdvLkSaxduxZ//vknXnjhBQDAzJkz8eKLL+Ljjz+Gr68vFi9ejNTUVMyfPx/W1taoXLkyDh06hE8//dSoMUhERERERFQSPPPv5G3duhWenp6oVKkSBgwYgFu3binTdu/eDVdXV6WBBwBNmzaFXq/H3r17lXkaNGgAa2trZZ7o6GicPn0ad+7ceXoLQkRERERE9BQ8071rtmjRAi+//DLKlSuHM2fOYMyYMWjZsiV2794NCwsLJCQkwNPT0yiNpaUl3NzckJCQAABISEhAuXLljObx8vJSppUqVSpHvikpKUhJSVGGk5KSCnvRiIiIiIiInohnupHXqVMn5f+qVauiWrVqCAoKwtatW9GkSZMnlu+UKVMwYcKEJ/b9RERERERET8oz/7hmVuXLl0fp0qXxzz//AAC8vb1x48YNo3nS0tJw+/Zt5T0+b29vXL9+3Wgew7C5d/1Gjx6NxMRE5XPp0qXCXhQiIiIiIqInolg18i5fvoxbt27Bx8cHABAZGYm7d+/iwIEDyjybN29GRkYGIiIilHm2b9+Ox48fK/Ns2LABlSpVMvmoJpDZ2Yuzs7PRh4iIiIiIqDgo0kbe/fv3cejQIRw6dAgAcO7cORw6dAgXL17E/fv3MXz4cOzZswfnz5/Hpk2b0KZNGwQHByM6OhoAEBoaihYtWqBv377Yt28fdu7cicGDB6NTp07w9fUFAHTp0gXW1tbo3bs3jh8/jqVLl2LGjBkYOnRoUS02ERERERHRE1Okjbz9+/ejRo0aqFGjBgBg6NChqFGjBsaOHQsLCwscOXIErVu3RsWKFdG7d2+Eh4fjjz/+gI2NjfIdixcvRkhICJo0aYIXX3wR9erVM4qB5+LigvXr1+PcuXMIDw/HsGHDMHbsWIZPICIiIiKiEkknIlLUhXjWJSUlwcXFBYmJiXx0k4iIiIiomAoc9XuB5j8/NeYJlUSd/LZLitU7eURERERERJQ7NvKIiIiIiIhKEDbyiIiIiIiIShA28oiIiIiIiEoQNvKIiIiIiIhKEDbyiIiIiIiIShA28oiIiIiIiEoQNvKIiIiIiIhKEDbyiIiIiIiIShA28oiIiIiIiEoQNvKIiIiIiIhKEDbyiIiIiIiIShA28oiIiIiIiEoQNvKIiIiIiIhKEDbyiIiIiIiIShA28oiIiIiIiEoQNvKIiIiIiIhKEDbyiIiIiIiIShA28oiIiIiIiEoQNvKIiIiIiIhKEDbyiIiIiIiISpAibeRt374drVq1gq+vL3Q6HVauXKlMe/z4MUaOHImqVavCwcEBvr6+iI2NxdWrV42+IzAwEDqdzugzdepUo3mOHDmC+vXrw9bWFn5+fvjoo4+exuIRERERERE9dUXayHvw4AGee+45zJ49O8e05ORkHDx4EO+//z4OHjyIFStW4PTp02jdunWOeSdOnIhr164pnzfeeEOZlpSUhObNmyMgIAAHDhzA9OnTMX78eHz99ddPdNmIiIiIiIiKgmVRZt6yZUu0bNnS5DQXFxds2LDBaNysWbNQq1YtXLx4Ef7+/sp4JycneHt7m/yexYsXIzU1FfPnz4e1tTUqV66MQ4cO4dNPP0W/fv0Kb2GIiIiIiIieAcXqnbzExETodDq4uroajZ86dSrc3d1Ro0YNTJ8+HWlpacq03bt3o0GDBrC2tlbGRUdH4/Tp07hz587TKjoREREREdFTUaR38gri0aNHGDlyJDp37gxnZ2dl/Jtvvonnn38ebm5u2LVrF0aPHo1r167h008/BQAkJCSgXLlyRt/l5eWlTCtVqlSOvFJSUpCSkqIMJyUlPYlFIiIiIiIiKnTFopH3+PFjdOzYESKCuXPnGk0bOnSo8n+1atVgbW2N119/HVOmTIGNjY2q/KZMmYIJEyZoKjMREREREVFReOYf1zQ08C5cuIANGzYY3cUzJSIiAmlpaTh//jwAwNvbG9evXzeaxzBs7j2+0aNHIzExUflcunRJ+4IQERERERE9Bc90I8/QwIuPj8fGjRvh7u6eZ5pDhw5Br9fD09MTABAZGYnt27fj8ePHyjwbNmxApUqVTD6qCQA2NjZwdnY2+hARERERERUHRfq45v379/HPP/8ow+fOncOhQ4fg5uYGHx8fvPLKKzh48CBWrVqF9PR0JCQkAADc3NxgbW2N3bt3Y+/evWjUqBGcnJywe/duDBkyBN26dVMacF26dMGECRPQu3dvjBw5EseOHcOMGTPw2WefFckyExERERERPUk6EZGiynzr1q1o1KhRjvE9evTA+PHjc3SYYrBlyxY0bNgQBw8exMCBA3Hq1CmkpKSgXLly6N69O4YOHWr0Pt6RI0cwaNAg/PnnnyhdujTeeOMNjBw5Mt/lTEpKgouLCxITE3lXj4iIiIiomAoc9XuB5j8/NeYJlUSd/LZLirSRV1ywkUdEREREVPz9Vxp5z/Q7eURERERERFQwbOQRERERERGVIGzkERERERERlSBs5BEREREREZUgbOQRERERERGVIGzkERERERERlSBs5BEREREREZUgbOQRERERERGVIGzkERERERERlSBs5BEREREREZUgbOQRERERERGVIGzkERERERERlSBs5BEREREREZUgbOQRERERERGVIGzkERERERERlSBs5BEREREREZUgbOQRERERERGVIGzkERERERERlSBs5BEREREREZUgbOQRERERERGVIGzkERERERERlSBF2sjbvn07WrVqBV9fX+h0OqxcudJouohg7Nix8PHxgZ2dHZo2bYr4+HijeW7fvo2uXbvC2dkZrq6u6N27N+7fv280z5EjR1C/fn3Y2trCz88PH3300ZNeNCIiIiIioiJRpI28Bw8e4LnnnsPs2bNNTv/oo4/wxRdf4Msvv8TevXvh4OCA6OhoPHr0SJmna9euOH78ODZs2IBVq1Zh+/bt6NevnzI9KSkJzZs3R0BAAA4cOIDp06dj/Pjx+Prrr5/48hERERERET1tOhGRoi4EAOh0Ovz8889o27YtgMy7eL6+vhg2bBjeeecdAEBiYiK8vLywYMECdOrUCSdPnkRYWBj+/PNPvPDCCwCAtWvX4sUXX8Tly5fh6+uLuXPn4t1330VCQgKsra0BAKNGjcLKlStx6tSpfJUtKSkJLi4uSExMhLOzc+EvPBERERERPXGBo34v0Pznp8Y8oZKok992yTP7Tt65c+eQkJCApk2bKuNcXFwQERGB3bt3AwB2794NV1dXpYEHAE2bNoVer8fevXuVeRo0aKA08AAgOjoap0+fxp07d57S0hARERERET0dqhp5Dx8+RHJysjJ84cIFfP7551i/fn2hFSwhIQEA4OXlZTTey8tLmZaQkABPT0+j6ZaWlnBzczOax9R3ZM0ju5SUFCQlJRl9iIiIiIiIigNVjbw2bdrgu+++AwDcvXsXERER+OSTT9CmTRvMnTu3UAtYFKZMmQIXFxfl4+fnV9RFIiIiIiIiyhdVjbyDBw+ifv36AIDly5fDy8sLFy5cwHfffYcvvviiUArm7e0NALh+/brR+OvXryvTvL29cePGDaPpaWlpuH37ttE8pr4jax7ZjR49GomJicrn0qVL2heIiIiIiIjoKVDVyEtOToaTkxMAYP369Xj55Zeh1+tRu3ZtXLhwoVAKVq5cOXh7e2PTpk3KuKSkJOzduxeRkZEAgMjISNy9excHDhxQ5tm8eTMyMjIQERGhzLN9+3Y8fvxYmWfDhg2oVKkSSpUqZTJvGxsbODs7G32IiIiIiIiKA1WNvODgYKxcuRKXLl3CunXr0Lx5cwDAjRs3CtQgun//Pg4dOoRDhw4ByOxs5dChQ7h48SJ0Oh3efvttfPDBB/j1119x9OhRxMbGwtfXV+mBMzQ0FC1atEDfvn2xb98+7Ny5E4MHD0anTp3g6+sLAOjSpQusra3Ru3dvHD9+HEuXLsWMGTMwdOhQNYtORERERET0TLNUk2js2LHo0qULhgwZgiZNmih31tavX48aNWrk+3v279+PRo0aKcOGhlePHj2wYMECjBgxAg8ePEC/fv1w9+5d1KtXD2vXroWtra2SZvHixRg8eDCaNGkCvV6P9u3bGz0y6uLigvXr12PQoEEIDw9H6dKlMXbsWKNYekRERERERCWF6jh5CQkJuHbtGp577jno9Zk3BPft2wdnZ2eEhIQUaiGLGuPkEREREREVf/+VOHmq7uQBmZ2WZO+4pFatWmq/joiIiIiIiApBvht5L7/8cr6/dMWKFaoKQ0RERERERNrku+OVrHHjnJ2dsWnTJuzfv1+ZfuDAAWzatAkuLi5PpKBERERERESUt3zfyYuLi1P+HzlyJDp27Igvv/wSFhYWAID09HQMHDiQ76wREREREREVIVUhFObPn4933nlHaeABgIWFBYYOHYr58+cXWuGIiIiIiIioYFQ18tLS0nDq1Kkc40+dOoWMjAzNhSIiIiIiIiJ1VPWu2bNnT/Tu3RtnzpxRetTcu3cvpk6dip49exZqAYmIiIiIiCj/VDXyPv74Y3h7e+OTTz7BtWvXAAA+Pj4YPnw4hg0bVqgFJCIiIiIiovwrcCMvLS0NS5YsQY8ePTBixAgkJSUBADtcISIiIiIiegYU+J08S0tL9O/fH48ePQKQ2bhjA4+IiIiIiOjZoKrjlVq1auGvv/4q7LIQERERERGRRqreyRs4cCCGDRuGy5cvIzw8HA4ODkbTq1WrViiFIyIiIiIiooJR1cjr1KkTAODNN99Uxul0OogIdDod0tPTC6d0REREREREVCCqGnnnzp0r7HIQERERET1TAkf9XqD5z0+NeUIlISoYVY28gICAwi4HERERERERFQJVjTwAOHPmDD7//HOcPHkSABAWFoa33noLQUFBhVY4IiIiIiIiKhhVvWuuW7cOYWFh2LdvH6pVq4Zq1aph7969qFy5MjZs2FDYZSQiIiIiIqJ8UnUnb9SoURgyZAimTp2aY/zIkSPRrFmzQikcERERERERFYyqO3knT55E7969c4zv1asXTpw4oblQREREREREpI6qRp6HhwcOHTqUY/yhQ4fg6emptUxERERERESkkqrHNfv27Yt+/frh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yqsFl9W84rysREWN29uz6Zlu5IlIrtP9/Pywbdu2PL8nICAAq1evLqxi/af9lzZkLqt5xXlZ6dnFekj/Vaz7RFTYnulGHlFxxQM2EZUkfMSfilpxPK5yu6GixEYeEREZKY4nU8UNT/7yVlT1kL8NEZUEbOQVYzwRI3q61J78cVslIiIqXDy25k5f1AUgIiIiIiKiwsNGHhERERERUQnCRh4REREREVEJwkYeERERERFRCcJGHhERERERUQnCRh4REREREVEJwkYeERERERFRCcJGHhERERERUQnCRh4REREREVEJwkYeERERERFRCcJGHhERERERUQnCRh4REREREVEJwkYeERERERFRCcJGHhERERERUQnCRh4REREREVEJwkYeERERERFRCcJGHhERERERUQnCRh4REREREVEJ8p9q5M2ePRuBgYGwtbVFREQE9u3bV9RFIiIiIiIiKlT/mUbe0qVLMXToUIwbNw4HDx7Ec889h+joaNy4caOoi0ZERERERFRo/jONvE8//RR9+/ZFz549ERYWhi+//BL29vaYP39+UReNiIiIiIio0FgWdQGehtTUVBw4cACjR49Wxun1ejRt2hS7d+/OMX9KSgpSUlKU4cTERABAUlLSky9sAWSkJBdo/qzlL0hatemKY1qW9+mlLW7lLWhalvfppS1u5S1oWpb32U3L8j69tMWtvAVNy/I+vbRa8nwWGMojIrnOp5O85igBrl69ijJlymDXrl2IjIxUxo8YMQLbtm3D3r17jeYfP348JkyY8LSLSURERERElKdLly6hbNmyZqf/J+7kFdTo0aMxdOhQZTgjIwO3b9+Gu7s7dDpdEZYsb0lJSfDz88OlS5fg7Oz8VNIWRZ7/pfJqScvysryFlZblZXkLKy3L++ymZXlZ3sJK+18q79MmIrh37x58fX1zne8/0cgrXbo0LCwscP36daPx169fh7e3d475bWxsYGNjYzTO1dX1SRax0Dk7O6uupGrTFkWeWtIWt/JqScvyPtm0xa28WtKyvE82bXErr5a0LO+zm5blfbJpi1t5taT9L5X3aXJxcclznv9ExyvW1tYIDw/Hpk2blHEZGRnYtGmT0eObRERERERExd1/4k4eAAwdOhQ9evTACy+8gFq1auHzzz/HgwcP0LNnz6IuGhERERERUaH5zzTyXn31Vdy8eRNjx45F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",
      "text/plain": [
       "<Figure size 900x400 with 1 Axes>"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    },
    {
     "output_type": "stream",
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "\nlongitude: invalid numeric values = 0\n"
     ]
    },
    {
     "output_type": "display_data",
     "data": {
      "text/html": [
       "<style scoped>\n",
       "  .table-result-container {\n",
       "    max-height: 300px;\n",
       "    overflow: auto;\n",
       "  }\n",
       "  table, th, td {\n",
       "    border: 1px solid black;\n",
       "    border-collapse: collapse;\n",
       "  }\n",
       "  th, td {\n",
       "    padding: 5px;\n",
       "  }\n",
       "  th {\n",
       "    text-align: left;\n",
       "  }\n",
       "</style><div class='table-result-container'><table class='table-result'><thead style='background-color: white'><tr><th>summary</th><th>value</th></tr></thead><tbody><tr><td>count</td><td>870847</td></tr><tr><td>mean</td><td>-87.67413923284879</td></tr><tr><td>stddev</td><td>0.6992998451917217</td></tr><tr><td>min</td><td>-87.9396778197</td></tr><tr><td>25%</td><td>-87.7223515775</td></tr><tr><td>50%</td><td>-87.6752881075</td></tr><tr><td>75%</td><td>-87.6344338412</td></tr><tr><td>max</td><td>0.0</td></tr></tbody></table></div>"
      ]
     },
     "metadata": {
      "application/vnd.databricks.v1+output": {
       "addedWidgets": {},
       "aggData": [],
       "aggError": "",
       "aggOverflow": false,
       "aggSchema": [],
       "aggSeriesLimitReached": false,
       "aggType": "",
       "arguments": {},
       "columnCustomDisplayInfos": {},
       "data": [
        [
         "count",
         "870847"
        ],
        [
         "mean",
         "-87.67413923284879"
        ],
        [
         "stddev",
         "0.6992998451917217"
        ],
        [
         "min",
         "-87.9396778197"
        ],
        [
         "25%",
         "-87.7223515775"
        ],
        [
         "50%",
         "-87.6752881075"
        ],
        [
         "75%",
         "-87.6344338412"
        ],
        [
         "max",
         "0.0"
        ]
       ],
       "datasetInfos": [],
       "dbfsResultPath": null,
       "isJsonSchema": true,
       "metadata": {},
       "overflow": false,
       "plotOptions": {
        "customPlotOptions": {},
        "displayType": "table",
        "pivotAggregation": null,
        "pivotColumns": null,
        "xColumns": null,
        "yColumns": null
       },
       "removedWidgets": [],
       "schema": [
        {
         "metadata": "{}",
         "name": "summary",
         "type": "\"string\""
        },
        {
         "metadata": "{}",
         "name": "value",
         "type": "\"string\""
        }
       ],
       "type": "table"
      }
     },
     "output_type": "display_data"
    },
    {
     "output_type": "stream",
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "IQR bounds: -87.85508161264998 -87.50222083225002\nFlagged values: 2680\n"
     ]
    },
    {
     "output_type": "display_data",
     "data": {
      "text/html": [
       "<style scoped>\n",
       "  .table-result-container {\n",
       "    max-height: 300px;\n",
       "    overflow: auto;\n",
       "  }\n",
       "  table, th, td {\n",
       "    border: 1px solid black;\n",
       "    border-collapse: collapse;\n",
       "  }\n",
       "  th, td {\n",
       "    padding: 5px;\n",
       "  }\n",
       "  th {\n",
       "    text-align: left;\n",
       "  }\n",
       "</style><div class='table-result-container'><table class='table-result'><thead style='background-color: white'><tr><th>value</th><th>count</th></tr></thead><tbody><tr><td>-87.9053091251</td><td>1553</td></tr><tr><td>-87.8827076595</td><td>142</td></tr><tr><td>-87.9141970727</td><td>113</td></tr><tr><td>-87.8930788455</td><td>65</td></tr><tr><td>0.0</td><td>55</td></tr><tr><td>-87.933993929</td><td>54</td></tr><tr><td>-87.8863332475</td><td>49</td></tr><tr><td>-87.8846894841</td><td>41</td></tr><tr><td>-87.8759908276</td><td>35</td></tr><tr><td>-87.8846128887</td><td>34</td></tr><tr><td>-87.8847539225</td><td>25</td></tr><tr><td>-87.8982420843</td><td>23</td></tr><tr><td>-87.8843952457</td><td>22</td></tr><tr><td>-87.8840180341</td><td>17</td></tr><tr><td>-87.8787288288</td><td>17</td></tr><tr><td>-87.8880919432</td><td>17</td></tr><tr><td>-87.8765435669</td><td>13</td></tr><tr><td>-87.9272616786</td><td>13</td></tr><tr><td>-87.8761560402</td><td>12</td></tr><tr><td>-87.8756954251</td><td>12</td></tr></tbody></table></div>"
      ]
     },
     "metadata": {
      "application/vnd.databricks.v1+output": {
       "addedWidgets": {},
       "aggData": [],
       "aggError": "",
       "aggOverflow": false,
       "aggSchema": [],
       "aggSeriesLimitReached": false,
       "aggType": "",
       "arguments": {},
       "columnCustomDisplayInfos": {},
       "data": [
        [
         -87.9053091251,
         1553
        ],
        [
         -87.8827076595,
         142
        ],
        [
         -87.9141970727,
         113
        ],
        [
         -87.8930788455,
         65
        ],
        [
         0.0,
         55
        ],
        [
         -87.933993929,
         54
        ],
        [
         -87.8863332475,
         49
        ],
        [
         -87.8846894841,
         41
        ],
        [
         -87.8759908276,
         35
        ],
        [
         -87.8846128887,
         34
        ],
        [
         -87.8847539225,
         25
        ],
        [
         -87.8982420843,
         23
        ],
        [
         -87.8843952457,
         22
        ],
        [
         -87.8840180341,
         17
        ],
        [
         -87.8787288288,
         17
        ],
        [
         -87.8880919432,
         17
        ],
        [
         -87.8765435669,
         13
        ],
        [
         -87.9272616786,
         13
        ],
        [
         -87.8761560402,
         12
        ],
        [
         -87.8756954251,
         12
        ]
       ],
       "datasetInfos": [],
       "dbfsResultPath": null,
       "isJsonSchema": true,
       "metadata": {},
       "overflow": false,
       "plotOptions": {
        "customPlotOptions": {},
        "displayType": "table",
        "pivotAggregation": null,
        "pivotColumns": null,
        "xColumns": null,
        "yColumns": null
       },
       "removedWidgets": [],
       "schema": [
        {
         "metadata": "{}",
         "name": "value",
         "type": "\"double\""
        },
        {
         "metadata": "{}",
         "name": "count",
         "type": "\"long\""
        }
       ],
       "type": "table"
      }
     },
     "output_type": "display_data"
    },
    {
     "output_type": "display_data",
     "data": {
      "image/png": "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//2XlEolOTo6SikqERFNmjSJBgwYQCVLlpT8N/IqPj6ePDw8yMgod4fm/FrXouhjPmZkZmaK2sszZ86QWq2matWq5Wl49g+1jikpKRQbGytqDz/55BNJeX/M+0WjsNv+x48fU1paGpUuXfqD5vtfIfVYUywxFFt3797lbt26vXc5tVrNBw8e5BUrVvD27ds5PT1d77Jz587lO3fuSCrP27dvediwYVy3bl2eOXMmMzNPmTKFLS0t2dLSktu3b89JSUl609+7d49fvXqlNT09PZ2PHDmiN92///7LBw8e5GfPnjEz89OnT3nmzJk8adIkvnLlisEyp6am8p9//smXL1/WmvfmzRv+6aeftKbHxsby7du3he9r1qzhkJAQdnd359q1a/PPP/9scB2fPn0qfD969Ch36NCB69Spwx07duQTJ04YLO/evXt5/PjxfODAAWZmPnLkCDdu3Jjr1avHq1at0ptu4MCBvH37dqEMfn5+rFKp2NnZmVUqFVeuXJnv37+vM+358+e5c+fO7O3tzWZmZmxhYcGVKlXisWPHGtyf73P+/HlWKpU656Wnp/Pw4cPZx8eHa9SowT/++KNofmJiot60ixcv5tKlS7NSqRR9ateuzWfPnjVYpg9dl5iZHz58yGvXruU//viD09LSRPNev37NkyZN0pnu7du3ot/yzZs3+ZtvvuFOnTrxmDFjRHU0P/N99uwZt27dmj08PLhv376ckZHBPXr0YIVCwUqlkoODg/nhw4cG887O2Nj4vduWmXnHjh1ct25dNjU1Ffapra0td+rUiRMSEvSmS0pK0vq8fPmSjY2N+fTp08I0XVauXMnR0dHCb2vjxo3s5+fH3t7ePH78+Fyv44daV+as/Tpu3DiuV68e+/n5sb+/P3/66af8ww8/cEZGRq7K+eDBAx4/fjx36NCBhw0bxlevXs1VOl0MHaekHjOsrKy4e/fufPz4ccnl0ufmzZtcr149nfPu3LnDgYGBrFKpuHHjxpyUlMQRERGsUChYoVBwmTJl+Pr167nOK7f1gVna8TEzM5OHDx/OFhYWQj3SlNXT05N///33XJc1L2U+f/48T5kyhRcvXiw63jFn/R4NnbfIqb9y2n59DNXf5ORk7tixI5cuXZqjo6M5LS2N+/fvL7SFoaGhetuWSpUq8eTJk/nu3bt5LpOc45QhiYmJetv9Tz/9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",
      "text/plain": [
       "<Figure size 900x400 with 1 Axes>"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    },
    {
     "output_type": "display_data",
     "data": {
      "text/html": [
       "<style scoped>\n",
       "  .table-result-container {\n",
       "    max-height: 300px;\n",
       "    overflow: auto;\n",
       "  }\n",
       "  table, th, td {\n",
       "    border: 1px solid black;\n",
       "    border-collapse: collapse;\n",
       "  }\n",
       "  th, td {\n",
       "    padding: 5px;\n",
       "  }\n",
       "  th {\n",
       "    text-align: left;\n",
       "  }\n",
       "</style><div class='table-result-container'><table class='table-result'><thead style='background-color: white'><tr><th>original</th><th>standardized</th><th>count</th></tr></thead><tbody><tr><td>CLEAR</td><td>CLEAR</td><td>687619</td></tr><tr><td>RAIN</td><td>RAIN</td><td>72654</td></tr><tr><td>UNKNOWN</td><td>UNKNOWN</td><td>54457</td></tr><tr><td>SNOW</td><td>SNOW</td><td>28897</td></tr><tr><td>CLOUDY/OVERCAST</td><td>CLOUDY/OVERCAST</td><td>25981</td></tr><tr><td>OTHER</td><td>OTHER</td><td>2932</td></tr><tr><td>FREEZING RAIN/DRIZZLE</td><td>FREEZING RAIN/DRIZZLE</td><td>2413</td></tr><tr><td>FOG/SMOKE/HAZE</td><td>FOG/SMOKE/HAZE</td><td>1273</td></tr><tr><td>SLEET/HAIL</td><td>SLEET/HAIL</td><td>1012</td></tr><tr><td>BLOWING SNOW</td><td>BLOWING SNOW</td><td>534</td></tr><tr><td>SEVERE CROSS WIND GATE</td><td>SEVERE CROSS WIND GATE</td><td>129</td></tr><tr><td>BLOWING SAND, SOIL, DIRT</td><td>BLOWING SAND, SOIL, DIRT</td><td>21</td></tr></tbody></table></div>"
      ]
     },
     "metadata": {
      "application/vnd.databricks.v1+output": {
       "addedWidgets": {},
       "aggData": [],
       "aggError": "",
       "aggOverflow": false,
       "aggSchema": [],
       "aggSeriesLimitReached": false,
       "aggType": "",
       "arguments": {},
       "columnCustomDisplayInfos": {},
       "data": [
        [
         "CLEAR",
         "CLEAR",
         687619
        ],
        [
         "RAIN",
         "RAIN",
         72654
        ],
        [
         "UNKNOWN",
         "UNKNOWN",
         54457
        ],
        [
         "SNOW",
         "SNOW",
         28897
        ],
        [
         "CLOUDY/OVERCAST",
         "CLOUDY/OVERCAST",
         25981
        ],
        [
         "OTHER",
         "OTHER",
         2932
        ],
        [
         "FREEZING RAIN/DRIZZLE",
         "FREEZING RAIN/DRIZZLE",
         2413
        ],
        [
         "FOG/SMOKE/HAZE",
         "FOG/SMOKE/HAZE",
         1273
        ],
        [
         "SLEET/HAIL",
         "SLEET/HAIL",
         1012
        ],
        [
         "BLOWING SNOW",
         "BLOWING SNOW",
         534
        ],
        [
         "SEVERE CROSS WIND GATE",
         "SEVERE CROSS WIND GATE",
         129
        ],
        [
         "BLOWING SAND, SOIL, DIRT",
         "BLOWING SAND, SOIL, DIRT",
         21
        ]
       ],
       "datasetInfos": [],
       "dbfsResultPath": null,
       "isJsonSchema": true,
       "metadata": {},
       "overflow": false,
       "plotOptions": {
        "customPlotOptions": {},
        "displayType": "table",
        "pivotAggregation": null,
        "pivotColumns": null,
        "xColumns": null,
        "yColumns": null
       },
       "removedWidgets": [],
       "schema": [
        {
         "metadata": "{}",
         "name": "original",
         "type": "\"string\""
        },
        {
         "metadata": "{}",
         "name": "standardized",
         "type": "\"string\""
        },
        {
         "metadata": "{}",
         "name": "count",
         "type": "\"long\""
        }
       ],
       "type": "table"
      }
     },
     "output_type": "display_data"
    },
    {
     "output_type": "display_data",
     "data": {
      "image/png": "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",
      "text/plain": [
       "<Figure size 900x400 with 1 Axes>"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    },
    {
     "output_type": "display_data",
     "data": {
      "text/html": [
       "<style scoped>\n",
       "  .table-result-container {\n",
       "    max-height: 300px;\n",
       "    overflow: auto;\n",
       "  }\n",
       "  table, th, td {\n",
       "    border: 1px solid black;\n",
       "    border-collapse: collapse;\n",
       "  }\n",
       "  th, td {\n",
       "    padding: 5px;\n",
       "  }\n",
       "  th {\n",
       "    text-align: left;\n",
       "  }\n",
       "</style><div class='table-result-container'><table class='table-result'><thead style='background-color: white'><tr><th>original</th><th>standardized</th><th>count</th></tr></thead><tbody><tr><td>DAYLIGHT</td><td>DAYLIGHT</td><td>560719</td></tr><tr><td>DARKNESS, LIGHTED ROAD</td><td>DARKNESS, LIGHTED ROAD</td><td>193985</td></tr><tr><td>UNKNOWN</td><td>UNKNOWN</td><td>44353</td></tr><tr><td>DARKNESS</td><td>DARKNESS</td><td>39892</td></tr><tr><td>DUSK</td><td>DUSK</td><td>24300</td></tr><tr><td>DAWN</td><td>DAWN</td><td>14673</td></tr></tbody></table></div>"
      ]
     },
     "metadata": {
      "application/vnd.databricks.v1+output": {
       "addedWidgets": {},
       "aggData": [],
       "aggError": "",
       "aggOverflow": false,
       "aggSchema": [],
       "aggSeriesLimitReached": false,
       "aggType": "",
       "arguments": {},
       "columnCustomDisplayInfos": {},
       "data": [
        [
         "DAYLIGHT",
         "DAYLIGHT",
         560719
        ],
        [
         "DARKNESS, LIGHTED ROAD",
         "DARKNESS, LIGHTED ROAD",
         193985
        ],
        [
         "UNKNOWN",
         "UNKNOWN",
         44353
        ],
        [
         "DARKNESS",
         "DARKNESS",
         39892
        ],
        [
         "DUSK",
         "DUSK",
         24300
        ],
        [
         "DAWN",
         "DAWN",
         14673
        ]
       ],
       "datasetInfos": [],
       "dbfsResultPath": null,
       "isJsonSchema": true,
       "metadata": {},
       "overflow": false,
       "plotOptions": {
        "customPlotOptions": {},
        "displayType": "table",
        "pivotAggregation": null,
        "pivotColumns": null,
        "xColumns": null,
        "yColumns": null
       },
       "removedWidgets": [],
       "schema": [
        {
         "metadata": "{}",
         "name": "original",
         "type": "\"string\""
        },
        {
         "metadata": "{}",
         "name": "standardized",
         "type": "\"string\""
        },
        {
         "metadata": "{}",
         "name": "count",
         "type": "\"long\""
        }
       ],
       "type": "table"
      }
     },
     "output_type": "display_data"
    },
    {
     "output_type": "display_data",
     "data": {
      "image/png": "iVBORw0KGgoAAAANSUhEUgAAA3kAAAGGCAYAAADGq0gwAAAAOnRFWHRTb2Z0d2FyZQBNYXRwbG90bGliIHZlcnNpb24zLjEwLjYsIGh0dHBzOi8vbWF0cGxvdGxpYi5vcmcvq6yFwwAAAAlwSFlzAAAPYQAAD2EBqD+naQAAgJ5JREFUeJzs3XVclff///EHISAomIgJ9oYtdjsDnTq7ZmJ355y5MGZgd32cU2e3TsXu1lnT2Z2ASihw/f7wx/mK6IaKO3B83m83bnre1/tc14vrOudwXte7rAzDMBARERERERGLYG3uAERERERERCT2KMkTERERERGxIEryRERERERELIiSPBEREREREQuiJE9ERERERMSCKMkTERERERGxIEryRERERERELIiSPBEREREREQuiJE9ERERERMSCKMkTkXipefPmJEqUyNxhWKx79+5Rp04dkidPjpWVFb6+vuYOKU6zsrJiyJAhpsfz5s3DysqKq1evvve+Ip975MiRD45nx44dWFlZsWPHjg/ehyVq3rw5Hh4eUcrevHb/xMPDg+bNm8d6XPLPdN5F3p+SPBGRz8DPP//MqlWrYly/e/fubN68mf79+7NgwQIqVar06YKLg6ZMmcK8efPMHca/ii9xxif79u1jyJAh+Pv7mzuUT+L27dsMGTKEEydOmDsUEfmEbM0dgIiIfHo///wzderUoUaNGjGq7+fnR/Xq1enVq9enDSyOmjJlCilSpPjg1oMmTZrQoEED7O3tYzewN7wrzlKlShEcHIydnd0nPb4lCA4Oxtb2/74O7du3j6FDh9K8eXOSJEkSpe6FCxewto7f98dv377N0KFD8fDwIG/evOYOJ0Ys4byL/Nf0jhGRT+758+fmDkHe0/3796N9wX0bXdu3s7GxwcHBASsrK7Mc39raGgcHB30xjgEHB4coSd4/sbe3J0GCBJ84IgEwDIPg4GBA513kQ+jTX0Tey61bt2jZsiVp0qTB3t6ejBkz0r59e168eAH833iinTt30qFDB1xdXUmXLh0A165do0OHDmTPnp2ECROSPHly6tatG23c0suXLxk6dChZs2bFwcGB5MmTU6JECbZs2fLWeGrUqEGiRIlImTIlvXr1Ijw8PEqdiIgIfH19yZEjBw4ODqRKlYq2bdvy5MmTKPWOHDmCt7c3KVKkIGHChGTMmJEWLVpEqXPnzh3Onz/Py5cv//E8Xb16FSsrK0aPHs3kyZPJlCkTjo6OVKxYkRs3bmAYBj/88APp0qUjYcKEVK9encePH0fbz5QpU8iRIwf29vakSZOGjh07RutGdvHiRWrXro2bmxsODg6kS5eOBg0aEBAQALwac/T8+XPmz5+PlZUVVlZW72yhirx+hmEwefJkU/3Xt73t2gJs3LiRkiVL4uTkROLEialSpQpnzpyJdoxVq1aRM2dOHBwcyJkzJytXrow2VupdY8oiz+ubXRTPnz9PnTp1SJYsGQ4ODhQoUIA1a9a89Xfbu3cvPXr0IGXKlDg5OVGzZk0ePHhgqufh4cGZM2fYuXOn6fcvU6bMW8/Xu7xtTF5ERARDhgwhTZo0ODo6UrZsWc6ePfvO8UahoaEfHOfbzl+ZMmXImTMnZ8+epWzZsjg6OpI2bVpGjRoV7djXrl3jm2++wcnJCVdXV1P33Q8Z5+fv70/37t3x8PDA3t6edOnS0bRpUx4+fGiqc//+fVq2bEmqVKlwcHAgT548zJ8/P8p+Xn9PzZgxg8yZM2Nvb0/BggU5fPhwtOO+7XX2Nq+PyRsyZAi9e/cGIGPGjKbzGnkd33atLl++TN26dUmWLBmOjo4UKVKE9evXR6kTeT1+//13fvrpJ9KlS4eDgwPlypXj0qVLMTqP//bZ+/jxY3r16kWuXLlIlCgRzs7OVK5cmZMnT0aJo2DBggD4+PiYfr/X308HDx6kUqVKuLi44OjoSOnSpdm7d2+0eHbs2EGBAgVwcHAgc+bMTJ8+nSFDhkS7sREWFsYPP/xgul4eHh589913hIaGRqnn4eFB1apV2bx5MwUKFCBhwoRMnz79nefd39+fbt26kT59euzt7cmSJQsjR44kIiIiSr3Fixfj5eVF4sSJcXZ2JleuXIwfPz5G51wkPlN3TRGJsdu3b1OoUCH8/f1p06YNX3zxBbdu3WLZsmUEBQVF6RrWoUMHUqZMyaBBg0ytPYcPH2bfvn00aNCAdOnScfXqVaZOnUqZMmU4e/Ysjo6OwKsvWsOHD6dVq1YUKlSIwMBAjhw5wrFjx6hQoYLpGOHh4Xh7e1O4cGFGjx7N1q1bGTNmDJkzZ6Z9+/amem3btmXevHn4+PjQpUsXrly5wqRJkzh+/Dh79+4lQYIE3L9/n4oVK5IyZUr69etHkiRJuHr1KitWrIhyDvr378/8+fO5cuVKtAkc3mbhwoW8ePGCzp078/jxY0aNGkW9evX46quv2LFjB3379uXSpUtMnDiRXr16MWfOHNNzhwwZwtChQylfvjzt27fnwoULTJ06lcOHD5vifvHiBd7e3oSGhtK5c2fc3Ny4desW69atw9/fHxcXFxYsWGA6l23atAEgc+bMb423VKlSLFiwgCZNmlChQgWaNm0arc7bru2CBQto1qwZ3t7ejBw5kqCgIKZOnUqJEiU4fvy46Vz98ccf1K5dG09PT4YPH86jR4/w8fGJkiy+rzNnzlC8eHHSpk1Lv379cHJy4vfff6dGjRosX76cmjVrRqnfuXNnkiZNyuDBg7l69Sq+vr506tSJJUuWAODr60vnzp1JlCgRAwYMACBVqlQfHF+k/v37M2rUKKpVq4a3tzcnT57E29ubkJCQt9b/FHE+efKESpUqUatWLerVq8eyZcvo27cvuXLlonLlysCr1tmvvvqKO3fu0LVrV9zc3Pjtt9/Yvn37e//Oz549o2TJkpw7d44WLVqQP39+Hj58yJo1a7h58yYpUqQgODiYMmXKcOnSJTp16kTGjBlZunQpzZs3x9/fn65du0bZ52+//cbTp09p27YtVlZWjBo1ilq1anH58mVTa8+Hvs5q1arFX3/9xaJFixg3bhwpUqQAIGXKlG+tf+/ePYoVK0ZQUBBdunQhefLkzJ8/n2+++YZly5ZFe+2NGDECa2trevXqRUBAAKNGjaJRo0YcPHjwH+OKyWfv5cuXWbVqFXXr1iVjxozcu3eP6dOnU7p0ac6ePUuaNGn48ssvGTZsGIMGDaJNmzaULFkSgGLFigGvumlXrlwZLy8vBg8ejLW1NXPnzuWrr75i9+7dFCpUCIDjx49TqVIlUqdOzdChQwkPD2fYsGFvPU+tWrVi/vz51KlTh549e3Lw4EGGDx/OuXPnoiXeFy5coGHDhrRt25bWrVuTPXv2t56PoKAgSpcuza1bt2jbti0ZMmRg37599O/fnzt37pgmitqyZQsNGzakXLlyjBw5EoBz586xd+/eaK8rEYtjiIjEUNOmTQ1ra2vj8OHD0bZFREQYhmEYc+fONQCjRIkSRlhYWJQ6QUFB0Z63f/9+AzD+97//mcry5MljVKlS5R9jadasmQEYw4YNi1KeL18+w8vLy/R49+7dBmAsXLgwSr1NmzZFKV+5cqUBvPV3e9txr1y58o/1rly5YgBGypQpDX9/f1N5//79DcDIkyeP8fLlS1N5w4YNDTs7OyMkJMQwDMO4f/++YWdnZ1SsWNEIDw831Zs0aZIBGHPmzDEMwzCOHz9uAMbSpUv/MR4nJyejWbNm/1jndYDRsWPHKGXvurZPnz41kiRJYrRu3TpK/bt37xouLi5RyvPmzWukTp06yjn5448/DMBwd3c3lW3fvt0AjO3bt0fZZ+R5nTt3rqmsXLlyRq5cuUznzjBevR6LFStmZM2aNVr85cuXN71eDcMwunfvbtjY2ESJKUeOHEbp0qX/+SS9BjAGDx4c7ViRr5O7d+8atra2Ro0aNaI8b8iQIQYQ5drERpxvO3+lS5eO9l4LDQ013NzcjNq1a5vKxowZYwDGqlWrTGXBwcHGF1988dZr8k8GDRpkAMaKFSuibYv83Xx9fQ3A+PXXX03bXrx4YRQtWtRIlCiRERgYaBjG/1375MmTG48fPzbVXb16tQEYa9euNZXF9HVmGNGv3S+//PLO97i7u3uUa9WtWzcDMHbv3m0qe/r0qZExY0bDw8PD9N6NvB5ffvmlERoaaqo7fvx4AzBOnz79ttNnEpPP3pCQkCifFYbx6pzZ29tH+Zw8fPhwtPdQ5H6yZs1qeHt7R3ndBQUFGRkzZjQqVKhgKqtWrZrh6Oho3Lp1y1R28eJFw9bW1nj9q+WJEycMwGjVqlWUY/Xq1csADD8/P1OZu7u7ARibNm2K9ju+ed5/+OEHw8nJyfjrr7+i1OvXr59hY2NjXL9+3TAMw+jatavh7Owc7W+RyOdA3TVFJEYiIiJYtWoV1apVo0CBAtG2v9lFp3Xr1tjY2EQpS5gwoen/L1++5NGjR2TJkoUkSZJw7Ngx07YkSZJw5swZLl68+K9xtWvXLsrjkiVLcvnyZdPjpUuX4uLiQoUKFXj48KHpx8vLi0SJEplaJyLHn61bt+4fu2LOmzcPwzBi1IoHULduXVxcXEyPCxcuDEDjxo2jjAMqXLgwL1684NatWwBs3bqVFy9e0K1btyjjqlq3bo2zs7OpO1jkvjdv3kxQUFCMYvpYb17bLVu24O/vT8OGDaOcYxsbGwoXLmw6x3fu3OHEiRM0a9YsyjmpUKECnp6eHxTL48eP8fPzo169ejx9+tR07EePHuHt7c3FixdN5zRSmzZtorxeS5YsSXh4ONeuXfugGGJi27ZthIWF0aFDhyjlnTt3fudzPkWciRIlonHjxqbHdnZ2FCpUKMp7ZtOmTaRNm5ZvvvnGVObg4EDr1q3f+3jLly8nT5480Vq04P8+MzZs2ICbmxsNGzY0bUuQIAFdunTh2bNn7Ny5M8rz6tevT9KkSU2PI1ujIn+HT/E6e5cNGzZQqFAhSpQoYSpLlCgRbdq04erVq5w9ezZKfR8fnyg9Ht6M/W1i+tlrb29v+qwIDw/n0aNHJEqUiOzZs0f5fH2XEydOcPHiRb799lsePXpkei89f/6ccuXKsWvXLiIiIggPD2fr1q3UqFGDNGnSmJ6fJUsWU2vw6+cHoEePHlHKe/bsCRCtW2vGjBnx9vb+11iXLl1KyZIlSZo0aZTPnPLlyxMeHs6uXbuAV5/rz58/f2tXfxFLpyRPRGLkwYMHBAYGkjNnzhjVz5gxY7Sy4OBgBg0aZBpDkSJFClKmTIm/v79p/BjAsGHD8Pf3J1u2bOTKlYvevXtz6tSpaPtzcHCI1j0oadKkUcbaXbx4kYCAAFxdXUmZMmWUn2fPnnH//n0ASpcuTe3atRk6dCgpUqSgevXqzJ07N9q4kfeVIUOGKI8jv3SmT5/+reWRsUd+kX+zu5KdnR2ZMmUybc+YMSM9evRg1qxZpEiRAm9vbyZPnhzlfMa2N69tZDL+1VdfRTvHf/zxh+kcR8acNWvWaPt8V7esf3Pp0iUMw2DgwIHRjj148GAA0/EjvXlNIhOGN8doxqbI3z1LlixRypMlSxYlYXndp4gzXbp00W7IvPmeuXbtGpkzZ45W783YY+Lvv//+18+Ma9eukTVr1miTxHz55Zem7a/7t/PyKV5n73Lt2rW37vNDY3+bmH72RkREMG7cOLJmzRrl8/XUqVMx+jyIfB83a9Ys2ntp1qxZhIaGEhAQwP379wkODn7r6+HNsmvXrmFtbR2t3M3NjSRJkkQ7P2/7u/GuWDdt2hQtzvLlywP/957v0KED2bJlo3LlyqRLl44WLVqwadOmGB1DJL7TmDwR+SReb7WL1LlzZ+bOnUu3bt0oWrQoLi4uWFlZ0aBBgyiD5UuVKsXff//N6tWr+eOPP5g1axbjxo1j2rRptGrVylTvzZbCt4mIiMDV1ZWFCxe+dXtkkmhlZcWyZcs4cOAAa9euZfPmzbRo0YIxY8Zw4MCBD154/V0xvqvcMIz3PsaYMWNo3ry56Xx16dKF4cOHc+DAgY8a6/Yub17byGu3YMEC3NzcotWP6cyFr3vXrJRvm1QHoFevXu9sAXjzC2ZsnvtP6VPEGV9+938Sn3+HTxn7zz//zMCBA2nRogU//PADyZIlw9ramm7dukWbjORtIuv88ssv71xaIVGiRO8cQ/pPYjrL7Nv+brxNREQEFSpUoE+fPm/dni1bNgBcXV05ceIEmzdvZuPGjWzcuJG5c+fStGnTaBP7iFgaJXkiEiMpU6bE2dmZP//884P3sWzZMpo1a8aYMWNMZSEhIW9ddDhZsmT4+Pjg4+PDs2fPKFWqFEOGDImS5MVE5syZ2bp1K8WLF4/RF4giRYpQpEgRfvrpJ3777TcaNWrE4sWL3/u4H8vd3R14NRFBpkyZTOUvXrzgypUrpjvWkXLlykWuXLn4/vvv2bdvH8WLF2fatGn8+OOPQMy/ZH2IyElcXF1do8X1usjf6W3dcC9cuBDlcWQLx5uvjTfv/EeemwQJEvzjsd9XbJ+vyN/90qVLUVorHj169FEtc5/iurq7u3P27FkMw4iy/5jOAvm6zJkz/+tnhru7O6dOnSIiIiJKa9758+dN29/H+7zO3uZ9zqm7u/tb9/mhsb9NTD97ly1bRtmyZZk9e3aUcn9/f9MEMvDu3y/yfezs7PyP7yVXV1ccHBze+np4s8zd3Z2IiAguXrxoat2EVxPW+Pv7f/D5yZw5M8+ePYvRe97Ozo5q1apRrVo1IiIi6NChA9OnT2fgwIEf1DotEl+ou6aIxIi1tTU1atRg7dq1HDlyJNr2mNyJtrGxiVZv4sSJ0VpnHj16FOVxokSJyJIlywd1naxXrx7h4eH88MMP0baFhYWZkognT55Eiy3ybvbrx43pEgofq3z58tjZ2TFhwoQocc2ePZuAgACqVKkCQGBgIGFhYVGemytXLqytraPE7eTk9NZkOjZ4e3vj7OzMzz///NbzEjntf+rUqcmbNy/z58+P0n1sy5Yt0cYuubu7Y2NjYxpbE2nKlClRHru6ulKmTBmmT5/OnTt33nns9xXb56tcuXLY2toyderUKOWTJk36qP1+iuvq7e3NrVu3oixBERISwsyZM997X7Vr1+bkyZNvXb4g8nX99ddfc/fuXdOsofDqvTlx4kQSJUpE6dKl3+uY7/M6exsnJycg+g2Gt/n66685dOgQ+/fvN5U9f/6cGTNm4OHhEStjAGP62fu2z9elS5dGG5P6rt/Py8uLzJkzM3r0aJ49exbtOJHvJRsbG8qXL8+qVau4ffu2afulS5fYuHFjlOd8/fXXAKbZLiONHTsWwPQ59r7q1avH/v372bx5c7Rt/v7+ps/EN/+WWFtbkzt3boCP7oovEtepJU9EYuznn3/mjz/+oHTp0rRp04Yvv/ySO3fusHTpUvbs2fOvi2dXrVqVBQsW4OLigqenJ/v372fr1q0kT548Sj1PT0/KlCmDl5cXyZIl48iRIyxbtoxOnTq9d8ylS5embdu2DB8+nBMnTlCxYkUSJEjAxYsXWbp0KePHj6dOnTrMnz+fKVOmULNmTTJnzszTp0+ZOXMmzs7Opi8q8P5LKHyolClT0r9/f4YOHUqlSpX45ptvuHDhAlOmTKFgwYKmyTP8/Pzo1KkTdevWJVu2bISFhbFgwQJsbGyoXbu2aX9eXl5s3bqVsWPHkiZNGjJmzGiaBOZjOTs7M3XqVJo0aUL+/Plp0KABKVOm5Pr166xfv57ixYubkpnhw4dTpUoVSpQoQYsWLXj8+DETJ04kR44cUb5Yuri4ULduXSZOnIiVlRWZM2dm3bp10cbXAUyePJkSJUqQK1cuWrduTaZMmbh37x779+/n5s2bUdYJiykvLy+mTp3Kjz/+SJYsWXB1deWrr7764HOUKlUqunbtypgxY/jmm2+oVKkSJ0+eZOPGjaRIkeKDW+RiO054teTIpEmTaNiwIV27diV16tQsXLgQBwcH4P1aunr37s2yZcuoW7cuLVq0wMvLi8ePH7NmzRqmTZtGnjx5aNOmDdOnT6d58+YcPXoUDw8Pli1bxt69e/H19SVx4sTv/TvE9HX2Nl5eXgAMGDCABg0akCBBAqpVq2ZKjl7Xr18/Fi1aROXKlenSpQvJkiUzfT4sX7481hajj8lnb9WqVRk2bBg+Pj4UK1aM06dPs3Dhwig9AeBVK1iSJEmYNm0aiRMnxsnJicKFC5MxY0ZmzZpF5cqVyZEjBz4+PqRNm5Zbt26xfft2nJ2dWbt2LfBqeZc//viD4sWL0759e8LDw5k0aRI5c+bkxIkTpmPlyZOHZs2aMWPGDPz9/SldujSHDh1i/vz51KhRg7Jly37Q+ejduzdr1qyhatWqNG/eHC8vL54/f87p06dZtmwZV69eJUWKFLRq1YrHjx/z1VdfkS5dOq5du8bEiRPJmzdvlJZFEYv030/oKSLx2bVr14ymTZsaKVOmNOzt7Y1MmTIZHTt2NE0LHjn9+9um+n7y5Inh4+NjpEiRwkiUKJHh7e1tnD9/Ptr02D/++KNRqFAhI0mSJEbChAmNL774wvjpp5+MFy9emOo0a9bMcHJyinaMwYMHG2/7aJsxY4bh5eVlJEyY0EicOLGRK1cuo0+fPsbt27cNwzCMY8eOGQ0bNjQyZMhg2NvbG66urkbVqlWNI0eORNnP+y6h8Msvv0Qpj5xK/c0lD9513iZNmmR88cUXRoIECYxUqVIZ7du3N548eWLafvnyZaNFixZG5syZDQcHByNZsmRG2bJlja1bt0bZz/nz541SpUoZCRMmjDZl/9vwD0sovGuZie3btxve3t6Gi4uL4eDgYGTOnNlo3rx5tHO4fPly48svvzTs7e0NT09PY8WKFUazZs2iTW3/4MEDo3bt2oajo6ORNGlSo23btsaff/751unf//77b6Np06aGm5ubkSBBAiNt2rRG1apVjWXLlv1r/G9bbuDu3btGlSpVjMSJExvAvy6nwL8soWAYhhEWFmYMHDjQcHNzMxImTGh89dVXxrlz54zkyZMb7dq1i9U437WEQo4cOaLF/rZzf/nyZaNKlSpGwoQJjZQpUxo9e/Y0li9fbgDGgQMH/vFcvOnRo0dGp06djLRp0xp2dnZGunTpjGbNmhkPHz401bl3757ps8HOzs7IlStXtGv8rveUYUQ//4YR89fZ2577ww8/GGnTpjWsra2jXMc3P6sM49Vrr06dOkaSJEkMBwcHo1ChQsa6deui1HnX+/5tS4K8y7999oaEhBg9e/Y0UqdObSRMmNAoXry4sX//fqN06dLRXr+rV682PD09TUsevH7848ePG7Vq1TKSJ09u2NvbG+7u7ka9evWMbdu2RdnHtm3bjHz58hl2dnZG5syZjVmzZhk9e/Y0HBwcotR7+fKlMXToUCNjxoxGggQJjPTp0xv9+/ePsuRJ5Ll919I5bzvvT58+Nfr3729kyZLFsLOzM1KkSGEUK1bMGD16tOlvxbJly4yKFSsarq6uhp2dnZEhQwajbdu2xp07d/71fIvEd1aGEQ9GKouIiEVr3rw5O3bs4OrVq+YO5T/l7+9P0qRJ+fHHH00LmsdVvr6+dO/enZs3b5I2bVpzhyNxUI0aNWK8/I2IfFoakyciIvIfCA4OjlYWOVapTJky/20w/+LNWENCQpg+fTpZs2ZVgidA9NfIxYsX2bBhQ5x7LYt8rjQmT0RE5D+wZMkS5s2bx9dff02iRInYs2cPixYtomLFihQvXtzc4UVRq1YtMmTIQN68eQkICODXX3/l/PnzpqVIgoOD/3XttWTJkkVZ+FssS6ZMmWjevLlp3c6pU6diZ2f3zmUNROS/pSRPRETkP5A7d25sbW0ZNWoUgYGBpslYIpe5iEu8vb2ZNWsWCxcuJDw8HE9PTxYvXkz9+vWBVwmrj4/PP+5j+/btatWxYJUqVWLRokXcvXsXe3t7ihYtys8///zWRehF5L+nMXkiIiLyXu7cucOZM2f+sY6Xl5dpvUMREflvKckTERERERGxIJp4RURERERExIJoTN5/KCIigtu3b5M4ceIPXvhWREREREQ+T4Zh8PTpU9KkSYO19bvb65Tk/Ydu375N+vTpzR2GiIiIiIjEYzdu3CBdunTv3K4k7z+UOHFi4NVFcXZ2NnM0IiIiIiISnwQGBpI+fXpTXvEuSvL+Q5FdNJ2dnZXkiYiIiIjIB/m3oV+aeEVERERERMSCKMkTERERERGxIEryRERERERELIiSPBEREREREQuiiVc+cx791ps7BAGujqhi7hBERERExEKoJU9ERERERMSCKMkTERERERGxIEryRERERERELIiSPBEREREREQuiJE9ERERERMSCKMkTERERERGxIEryRERERERELIiSPBEREREREQuiJE9ERERERMSCKMkTERERERGxIEryRERERERELIiSPBEREREREQuiJE9ERERERMSCKMkTERERERGxIEryRERERERELIiSPBEREREREQuiJE9ERERERMSCKMkTERERERGxIEryRERERERELIiSPBEREREREQuiJE9ERERERMSCKMkTERERERGxIEryRERERERELIiSPBEREREREQuiJE9ERERERMSCKMkTERERERGxIEryRERERERELIiSPBEREREREQuiJE9ERERERMSCKMkTERERERGxIEryRERERERELIiSPBEREREREQuiJE9ERERERMSCKMkTERERERGxIEryRERERERELEicSfJGjBiBlZUV3bp1M5WFhITQsWNHkidPTqJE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H5TkAfz999/4+vpy7tw5ADw9PenatSuZM2eOteBERERERETk/XzQ7JqbN2/G09OTQ4cOkTt3bnLnzs3BgwfJkSMHW7Zsie0YRUREREREJIY+qCWvX79+dO/enREjRkQr79u3LxUqVIiV4EREREREROT9fFBL3rlz52jZsmW08hYtWnD27NmPDkpEREREREQ+zAcleSlTpuTEiRPRyk+cOIGrq+vHxiQiIiIiIiIf6IO6a7Zu3Zo2bdpw+fJlihUrBsDevXsZOXIkPXr0iNUARUREREREJOY+KMkbOHAgiRMnZsyYMfTv3x+ANGnSMGTIkCgLpIuIiIiIiMh/64OSPCsrK7p370737t15+vQpAIkTJ47VwEREREREROT9fVCSd+XKFcLCwsiaNWuU5O7ixYskSJAADw+P2IpPRERERERE3sMHTbzSvHlz9u3bF6384MGDNG/e/GNjEhERERERkQ/0QUne8ePHKV68eLTyIkWKvHXWTREREREREflvfFCSZ2VlZRqL97qAgADCw8M/OigRERERERH5MB+U5JUqVYrhw4dHSejCw8MZPnw4JUqUiLXgRERERERE5P180MQrI0eOpFSpUmTPnp2SJUsCsHv3bgIDA/Hz84vVAEVERERERCTmPqglz9PTk1OnTlGvXj3u37/P06dPadq0KefPnydnzpyxHaOIiIiIiIjE0Ae15MGrxc9//vnn2IxFREREREREPtIHteTBq+6ZjRs3plixYty6dQuABQsWsGfPnlgLTkRERERERN7PByV5y5cvx9vbm4QJE3Ls2DFCQ0OBV7NrqnVPRERERETEfD4oyfvxxx+ZNm0aM2fOJEGCBKby4sWLc+zYsVgLTkRERERERN7PByV5Fy5coFSpUtHKXVxc8Pf3/9iYRERERERE5AN9UJLn5ubGpUuXopXv2bOHTJkyfXRQIiIiIiIi8mE+KMlr3bo1Xbt25eDBg1hZWXH79m0WLlxIz549ad++fWzHKCIiIiIiIjH0QUlev379+PbbbylXrhzPnj2jVKlStGrVivbt29OqVasY72f48OEULFiQxIkT4+rqSo0aNbhw4UKUOiEhIXTs2JHkyZOTKFEiateuzb1796LUuX79OlWqVMHR0RFXV1d69+5NWFhYlDo7duwgf/782NvbkyVLFubNmxctnsmTJ+Ph4YGDgwOFCxfm0KFD7x2LiIiIiIiIOX1QkmdlZcWAAQN4/Pgxf/75JwcOHODBgwe4uLiQMWPGGO9n586ddOzYkQMHDrBlyxZevnxJxYoVef78ualO9+7dWbt2LUuXLmXnzp3cvn2bWrVqmbaHh4dTpUoVXrx4wb59+5g/fz7z5s1j0KBBpjpXrlyhSpUqlC1blhMnTtCtWzdatWrF5s2bTXWWLFlCjx49GDx4MMeOHSNPnjx4e3tz//79GMciIiIiIiJiblaGYRgxrRwaGsqQIUPYsmUL9vb29O7dmxo1ajB37ly+//57bGxs6NixI3379v2gYB48eICrqys7d+6kVKlSBAQEkDJlSn777Tfq1KkDwPnz5/nyyy/Zv38/RYoUYePGjVStWpXbt2+TKlUqAKZNm0bfvn158OABdnZ29O3bl/Xr1/Pnn3+ajtWgQQP8/f3ZtGkTAIULF6ZgwYJMmjQJgIiICNKnT0/nzp3p169fjGL5N4GBgbi4uBAQEICzs/MHnaPY5tFvvblDEODqiCrmDkFERERE4riY5hPv1ZI3aNAgpk6dioeHB1euXKFu3bq0adOGcePGMWbMGK5cufLBCR68WmcPIFmyZAAcPXqUly9fUr58eVOdL774ggwZMrB//34A9u/fT65cuUwJHoC3tzeBgYGcOXPGVOf1fUTWidzHixcvOHr0aJQ61tbWlC9f3lQnJrG8KTQ0lMDAwCg/IiIiIiIin5Lt+1ReunQp//vf//jmm2/4888/yZ07N2FhYZw8eRIrK6uPCiQiIoJu3bpRvHhxcubMCcDdu3exs7MjSZIkUeqmSpWKu3fvmuq8nuBFbo/c9k91AgMDCQ4O5smTJ4SHh7+1zvnz52Mcy5uGDx/O0KFDY3gGREREREREPt57teTdvHkTLy8vAHLmzIm9vT3du3f/6AQPoGPHjvz5558sXrz4o/cVV/Tv35+AgADTz40bN8wdkoiIiIiIWLj3askLDw/Hzs7u/55sa0uiRIk+OohOnTqxbt06du3aRbp06Uzlbm5uvHjxAn9//ygtaPfu3cPNzc1U581ZMCNnvHy9zpuzYN67dw9nZ2cSJkyIjY0NNjY2b63z+j7+LZY32dvbY29v/x5nQuTT0fjLuENjMEVERORTeq+WPMMwaN68ObVq1aJWrVqEhITQrl070+PIn/fZX6dOnVi5ciV+fn7RZub08vIiQYIEbNu2zVR24cIFrl+/TtGiRQEoWrQop0+fjjIL5pYtW3B2dsbT09NU5/V9RNaJ3IednR1eXl5R6kRERLBt2zZTnZjEIiIiIiIiYm7v1ZLXrFmzKI8bN278UQfv2LEjv/32G6tXryZx4sSmsW0uLi4kTJgQFxcXWrZsSY8ePUiWLBnOzs507tyZokWLmmazrFixIp6enjRp0oRRo0Zx9+5dvv/+ezp27GhqRWvXrh2TJk2iT58+tGjRAj8/P37//XfWr/+/lo0ePXrQrFkzChQoQKFChfD19eX58+f4+PiYYvq3WERERERERMztvZK8uXPnxurBp06dCkCZMmWiHad58+YAjBs3Dmtra2rXrk1oaCje3t5MmTLFVNfGxoZ169bRvn17ihYtipOTE82aNWPYsGGmOhkzZmT9+vV0796d8ePHky5dOmbNmoW3t7epTv369Xnw4AGDBg3i7t275M2bl02bNkWZjOXfYhERERERETG391onTz6O1smTd/kvxmjpWscdGpMnIiIiH+KTrJMnIiIiIiIicZuSPBEREREREQuiJE9ERERERMSCKMkTERERERGxIEryRERERERELIiSPBEREREREQuiJE9ERERERMSCKMkTERERERGxIEryRERERERELIiSPBEREREREQuiJE9ERERERMSCKMkTERERERGxIEryRERERERELIiSPBEREREREQuiJE9ERERERMSCKMkTERERERGxIEryRERERERELIiSPBEREREREQuiJE9ERERERMSCKMkTERERERGxIEryRERERERELIiSPBEREREREQuiJE9ERERERMSCKMkTERERERGxIEryRERERERELIiSPBEREREREQuiJE9ERERERMSCKMkTERERERGxIEryRERERERELIiSPBEREREREQuiJE9ERERERMSCKMkTERERERGxILbmDkBERGKfR7/15g5BgKsjqpg7BBER+QwpyRMREYnHlNDHHUrqRSSuUHdNERERERERC6IkT0RERERExIIoyRMREREREbEgGpMnIiIiEk9oDGbcoTGYEpepJU9ERERERMSCKMl7T5MnT8bDwwMHBwcKFy7MoUOHzB2SiIiIiIiIibprvoclS5bQo0cPpk2bRuHChfH19cXb25sLFy7g6upq7vBERERExEKoa27cER+75qol7z2MHTuW1q1b4+Pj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",
      "text/plain": [
       "<Figure size 900x400 with 1 Axes>"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    },
    {
     "output_type": "display_data",
     "data": {
      "text/html": [
       "<style scoped>\n",
       "  .table-result-container {\n",
       "    max-height: 300px;\n",
       "    overflow: auto;\n",
       "  }\n",
       "  table, th, td {\n",
       "    border: 1px solid black;\n",
       "    border-collapse: collapse;\n",
       "  }\n",
       "  th, td {\n",
       "    padding: 5px;\n",
       "  }\n",
       "  th {\n",
       "    text-align: left;\n",
       "  }\n",
       "</style><div class='table-result-container'><table class='table-result'><thead style='background-color: white'><tr><th>original</th><th>standardized</th><th>count</th></tr></thead><tbody><tr><td>DRY</td><td>DRY</td><td>642353</td></tr><tr><td>WET</td><td>WET</td><td>111634</td></tr><tr><td>UNKNOWN</td><td>UNKNOWN</td><td>86750</td></tr><tr><td>SNOW OR SLUSH</td><td>SNOW OR SLUSH</td><td>28447</td></tr><tr><td>ICE</td><td>ICE</td><td>6052</td></tr><tr><td>OTHER</td><td>OTHER</td><td>2398</td></tr><tr><td>SAND, MUD, DIRT</td><td>SAND, MUD, DIRT</td><td>288</td></tr></tbody></table></div>"
      ]
     },
     "metadata": {
      "application/vnd.databricks.v1+output": {
       "addedWidgets": {},
       "aggData": [],
       "aggError": "",
       "aggOverflow": false,
       "aggSchema": [],
       "aggSeriesLimitReached": false,
       "aggType": "",
       "arguments": {},
       "columnCustomDisplayInfos": {},
       "data": [
        [
         "DRY",
         "DRY",
         642353
        ],
        [
         "WET",
         "WET",
         111634
        ],
        [
         "UNKNOWN",
         "UNKNOWN",
         86750
        ],
        [
         "SNOW OR SLUSH",
         "SNOW OR SLUSH",
         28447
        ],
        [
         "ICE",
         "ICE",
         6052
        ],
        [
         "OTHER",
         "OTHER",
         2398
        ],
        [
         "SAND, MUD, DIRT",
         "SAND, MUD, DIRT",
         288
        ]
       ],
       "datasetInfos": [],
       "dbfsResultPath": null,
       "isJsonSchema": true,
       "metadata": {},
       "overflow": false,
       "plotOptions": {
        "customPlotOptions": {},
        "displayType": "table",
        "pivotAggregation": null,
        "pivotColumns": null,
        "xColumns": null,
        "yColumns": null
       },
       "removedWidgets": [],
       "schema": [
        {
         "metadata": "{}",
         "name": "original",
         "type": "\"string\""
        },
        {
         "metadata": "{}",
         "name": "standardized",
         "type": "\"string\""
        },
        {
         "metadata": "{}",
         "name": "count",
         "type": "\"long\""
        }
       ],
       "type": "table"
      }
     },
     "output_type": "display_data"
    },
    {
     "output_type": "display_data",
     "data": {
      "image/png": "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NDQ0cPToUant9u3biI6OhqOjIwDA0dER169fVxgFMzg4GAYGBrCzs5P6vLuOnD4569DU1ISDg4NCH7lcjqNHj0p98pOFiIiIiIhI2ZR6JM/LywtbtmzBnj17ULx4cenaNkNDQ+jo6MDQ0BADBgyAr68vSpYsCQMDA4wYMQKOjo7SaJZt2rSBnZ0devfujblz5yI2NhY//fQTvLy8pKNoQ4cOxbJlyzB+/Hj0798fISEh+PPPP3HgwD8jS/r6+sLT0xN169ZF/fr1ERAQgNTUVPTr10/K9LEsREREREREyqbUIm/lypUAgObNmyu0r1+/Hn379gUALFq0CGpqanB3d0d6ejpcXFywYsUKqa+6ujr279+PYcOGwdHREXp6evD09MT06dOlPjY2Njhw4AB8fHywePFilClTBmvXroWLi4vU57vvvsOzZ8/g5+eH2NhY1KpVC4GBgQqDsXwsCxERERERkbIVqnnyVB3nyVN9nCePiIiIiL6WIjlPHhEREREREX0eFnlEREREREQqhEUeERERERGRCmGRR0REREREpEJY5BEREREREakQFnlEREREREQqhEUeERERERGRCmGRR0REREREpEJY5BEREREREakQFnlEREREREQqhEUeERERERGRCmGRR0REREREpEJY5BEREREREakQFnlEREREREQqhEUeERERERGRCmGRR0REREREpEJY5BEREREREakQFnlEREREREQqhEUeERERERGRClFqkXfy5El07NgRlpaWkMlk2L17t8JyIQT8/PxQqlQp6OjowNnZGXfu3FHok5CQgF69esHAwABGRkYYMGAAUlJSFPpcu3YNTZs2hba2NqysrDB37txcWbZv344qVapAW1sb9vb2OHjw4CdnISIiIiIiUrZiyrzz1NRU1KxZE/3790fXrl1zLZ87dy6WLFmCjRs3wsbGBj///DNcXFxw8+ZNaGtrAwB69eqFp0+fIjg4GJmZmejXrx8GDx6MLVu2AACSk5PRpk0bODs7Y9WqVbh+/Tr69+8PIyMjDB48GABw5swZ9OzZE/7+/ujQoQO2bNkCNzc3XLp0CdWrV893FqKvwXriAWVHUCkPZrsqOwIRERHRVyUTQghlhwAAmUyGXbt2wc3NDcDbI2eWlpYYM2YMxo4dCwBISkqCubk5NmzYAA8PD9y6dQt2dna4cOEC6tatCwAIDAxE+/bt8fjxY1haWmLlypWYPHkyYmNjoampCQCYOHEidu/ejcjISADAd999h9TUVOzfv1/K07BhQ9SqVQurVq3KV5b8SE5OhqGhIZKSkmBgYPBFttvnYgHxZX2NAoL76MtikUdERERFVX7riUJ7TV5UVBRiY2Ph7OwstRkaGqJBgwYICwsDAISFhcHIyEgq8ADA2dkZampqOHfunNSnWbNmUoEHAC4uLrh9+zZevnwp9Xn3fnL65NxPfrIQEREREREVBko9XfNDYmNjAQDm5uYK7ebm5tKy2NhYmJmZKSwvVqwYSpYsqdDHxsYm1zpylpUoUQKxsbEfvZ+PZclLeno60tPTpdvJyckf+IuJiIiIiIg+X6E9kqcK/P39YWhoKP1YWVkpOxIREREREam4QlvkWVhYAADi4uIU2uPi4qRlFhYWiI+PV1ielZWFhIQEhT55rePd+3hfn3eXfyxLXiZNmoSkpCTp59GjRx/5q4mIiIiIiD5PoS3ybGxsYGFhgaNHj0ptycnJOHfuHBwdHQEAjo6OSExMRHh4uNQnJCQEcrkcDRo0kPqcPHkSmZmZUp/g4GBUrlwZJUqUkPq8ez85fXLuJz9Z8qKlpQUDAwOFHyIiIiIioq9JqUVeSkoKrly5gitXrgB4O8DJlStXEB0dDZlMhtGjR2PmzJnYu3cvrl+/jj59+sDS0lIagbNq1apo27YtBg0ahPPnzyM0NBTe3t7w8PCApaUlAOD777+HpqYmBgwYgIiICGzbtg2LFy+Gr6+vlGPUqFEIDAzEggULEBkZialTp+LixYvw9vYGgHxlISIiIiIiKgyUOvDKxYsX0aJFC+l2TuHl6emJDRs2YPz48UhNTcXgwYORmJiIJk2aIDAwUGFeus2bN8Pb2xutWrWCmpoa3N3dsWTJEmm5oaEhgoKC4OXlBQcHB5iYmMDPz0+aIw8AGjVqhC1btuCnn37Cjz/+iIoVK2L37t3SHHkA8pWFiL5NnObiy+NUF0RERAVXaObJ+xZwnjzVx3nyCj/uo6KBRR4REVFuRX6ePCIiIiIiIvp0LPKIiIiIiIhUCIs8IiIiIiIiFcIij4iIiIiISIWwyCMiIiIiIlIhLPKIiIiIiIhUCIs8IiIiIiIiFcIij4iIiIiISIWwyCMiIiIiIlIhLPKIiIiIiIhUCIs8IiIiIiIiFcIij4iIiIiISIWwyCMiIiIiIlIhLPKIiIiIiIhUCIs8IiIiIiIiFVJM2QGIiIj+C9YTDyg7gkp5MNtV2RGIiOg9eCSPiIiIiIhIhbDIIyIiIiIiUiEs8oiIiIiIiFQIizwiIiIiIiIVwiLvEy1fvhzW1tbQ1tZGgwYNcP78eWVHIiIiIiIikrDI+wTbtm2Dr68vpkyZgkuXLqFmzZpwcXFBfHy8sqMREREREREB4BQKn2ThwoUYNGgQ+vXrBwBYtWoVDhw4gN9++w0TJ05UcjoiIqKijdNcfFmc5oLo28UiL58yMjIQHh6OSZMmSW1qampwdnZGWFhYnr+Tnp6O9PR06XZSUhIAIDk5+euG/QTy9NfKjqBSvsa+5T76sriPigbup8KP+6jw+1qfN6pPOfxV1vutujHNRdkRqAjJeV4LIT7Yj0VePj1//hzZ2dkwNzdXaDc3N0dkZGSev+Pv749p06blareysvoqGUn5DAOUnYA+hvuoaOB+Kvy4jwo/7qOigfuJCuLVq1cwNDR873IWeV/RpEmT4OvrK92Wy+VISEiAsbExZDKZEpMVLcnJybCyssKjR49gYGCg7DiUB+6jooH7qfDjPir8uI+KBu6nwo/7qGCEEHj16hUsLS0/2I9FXj6ZmJhAXV0dcXFxCu1xcXGwsLDI83e0tLSgpaWl0GZkZPS1Iqo8AwMDvggUctxHRQP3U+HHfVT4cR8VDdxPhR/30af70BG8HBxdM580NTXh4OCAo0ePSm1yuRxHjx6Fo6OjEpMRERERERH9g0fyPoGvry88PT1Rt25d1K9fHwEBAUhNTZVG2yQiIiIiIlI2Fnmf4LvvvsOzZ8/g5+eH2NhY1KpVC4GBgbkGY6EvS0tLC1OmTMl16isVHtxHRQP3U+HHfVT4cR8VDdxPhR/30dclEx8bf5OIiIiIiIiKDF6TR0REREREpEJY5BEREREREakQFnlEREREREQqhEUeFSm8hJSIiIiI8iMjI0PZEZSGRR4VKTKZTNkR6AOCgoKUHYGI3uPvv//G77//ruwYRET/ma5du2L16tXKjqEULPKoyFiwYAEyMzOVHYPe4+7du2jbti0iIiKUHYWI8rBu3TrMmjULgwcPxqlTp5Qdh4joqzpy5AiOHj2KDh06KDuKUnAKBSoSTp06hVatWiE8PBz29vbKjkN5cHJyQqVKlbBmzRrI5XKoqfE7JFVw5MgR2NnZwdLSEsDbU6Z5RL1oun//PrZv344jR44gLS0NLVu2RN++fWFjY6PsaEVOSEgIGjZsCF1dXWVHoU/E96dvh62tLfr06QM/P79vcr+zyKMio3PnzqhatSpmz56t7Cj0L0FBQejQoQMeP34MMzMzACwGVMHZs2fRpUsXuLm5oVOnTnBycpI+1HL/Fi3v7q+HDx9i8ODBuHz5MmrWrInOnTvD09MTxYsXV3LKomHz5s1YtGgRQkNDOYlzERMUFIS//voLDx48gIeHBzp37oySJUsqOxZ9Bb///jv69u2LK1euoGrVqtDQ0FB2pP8cizwq9HK+fdm0aROGDx+O48ePw8HB4Zv8VqawqlGjBuLi4rBkyRLUr1+fRwZUyJIlS7B582YIIdC2bVt07NgR9erVk5az2Cs6MjIyoKmpCQAoXbo0OnbsiPT0dNy6dQvlypVDjx494O7uruSUhZ+pqSkmT56M0aNHAwBevnwJLS0tHtUr5C5fvozOnTvD3t4eKSkpOH36NH766SdMmzZN2dHoC8vOzkbJkiWRkpICKysrjBo1Ct26dUOZMmW+qfcrFnlUpLRq1QqNGzfG9OnTlR2F/t+sWbOwdOlSNG3aFGfOnEGzZs3g4eGBJk2a8BvSIiw7Oxvq6uoAgISEBMyePRv79u2DpaUl3Nzc4OLigkqVKik5JX1MZmYmsrOzoa2tLbWNGzcOJ0+exLlz5/Dy5Uts374dhw4dwvXr1/Hrr7+iZcuWSkxcuE2ePBm7du3CzZs3pbaGDRti9uzZaN68uUJffgFSuNSoUQPt2rWDn58f1NXV0bp1a9y5cwcRERGIjo6GgYEBMjMzUbx4cWhra8PY2FjZkamABg4ciOjoaAQFBWHChAlYsGABateujUmTJqFFixYoUaKEsiP+NwRRIZadnS3i4uJEbGysiIiIELNnzxYlSpQQ58+fF5mZmcqO981LTU0V6urq4tixY0IIIfbt2ycaNGggbG1tha+vrzh9+rR48+aNckPSF3Pz5k3Rv39/UbVqVdGvXz/xxx9/iPj4eGXHog/44YcfxJgxY8Tt27eFEELExcWJ4sWLi8OHDyv0i4yMFMuWLVNGxCIjISFBaGhoiFOnTkltCxYsEGXLlhXJyckKfV+8ePFfx6MP2LBhgzAzM1N4P6pTp46QyWTi+++/F6ampqJ69erCxMRE6OnpicjISCWmpc9x7949IZPJxNmzZ6W2J0+eiA4dOgiZTCa6d+8uQkNDxevXr5WY8r/BI3lUaO3btw/e3t5IT0+HtrY2nj17hqpVq+LSpUuoUKECRo0aha5du6JUqVL8tlRJZs6ciRMnTiA4OFjhW+uAgAAsW7YMRkZG+P7779GmTRtUr15dyWkpv3bs2AEtLS08fPgQ1atXx4MHD1ClShXIZDJYWFhg1apV+OOPP5CdnY0+ffrgl19+UXZkeo/p06djzpw5sLKywty5c7F69Wro6+tj27ZtABSP2NKH9e3bF0FBQTh69CiqVq0KIQRMTEywcuVK9OjRQ3oN3Lt3L3bt2oX169crOzL9v0qVKiEpKQnBwcGoUaMGdu3ahQEDBmDHjh2oUKECSpcujfDwcJQoUQL3799H27ZtlR2ZCujPP//E3bt38eOPPyIjIwMymUy6Hu/EiRMYOnQoYmNj0bt3b/j4+Kj25SVKLTGJPuD06dNi4cKF4vz58+L48eMiNjZW3L9/X2RlZYnRo0cLmUwmmjVrJv7880+Rmpqq7LjfnOfPn4u1a9dKR3LkcrnC0dUXL14ILy8vUbZsWVGvXj3x999/KysqfYKLFy8KmUwmdHR0RN26dYWpqamwt7cX+vr6olKlSkJTU1O0bNlSqKurC5lMJv744w9lR6aPSElJEb179xYymUzIZDKxYcOGXN9iZ2dnKyld0TF16lRRunRp0bx5c7F161bRvXt34ezsrNAnMzNTGBsbi8WLFyspJeXl7NmzolWrVkJDQ0OMGDFClCtXTgQEBCg7Fn0F6enp4tGjRyIjI0Nqy8rKEnK5XLq9YsUKIZPJxPHjx5UR8T/DIo8KrY+djvnw4UPRsmVLIZPJeGqMErRt2zbPD/hyuVxkZWVJty9cuCC8vLz+y2j0Ga5cuSIcHR2FTCYTI0eOFJGRkSI5OVnExsaKx48fi3v37olr166Je/fuidDQUGXHpfeIjo4W9+/fVziNMDIyUjRv3lxoaGiIwYMHiytXroj09HQlpix67t69K3r27CksLCyETCYTc+bMEQkJCdLyn3/+Wdja2ioxIb0rLS1NPHv2TLr9xx9/CDs7OyGTycTs2bNFYmKiEtPRlzZ16lRRrVo1YWdnJ7y9vcWdO3cUlqelpUn//xa+2GKRR4VOamqqmDVrlnBwcBDdunUTK1euFG/evJG+hcnOzlb4hubu3bvKivrN+uOPP4SGhoZISkqS2t79vxBv99O735xR4ffy5Uvp/2vXrhUmJiaiQoUKYvXq1dyXRcjr169F27Ztxfjx40VcXJwQQvEDzZYtW4SFhYWwtLQUP/30k0KRQrklJiaKgwcPStc1CiHEiRMnRIsWLUT58uXFiBEjRGhoqLhz547Q1tYWR44cUWJaelf//v3Fhg0bFNpevXolZs2aJfT09IS9vb3Yu3cvr/FXAfPmzRO2trZi5syZomfPnkJNTU38/PPPyo6lVLwmjwodT09PREZGokqVKjh9+jRSU1Oxa9cuODo6Kjsa/T8zMzP4+fnB29sbAHDo0CHs3bsXixcvloZoz5GVlYVixYopIyZ9ourVq2PgwIHw9vZGsWLF8PLlS8yYMQPLly+Hg4MDZs2ahWbNmnHqkkJuwIABePz4Mfz8/NC4cWOp/fXr19DS0pKuwZswYQJ+++03xMTEfJNzSOVXr1698PDhQ3h4eEiveTlWrVqFRYsWoUSJEoiLi0O1atWwf/9+JSWldx07dgytWrXC48ePYWlpCQBIS0uTRpqNjo7G5MmTsXXrVjRq1Ah79+6FoaGhMiNTAaWmpsLExAQ7d+5Eu3btAACOjo6Ii4vDhg0b8PTpU8THx6Ny5cqIjo5G165dv43Rv5VdZRK968yZM0JHR0fcuHFDCPF2ND8NDQ0xaNAgcenSJREeHi52794toqOjRXBwsJLTfpt+/vlnUa1aNYW28uXLix9//FGh7d3TIqjwi42NFd99952oW7eu2LNnj8Kymzdvig4dOggNDQ3x3Xff8frKQuzGjRtCX19fXLt2TWpLTEwUixcvFh07dhTOzs5i27Zt0jI+Tz9swoQJokWLFuLWrVsK7e+ekp6cnCxGjBghLCwsRGxs7H8dkd7D1tZW+Pn5SbcvX74s/Pz8cj3mjxw5IgYNGvRfx6MvaMCAAcLBwUG6nZ2dLUqUKCHMzc2Fl5eXqFKlimjfvr10rfm3cpo6izwqVOrUqSOGDRsm3b5w4YKQyWSiZs2aomXLlqJq1aqiUqVKolixYqJLly5KTPptSkxMFGpqasLf3196kVy0aJGoUqVKriHER40apfIXNauaJ0+eiI4dOwpdXV2xdevWXMsPHTokTE1NOWBBITZhwgTRrVs36fTM2NhY4eXlJczNzUXnzp1Fp06dRK1atcTly5eVG7QIePr0qdDV1RVHjx59b593Lx3gaa+Fx9KlS0WZMmWEXC6XTjWvUaNGrmLu3WKdiqYXL14IIyMj4eDgINatWydev34tvL29RbNmzcTDhw+FEG/HeMjMzBTJyckiKipKCPFt7HsWeVRonDp1SshkMuHl5SVOnDghhBDCyclJ9O3bVzqy9/DhQ/Hq1SsRFhYmHj9+rMy436TLly+LMmXKCHt7ezFz5kxx+vRpUbJkSbFr1y4hxD+D5WzevFloaWl9Exc2qyJvb29hYWEhFi5cKI3CmPNBideuFG5LliwRTk5O0u3evXuLli1bii1btggh3o6eampqKjZv3qykhEXHwoULRcuWLXN9gSXEP8+HJUuWCB8fn2/iA2NRIZfLhZGRkZgxY4bU9r///U9YWVlJ16jm7L+5c+dyACkVcOvWLfHdd9+JMmXKiHbt2gldXV2xf/9+hT7f4nOUF8pQodGkSRMEBARg9erVCAsLQ+XKlXHz5k3873//Q5kyZQAAZcuWBQA0bNhQmVG/SVevXsWff/6J6OhoLFq0CAEBAVi0aBHMzc1hb28PAChWrBiysrIwfvx4zJkzh9duFQGPHz/GgwcP0LBhQ+naySlTpiA7OxurVq1CmTJl0L17d8hkMmRnZ/P6ykKubNmyOH36NNzc3KCmpoZDhw5h9+7daN68OQDA3t4edevWxYsXL5QbtAjQ19dHTEwMihcvDgAKc4Hm/GtgYIDU1FTON1iIhIaGIiUlBceOHYOZmRnatGmDiRMnYsqUKTAzM5P2VXBwMCZPnoz4+HhlR6YCSkhIgIaGBqpUqYKtW7fi4MGDmDt3LtTU1BASEoLixYujXr160NHR+Safn/wERkon3hn7Z+TIkbh48SI6d+6M4OBg6Ojo4NixY3j48KESExIAxMTEYM6cORg8eDC8vb0RGhqKLl26ICEhAT/++CN27NiB9PR0+Pv7Q0tLC6NGjVJ2ZMqHTp06oVOnTqhZsyZ++uknhISE4OXLl1i+fDm6dOkCDw8PrF27FgC+yTfJoiImJgYA0LlzZ/z11194/vw5DA0NcfDgQbi4uEBLSwsAcOHCBYSFhcHNzU2JaYsGTU1N3L59GxcvXgTwT2H37nvWtWvX8Pr161wDTpHyNGnSBH///TdKlSqFGTNmoHXr1tDS0pImOM95HRs9ejTGjBkDIyMjJaalz9GvXz8EBATg6tWrEEKgffv2OH78OGbNmoW9e/fCx8cHK1aswJUrV5QdVSk4uiYpnRACCQkJWLNmDVJSUmBlZYVOnTpBS0sLPj4+CA4ORosWLfD999+jYcOGMDY2Vnbkb1JmZibWr1+PgIAAtGrVCkuXLgUABAYGYsaMGYiPj0ezZs2wceNGBAUFoWXLlkpOTB+TlpaGKVOm4NSpU2jTpg0iIiKQkpICNTU1ZGVlYcCAAdiyZQsOHz6M6dOnw9fXl4VeIZSamoqOHTuiTp06GD58OMqXLw9AcSRB4O1ogh4eHqhXrx4WL16srLiFXkpKCvT19ZGRkYEqVaqgYsWKmD9/PqpWrSodyZbL5bh8+TKcnJxw8uRJ1KlTR8mpCQCuX78OKysrqXALCQnB3LlzcfXqVfTo0QOdO3dGy5YtsWbNGvz444949uyZcgNTgQghkJmZicGDB+P48eOoXLkyevbsiWbNmkmvfy9fvsTUqVOxdetW1KxZE3v27IGOjo6Sk//HlHemKNFb69atEw0aNBDGxsbCzMxMmJiYiFKlSokpU6aIrKwsERISIhwdHYWFhYX45ZdflB33m7dq1SpRrFgx4e7uLt68eSO1r1y5UhgbG4vu3bsrMR19qujoaNG3b1/h6uoqnj59Kl68eCHOnDkjpk+fLuzs7ES9evWETCYTY8eOVXZUeo/79++Lvn37CicnJ9G6dWuxbNmyXNeRHTt2TLRu3Vo4OTlxzsMPyM7OFu7u7mLevHkiLS1NBAUFieLFi4uKFSuK5cuXi3PnzonXr1+LlStXiiZNmghPT09lR6b/d+7cOWFtbS1++eUXER4ernAN1ooVK0TlypVFrVq1xJQpU4Surq50nSoVbVevXhUdOnQQZcqUEb179xZ79+4V8fHx0vLz58+L//3vf0II8c299vFIHinV6dOnMXDgQPTr1w8eHh4oV64c9u/fj507d+LAgQNo1qwZtm7dCnV1dcyYMQP169eHi4uLsmN/Ux49egQrKyuFtsOHD2P48OGoWbMmpk2bJl2T9/r1awCArq7uf56TPs+AAQNw4sQJBAQEoEOHDlL7mTNn8OTJE3Tu3JmnpBVicrkc+/btw44dO3Dnzh1YWVmhT58+6NixIwDgypUrOHPmDBo3boyaNWsqOW3h9ezZMwwdOhSxsbEoVaoUvLy8YGhoiEWLFmHz5s3Q09NDWloaihcvjv79+2P69Ol8vSsk3rx5g7Fjx+LgwYMoX748evbsCScnJ1SsWBHA2yO006dPx6JFi+Do6IiTJ08qOTEVhFwuz/N6/+3bt2P27NlISUmBm5sbOnXqhNq1ays8P8U719V+C1jkkVJVrlwZ3bt3x9SpUxUGdEhNTcWSJUvw008/wd/fH+PHj1diym9XbGws7OzsUKlSJQwePBimpqawtbVF1apVsWvXLkydOhVNmjTBvHnz+EGnCHn+/DmuX7+OFi1aKLTPmTMH4eHhGDFiBJo2baqkdPSp3h30IyEhAX/++ScOHjyIxMREdOrUCT4+PlBTU/umPtx8DrlcjmPHjmHx4sWIj49HzZo18cMPP6BMmTIIDAyEiYkJKlasiFq1aik7KuXh9u3bmDZtGo4ePYo2bdrA3d0djo6OMDc3BwD8/fffMDAwgIWFhZKTUkGlpKTg6NGjEEJAU1MT7du3l5bNmjULa9euhYWFBTp06CB9UfMtYpFHShMQEIAlS5bg/v37kMvlCh9Acv4/bNgwnD9/HhcvXuQHFCU4d+4c2rRpAy0tLVSsWBEVK1bE/fv3YWhoiDFjxuDw4cOYM2cOunTpgjVr1qBkyZLKjkz5MGbMGKxevRpWVlbw8PBA5cqV0bBhQ5QrVw4jR45ESEgI1qxZg0aNGik7KuWTXC4HAOkb7ps3b2Lx4sU4ePAg/vjjDzRp0kSZ8YqkN2/e4Pfff8f27duRlpaGLl26oE+fPjA1NVV2NMqDXC5HZmYmtLS0sHnzZnh5ecHW1hZJSUno1KkT3NzcUKtWLWm0VCqaNm/ejIULFyIyMhLp6emwsLBA+fLlMWbMGHTu3BkAEBcXBx8fH6SmpmLPnj1KTqw8LPJIKeRyOSwtLdGqVSts3rxZoV1NTU36d/r06Th+/DgOHDgAbW1tFnpKcOTIEezfvx/Vq1dHw4YN8ebNG6xduxYXLlxAw4YNsXv3bsTGxiI4OBitWrVSdlzKhzNnzuDZs2c4fvw4du7cieLFiyM5ORkNGjRAz549sWzZMkRGRmL+/Pno2bMnn3eF1F9//YWmTZvCzMxMavv3UP5OTk6oXr06li9froyIKiE2NhaLFy/G8ePHYWRkhLZt22LkyJF8XhQymZmZ0NDQQHp6OsqWLYvVq1fDzc0NAQEBWLlyJYoVK4ahQ4dixIgRyo5KBbRt2zbMnz8fTZo0wfDhw5GcnIzdu3cjKCgIT58+xejRozFs2DBpgJXXr19DV1f3m53ihFMokFK8fPkSjRs3RnR0NNzd3bFz504A/3wLnfPdg6GhIfT09KCurs431P9Yzj5o2rQpKlasiIULFyIwMBD16tXD6tWrERISAjc3NyxevBhTpkxhgVeENGrUCJ07d8aiRYvw8OFD+Pv7Y/LkyXj9+jUGDRqEV69eITY2FidOnODzrpDavXs3unfvjv79+yMkJAQpKSkA/hkePiMjAwDQvHlzPH/+HFlZWUrLWtRZWFjA398fq1evhoaGBqKjo/m8KCTu3r2L6dOnAwA0NDQAAGPHjkXFihXRrl07AG+nSggLC0OdOnVQokQJpWWlzzdq1Ch4enpizpw5qFixIhwcHDBjxgwsXrwYlSpVwrx58xAVFQXg7WeYnGLvWyzwAB7JIyWSy+UICQnB0qVLERcXh1q1aqF///6oX78+ACArKwu1a9dGv3794Ovrq+S035aEhASULFlS4QLnwMBAeHt7w9nZGZMnT841GAsVDTdv3kRERARev36NsmXLStfl5XzT+fTpUxw5cgT379/HoEGDYGlpqeTE9D5XrlzBsGHDEB4ejoEDB2Lo0KGoXLmyNCdednY2mjRpgs6dO2PixIlKTqsasrOzkZ6ezmuQC4ndu3eja9eusLW1xYoVK1CjRg1UqlQJe/bsgZOTE4QQyM7OVrjmn4qmESNG4NKlSwgNDZXer949Qvfq1Ss4ODigffv2CAgIUG7YQoJFHindmzdvsGnTJmzbtg2ZmZlo3rw5xowZgx07duDnn3+WJvml/4ZcLoe1tTVMTEzg4eEBKysrtGnTBsbGxjh58iQ2btyIGjVqwMvLC8WKFXvvSFdUuLx+/Ro//vgjtm7disTERGhqakIIAQcHByxdulQaITVHVlYWPxgVUkIIyOVy6cPNH3/8AR8fHwDAyJEj0apVKwghcPDgQWzatEn6ZptIldy+fRsZGRlQV1fHokWL8Ntvv0FdXR1t2rTB/v37AfxzCci3erqeqoiLi0OpUqWwZs0aDBgwAACksRxkMpm0n9u0aYOKFSti+fLl/GwCnq5JhYCOjg4GDx6MzZs3o3HjxggJCUG3bt0waNAgTtirBG/evMEvv/yCOnXqYOXKlZgzZw6qVKmC3r17Izo6GhoaGli2bBlmzpwJAN/8i2hRMXToUERERGDWrFl4/vw5du7ciVGjRuHRo0do1aoVtm7dCuDtdS0AWOAVcjnfYgNAz549ERsbi8GDByMgIACDBg1Cq1atcO3aNaxZs0bJSYm+jqZNm+LRo0ews7PDsmXLcPToUXTt2hWHDh3C8OHD8erVK+n9ie9TRVtYWBgqVaqEbdu2Yfr06Xjy5Ik0YnB2djbU1NSQmZmJypUrS6docp/zSB4VQteuXcPkyZNhZGSETZs2KTvON+3Fixc4e/YsoqKisGXLFjx58gRVq1bF8ePHkZGRgX379sHV1VXZMekjLl++jCZNmuDixYuoWrWq1J6VlYWQkBD8+OOPEELgzJkz0ql+VHS8e9T15cuXCA0NhYWFBapWrQo9PT0lpyP68n766Sds27YNd+7cUWhPSEjA/v37MWPGDCQkJOCnn36SjnJT0Xbq1Cls27YNly5dgpGREdzd3fHDDz9I71lxcXFo0KABli5dio4dO/JIHljkUSHF6x4Kp6tXr+LChQt4/PgxLly4gAMHDig7EuXDmDFj8OTJE2zdulX61hP4Z6qSK1euwNHREb/++it69+6tzKj0AadPn8bz58/RokULad6nnMl95XI5hBBQV1dHTEwMnjx5gnr16ik5MdGXl5iYCDMzM5w9exZ16tRBZmYm1NXVFT7QP3r0COvXr8fUqVOxaNEijBo1SomJ6XO8O4F5ZmYmdu3ahV27diEqKgrly5dH79690a5dO0yePBmBgYEIDw9XcuLCg+fjUKGkrq7OAq8QqlmzJmrWrAngn9E3qfAzNjbG5cuXASiOMpbzTWflypVRpUoVJCUlKSsi5cPPP/+Mu3fvwtPTEx07dkTt2rWhqakJ4G3Brqamhjdv3qBTp05o1aoVizxSST4+PsjKysLhw4dRoUIF6QuPd49oW1lZ4ccff4S7uzvs7OyUGZc+U06BJ5fLoaGhgR49esDJyQnbtm1DYGAgfvnlF2zZsgWbN2/G+fPnAeSeSuZb9W0fxySiT/JuYcchxIsOY2NjnDlzBmfPnpUmzQb+uWZBR0cHlpaWePXqlbIiUj4cO3YM3t7e2Lx5M0aPHo1Vq1bh9u3bAP55Pm7fvh3Xrl3DpEmTlBmV6KsICwvDxo0bMXToUOzevRutW7fG+vXrAfxzHXHOdCHFihVDtWrV+F6lItTU1CCEgBAC5ubmGDlyJObOnYsWLVrgzJkzGDZsGOrWraswKNW3jqdrEhGpuKioKDRs2BB169bF0qVLUb58eYVTYE6fPo3WrVvj3r17nDKhEMrOzkZKSop0xOLp06f46aefEBgYiLp166Jnz55o3rw5dHV1UaNGDfTv3x9+fn5KTk305dnb26NLly6YPn069u7di3379uHMmTOwtrbGuHHj0Lx5cwBvnzM5R7dJ9fz7ertTp06hfv360NLS4rV472CRR0SkgjIyMqRrVwBg3759GDBgALS0tDBmzBg4OjrC1NQUwcHBWLVqFVq3bo25c+cqOTXlZcWKFZDL5Wjbti0qVKggFeehoaH4+eefcf/+fbi6uuL58+cIDQ3F48ePlZyY6MvbunUrvv/+e6SkpEiXczx58gRBQUHYs2cPIiMj0bx5c0ycOBHW1tbKDUv/CRZ0H8Yij4hIBU2ePBkPHz5E79690aRJE+jp6eHMmTNYuHAh9u/fL821VqZMGfTq1UuaEoMKl0OHDsHb2xsjRozAsGHDpJHk3j0S+9tvvyEgIAA3btzAnj170LFjR2VGJvoqnj17hlevXqF8+fK5lkVERODAgQMIDAxEREQE1q5dy+cBffNY5BERqaBFixbh999/h7a2Ntq2bQs3NzfUrFkTmZmZePDgAY4fPw4bGxuUL18+zw9NVDhYW1tj+PDhGD16tDTIyqNHjxAaGoqUlBQMHDgQwNtR5/bv348uXbooMy7RV5GSkoLTp08jLCwMCQkJqFWrFnr37i09J4C31+KFhobiwIEDmDRpEkqUKKHExETKxyKPiEhFPXv2DLNnz8bBgwdhZWWFrl27om3btjyVqYjYuHEjFi1ahPPnz0sfZnfu3Ak/Pz/ExcUhMzMTVatWxe+//46KFSsqOS3R1/Hs2TMMGTIEoaGh0NTURLFixfDkyRNYWlpi7ty56NGjh0L/9PR0zvepAngq5ufj1iMiUhE539llZ2cDAExNTbFgwQJs3LgRJiYmmD9/Pvz8/LBlyxa8ePFCmVEpH54/fw4LCwu8fv0aAPDXX39h4cKFcHBwwNmzZ7Ft2zY8ePAAV65cUW5Qoq+oX79+AN6OHPvo0SMEBwdj8+bNqFKlCjw8PDBlyhRkZ2dLo2qywCua/n3MKa8CL2d0aLlcLv2fx6rej0fyiIhUyIsXL/DixQuYmJhI32iXLFkSwNsiYe7cudDW1kaFChUwadIkHgEqxHbu3AkvLy/8/vvvSE9PR+/evTFw4EB4eXnB2toar169Qo8ePdCsWTNOmUAq6cyZM3B1dcXVq1dRtmxZhWV///03pk6dipCQEISHh6N06dJKSklfyps3bxAUFITr169L8/JaWFgonJYLvJ0r0cbGBiNHjlRS0qKBk6ETEamIkSNHYtmyZahXrx4iIiJQsWJFREVFoXz58oiPj0fDhg3x/PlzREVF4eLFi1iyZImyI9MHtG/fHk2bNoWLiwtsbGzQrl07zJo1CxoaGtLAKw8fPuTpt6SyDh8+jBYtWsDS0lKa4DrnsV+pUiWsWrUK1tbW2Lp1K8aMGaPsuPQZtm/fjt9++w2HDx+GiYkJEhISYGtri5EjR+L777+HkZERsrOzpfnyfv75Z1hZWfE65A9gkUdEpAIyMjJw8+ZNAG8nAd60aRMAQF9fHw8ePECJEiUQGRmJHj164NatW2jYsCH09fWVGZk+QAgBbW1t/Pnnn7h16xYAoGLFitKEz3K5HLNnz4ZcLkfPnj2VGZXoqzEzM8Pt27elx/27o8oKIaCvr4969epJpzRT0XTjxg1MnToVbdq0wZIlS1CsWDHExcVh/vz58Pb2Rnh4ONatWydNch4QEIBSpUrh+fPnSk5euLHIIyJSAZqamjh48CC2bt2KcePGYerUqZgwYQK/5SyiZDIZhBAQQqBq1aoKyxITE7Fx40Zs27YNv/76q5ISEn191tbWuHXrFjZt2gQPDw9oaGgA+Oc6rJzrtnjlUdHWr18/tGrVCjNnzoSenh4AwMbGBtu3b8eaNWswfPhwVK9eHT4+PtLvDBo0SCr+KW+8Jo+IqIgLCQnByZMnMXXqVABvB+yYMmUKfv31VzRs2BD+/v5wdHRUONWJiq4DBw5g/vz56NixI3x9fZUdh+irSUlJgbOzM168eIEFCxbAyckJBgYG0pcghw4dQrdu3RATEwMjIyNlx6UC2Lx5M0aNGoWHDx9CT09PKthz9nFGRga+++47xMTE4NSpU9DS0uL7WD6xyCMiKuI8PT2RlpaGbdu2ITMzU/q2+/r16xg3bhyOHDmC/v37Y+zYsahUqZKS09LH5OcDTGJiIvT09KR9TaSq7t69Cw8PD9y6dQvu7u5o2rQpSpcujeDgYAQHB+OHH37AxIkTlR2TCkhPTw+DBw/GokWL3ttn/vz52L9/P0JCQiCTyVjg5ROnUCAiKuKcnZ1x9epVAFD40G9vb4/AwED89ddfCAkJQY0aNZCQkKCsmJRPMplMmgbjfYyMjFjg0TfB1tYWhw8fxuTJk3H06FF4e3vDzc0Np06dwujRo1ngFWHPnz9HgwYNsGrVKgwaNAhRUVG5+gghoKOjAx0dHbx584YF3ifgkTwioiJMCIEbN26gdevWOHHiBCpXrqywLOcN8fXr1wgPD0fTpk2VFZU+4N69e4iIiMDz58/h5uYmTXtBRIpCQ0NRtmxZGBoawsDAQNlx6AvYuXMnJkyYgBcvXmDixIkYPHiwwum3jRo1gouLC6ZMmcJJ0j8BizwioiIuJSUFdnZ2WLhwIbp166awLDk5GWfPnkV8fDx++OEHJSWkD7l06RK8vLxw69YtGBgYwNDQEL/99hvq1asnFeo5H2z4AYeIVMHhw4dRqVIllCtXDmpqasjIyMCCBQvg7++PMmXKYPr06ejWrRv+97//wdvbG4mJiQDydzo7vcV3CiKiIujOnTsYOnQooqOjoa+vj2rVquH8+fMAgKtXr+KPP/5Anz59UKlSJbi7u+PZs2dKTkzv4+npiQYNGuDkyZMYP348bt68iZ07dwIA0tLSAPwziiALPCIq6mJiYtCuXTt069YNu3fvxosXL6CpqYlJkybh1q1bqF+/Pr777ju0b98ew4cPx9y5cwEAWVlZLPA+AY/kEREVQcePH0eHDh1gYGAAPz8/JCUlYd26dZDL5Xjx4gWMjY1RtWpVtGvXDs2aNUP16tWVHZnysGLFCsyZMwcPHjyQPryULl0ahoaGaNmyJZ48eYInT56gatWqePToEfbu3cv5DYmoyIuJicGIESOwa9cudOnSBb6+vqhVq5Y0hcK5c+cwatQoZGZmIjw8XMlpiyYWeURERVRqairmzp2LuXPnIj09HYaGhhg2bBjatWsHe3t7DileBFhaWqJFixbYvHkzAOCPP/5A//79MWLECFSpUgUZGRmIj4/HnTt3YG9vj/Hjxys5MRHR58nKypLmuDt16hSGDh2KBw8eYOTIkRg7diyMjY0BAHK5HCkpKTAwMFD4HcofFnlEREXM06dPUapUKen2gwcPsGDBAixfvhzfffcdpk6disqVK0uTafMUv8Lp9u3bGDVqFFJSUlC2bFn06dMHQ4YMwYwZM9CnTx8A/1x/8u7cUURERVV2djbU1dWRnZ0NmUwmvT+tXr0a48aNQ+XKlbFv3z5YWFgoOWnRx3d+IqIiZNOmTShdujRmzZqF169fAwCsra2xdOlSHD9+HH///Tfq1KmDsWPHIjY2lgVeIVa5cmVs2rQJHh4eSE5Ohre3N169eqUwl6FcLkdmZibnhiIilaCuri79X01NDVlZWQCAIUOGIDIyEmlpaR+cM4/yj+/+RERFSOfOnTF79mwsXrwY1atXx59//ikta9asGS5evIhly5Zh4cKF+P3335WYlD5ELpcDAExNTeHt7Y05c+agd+/esLOzw6RJkzBr1izExsZCXV2d8+ERUZEXFxcHW1tbbN26FcDbYu/d0YKFENLp6w8ePEBGRgZ4suHn4emaRERF0IMHD+Dv749169ahWbNmmDdvHhwcHKTlSUlJMDQ0VGJC+pCXL18iNjYWkZGRcHJykubFO3bsGLZt24Zr167B2NgYHTp0wJAhQ5Sclojo89y6dQtTpkzBiRMnYGdnh0WLFqFWrVoAgMzMTBQrVgwymQxz5sxBaGgo9u7dq9zAKoBH8oiIiiBra2usXr0aJ0+ehL6+PurXr48RI0YgNjYWAFjgFWJLly6Fs7MzqlWrBg8PD5QqVQoDBgzAnTt30KJFCyxatAgjRoxARkYGIiIilB2XiOizVa1aFQEBAVi1ahW0tLTQrFkzDB48GMnJydDQ0IBMJsPTp08REBAgzemanZ2t5NRFG4/kEREVAXv27IGuri40NDTw5s0bWFlZ4dWrVyhdujTi4uIQFhYGHx8fGBgYYOPGjejUqZOyI1MelixZgtWrV8Pd3R1du3ZFVFQUwsPD8dtvvyE7OxsbN25E27ZtAQBPnjyBrq4uSpQooeTUREQFt3XrVnh4eAB4e6r6vXv3cOTIEaxatQpRUVEYMGAA1NXVceXKFejr62P37t3KDawiWOQRERVyO3fuRLdu3QAAzZs3R0REBHR0dPDy5UsYGRnhzZs30NXVRWZmJp4+fYqTJ0+iSZMmSk5N/5aeng4zMzP89ttvcHd3l9rT0tJw+fJlTJw4EdHR0Th9+jRKly6txKRERF/GkiVLMHr0aFSqVAkzZ86U3stev36NO3fuICQkBJs3b4aWlhZ69OgBDw8PmJubS6NwUsFxwgkiokLuxYsXsLe3R2ZmJqytrbFt2zZkZWVBW1sbly5dQvny5XHr1i2UKlUKaWlpcHR0VHZkysO6detQs2ZNdOnSBcA/0yNoa2ujYcOGmD59Olq1aoU9e/Zg+PDhSk5LRPT5dHR0UKpUKVhYWKBv376YO3cu1q1bB3t7e9SsWRM1atSAj48PUlNTpYnQAbDA+wJ4TR4RUSF29epVDBo0CH/++SdcXV0RHh6Orl27IjQ0FCVKlECrVq1gY2OD9u3bo3bt2izwCjFtbW2kpqYiIyNDoT2n2HNycoKTkxOePn0qtRMRFWVubm6oV68eAOCPP/6ApaUlatasif79+yMtLU2aGkZTU1OZMVUSizwiokIqJSUFbdq0Qe3atZGYmIh58+Zh0aJFKFOmDH788Ud06dIF586dk/qzKCjcdHV1ceXKFdy9excAFCY5z5lSwdraGs+fP5eWExEVZaamptiwYQO0tbVx8OBBLFy4EGvWrMHJkydhbGyMgIAAAOBUMV8BizwiokJKXV0d69atQ5UqVeDs7Izvv/8e1apVw+bNmzF58mSkpqaif//+GDx4MOLj41kUFHJdunRBtWrVMGLECJw/fx5ZWVnSJOdqamqIi4vDrl270LlzZ2VHJSIqsH9/4WhkZIRx48bh+vXrOH36NAYMGICjR49i/Pjx8PX1Rbt27ZSUVLVx4BUiokIuJiYGx44dw/LlyxEREYHx48dj8uTJePToETZt2oRNmzZh2bJlaNWqlbKj0nvkTPq7fv16DB06FJUrV8aQIUNQv3591KtXD0FBQVizZg1evnyJI0eOKDsuEVGB3bp1C0IIZGRkoEyZMjAxMQEAHD58GEOHDsX8+fPh7u6OtLQ0XLp0CYaGhqhWrZrC5Oj0+VjkEREVUu+OLiaXy3Hnzh3s2bMHa9euRdmyZbFlyxYYGBggIiJCYSJ0KtzCw8MxatQonDlzBqampnjz5g2KFSsGFxcXzJs3D2XKlFF2RCKiAjMwMEBKSgp++OEHnDp1CtWrV4etrS1KlSqF8PBwREVF4eDBg1LxR18HizwiokImLS0N2traAP65Vivn282UlBQcO3YMfn5+6NmzJ8aPH6+0nPRphBAQQkj7MiQkBCdOnIC5uTmqVKmCpk2b8roUIirS7t27h27duuHq1atwc3PD5MmTcfToUbx69Qrnzp3D33//jbJly+LYsWMcQfMrY5FHRFSIyOVyjBo1Cs2aNUOHDh2go6MDALnmDBoxYgQePHiAv/76i6OSFXKc74mIvhVyuRzR0dH466+/MGvWLFhbWyMgIABNmzYFADx58gTa2towNjaWRhamr4MnvhIRFSJPnz7F6dOnsWTJEvz8888IDQ0F8M+cQenp6QCAGjVq4NWrV3yDLKSuX7+OoUOHAnj/fE85R2mJiFSFmpoarK2tMWrUKJw4cQJ2dnZo3rw5WrdujVu3bqF06dIwNjaGXC7n+9dXxiKPiKgQKV26NC5evAhvb2+cOHECU6dOxZw5cxAZGQkA0NLSQkpKClasWIG2bdvy9L5CKjo6Gr/99hv69u2L6OjoPPtwgAEiUlXFihVD9erVsWbNGgQFBSEjIwP29vYYNWoUUlJS+Pr3H+DpmkREhVRKSgrmzZuHvXv3omzZsqhVqxZKly6NkydP4ubNm7h06ZKyI9J7ZGZmYt26dVi+fDnatGkDf39/aGpq8tRNIvomvXz5Env27MHo0aPh4OCAo0ePKjuSymORR0RUyEVHR2Pu3Lm4cuWKdBpgz549UatWLWVHo49Yvnw5Ro0aBQ8PD2zYsAHFihVTdiQiIqWJiopCsWLFYGVlxS+9vjIWeURERURqairkcjmKFy+u7Cj0Hk+ePEHp0qUV2g4cOABvb2/UrVsXv/zyCypVqsQBB4iI6KtikUdERPQFPHv2DNWrV0fFihUxePBgmJiYoEKFCqhcuTL++usvTJ8+HU5OTpg7dy60tbVZ6BER0VfD80aIiIi+gHv37iElJQWRkZFYtWoVKlasiKioKJiYmMDX1xft2rXD3LlzERcXh9WrV8PIyEjZkYmISEXxSB4REdEXEhQUhIMHD6J69eqoX78+UlNTsWbNGly+fBmNGjXCzp07ERcXh6CgIDg7Oys7LhHRf0Iul3NEzf8YizwiIqLPlPMB5s2bN1izZg1+/fVXDB48GCNHjgQAPH/+HOfPn0diYiIiIiLwyy+/KDkxEdGXl1cxxwJPOVjkERERfYbExEQYGRkpXGO3b98+jBo1Cm3btsXkyZNzDcZCRFTUBQYG4vHjxzAxMYGVlRUcHBykZTkjZ+7atQshISHw9/eHnp4er0P+D/GaPCIiogISQqB27dowNTWFh4cHrKys0Lp1a3Ts2BEGBgbYuHEj/vrrLwwfPhzFihXjkOFEVORduHABv/76KzZu3Ag9PT2kpKSgUqVKcHFxgbe3N8qXLy+9zl24cAE7duxA48aN4eHhoeTk3xYeySMiIiqg+Ph47NmzBydOnMDJkydRokQJxMbGokOHDnB2dsaJEydw7NgxeHp64scff1R2XCKizyKEQP369VGzZk20a9cO7dq1w6lTp7BmzRqEhYWhfv36WLx4McqWLSv9ztq1a/HXX3/h0KFDSkz+7WGRR0RE9AU8ffoU58+fx7179/DHH38gPj4ednZ2CAkJQWZmJvbt2wdXV1dlxyQiKjAvLy9cu3YNO3fuhKmpqdQuhMDKlSvh7e0Nb29vLFmyBFlZWShW7O1JgzmntdN/h0UeERFRAcXFxeHFixcoVqwYKlWqpLAsPDwcFy9exKNHj3D+/HkEBQUpKSUR0ee7f/8+KlWqhGvXrsHOzg5yuRwymQxCCGlglQULFmDx4sU4d+4cSpUqpeTE3zZek0dERPSJ7ty5g61bt2LBggXIzs5Geno6mjdvDl9fX7Rt2xYA4ODgIA1EIJfLlRmXiOiz+fr6onr16rCxsQEAqKmpSQVezvXG1tbW0vXHpFwcz5SIiOgT9e3bF6GhoZg2bRpWrFiBX375Bc+fP0enTp0wefLkXP05fDgRFWWJiYl4/fo1ZDIZRo4ciT179iAtLU0aLTPnX0NDQ1haWiI9PV2ZcQk8kkdERPRJ5s2bh/j4eBw4cEC6xiQzMxPu7u5Yu3Yt5syZAxMTE/j4+Cg3KBHRF2JkZISDBw9izZo1+OOPP3Dz5k2cOXMGXbp0QcOGDaUvsnbs2IESJUqgQoUKSk5MvCaPiIgonzIzM1G/fn34+vqid+/eyM7OhpqamvQtdlxcHPr374+HDx/i7Nmz0NfXV3JiIqLPExkZiWLFisHW1hYA8OTJEyxduhRHjhxByZIl4ezsjJ49eyI7OxtVqlTBxYsXUb16dU4Zo2Q8f4SIiCgfhBBITk6GlpYWsrKyALw9RendyX3Nzc0xbtw4vHz5Em/evFFWVCKiLyIzMxN9+vSBn58fdu3ahYSEBJQuXRqzZ8/GihUrYGFhga1bt2LSpElwcnKCu7s7qlevDrlczgJPyVjkERER5YNMJkOJEiWQkJCA8PBwAP9ca5dzUkx2djaMjIxQsmRJPH78WGlZiYg+lxACGhoaGDhwIB49eoQZM2Zgzpw5OHHiBLKyslC/fn38/vvv+PHHHxETEwPg7Zx4VDjwdE0iIqJ8yDn1aOHChfDz88PSpUvh7u4OAwMDhX5z5szBxo0bcfPmTSUlJSL6sl6/fo158+Zh+/btMDY2RseOHdGmTRvUqFEDAPDmzRtERUXBzs5OYX48Uh4WeURERB/x7oeWyMhI9OzZEw8ePMDw4cPh6uqKOnXqQFNTE7t27cKwYcPw22+/oUOHDkpOTURUMEIIhVPRc9y9excBAQEICgpC3bp10bp1a7Rq1Qply5ZVQkr6EBZ5REREH9GnTx80bdoUgwYNAgCkp6dj6NCh2LhxIywsLKClpYWMjAyULFkSHTt2xKxZs5ScmIio4G7duoWkpCTExMSgfPnySEhIgImJCUqUKAFdXV3s2bMHCxcuBADUqFEDy5YtQ8mSJZWcmt7FIo+IiOgD7ty5Ax8fH8THx6Ns2bIYMmQIWrduDQCIiIjAmjVrAADFixdHv379YGVlBQ0NDWVGJiL6LPr6+nj9+jVq166NW7duwcbGBnfu3IGNjQ3u37+PJk2a4PLly0hOToa7uzu2b9+u7Mj0LyzyiIiIPuLRo0fYt28fDh06hCdPnqBx48bw9vZG5cqVASie2vS+05yIiIqCZ8+e4fvvv8fRo0fRoUMH+Pn5wdDQEJqamoiPj4eenh4ePHiAsmXL4u+//0bLli1hZGTEKRMKGRZ5RERE7yGXy6URNAHg4sWL2L9/P4KCgiCEQPv27eHj48P58IhIpcjlcuzevRs+Pj4AAB8fH3h7e3NAlSKERR4REVEe5HI5MjIyoK2tjYyMDGhqakrLzpw5g23btiEyMhLq6uoYMGAA3N3dlZiWiOjLS01NxZw5c7BgwQLY2tpi1qxZaNOmDU9JLwJY5BEREeWhZ8+eePp/7d17VFVl/sfx94EAoYMgkIkGGWIJhpc0nTIuhtMZb1mzplScSUqpxmmw8QqKEyuyZTmOpY0ux1GZYRi7jEvUxokaFERM8QIGCooIhJNrVDAFL6Cc/fvDaf88eW2sTuLntdZZS57n2c/+7n3WcvHl+e5nHz5MfX093bp1o7Kyki5dutDQ0EBERAQ7duygqqqKmpoaBg4cSE5OjrNDFhG5YV+VnF+8q3B1dTXJycm8//77PPnkk8ycOZPevXs7OVK5GiV5IiIiX7N582aioqKwWq3ExsYSGBhIaGgo5eXlWK1WKisrzY0I/Pz8mDx5Mr169XJ22CIi/7Oqqiruuecempqa8PDwuOyY3Nxcxo8fT8eOHdm0adP3HKF8E0ryRERELmP58uX8/ve/p3379gwePJjRo0dz1113XTLuar8QiYjcDDIzM0lISOD+++/n4Ycf5tixYwwZMgSr1Uq3bt3o0qULjY2N+Pj4AHDs2DECAgK02coPmJI8ERGRi1z8/F1DQwOzZs1i1apVdOnShbFjxxIVFUWXLl2cHKWIyLcnLS2NTZs2MWTIENzd3SkpKWH79u34+/uTk5PDgAEDaNeuHY2NjcyfP58ePXo4O2S5BiV5IiIi/3Xy5EnWrl1LcHAw/fv3N1fo9uzZw8yZM9m5cyfR0dGMHj2aH/3oR/j7+zs5YhGRG1dTU8OECRPo2bMnr7/+utkeGxuLi4sLjz32GI2NjWzZsoXMzEzat2/vxGjleijJExER+a/x48dTU1PDpEmTGDx4MHa7HYvFYr73btWqVcydO5fq6moSExOZMWOGkyMWEfl2lJeXM2rUKAYOHMj8+fPZs2cPvXr1oqCggH79+jm8A1Rlmj98SvJERESADRs28LOf/Yzs7Gx69eplbhFeU1NDVVUVUVFR5jvz0tLS6NevHzabzZkhi4jcMMMwMAwDFxcX1qxZwxtvvMH8+fNJSkoiODiY9PR0M7mTm4eSPBEREWDAgAH8+Mc/JjU1FYDjx4+zdu1aJk2aZD6jt2TJEh5//HEnRiki8u2w2+3mH64uNmfOHGbMmIHVaqW4uJiQkBAnRCc3Sq+tFxGRW151dTUtLS307dvXbHv99dfZvHkzY8aMYdiwYSxatIiFCxcydOhQlSmJyE3v73//O1arlcjISLy9vc1yzKSkJE6fPs0///nPyyaBcnPQNyciIre84OBgXF1d2bFjB6dPn+btt99m5cqVxMfHs2DBAh577DFsNhv19fV88cUXzg5XROSGpKenM3v2bGpqavD29gZwKMlMSEjgtttuw2az8dlnnzkrTLkBSvJEROSW9tWzKI8//jivvvoq3bp1Izk5mZSUFMaOHWuOCwgI4Pz58wQEBDgxWhGRG3P+/HmmTJlCYmIiY8aMMdvr6urYunUrhw4dIigoiOzsbAA2btzorFDlBuiZPBERkf8qLS0lLy+PBx98kH79+pntJ06cYMCAAYwaNYqUlBQnRigicmNmzpzJli1bHJK3nJwcEhMTOXHiBPX19cyaNYvk5GRWr16NzWbDy8vLYXdN+eFTkiciInIZX/1Cs3fvXjIzM1mzZg2lpaXODktE5H/W3NxMfHw8ISEhvPrqq7i4uJCenk56ejo+Pj5MmDCB/Px8MjIyyM/PJzg4GEAJ3k1IG6+IiIhchsVi4dy5cyQlJXHy5EkWL17s7JBERG6Iu7s7gYGBFBYWcuLECcrLy5k2bRoJCQkkJiZy55134uvrywcffEB5ebmZ5CnBu/koyRMREbkCNzc3/vSnP3Hs2DHCw8OdHY6IyA0bPHgwy5Yt45577sHd3R2bzca0adPw8fEBIDAwELvdjq+vr3MDlRuick0RERERkVvIiRMnyMjIIDw8nEcffdRst9vt/PKXv6S8vJy8vDwnRig3SkmeiIiIiMgt7ujRo2RnZzNt2jRycnIICwujpaVF7wW9SalcU0RERETkFvfOO++wfv16pk+fTlhYGHa7XQneTUwreSIiIiIit7jm5mbKy8uJiIjAYrFoR82bnJI8ERERERGRVsTF2QGIiIiIiIjIt0dJnoiIiIiISCuiJE9ERERERKQVUZInIiIiIiLSiijJExERERERaUWU5ImIiIiIiLQiSvJEROSmVl1djcViobi42NmhfK+ysrIIDQ3F1dWVl19+2dnhOE1MTMwtff0iIpdzm7MDEBERkW/uhRde4NlnnyUxMRFvb29nhyMiIj8gSvJEROR70dzcjLu7u7PDuOmdO3eOpqYmjhw5gs1mo2PHjs4OSUREfmBUrikiIt+JmJgYXnrpJV5++WUCAgKw2Wzk5eXRr18/PDw8CAwMJCkpifPnz5vHfPTRRzzyyCP4+vri7+/PsGHDqKysdJi3sLCQ3r1706ZNG/r27UtRUZFDf9++ffnd735n/vzEE0/g5uZGY2MjAIcOHcJisXDgwAEAMjIy6Nu3L97e3nTo0IG4uDiOHDkCgGEYhIaGOswHUFxc7DDHlRiGQWpqKsHBwXh4eNCxY0cSExPNfovFQlZWlsMxvr6+pKenA/9fivree+8RHR1NmzZtyMzMNFfuHn30USwWC7m5udTV1TF69Gg6deqEl5cXERERrFy50mFuu93Om2++SWhoKB4eHgQHBzN79myzv7a2lqeffhpfX1/8/PwYMWIE1dXVV73Giy1fvpzu3bub3+9LL71k9n3++eeMGDECq9VK27Ztefrpp/nPf/5j9qemptKrVy8yMjLo3LkzPj4+jBo1ioaGBnPMqVOneOaZZ7BarQQGBjJv3rzrjk1E5FaiJE9ERL4zf/7zn3F3d6egoIDU1FSGDBnCgw8+yO7du1m8eDHLli3jtddeM8efOnWKSZMmsWPHDnJycnBxceHJJ5/EbrcD0NjYyLBhwwgPD2fnzp2kpqYyZcoUh3NGR0eTm5sLXEiy8vPz8fX1ZfPmzQDk5eXRqVMnQkNDgQsrY2lpaezevZusrCyqq6uJj48HLiRhzz33HCtWrHA4x4oVK4iKijLnuJJVq1Yxf/58lixZQkVFBVlZWURERHzj+5iUlMTEiRMpKytj4MCB7Nu3z5z/8OHDPPzww5w9e5Y+ffrwj3/8g9LSUp5//nl+8YtfUFhYaM6TnJzMnDlzmDVrFnv37uVvf/sbd955p3kfbDYb3t7e5OfnU1BQgNVq5Sc/+QnNzc3XjHHx4sX86le/4vnnn6ekpIS1a9ea98dutzNixAjq6+vJy8vjk08+4eDBg4wcOdJhjsrKSrKysvjwww/58MMPycvLY86cOWb/1KlTycvLY82aNXz88cfk5uaya9eub3w/RURaPUNEROQ7EB0dbfTu3dv8ecaMGcZ9991n2O12s+0Pf/iDYbVajZaWlsvOcfToUQMwSkpKDMMwjCVLlhj+/v7GmTNnzDGLFy82AKOoqMgwDMNYu3at4ePjY5w/f94oLi42OnToYEycONGYPn26YRiGMX78eCMuLu6KcW/fvt0AjIaGBsMwDOPf//634erqamzbts0wDMNobm42AgICjPT09Gveg3nz5hn33nuv0dzcfNl+wFi9erVDm4+Pj7FixQrDMAyjqqrKAIy33nrLYczx48cNwNi4ceNVzz906FBj8uTJhmEYxsmTJw0PDw9j6dKllx2bkZFxyffT1NRkeHp6GtnZ2Vc9j2EYRseOHY2ZM2detu/jjz82XF1djc8//9xs27NnjwEYhYWFhmEYxiuvvGJ4eXkZJ0+eNMdMnTrV6N+/v2EYhtHQ0GC4u7sb77//vtlfV1dneHp6GhMnTrxmfCIitxKt5ImIyHemT58+5r/Lysp46KGHsFgsZtuAAQNobGzk0KFDAFRUVDB69GhCQkJo27YtnTt3Bi6U+n01R48ePWjTpo05x0MPPeRwzsjISBoaGigqKiIvL4/o6GhiYmLM1b28vDxiYmLM8Tt37mT48OEEBwfj7e1NdHS0wzk7duzI0KFDWb58OQDr1q2jqamJp5566prX/9RTT3HmzBlCQkJISEhg9erVDuWp16tv377XHNPS0kJaWhoRERH4+flhtVrJzs52uHdNTU3ExsZe9vjdu3dz4MABvL29sVqtWK1W/Pz8OHv27CUls1935MgRvvjiiyvOXVZWRlBQEEFBQWZbeHg4vr6+lJWVmW2dO3d22EQmMDDQLJ2trKykubmZ/v37m/1+fn7cd99917gzIiK3HiV5IiLynbn99tu/0fjhw4dTX1/P0qVL2bZtG9u2bQO4rnLBr/j6+tKzZ09yc3PNhC4qKoqioiL2799PRUWFmcidOnUKm81G27ZtyczMZPv27axevfqSc44fP553332XM2fOsGLFCkaOHImXl9c1YwkKCmLfvn0sWrQIT09PJkyYQFRUFOfOnQMulIMahuFwzFd9F7ue+zh37lzefvttpk+fzsaNGykuLsZms5nX4enpedXjGxsb6dOnD8XFxQ6f/fv3ExcXd9VjrzX39XJzc3P42WKxmKW6IiJy/ZTkiYjI9yIsLIxPP/3UIakpKCjA29ubu+66i7q6Ovbt20dKSgqxsbGEhYVx/PjxS+b47LPPOHv2rNm2devWS84VHR3Nxo0b2bRpEzExMfj5+REWFsbs2bMJDAzk3nvvBaC8vJy6ujrmzJlDZGQk3bp1M1eOLjZkyBBuv/12Fi9ezEcffcRzzz133dft6enJ8OHDWbBgAbm5uXz66aeUlJQAcMcdd3D48GFzbEVFBadPn77uuS9WUFDAiBEj+PnPf07Pnj0JCQlh//79Zn/Xrl3x9PQkJyfnssc/8MADVFRU0L59e0JDQx0+Pj4+Vz23t7c3nTt3vuLcYWFh1NbWUltba7bt3buXL7/8kvDw8Ou6vi5duuDm5mYm/gDHjx93uEYREblASZ6IiHwvJkyYQG1tLb/+9a8pLy9nzZo1vPLKK0yaNAkXFxfatWuHv78/f/zjHzlw4AAbNmxg0qRJDnPExcVhsVhISEhg7969rF+//pKdL+HCzp7Z2dncdtttdOvWzWzLzMw0V/EAgoODcXd3Z+HChRw8eJC1a9eSlpZ2yXyurq7Ex8eTnJxM165dLykRvZL09HSWLVtGaWkpBw8e5K9//Suenp7cfffdwIXdMd955x2KiorYsWMHL7744iWrWdera9eufPLJJ2zZsoWysjJeeOEFh90r27Rpw/Tp05k2bRp/+ctfqKysZOvWrSxbtgyAMWPGEBAQwIgRI8jPz6eqqorc3FwSExPNctqrSU1NZd68eSxYsICKigp27drFwoULARg0aBARERGMGTOGXbt2UVhYyDPPPEN0dPR1laICWK1Wxo0bx9SpU9mwYQOlpaXEx8fj4qJfZUREvk7/M4qIyPeiU6dOrF+/nsLCQnr27MmLL77IuHHjSElJAcDFxYV3332XnTt3cv/99/Ob3/yGuXPnOsxhtVpZt24dJSUl9O7dm5kzZ/LGG29ccq7IyEjsdrtDQhcTE0NLS4vD83h33HEH6enpfPDBB4SHhzNnzpzLJo0A48aNo7m5mWefffa6r9nX15elS5cyYMAAevTowb/+9S/WrVuHv78/APPmzSMoKIjIyEji4uKYMmXKdZWBXk5KSgoPPPAANpuNmJgYOnTowBNPPOEwZtasWUyePJnf/va3hIWFMXLkSHPl0svLi02bNhEcHMxPf/pTwsLCGDduHGfPnqVt27bXPP/YsWN56623WLRoEd27d2fYsGFUVFQAF8ou16xZQ7t27YiKimLQoEGEhITw3nvvfaNrnDt3LpGRkQwfPpxBgwbxyCOPODz3KSIiF1iMrz8MICIiIpfIz88nNjaW2tpa87UDIiIiP0RK8kRERK6iqamJo0ePMnbsWDp06EBmZqazQxIREbkqlWuKiIhcxcqVK7n77rv58ssvefPNNx36MjMzzdcNfP3TvXt3J0X83bjSdVqtVvLz850dnoiIXEQreSIiIv+jhoYGh81NLubm5mZusNIaHDhw4Ip9nTp1+tZeoyAiIjdOSZ6IiIiIiEgronJNERERERGRVkRJnoiIiIiISCuiJE9ERERERKQVUZInIiIiIiLSiijJExERERERaUWU5ImIiIiIiLQiSvJERERERERaESV5IiIiIiIircj/AaFAAzlq2GjjAAAAAElFTkSuQmCC",
      "text/plain": [
       "<Figure size 900x400 with 1 Axes>"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    },
    {
     "output_type": "display_data",
     "data": {
      "text/html": [
       "<style scoped>\n",
       "  .table-result-container {\n",
       "    max-height: 300px;\n",
       "    overflow: auto;\n",
       "  }\n",
       "  table, th, td {\n",
       "    border: 1px solid black;\n",
       "    border-collapse: collapse;\n",
       "  }\n",
       "  th, td {\n",
       "    padding: 5px;\n",
       "  }\n",
       "  th {\n",
       "    text-align: left;\n",
       "  }\n",
       "</style><div class='table-result-container'><table class='table-result'><thead style='background-color: white'><tr><th>original</th><th>standardized</th><th>count</th></tr></thead><tbody><tr><td>null</td><td>null</td><td>671642</td></tr><tr><td>Y</td><td>Y</td><td>196319</td></tr><tr><td>N</td><td>N</td><td>9961</td></tr></tbody></table></div>"
      ]
     },
     "metadata": {
      "application/vnd.databricks.v1+output": {
       "addedWidgets": {},
       "aggData": [],
       "aggError": "",
       "aggOverflow": false,
       "aggSchema": [],
       "aggSeriesLimitReached": false,
       "aggType": "",
       "arguments": {},
       "columnCustomDisplayInfos": {},
       "data": [
        [
         null,
         null,
         671642
        ],
        [
         "Y",
         "Y",
         196319
        ],
        [
         "N",
         "N",
         9961
        ]
       ],
       "datasetInfos": [],
       "dbfsResultPath": null,
       "isJsonSchema": true,
       "metadata": {},
       "overflow": false,
       "plotOptions": {
        "customPlotOptions": {},
        "displayType": "table",
        "pivotAggregation": null,
        "pivotColumns": null,
        "xColumns": null,
        "yColumns": null
       },
       "removedWidgets": [],
       "schema": [
        {
         "metadata": "{}",
         "name": "original",
         "type": "\"string\""
        },
        {
         "metadata": "{}",
         "name": "standardized",
         "type": "\"string\""
        },
        {
         "metadata": "{}",
         "name": "count",
         "type": "\"long\""
        }
       ],
       "type": "table"
      }
     },
     "output_type": "display_data"
    },
    {
     "output_type": "display_data",
     "data": {
      "image/png": "iVBORw0KGgoAAAANSUhEUgAAA3kAAAGGCAYAAADGq0gwAAAAOnRFWHRTb2Z0d2FyZQBNYXRwbG90bGliIHZlcnNpb24zLjEwLjYsIGh0dHBzOi8vbWF0cGxvdGxpYi5vcmcvq6yFwwAAAAlwSFlzAAAPYQAAD2EBqD+naQAAXjZJREFUeJzt3XlcFXX////nAdlED7iwSOJuKq6JieRaomTUlYVbi+J+aWgplcqnQi2Tsssrd225Ui/Tb2UumfuWZYq7drlyaa6pgKmAmoLA/P7ox1weQQXSDp4e99vt3G6dmdeZeZ05Zyaezpn3WAzDMAQAAAAAcAhO9m4AAAAAAHD3EPIAAAAAwIEQ8gAAAADAgRDyAAAAAMCBEPIAAAAAwIEQ8gAAAADAgRDyAAAAAMCBEPIAAAAAwIEQ8gAAAADAgRDyANhFz549VapUKXu34bCSk5PVqVMnlStXThaLRRMmTLB3S8WaxWLRqFGj7N1GsdazZ09VqVLF3m38YRs2bJDFYtGGDRvs3YqNKlWqqGfPnvf8NX81o0aNksVisXcbwJ+OkAcA94GxY8dq8eLFBa4fOnSoVq1apdjYWM2ZM0ePP/74vWuuGJo2bZpmzZr1p6yrsJ9NcXbmzBmNGjVKe/bssXcrxdLy5cv/8v8Y8GfuWwCKzmIYhmHvJgD89fTs2VNff/21Ll++bO9W7gulSpVSp06dCvzHlb+/v8LCwvT555/f28aKqXr16ql8+fIFPltz7do1lShRQiVKlCj0ugr72RRnO3bs0MMPP6yZM2fmOUN0/fp15eTkyM3NzT7N3SUbNmzQo48+qu+++05t2rQp1GsHDRqkqVOn6l786VSlShW1adOmUN+jjIwMOTk5ycXF5a73cyuF3bfsLSsrS1lZWXJ3d7d3K8CfijN5AO7oypUr9m4BhZSSkiJvb+871vHZ/s7d3b1IAe9euXbtmnJycuzdhg0XF5diGfCysrKUmZlp7zbsws3N7U8NePeT3GNbiRIlCHj4SyLkAX8xp0+fVp8+fRQQECA3NzdVrVpVAwcONP9ImjVrliwWi77//nu99NJL8vX1VcWKFSVJJ06c0EsvvaRatWrJw8ND5cqVU+fOnXX8+HGbdVy/fl2jR49WzZo15e7urnLlyqlFixZas2ZNvv107NhRpUqVko+Pj1577TVlZ2fb1OTk5GjChAmqW7eu3N3d5efnp7///e+6ePGiTd2OHTsUHh6u8uXLy8PDQ1WrVlXv3r1tas6ePatDhw7p+vXrt91Ox48fl8Vi0T/+8Q9NnTpV1apVU8mSJdW+fXudOnVKhmHonXfeUcWKFeXh4aGnn35aFy5cyLOcadOmqW7dunJzc1NAQICio6OVmppqU3P48GFFRkbK399f7u7uqlixorp166a0tDRJv18vduXKFc2ePVsWi0UWi+WW1+Hkfn6GYWjq1Klm/Y3z8vtsJWnFihVq2bKlPD09Vbp0aUVERGj//v151rF48WLVq1dP7u7uqlevnhYtWpTneq1bXfeUu11vPltx6NAhderUSWXLlpW7u7uaNGmiJUuW5PveNm3apJiYGPn4+MjT01PPPPOMzp07Z9ZVqVJF+/fv1/fff2++/zudsbn5mrzc63iOHDminj17ytvbW15eXurVq5d+++03m9fd7rM5ffq0evfuLT8/P7m5ualu3br67LPPbNadu62++OILvfnmm3rggQdUsmRJpaenF3hfKsj2k6TU1FQNHTpUVapUkZubmypWrKgePXro119/1YYNG/Twww9Lknr16mW+n9zPKr9r8q5cuaJXX31VgYGBcnNzU61atfSPf/wjz5kui8WiQYMGmd+d3G2xcuXK234uN7txv5wwYYKqV68uNzc3HThwoFDb4WYbN25U586dValSJbm5uSkwMFBDhw7V1atXzZqePXtq6tSp5vu5cd+SCn6cMgxDY8aMUcWKFVWyZEk9+uij+e5nBVHQa/JycnI0ceJE1a9fX+7u7vLx8dHjjz+uHTt2mDUzZ87UY489Jl9fX7m5uSkoKEjTp0/Ps77b7VupqakaMmSI+X2oUaOG3n///Tz/YHH+/Hl1795dVqtV3t7eioqK0k8//ZTvsWH9+vXmccnb21tPP/20Dh48aFOTu78eOHBAzz//vMqUKaMWLVrYzLvZ559/ruDgYHl4eKhs2bLq1q2bTp06ZVNzp2MzUJwVn3+2BHDPnTlzRk2bNlVqaqr69++v2rVr6/Tp0/r666/122+/ydXV1ax96aWX5OPjo7i4OPNfRLdv367NmzerW7duqlixoo4fP67p06erTZs2OnDggEqWLCnp9/+pxsfHq2/fvmratKnS09O1Y8cO7dq1S+3atTPXkZ2drfDwcIWEhOgf//iH1q5dq/Hjx6t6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",
      "text/plain": [
       "<Figure size 900x400 with 1 Axes>"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    },
    {
     "output_type": "stream",
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Query plan for yearly aggregation:\n== Physical Plan ==\nAdaptiveSparkPlan (14)\n+- == Initial Plan ==\n   PhotonResultStage (13)\n   +- PhotonColumnarToRow (12)\n      +- PhotonSort (11)\n         +- PhotonShuffleExchangeSource (10)\n            +- PhotonShuffleMapStage (9)\n               +- PhotonShuffleExchangeSink (8)\n                  +- PhotonGroupingAgg (7)\n                     +- PhotonShuffleExchangeSource (6)\n                        +- PhotonShuffleMapStage (5)\n                           +- PhotonShuffleExchangeSink (4)\n                              +- PhotonGroupingAgg (3)\n                                 +- PhotonProject (2)\n                                    +- PhotonScan parquet chicago_crashlens.raw.crashes (1)\n\n\n(1) PhotonScan parquet chicago_crashlens.raw.crashes\nOutput [1]: [crash_date#15006]\nLocation: PreparedDeltaFileIndex [s3://dbstorage-prod-ldqnfthp8e/uc/8db973d1-880b-45ee-8707-4cf102865ba6/53bc9498-a4bd-46f7-901e-5f4aebae5ca5/__unitystorage/catalogs/bfcae12f-d4d6-4856-8be7-354f37713f19/tables/b5401a45-b95e-4268-bc9f-e72df749d751]\nReadSchema: struct<crash_date:timestamp>\nRequiredDataFilters: [isnotnull(crash_date#15006), isnotnull(try_cast(cast(crash_date#15006 as string) as timestamp))]\n\n(2) PhotonProject\nInput [1]: [crash_date#15006]\nArguments: [year(cast(try_cast(cast(crash_date#15006 as string) as timestamp) as date)) AS _groupingexpression#15032]\n\n(3) PhotonGroupingAgg\nInput [1]: [_groupingexpression#15032]\nArguments: [_groupingexpression#15032], [partial_count(1) AS count#15038L], [count#15037L], [_groupingexpression#15032, count#15038L], false\n\n(4) PhotonShuffleExchangeSink\nInput [2]: [_groupingexpression#15032, count#15038L]\nArguments: hashpartitioning(_groupingexpression#15032, 114)\n\n(5) PhotonShuffleMapStage\nInput [2]: [_groupingexpression#15032, count#15038L]\nArguments: ENSURE_REQUIREMENTS, [id=#13782]\n\n(6) PhotonShuffleExchangeSource\nInput [2]: [_groupingexpression#15032, count#15038L]\nArguments: false\n\n(7) PhotonGroupingAgg\nInput [2]: [_groupingexpression#15032, count#15038L]\nArguments: [_groupingexpression#15032], [finalmerge_count(merge count#15038L) AS count(1)#15031L], [count(1)#15031L], [_groupingexpression#15032 AS year#15029, count(1)#15031L AS count#15030L], true\n\n(8) PhotonShuffleExchangeSink\nInput [2]: [year#15029, count#15030L]\nArguments: rangepartitioning(year#15029 ASC NULLS FIRST, 114)\n\n(9) PhotonShuffleMapStage\nInput [2]: [year#15029, count#15030L]\nArguments: ENSURE_REQUIREMENTS, [id=#13788]\n\n(10) PhotonShuffleExchangeSource\nInput [2]: [year#15029, count#15030L]\nArguments: false\n\n(11) PhotonSort\nInput [2]: [year#15029, count#15030L]\nArguments: [year#15029 ASC NULLS FIRST]\n\n(12) PhotonColumnarToRow\nInput [2]: [year#15029, count#15030L]\n\n(13) PhotonResultStage\nInput [2]: [year#15029, count#15030L]\n\n(14) AdaptiveSparkPlan\nOutput [2]: [year#15029, count#15030L]\nArguments: isFinalPlan=false\n\n\n== Photon Explanation ==\nThe query is fully supported by Photon.\n== Optimizer Statistics (table names per statistics state) ==\n  missing = \n  partial = \n  full    = crashes\n\n\nSOURCE: vehicles\nRows: 1792374\nroot\n |-- crash_unit_id: string (nullable = true)\n |-- crash_record_id: string (nullable = true)\n |-- crash_date: string (nullable = true)\n\n"
     ]
    },
    {
     "output_type": "display_data",
     "data": {
      "text/html": [
       "<style scoped>\n",
       "  .table-result-container {\n",
       "    max-height: 300px;\n",
       "    overflow: auto;\n",
       "  }\n",
       "  table, th, td {\n",
       "    border: 1px solid black;\n",
       "    border-collapse: collapse;\n",
       "  }\n",
       "  th, td {\n",
       "    padding: 5px;\n",
       "  }\n",
       "  th {\n",
       "    text-align: left;\n",
       "  }\n",
       "</style><div class='table-result-container'><table class='table-result'><thead style='background-color: white'><tr><th>crash_unit_id__missing</th><th>crash_unit_id__whitespace</th><th>crash_record_id__missing</th><th>crash_record_id__whitespace</th><th>crash_date__missing</th><th>crash_date__whitespace</th></tr></thead><tbody><tr><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td></tr></tbody></table></div>"
      ]
     },
     "metadata": {
      "application/vnd.databricks.v1+output": {
       "addedWidgets": {},
       "aggData": [],
       "aggError": "",
       "aggOverflow": false,
       "aggSchema": [],
       "aggSeriesLimitReached": false,
       "aggType": "",
       "arguments": {},
       "columnCustomDisplayInfos": {},
       "data": [
        [
         0,
         0,
         0,
         0,
         0,
         0
        ]
       ],
       "datasetInfos": [],
       "dbfsResultPath": null,
       "isJsonSchema": true,
       "metadata": {},
       "overflow": false,
       "plotOptions": {
        "customPlotOptions": {},
        "displayType": "table",
        "pivotAggregation": null,
        "pivotColumns": null,
        "xColumns": null,
        "yColumns": null
       },
       "removedWidgets": [],
       "schema": [
        {
         "metadata": "{}",
         "name": "crash_unit_id__missing",
         "type": "\"long\""
        },
        {
         "metadata": "{}",
         "name": "crash_unit_id__whitespace",
         "type": "\"long\""
        },
        {
         "metadata": "{}",
         "name": "crash_record_id__missing",
         "type": "\"long\""
        },
        {
         "metadata": "{}",
         "name": "crash_record_id__whitespace",
         "type": "\"long\""
        },
        {
         "metadata": "{}",
         "name": "crash_date__missing",
         "type": "\"long\""
        },
        {
         "metadata": "{}",
         "name": "crash_date__whitespace",
         "type": "\"long\""
        }
       ],
       "type": "table"
      }
     },
     "output_type": "display_data"
    },
    {
     "output_type": "stream",
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Exact duplicate rows: 0\nRepeated identifier groups: 0\n"
     ]
    },
    {
     "output_type": "display_data",
     "data": {
      "text/html": [
       "<style scoped>\n",
       "  .table-result-container {\n",
       "    max-height: 300px;\n",
       "    overflow: auto;\n",
       "  }\n",
       "  table, th, td {\n",
       "    border: 1px solid black;\n",
       "    border-collapse: collapse;\n",
       "  }\n",
       "  th, td {\n",
       "    padding: 5px;\n",
       "  }\n",
       "  th {\n",
       "    text-align: left;\n",
       "  }\n",
       "</style><div class='table-result-container'><table class='table-result'><thead style='background-color: white'><tr><th>_id</th><th>count</th></tr></thead><tbody></tbody></table></div>"
      ]
     },
     "metadata": {
      "application/vnd.databricks.v1+output": {
       "addedWidgets": {},
       "aggData": [],
       "aggError": "",
       "aggOverflow": false,
       "aggSchema": [],
       "aggSeriesLimitReached": false,
       "aggType": "",
       "arguments": {},
       "columnCustomDisplayInfos": {},
       "data": [],
       "datasetInfos": [],
       "dbfsResultPath": null,
       "isJsonSchema": true,
       "metadata": {},
       "overflow": false,
       "plotOptions": {
        "customPlotOptions": {},
        "displayType": "table",
        "pivotAggregation": null,
        "pivotColumns": null,
        "xColumns": null,
        "yColumns": null
       },
       "removedWidgets": [],
       "schema": [
        {
         "metadata": "{}",
         "name": "_id",
         "type": "\"string\""
        },
        {
         "metadata": "{}",
         "name": "count",
         "type": "\"long\""
        }
       ],
       "type": "table"
      }
     },
     "output_type": "display_data"
    },
    {
     "output_type": "stream",
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Nonblank invalid dates: 0\n"
     ]
    },
    {
     "output_type": "display_data",
     "data": {
      "text/html": [
       "<style scoped>\n",
       "  .table-result-container {\n",
       "    max-height: 300px;\n",
       "    overflow: auto;\n",
       "  }\n",
       "  table, th, td {\n",
       "    border: 1px solid black;\n",
       "    border-collapse: collapse;\n",
       "  }\n",
       "  th, td {\n",
       "    padding: 5px;\n",
       "  }\n",
       "  th {\n",
       "    text-align: left;\n",
       "  }\n",
       "</style><div class='table-result-container'><table class='table-result'><thead style='background-color: white'><tr><th>earliest_date</th><th>latest_date</th></tr></thead><tbody><tr><td>2018-01-01T00:00:00.000Z</td><td>2025-12-31T23:52:00.000Z</td></tr></tbody></table></div>"
      ]
     },
     "metadata": {
      "application/vnd.databricks.v1+output": {
       "addedWidgets": {},
       "aggData": [],
       "aggError": "",
       "aggOverflow": false,
       "aggSchema": [],
       "aggSeriesLimitReached": false,
       "aggType": "",
       "arguments": {},
       "columnCustomDisplayInfos": {},
       "data": [
        [
         "2018-01-01T00:00:00.000Z",
         "2025-12-31T23:52:00.000Z"
        ]
       ],
       "datasetInfos": [],
       "dbfsResultPath": null,
       "isJsonSchema": true,
       "metadata": {},
       "overflow": false,
       "plotOptions": {
        "customPlotOptions": {},
        "displayType": "table",
        "pivotAggregation": null,
        "pivotColumns": null,
        "xColumns": null,
        "yColumns": null
       },
       "removedWidgets": [],
       "schema": [
        {
         "metadata": "{}",
         "name": "earliest_date",
         "type": "\"timestamp\""
        },
        {
         "metadata": "{}",
         "name": "latest_date",
         "type": "\"timestamp\""
        }
       ],
       "type": "table"
      }
     },
     "output_type": "display_data"
    },
    {
     "output_type": "display_data",
     "data": {
      "text/html": [
       "<style scoped>\n",
       "  .table-result-container {\n",
       "    max-height: 300px;\n",
       "    overflow: auto;\n",
       "  }\n",
       "  table, th, td {\n",
       "    border: 1px solid black;\n",
       "    border-collapse: collapse;\n",
       "  }\n",
       "  th, td {\n",
       "    padding: 5px;\n",
       "  }\n",
       "  th {\n",
       "    text-align: left;\n",
       "  }\n",
       "</style><div class='table-result-container'><table class='table-result'><thead style='background-color: white'><tr><th>year</th><th>count</th></tr></thead><tbody><tr><td>2018</td><td>241884</td></tr><tr><td>2019</td><td>240202</td></tr><tr><td>2020</td><td>189605</td></tr><tr><td>2021</td><td>222458</td></tr><tr><td>2022</td><td>220602</td></tr><tr><td>2023</td><td>227436</td></tr><tr><td>2024</td><td>228316</td></tr><tr><td>2025</td><td>221871</td></tr></tbody></table></div>"
      ]
     },
     "metadata": {
      "application/vnd.databricks.v1+output": {
       "addedWidgets": {},
       "aggData": [],
       "aggError": "",
       "aggOverflow": false,
       "aggSchema": [],
       "aggSeriesLimitReached": false,
       "aggType": "",
       "arguments": {},
       "columnCustomDisplayInfos": {},
       "data": [
        [
         2018,
         241884
        ],
        [
         2019,
         240202
        ],
        [
         2020,
         189605
        ],
        [
         2021,
         222458
        ],
        [
         2022,
         220602
        ],
        [
         2023,
         227436
        ],
        [
         2024,
         228316
        ],
        [
         2025,
         221871
        ]
       ],
       "datasetInfos": [],
       "dbfsResultPath": null,
       "isJsonSchema": true,
       "metadata": {},
       "overflow": false,
       "plotOptions": {
        "customPlotOptions": {},
        "displayType": "table",
        "pivotAggregation": null,
        "pivotColumns": null,
        "xColumns": null,
        "yColumns": null
       },
       "removedWidgets": [],
       "schema": [
        {
         "metadata": "{}",
         "name": "year",
         "type": "\"integer\""
        },
        {
         "metadata": "{}",
         "name": "count",
         "type": "\"long\""
        }
       ],
       "type": "table"
      }
     },
     "output_type": "display_data"
    },
    {
     "output_type": "stream",
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Not downloaded: vehicle_year\nNot downloaded: num_passengers\nNot downloaded: vehicle_type\nNot downloaded: make\nQuery plan for yearly aggregation:\n== Physical Plan ==\nAdaptiveSparkPlan (14)\n+- == Initial Plan ==\n   PhotonResultStage (13)\n   +- PhotonColumnarToRow (12)\n      +- PhotonSort (11)\n         +- PhotonShuffleExchangeSource (10)\n            +- PhotonShuffleMapStage (9)\n               +- PhotonShuffleExchangeSink (8)\n                  +- PhotonGroupingAgg (7)\n                     +- PhotonShuffleExchangeSource (6)\n                        +- PhotonShuffleMapStage (5)\n                           +- PhotonShuffleExchangeSink (4)\n                              +- PhotonGroupingAgg (3)\n                                 +- PhotonProject (2)\n                                    +- PhotonScan parquet chicago_crashlens.raw.vehicles (1)\n\n\n(1) PhotonScan parquet chicago_crashlens.raw.vehicles\nOutput [1]: [crash_date#15542]\nLocation: PreparedDeltaFileIndex [s3://dbstorage-prod-ldqnfthp8e/uc/8db973d1-880b-45ee-8707-4cf102865ba6/53bc9498-a4bd-46f7-901e-5f4aebae5ca5/__unitystorage/catalogs/bfcae12f-d4d6-4856-8be7-354f37713f19/tables/fa259e09-242b-4eec-b6dd-b5273d3fc72b]\nReadSchema: struct<crash_date:timestamp>\nRequiredDataFilters: [isnotnull(crash_date#15542), isnotnull(try_cast(cast(crash_date#15542 as string) as timestamp))]\n\n(2) PhotonProject\nInput [1]: [crash_date#15542]\nArguments: [year(cast(try_cast(cast(crash_date#15542 as string) as timestamp) as date)) AS _groupingexpression#15585]\n\n(3) PhotonGroupingAgg\nInput [1]: [_groupingexpression#15585]\nArguments: [_groupingexpression#15585], [partial_count(1) AS count#15591L], [count#15590L], [_groupingexpression#15585, count#15591L], false\n\n(4) PhotonShuffleExchangeSink\nInput [2]: [_groupingexpression#15585, count#15591L]\nArguments: hashpartitioning(_groupingexpression#15585, 102)\n\n(5) PhotonShuffleMapStage\nInput [2]: [_groupingexpression#15585, count#15591L]\nArguments: ENSURE_REQUIREMENTS, [id=#15348]\n\n(6) PhotonShuffleExchangeSource\nInput [2]: [_groupingexpression#15585, count#15591L]\nArguments: false\n\n(7) PhotonGroupingAgg\nInput [2]: [_groupingexpression#15585, count#15591L]\nArguments: [_groupingexpression#15585], [finalmerge_count(merge count#15591L) AS count(1)#15584L], [count(1)#15584L], [_groupingexpression#15585 AS year#15550, count(1)#15584L AS count#15551L], true\n\n(8) PhotonShuffleExchangeSink\nInput [2]: [year#15550, count#15551L]\nArguments: rangepartitioning(year#15550 ASC NULLS FIRST, 102)\n\n(9) PhotonShuffleMapStage\nInput [2]: [year#15550, count#15551L]\nArguments: ENSURE_REQUIREMENTS, [id=#15354]\n\n(10) PhotonShuffleExchangeSource\nInput [2]: [year#15550, count#15551L]\nArguments: false\n\n(11) PhotonSort\nInput [2]: [year#15550, count#15551L]\nArguments: [year#15550 ASC NULLS FIRST]\n\n(12) PhotonColumnarToRow\nInput [2]: [year#15550, count#15551L]\n\n(13) PhotonResultStage\nInput [2]: [year#15550, count#15551L]\n\n(14) AdaptiveSparkPlan\nOutput [2]: [year#15550, count#15551L]\nArguments: isFinalPlan=false\n\n\n== Photon Explanation ==\nThe query is fully supported by Photon.\n== Optimizer Statistics (table names per statistics state) ==\n  missing = \n  partial = \n  full    = vehicles\n\n\nSOURCE: people\nRows: 1927665\nroot\n |-- person_id: string (nullable = true)\n |-- crash_record_id: string (nullable = true)\n |-- crash_date: string (nullable = true)\n\n"
     ]
    },
    {
     "output_type": "display_data",
     "data": {
      "text/html": [
       "<style scoped>\n",
       "  .table-result-container {\n",
       "    max-height: 300px;\n",
       "    overflow: auto;\n",
       "  }\n",
       "  table, th, td {\n",
       "    border: 1px solid black;\n",
       "    border-collapse: collapse;\n",
       "  }\n",
       "  th, td {\n",
       "    padding: 5px;\n",
       "  }\n",
       "  th {\n",
       "    text-align: left;\n",
       "  }\n",
       "</style><div class='table-result-container'><table class='table-result'><thead style='background-color: white'><tr><th>person_id__missing</th><th>person_id__whitespace</th><th>crash_record_id__missing</th><th>crash_record_id__whitespace</th><th>crash_date__missing</th><th>crash_date__whitespace</th></tr></thead><tbody><tr><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td></tr></tbody></table></div>"
      ]
     },
     "metadata": {
      "application/vnd.databricks.v1+output": {
       "addedWidgets": {},
       "aggData": [],
       "aggError": "",
       "aggOverflow": false,
       "aggSchema": [],
       "aggSeriesLimitReached": false,
       "aggType": "",
       "arguments": {},
       "columnCustomDisplayInfos": {},
       "data": [
        [
         0,
         0,
         0,
         0,
         0,
         0
        ]
       ],
       "datasetInfos": [],
       "dbfsResultPath": null,
       "isJsonSchema": true,
       "metadata": {},
       "overflow": false,
       "plotOptions": {
        "customPlotOptions": {},
        "displayType": "table",
        "pivotAggregation": null,
        "pivotColumns": null,
        "xColumns": null,
        "yColumns": null
       },
       "removedWidgets": [],
       "schema": [
        {
         "metadata": "{}",
         "name": "person_id__missing",
         "type": "\"long\""
        },
        {
         "metadata": "{}",
         "name": "person_id__whitespace",
         "type": "\"long\""
        },
        {
         "metadata": "{}",
         "name": "crash_record_id__missing",
         "type": "\"long\""
        },
        {
         "metadata": "{}",
         "name": "crash_record_id__whitespace",
         "type": "\"long\""
        },
        {
         "metadata": "{}",
         "name": "crash_date__missing",
         "type": "\"long\""
        },
        {
         "metadata": "{}",
         "name": "crash_date__whitespace",
         "type": "\"long\""
        }
       ],
       "type": "table"
      }
     },
     "output_type": "display_data"
    },
    {
     "output_type": "stream",
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Exact duplicate rows: 0\nRepeated identifier groups: 0\n"
     ]
    },
    {
     "output_type": "display_data",
     "data": {
      "text/html": [
       "<style scoped>\n",
       "  .table-result-container {\n",
       "    max-height: 300px;\n",
       "    overflow: auto;\n",
       "  }\n",
       "  table, th, td {\n",
       "    border: 1px solid black;\n",
       "    border-collapse: collapse;\n",
       "  }\n",
       "  th, td {\n",
       "    padding: 5px;\n",
       "  }\n",
       "  th {\n",
       "    text-align: left;\n",
       "  }\n",
       "</style><div class='table-result-container'><table class='table-result'><thead style='background-color: white'><tr><th>_id</th><th>count</th></tr></thead><tbody></tbody></table></div>"
      ]
     },
     "metadata": {
      "application/vnd.databricks.v1+output": {
       "addedWidgets": {},
       "aggData": [],
       "aggError": "",
       "aggOverflow": false,
       "aggSchema": [],
       "aggSeriesLimitReached": false,
       "aggType": "",
       "arguments": {},
       "columnCustomDisplayInfos": {},
       "data": [],
       "datasetInfos": [],
       "dbfsResultPath": null,
       "isJsonSchema": true,
       "metadata": {},
       "overflow": false,
       "plotOptions": {
        "customPlotOptions": {},
        "displayType": "table",
        "pivotAggregation": null,
        "pivotColumns": null,
        "xColumns": null,
        "yColumns": null
       },
       "removedWidgets": [],
       "schema": [
        {
         "metadata": "{}",
         "name": "_id",
         "type": "\"string\""
        },
        {
         "metadata": "{}",
         "name": "count",
         "type": "\"long\""
        }
       ],
       "type": "table"
      }
     },
     "output_type": "display_data"
    },
    {
     "output_type": "stream",
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Nonblank invalid dates: 0\n"
     ]
    },
    {
     "output_type": "display_data",
     "data": {
      "text/html": [
       "<style scoped>\n",
       "  .table-result-container {\n",
       "    max-height: 300px;\n",
       "    overflow: auto;\n",
       "  }\n",
       "  table, th, td {\n",
       "    border: 1px solid black;\n",
       "    border-collapse: collapse;\n",
       "  }\n",
       "  th, td {\n",
       "    padding: 5px;\n",
       "  }\n",
       "  th {\n",
       "    text-align: left;\n",
       "  }\n",
       "</style><div class='table-result-container'><table class='table-result'><thead style='background-color: white'><tr><th>earliest_date</th><th>latest_date</th></tr></thead><tbody><tr><td>2018-01-01T00:00:00.000Z</td><td>2025-12-31T23:52:00.000Z</td></tr></tbody></table></div>"
      ]
     },
     "metadata": {
      "application/vnd.databricks.v1+output": {
       "addedWidgets": {},
       "aggData": [],
       "aggError": "",
       "aggOverflow": false,
       "aggSchema": [],
       "aggSeriesLimitReached": false,
       "aggType": "",
       "arguments": {},
       "columnCustomDisplayInfos": {},
       "data": [
        [
         "2018-01-01T00:00:00.000Z",
         "2025-12-31T23:52:00.000Z"
        ]
       ],
       "datasetInfos": [],
       "dbfsResultPath": null,
       "isJsonSchema": true,
       "metadata": {},
       "overflow": false,
       "plotOptions": {
        "customPlotOptions": {},
        "displayType": "table",
        "pivotAggregation": null,
        "pivotColumns": null,
        "xColumns": null,
        "yColumns": null
       },
       "removedWidgets": [],
       "schema": [
        {
         "metadata": "{}",
         "name": "earliest_date",
         "type": "\"timestamp\""
        },
        {
         "metadata": "{}",
         "name": "latest_date",
         "type": "\"timestamp\""
        }
       ],
       "type": "table"
      }
     },
     "output_type": "display_data"
    },
    {
     "output_type": "display_data",
     "data": {
      "text/html": [
       "<style scoped>\n",
       "  .table-result-container {\n",
       "    max-height: 300px;\n",
       "    overflow: auto;\n",
       "  }\n",
       "  table, th, td {\n",
       "    border: 1px solid black;\n",
       "    border-collapse: collapse;\n",
       "  }\n",
       "  th, td {\n",
       "    padding: 5px;\n",
       "  }\n",
       "  th {\n",
       "    text-align: left;\n",
       "  }\n",
       "</style><div class='table-result-container'><table class='table-result'><thead style='background-color: white'><tr><th>year</th><th>count</th></tr></thead><tbody><tr><td>2018</td><td>265712</td></tr><tr><td>2019</td><td>264009</td></tr><tr><td>2020</td><td>199992</td></tr><tr><td>2021</td><td>233799</td></tr><tr><td>2022</td><td>233845</td></tr><tr><td>2023</td><td>245190</td></tr><tr><td>2024</td><td>246702</td></tr><tr><td>2025</td><td>238416</td></tr></tbody></table></div>"
      ]
     },
     "metadata": {
      "application/vnd.databricks.v1+output": {
       "addedWidgets": {},
       "aggData": [],
       "aggError": "",
       "aggOverflow": false,
       "aggSchema": [],
       "aggSeriesLimitReached": false,
       "aggType": "",
       "arguments": {},
       "columnCustomDisplayInfos": {},
       "data": [
        [
         2018,
         265712
        ],
        [
         2019,
         264009
        ],
        [
         2020,
         199992
        ],
        [
         2021,
         233799
        ],
        [
         2022,
         233845
        ],
        [
         2023,
         245190
        ],
        [
         2024,
         246702
        ],
        [
         2025,
         238416
        ]
       ],
       "datasetInfos": [],
       "dbfsResultPath": null,
       "isJsonSchema": true,
       "metadata": {},
       "overflow": false,
       "plotOptions": {
        "customPlotOptions": {},
        "displayType": "table",
        "pivotAggregation": null,
        "pivotColumns": null,
        "xColumns": null,
        "yColumns": null
       },
       "removedWidgets": [],
       "schema": [
        {
         "metadata": "{}",
         "name": "year",
         "type": "\"integer\""
        },
        {
         "metadata": "{}",
         "name": "count",
         "type": "\"long\""
        }
       ],
       "type": "table"
      }
     },
     "output_type": "display_data"
    },
    {
     "output_type": "stream",
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Not downloaded: age\nNot downloaded: person_type\nNot downloaded: sex\nNot downloaded: injury_classification\nQuery plan for yearly aggregation:\n== Physical Plan ==\nAdaptiveSparkPlan (14)\n+- == Initial Plan ==\n   PhotonResultStage (13)\n   +- PhotonColumnarToRow (12)\n      +- PhotonSort (11)\n         +- PhotonShuffleExchangeSource (10)\n            +- PhotonShuffleMapStage (9)\n               +- PhotonShuffleExchangeSink (8)\n                  +- PhotonGroupingAgg (7)\n                     +- PhotonShuffleExchangeSource (6)\n                        +- PhotonShuffleMapStage (5)\n                           +- PhotonShuffleExchangeSink (4)\n                              +- PhotonGroupingAgg (3)\n                                 +- PhotonProject (2)\n                                    +- PhotonScan parquet chicago_crashlens.raw.people (1)\n\n\n(1) PhotonScan parquet chicago_crashlens.raw.people\nOutput [1]: [crash_date#16096]\nLocation: PreparedDeltaFileIndex [s3://dbstorage-prod-ldqnfthp8e/uc/8db973d1-880b-45ee-8707-4cf102865ba6/53bc9498-a4bd-46f7-901e-5f4aebae5ca5/__unitystorage/catalogs/bfcae12f-d4d6-4856-8be7-354f37713f19/tables/363bbd8b-f0d3-414b-bcf4-1203a7a34e71]\nReadSchema: struct<crash_date:timestamp>\nRequiredDataFilters: [isnotnull(crash_date#16096), isnotnull(try_cast(cast(crash_date#16096 as string) as timestamp))]\n\n(2) PhotonProject\nInput [1]: [crash_date#16096]\nArguments: [year(cast(try_cast(cast(crash_date#16096 as string) as timestamp) as date)) AS _groupingexpression#16139]\n\n(3) PhotonGroupingAgg\nInput [1]: [_groupingexpression#16139]\nArguments: [_groupingexpression#16139], [partial_count(1) AS count#16145L], [count#16144L], [_groupingexpression#16139, count#16145L], false\n\n(4) PhotonShuffleExchangeSink\nInput [2]: [_groupingexpression#16139, count#16145L]\nArguments: hashpartitioning(_groupingexpression#16139, 131)\n\n(5) PhotonShuffleMapStage\nInput [2]: [_groupingexpression#16139, count#16145L]\nArguments: ENSURE_REQUIREMENTS, [id=#16922]\n\n(6) PhotonShuffleExchangeSource\nInput [2]: [_groupingexpression#16139, count#16145L]\nArguments: false\n\n(7) PhotonGroupingAgg\nInput [2]: [_groupingexpression#16139, count#16145L]\nArguments: [_groupingexpression#16139], [finalmerge_count(merge count#16145L) AS count(1)#16138L], [count(1)#16138L], [_groupingexpression#16139 AS year#16104, count(1)#16138L AS count#16105L], true\n\n(8) PhotonShuffleExchangeSink\nInput [2]: [year#16104, count#16105L]\nArguments: rangepartitioning(year#16104 ASC NULLS FIRST, 131)\n\n(9) PhotonShuffleMapStage\nInput [2]: [year#16104, count#16105L]\nArguments: ENSURE_REQUIREMENTS, [id=#16928]\n\n(10) PhotonShuffleExchangeSource\nInput [2]: [year#16104, count#16105L]\nArguments: false\n\n(11) PhotonSort\nInput [2]: [year#16104, count#16105L]\nArguments: [year#16104 ASC NULLS FIRST]\n\n(12) PhotonColumnarToRow\nInput [2]: [year#16104, count#16105L]\n\n(13) PhotonResultStage\nInput [2]: [year#16104, count#16105L]\n\n(14) AdaptiveSparkPlan\nOutput [2]: [year#16104, count#16105L]\nArguments: isFinalPlan=false\n\n\n== Photon Explanation ==\nThe query is fully supported by Photon.\n== Optimizer Statistics (table names per statistics state) ==\n  missing = \n  partial = \n  full    = people\n\n"
     ]
    }
   ],
   "source": [
    "for name, identifier in SOURCES.items():\n",
    "    profile_source(name, identifier)"
   ]
  }
 ],
 "metadata": {
  "application/vnd.databricks.v1+notebook": {
   "computePreferences": null,
   "dashboards": [],
   "environmentMetadata": {
    "base_environment": "",
    "environment_version": "6"
   },
   "inputWidgetPreferences": null,
   "language": "python",
   "notebookMetadata": {
    "pythonIndentUnit": 4
   },
   "notebookName": "spark_eda",
   "widgets": {}
  },
  "language_info": {
   "name": "python"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 0
}