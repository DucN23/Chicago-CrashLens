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
     "nuid": "3ed3b9b1-fb5e-4461-8af4-3c92965dce1c",
     "showTitle": false,
     "tableResultSettingsMap": {},
     "title": ""
    }
   },
   "source": [
    "# Chicago CrashLens: Cleaning and Feature Preparation\n",
    "Cleaning rules are explicit project choices, not inferred findings."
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
     "finishTime": 1796125077394,
     "inputWidgets": {},
     "nuid": "075a8394-9e00-4bc7-9b80-8e15c9db9636",
     "showTitle": false,
     "startTime": 1796125076156,
     "submitTime": 1796125073907,
     "tableResultSettingsMap": {},
     "title": ""
    }
   },
   "outputs": [],
   "source": [
    "from pyspark.sql import functions as F\n",
    "\n",
    "DB = \"chicago_crashlens.duc_spark\"\n",
    "\n",
    "START = \"2018-01-01\"\n",
    "END = \"2026-01-01\"\n",
    "\n",
    "spark.sql(f\"CREATE SCHEMA IF NOT EXISTS {DB}\")\n",
    "\n",
    "QUALITY = []\n",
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
    "    ])\n",
    "\n",
    "def record(name, stage, df):\n",
    "    count = df.count()\n",
    "    QUALITY.append((name, stage, count))\n",
    "    print(name, stage, count)\n",
    "    return df\n",
    "\n",
    "def clean_base(name, identifier):\n",
    "    df = record(name, \"raw\", read_source(name))\n",
    "\n",
    "    for column in df.columns:\n",
    "        df = df.withColumn(\n",
    "            column,\n",
    "            F.when(\n",
    "                F.trim(F.col(column)) == \"\", None\n",
    "            ).otherwise(F.trim(F.col(column)))\n",
    "        )\n",
    "\n",
    "    df = record(name, \"exact_duplicates_removed\", df.dropDuplicates())\n",
    "\n",
    "    df = df.withColumn(\n",
    "        \"crash_date\", F.expr(\"try_cast(crash_date as timestamp)\")\n",
    "    )\n",
    "\n",
    "    valid = (\n",
    "        F.col(identifier).isNotNull()\n",
    "        & F.col(\"crash_record_id\").isNotNull()\n",
    "        & F.col(\"crash_date\").isNotNull()\n",
    "        & (F.col(\"crash_date\") >= F.lit(START).cast(\"timestamp\"))\n",
    "        & (F.col(\"crash_date\") < F.lit(END).cast(\"timestamp\"))\n",
    "    )\n",
    "\n",
    "    df = record(name, \"valid_ids_dates_window\", df.filter(valid))\n",
    "\n",
    "    conflicts = (\n",
    "        df.groupBy(identifier).count()\n",
    "        .filter(F.col(\"count\") > 1)\n",
    "        .select(identifier)\n",
    "    )\n",
    "\n",
    "    # Preserve conflicting records for inspection.\n",
    "    (\n",
    "        df.join(conflicts, identifier, \"inner\")\n",
    "        .write.format(\"delta\").mode(\"overwrite\")\n",
    "        .option(\"overwriteSchema\", True)\n",
    "        .saveAsTable(f\"{DB}.{name}_conflicts\")\n",
    "    )\n",
    "\n",
    "    df = df.join(conflicts, identifier, \"left_anti\")\n",
    "    return record(name, \"conflicting_ids_excluded\", df)\n",
    "\n",
    "def numeric(df, column):\n",
    "    if column in df.columns:\n",
    "        df = df.withColumn(\n",
    "            column, F.expr(f\"try_cast(`{column}` as double)\")\n",
    "        )\n",
    "        df = df.withColumn(\n",
    "            column,\n",
    "            F.when(\n",
    "                F.isnan(column)\n",
    "                | (F.abs(F.col(column)) == float(\"inf\")),\n",
    "                None\n",
    "            ).otherwise(F.col(column))\n",
    "        )\n",
    "    return df\n",
    "\n",
    "def categories(df, columns):\n",
    "    for column in columns:\n",
    "        if column in df.columns:\n",
    "            df = df.withColumn(\n",
    "                column,\n",
    "                F.coalesce(\n",
    "                    F.upper(F.trim(F.col(column))),\n",
    "                    F.lit(\"UNKNOWN\")\n",
    "                )\n",
    "            )\n",
    "    return df\n",
    "\n",
    "def save(df, name):\n",
    "    (\n",
    "        df.write.format(\"delta\").mode(\"overwrite\")\n",
    "        .option(\"overwriteSchema\", True)\n",
    "        .saveAsTable(f\"{DB}.{name}\")\n",
    "    )"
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
     "finishTime": 1796125107871,
     "inputWidgets": {},
     "nuid": "d0825ee0-5d57-4ac6-bf85-32574555d385",
     "showTitle": false,
     "startTime": 1796125077442,
     "submitTime": 1796125073920,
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
      "crashes raw 877922\ncrashes exact_duplicates_removed 877922\ncrashes valid_ids_dates_window 877922\ncrashes conflicting_ids_excluded 877922\ncrashes valid_injury_target 875935\n"
     ]
    }
   ],
   "source": [
    "crashes = clean_base(\"crashes\", \"crash_record_id\")\n",
    "\n",
    "for column in [\n",
    "    \"posted_speed_limit\", \"injuries_total\", \"latitude\", \"longitude\"\n",
    "]:\n",
    "    crashes = numeric(crashes, column)\n",
    "\n",
    "# Unknown or invalid outcomes must not become \"no injury\".\n",
    "crashes = crashes.filter(\n",
    "    F.col(\"injuries_total\").isNotNull()\n",
    "    & (F.col(\"injuries_total\") >= 0)\n",
    "    & (F.col(\"injuries_total\") == F.floor(\"injuries_total\"))\n",
    ")\n",
    "crashes = record(\"crashes\", \"valid_injury_target\", crashes)\n",
    "\n",
    "# Retain the existing local pipeline's speed-limit rule.\n",
    "crashes = crashes.withColumn(\n",
    "    \"posted_speed_limit\",\n",
    "    F.when(\n",
    "        F.col(\"posted_speed_limit\").between(1, 100),\n",
    "        F.col(\"posted_speed_limit\")\n",
    "    )\n",
    ")\n",
    "\n",
    "valid_location = (\n",
    "    F.col(\"latitude\").between(41.60, 42.10)\n",
    "    & F.col(\"longitude\").between(-88.0, -87.40)\n",
    ")\n",
    "\n",
    "# These bounds are a coarse geographic sanity check, not a city polygon.\n",
    "crashes = crashes.withColumn(\n",
    "    \"valid_location\",\n",
    "    F.coalesce(valid_location, F.lit(False))\n",
    ")\n",
    "\n",
    "for column in [\"latitude\", \"longitude\"]:\n",
    "    crashes = crashes.withColumn(\n",
    "        column,\n",
    "        F.when(F.col(\"valid_location\"), F.col(column))\n",
    "    )\n",
    "\n",
    "crashes = categories(crashes, [\n",
    "    \"weather_condition\", \"lighting_condition\",\n",
    "    \"roadway_surface_cond\", \"intersection_related_i\"\n",
    "])\n",
    "\n",
    "crashes = (\n",
    "    crashes\n",
    "    .withColumn(\n",
    "        \"injury_crash\",\n",
    "        (F.col(\"injuries_total\") > 0).cast(\"double\")\n",
    "    )\n",
    "    .withColumn(\"hour\", F.hour(\"crash_date\").cast(\"string\"))\n",
    "    .withColumn(\"day_of_week\", F.dayofweek(\"crash_date\").cast(\"string\"))\n",
    "    .withColumn(\"month\", F.month(\"crash_date\").cast(\"string\"))\n",
    "    .withColumn(\"year\", F.year(\"crash_date\"))\n",
    ")\n",
    "\n",
    "save(crashes, \"crashes_clean\")"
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
     "finishTime": 1796125126764,
     "inputWidgets": {},
     "nuid": "4d5ec29d-0db7-4443-a567-c808ba754053",
     "showTitle": false,
     "startTime": 1796125107944,
     "submitTime": 1796125073934,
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
      "vehicles raw 1792374\nvehicles exact_duplicates_removed 1792374\nvehicles valid_ids_dates_window 1792374\nvehicles conflicting_ids_excluded 1792374\n"
     ]
    }
   ],
   "source": [
    "vehicles = clean_base(\"vehicles\", \"crash_unit_id\")\n",
    "\n",
    "for column in [\"vehicle_year\", \"num_passengers\"]:\n",
    "    vehicles = numeric(vehicles, column)\n",
    "\n",
    "if \"vehicle_year\" in vehicles.columns:\n",
    "    vehicles = vehicles.withColumn(\n",
    "        \"vehicle_year\",\n",
    "        F.when(\n",
    "            (F.col(\"vehicle_year\") >= 1886)\n",
    "            & (F.col(\"vehicle_year\") <= F.year(\"crash_date\") + 1)\n",
    "            & (F.col(\"vehicle_year\") == F.floor(\"vehicle_year\")),\n",
    "            F.col(\"vehicle_year\")\n",
    "        )\n",
    "    )\n",
    "\n",
    "if \"num_passengers\" in vehicles.columns:\n",
    "    vehicles = vehicles.withColumn(\n",
    "        \"num_passengers\",\n",
    "        F.when(\n",
    "            (F.col(\"num_passengers\") >= 0)\n",
    "            & (F.col(\"num_passengers\") == F.floor(\"num_passengers\")),\n",
    "            F.col(\"num_passengers\")\n",
    "        )\n",
    "    )\n",
    "\n",
    "vehicles = categories(vehicles, [\"vehicle_type\", \"make\"])\n",
    "save(vehicles, \"vehicles_clean\")"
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
     "finishTime": 1796125145685,
     "inputWidgets": {},
     "nuid": "6b78d606-7268-496f-99d3-0c44eedbd16f",
     "showTitle": false,
     "startTime": 1796125126789,
     "submitTime": 1796125073949,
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
      "people raw 1927665\npeople exact_duplicates_removed 1927665\npeople valid_ids_dates_window 1927665\npeople conflicting_ids_excluded 1927665\n"
     ]
    }
   ],
   "source": [
    "people = clean_base(\"people\", \"person_id\")\n",
    "people = numeric(people, \"age\")\n",
    "\n",
    "if \"age\" in people.columns:\n",
    "    people = people.withColumn(\n",
    "        \"age\",\n",
    "        F.when(\n",
    "            F.col(\"age\").between(0, 120)\n",
    "            & (F.col(\"age\") == F.floor(\"age\")),\n",
    "            F.col(\"age\")\n",
    "        )\n",
    "    )\n",
    "\n",
    "people = categories(\n",
    "    people, [\"person_type\", \"sex\", \"injury_classification\"]\n",
    ")\n",
    "save(people, \"people_clean\")"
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
     "finishTime": 1796125168002,
     "inputWidgets": {},
     "nuid": "e262258f-2958-4631-801f-7e2482f116cb",
     "showTitle": false,
     "startTime": 1796125145715,
     "submitTime": 1796125073962,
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
      "Unmatched crash records:\n"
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
       "</style><div class='table-result-container'><table class='table-result'><thead style='background-color: white'><tr><th>without_vehicle_match</th><th>without_person_match</th></tr></thead><tbody><tr><td>0</td><td>0</td></tr></tbody></table></div>"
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
         "name": "without_vehicle_match",
         "type": "\"long\""
        },
        {
         "metadata": "{}",
         "name": "without_person_match",
         "type": "\"long\""
        }
       ],
       "type": "table"
      }
     },
     "output_type": "display_data"
    }
   ],
   "source": [
    "# Aggregate before joining to avoid multiplying crash rows.\n",
    "vehicle_counts = vehicles.groupBy(\"crash_record_id\").agg(\n",
    "    F.count(\"*\").alias(\"vehicle_records\")\n",
    ")\n",
    "\n",
    "person_counts = people.groupBy(\"crash_record_id\").agg(\n",
    "    F.count(\"*\").alias(\"person_records\")\n",
    ")\n",
    "\n",
    "integrated = (\n",
    "    crashes\n",
    "    .join(vehicle_counts, \"crash_record_id\", \"left\")\n",
    "    .join(person_counts, \"crash_record_id\", \"left\")\n",
    ")\n",
    "\n",
    "# An unmatched record count remains null, not zero.\n",
    "save(integrated, \"crashes_integrated\")\n",
    "\n",
    "print(\"Unmatched crash records:\")\n",
    "display(integrated.agg(\n",
    "    F.sum(\n",
    "        F.col(\"vehicle_records\").isNull().cast(\"long\")\n",
    "    ).alias(\"without_vehicle_match\"),\n",
    "    F.sum(\n",
    "        F.col(\"person_records\").isNull().cast(\"long\")\n",
    "    ).alias(\"without_person_match\")\n",
    "))"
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
     "finishTime": 1796125177942,
     "inputWidgets": {},
     "nuid": "071c92f3-fffc-4ed8-ba30-f198b9952fb8",
     "showTitle": false,
     "startTime": 1796125168270,
     "submitTime": 1796125073975,
     "tableResultSettingsMap": {},
     "title": ""
    }
   },
   "outputs": [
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
       "</style><div class='table-result-container'><table class='table-result'><thead style='background-color: white'><tr><th>source</th><th>stage</th><th>rows</th></tr></thead><tbody><tr><td>crashes</td><td>conflicting_ids_excluded</td><td>877922</td></tr><tr><td>crashes</td><td>exact_duplicates_removed</td><td>877922</td></tr><tr><td>crashes</td><td>raw</td><td>877922</td></tr><tr><td>crashes</td><td>valid_ids_dates_window</td><td>877922</td></tr><tr><td>crashes</td><td>valid_injury_target</td><td>875935</td></tr><tr><td>people</td><td>conflicting_ids_excluded</td><td>1927665</td></tr><tr><td>people</td><td>exact_duplicates_removed</td><td>1927665</td></tr><tr><td>people</td><td>raw</td><td>1927665</td></tr><tr><td>people</td><td>valid_ids_dates_window</td><td>1927665</td></tr><tr><td>vehicles</td><td>conflicting_ids_excluded</td><td>1792374</td></tr><tr><td>vehicles</td><td>exact_duplicates_removed</td><td>1792374</td></tr><tr><td>vehicles</td><td>raw</td><td>1792374</td></tr><tr><td>vehicles</td><td>valid_ids_dates_window</td><td>1792374</td></tr></tbody></table></div>"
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
         "crashes",
         "conflicting_ids_excluded",
         877922
        ],
        [
         "crashes",
         "exact_duplicates_removed",
         877922
        ],
        [
         "crashes",
         "raw",
         877922
        ],
        [
         "crashes",
         "valid_ids_dates_window",
         877922
        ],
        [
         "crashes",
         "valid_injury_target",
         875935
        ],
        [
         "people",
         "conflicting_ids_excluded",
         1927665
        ],
        [
         "people",
         "exact_duplicates_removed",
         1927665
        ],
        [
         "people",
         "raw",
         1927665
        ],
        [
         "people",
         "valid_ids_dates_window",
         1927665
        ],
        [
         "vehicles",
         "conflicting_ids_excluded",
         1792374
        ],
        [
         "vehicles",
         "exact_duplicates_removed",
         1792374
        ],
        [
         "vehicles",
         "raw",
         1792374
        ],
        [
         "vehicles",
         "valid_ids_dates_window",
         1792374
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
         "name": "source",
         "type": "\"string\""
        },
        {
         "metadata": "{}",
         "name": "stage",
         "type": "\"string\""
        },
        {
         "metadata": "{}",
         "name": "rows",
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
       "</style><div class='table-result-container'><table class='table-result'><thead style='background-color: white'><tr><th>summary</th><th>posted_speed_limit</th><th>latitude</th><th>longitude</th></tr></thead><tbody><tr><td>count</td><td>871691</td><td>868821</td><td>868821</td></tr><tr><td>mean</td><td>28.623021231147277</td><td>41.85793477713448</td><td>-87.67969565056845</td></tr><tr><td>stddev</td><td>5.49500887709332</td><td>0.08648578086901473</td><td>0.05930306630254079</td></tr><tr><td>min</td><td>1.0</td><td>41.6446127175</td><td>-87.9396778197</td></tr><tr><td>25%</td><td>30.0</td><td>41.7841764848</td><td>-87.7223821782</td></tr><tr><td>50%</td><td>30.0</td><td>41.8749523027</td><td>-87.675305838</td></tr><tr><td>75%</td><td>30.0</td><td>41.925064062</td><td>-87.6344738282</td></tr><tr><td>max</td><td>70.0</td><td>42.0227798611</td><td>-87.5245873348</td></tr></tbody></table></div>"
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
         "871691",
         "868821",
         "868821"
        ],
        [
         "mean",
         "28.623021231147277",
         "41.85793477713448",
         "-87.67969565056845"
        ],
        [
         "stddev",
         "5.49500887709332",
         "0.08648578086901473",
         "0.05930306630254079"
        ],
        [
         "min",
         "1.0",
         "41.6446127175",
         "-87.9396778197"
        ],
        [
         "25%",
         "30.0",
         "41.7841764848",
         "-87.7223821782"
        ],
        [
         "50%",
         "30.0",
         "41.8749523027",
         "-87.675305838"
        ],
        [
         "75%",
         "30.0",
         "41.925064062",
         "-87.6344738282"
        ],
        [
         "max",
         "70.0",
         "42.0227798611",
         "-87.5245873348"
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
         "name": "posted_speed_limit",
         "type": "\"string\""
        },
        {
         "metadata": "{}",
         "name": "latitude",
         "type": "\"string\""
        },
        {
         "metadata": "{}",
         "name": "longitude",
         "type": "\"string\""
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
       "</style><div class='table-result-container'><table class='table-result'><thead style='background-color: white'><tr><th>missing_speed</th><th>missing_latitude</th><th>missing_longitude</th></tr></thead><tbody><tr><td>4244</td><td>7114</td><td>7114</td></tr></tbody></table></div>"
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
         4244,
         7114,
         7114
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
         "name": "missing_speed",
         "type": "\"long\""
        },
        {
         "metadata": "{}",
         "name": "missing_latitude",
         "type": "\"long\""
        },
        {
         "metadata": "{}",
         "name": "missing_longitude",
         "type": "\"long\""
        }
       ],
       "type": "table"
      }
     },
     "output_type": "display_data"
    }
   ],
   "source": [
    "quality = spark.createDataFrame(\n",
    "    QUALITY, [\"source\", \"stage\", \"rows\"]\n",
    ")\n",
    "save(quality, \"cleaning_counts\")\n",
    "display(quality.orderBy(\"source\", \"stage\"))\n",
    "\n",
    "# Check numeric scales and remaining missingness after cleaning.\n",
    "display(crashes.select(\n",
    "    \"posted_speed_limit\", \"latitude\", \"longitude\"\n",
    ").summary())\n",
    "\n",
    "display(crashes.agg(\n",
    "    F.sum(F.col(\"posted_speed_limit\").isNull().cast(\"long\"))\n",
    "        .alias(\"missing_speed\"),\n",
    "    F.sum(F.col(\"latitude\").isNull().cast(\"long\"))\n",
    "        .alias(\"missing_latitude\"),\n",
    "    F.sum(F.col(\"longitude\").isNull().cast(\"long\"))\n",
    "        .alias(\"missing_longitude\")\n",
    "))"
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
   "notebookName": "spark_cleaning",
   "widgets": {}
  },
  "language_info": {
   "name": "python"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 0
}