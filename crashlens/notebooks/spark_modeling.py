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
     "nuid": "b20158b3-7dec-4c8b-bcbc-4f5a0dea3705",
     "showTitle": false,
     "tableResultSettingsMap": {},
     "title": ""
    }
   },
   "source": [
    "# Chicago CrashLens: Spark Classification\n",
    "Question: Which conditions are associated with injury outcomes\n",
    "among reported crashes?\n",
    "Train: 2018–2024. Test: 2025.\n",
    "Hyperparameters are fixed in advance; the test set is not used for tuning."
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
     "finishTime": 1796125225311,
     "inputWidgets": {},
     "nuid": "64544a53-78c4-4535-a06f-0717db23cc72",
     "showTitle": false,
     "startTime": 1796125211909,
     "submitTime": 1796125209869,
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
      "Training classes: {1.0: 114642, 0.0: 652388}\nTest classes: {1.0: 17903, 0.0: 91002}\n"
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
       "</style><div class='table-result-container'><table class='table-result'><thead style='background-color: white'><tr><th>injury_crash</th><th>class_weight</th><th>count</th></tr></thead><tbody><tr><td>0.0</td><td>0.5878633573885479</td><td>652388</td></tr><tr><td>1.0</td><td>3.3453271924774515</td><td>114642</td></tr></tbody></table></div>"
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
         0.5878633573885479,
         652388
        ],
        [
         1.0,
         3.3453271924774515,
         114642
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
         "name": "injury_crash",
         "type": "\"double\""
        },
        {
         "metadata": "{}",
         "name": "class_weight",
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
    }
   ],
   "source": [
    "from pyspark.sql import functions as F\n",
    "from pyspark.ml import Pipeline\n",
    "from pyspark.ml.feature import (\n",
    "    Imputer, StringIndexer, OneHotEncoder, VectorAssembler\n",
    ")\n",
    "from pyspark.ml.classification import (\n",
    "    LogisticRegression, RandomForestClassifier\n",
    ")\n",
    "from pyspark.ml.evaluation import BinaryClassificationEvaluator\n",
    "import matplotlib.pyplot as plt\n",
    "\n",
    "DB = \"chicago_crashlens.duc_spark\"\n",
    "\n",
    "data = spark.table(f\"{DB}.crashes_clean\")\n",
    "\n",
    "categorical = [\n",
    "    \"hour\", \"day_of_week\", \"month\",\n",
    "    \"weather_condition\", \"lighting_condition\",\n",
    "    \"roadway_surface_cond\", \"intersection_related_i\"\n",
    "]\n",
    "\n",
    "numeric = [\"posted_speed_limit\", \"latitude\", \"longitude\"]\n",
    "label = \"injury_crash\"\n",
    "\n",
    "# Explicit allowlist excludes injury/severity fields and identifiers.\n",
    "data = data.select(\n",
    "    \"crash_date\", label, *categorical, *numeric\n",
    ")\n",
    "\n",
    "train = data.filter(\n",
    "    F.col(\"crash_date\") < F.lit(\"2025-01-01\").cast(\"timestamp\")\n",
    ")\n",
    "\n",
    "test = data.filter(\n",
    "    (F.col(\"crash_date\") >= F.lit(\"2025-01-01\").cast(\"timestamp\"))\n",
    "    & (F.col(\"crash_date\") < F.lit(\"2026-01-01\").cast(\"timestamp\"))\n",
    ")\n",
    "\n",
    "train_counts = {\n",
    "    float(row[label]): row[\"count\"]\n",
    "    for row in train.groupBy(label).count().collect()\n",
    "}\n",
    "\n",
    "test_counts = {\n",
    "    float(row[label]): row[\"count\"]\n",
    "    for row in test.groupBy(label).count().collect()\n",
    "}\n",
    "\n",
    "print(\"Training classes:\", train_counts)\n",
    "print(\"Test classes:\", test_counts)\n",
    "\n",
    "if set(train_counts) != {0.0, 1.0}:\n",
    "    raise ValueError(\"Training needs both injury and non-injury records\")\n",
    "\n",
    "if set(test_counts) != {0.0, 1.0}:\n",
    "    raise ValueError(\"Test data needs both classes for AUC evaluation\")\n",
    "\n",
    "# Imputer cannot learn from an entirely missing training column.\n",
    "for column in numeric:\n",
    "    if train.filter(F.col(column).isNotNull()).limit(1).count() == 0:\n",
    "        raise ValueError(f\"No valid training values for {column}\")\n",
    "\n",
    "# Balanced weights derived only from training data.\n",
    "total_train = sum(train_counts.values())\n",
    "\n",
    "train = train.withColumn(\n",
    "    \"class_weight\",\n",
    "    F.when(\n",
    "        F.col(label) == 1,\n",
    "        F.lit(total_train / (2 * train_counts[1.0]))\n",
    "    ).otherwise(\n",
    "        F.lit(total_train / (2 * train_counts[0.0]))\n",
    "    )\n",
    ")\n",
    "\n",
    "display(train.groupBy(label, \"class_weight\").count())"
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
     "finishTime": 1796125225885,
     "inputWidgets": {},
     "nuid": "099fddac-a1f8-42d9-b9d7-b3efdb60f5d9",
     "showTitle": false,
     "startTime": 1796125225651,
     "submitTime": 1796125209883,
     "tableResultSettingsMap": {},
     "title": ""
    }
   },
   "outputs": [],
   "source": [
    "def build_pipeline(classifier):\n",
    "    indexed = [f\"{c}_index\" for c in categorical]\n",
    "    encoded = [f\"{c}_encoded\" for c in categorical]\n",
    "    imputed = [f\"{c}_imputed\" for c in numeric]\n",
    "\n",
    "    indexer = StringIndexer(\n",
    "        inputCols=categorical,\n",
    "        outputCols=indexed,\n",
    "        handleInvalid=\"keep\"\n",
    "    )\n",
    "\n",
    "    encoder = OneHotEncoder(\n",
    "        inputCols=indexed,\n",
    "        outputCols=encoded,\n",
    "        handleInvalid=\"keep\"\n",
    "    )\n",
    "\n",
    "    imputer = Imputer(\n",
    "        inputCols=numeric,\n",
    "        outputCols=imputed,\n",
    "        strategy=\"median\"\n",
    "    )\n",
    "\n",
    "    assembler = VectorAssembler(\n",
    "        inputCols=encoded + imputed,\n",
    "        outputCol=\"features\"\n",
    "    )\n",
    "\n",
    "    return Pipeline(stages=[\n",
    "        indexer, encoder, imputer, assembler, classifier\n",
    "    ])\n",
    "\n",
    "models = {\n",
    "    \"logistic_regression\": LogisticRegression(\n",
    "        labelCol=label,\n",
    "        weightCol=\"class_weight\",\n",
    "        maxIter=50,\n",
    "        regParam=0.1,\n",
    "        standardization=True\n",
    "    ),\n",
    "    \"random_forest\": RandomForestClassifier(\n",
    "        labelCol=label,\n",
    "        weightCol=\"class_weight\",\n",
    "        numTrees=50,\n",
    "        maxDepth=8,\n",
    "        maxBins=64,\n",
    "        seed=42\n",
    "    )\n",
    "}"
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
     "finishTime": 1796125226221,
     "inputWidgets": {},
     "nuid": "18865ef0-867b-4c3e-8ae6-d845a005ac0e",
     "showTitle": false,
     "startTime": 1796125225950,
     "submitTime": 1796125209895,
     "tableResultSettingsMap": {},
     "title": ""
    }
   },
   "outputs": [],
   "source": [
    "def safe_divide(a, b):\n",
    "    return float(a / b) if b else 0.0\n",
    "\n",
    "def evaluate(name, predictions, has_scores=True):\n",
    "    counts = {\n",
    "        (int(row[label]), int(row[\"prediction\"])): row[\"count\"]\n",
    "        for row in predictions.groupBy(label, \"prediction\")\n",
    "        .count().collect()\n",
    "    }\n",
    "\n",
    "    tn = counts.get((0, 0), 0)\n",
    "    fp = counts.get((0, 1), 0)\n",
    "    fn = counts.get((1, 0), 0)\n",
    "    tp = counts.get((1, 1), 0)\n",
    "\n",
    "    precision = safe_divide(tp, tp + fp)\n",
    "    recall = safe_divide(tp, tp + fn)\n",
    "    specificity = safe_divide(tn, tn + fp)\n",
    "    f1 = safe_divide(2 * precision * recall, precision + recall)\n",
    "    accuracy = safe_divide(tp + tn, tp + tn + fp + fn)\n",
    "\n",
    "    roc_auc = None\n",
    "    pr_auc = None\n",
    "\n",
    "    if has_scores:\n",
    "        evaluator = BinaryClassificationEvaluator(\n",
    "            labelCol=label,\n",
    "            rawPredictionCol=\"rawPrediction\"\n",
    "        )\n",
    "        roc_auc = evaluator.evaluate(\n",
    "            predictions, {evaluator.metricName: \"areaUnderROC\"}\n",
    "        )\n",
    "        pr_auc = evaluator.evaluate(\n",
    "            predictions, {evaluator.metricName: \"areaUnderPR\"}\n",
    "        )\n",
    "\n",
    "    matrix = [[tn, fp], [fn, tp]]\n",
    "\n",
    "    fig, ax = plt.subplots(figsize=(5, 4))\n",
    "    ax.imshow(matrix, cmap=\"Blues\")\n",
    "    ax.set_xticks([0, 1], [\"No injury\", \"Injury\"])\n",
    "    ax.set_yticks([0, 1], [\"No injury\", \"Injury\"])\n",
    "    ax.set_xlabel(\"Predicted\")\n",
    "    ax.set_ylabel(\"Actual\")\n",
    "    ax.set_title(f\"{name}: 2025 confusion matrix\")\n",
    "\n",
    "    for i in range(2):\n",
    "        for j in range(2):\n",
    "            ax.text(j, i, str(matrix[i][j]), ha=\"center\", va=\"center\")\n",
    "\n",
    "    plt.tight_layout()\n",
    "    plt.show()\n",
    "    plt.close(fig)\n",
    "\n",
    "    return (\n",
    "        name, accuracy, precision, recall, f1,\n",
    "        (recall + specificity) / 2,\n",
    "        roc_auc, pr_auc, tn, fp, fn, tp\n",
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
     "finishTime": 1796125286204,
     "inputWidgets": {},
     "nuid": "3a4c2df4-0075-4d57-9d43-5ef4e80735ff",
     "showTitle": false,
     "startTime": 1796125226328,
     "submitTime": 1796125209907,
     "tableResultSettingsMap": {},
     "title": ""
    }
   },
   "outputs": [
    {
     "output_type": "display_data",
     "data": {
      "image/png": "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",
      "text/plain": [
       "<Figure size 500x400 with 1 Axes>"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    },
    {
     "output_type": "display_data",
     "data": {
      "image/png": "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",
      "text/plain": [
       "<Figure size 500x400 with 1 Axes>"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    },
    {
     "output_type": "display_data",
     "data": {
      "image/png": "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",
      "text/plain": [
       "<Figure size 500x400 with 1 Axes>"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    }
   ],
   "source": [
    "results = []\n",
    "\n",
    "# The majority class is determined using training data only.\n",
    "majority = max(train_counts, key=train_counts.get)\n",
    "baseline = test.withColumn(\"prediction\", F.lit(majority))\n",
    "\n",
    "results.append(evaluate(\n",
    "    \"majority_baseline\", baseline, has_scores=False\n",
    "))\n",
    "\n",
    "for name, classifier in models.items():\n",
    "    pipeline = build_pipeline(classifier)\n",
    "\n",
    "    # All preprocessing is fitted using training data only.\n",
    "    fitted = pipeline.fit(train)\n",
    "    predictions = fitted.transform(test)\n",
    "\n",
    "    results.append(evaluate(name, predictions))\n",
    "\n",
    "    # Save compact predictions as Delta output.\n",
    "    (\n",
    "        predictions.select(\n",
    "            \"crash_date\", label, \"prediction\", \"probability\"\n",
    "        )\n",
    "        .write.format(\"delta\").mode(\"overwrite\")\n",
    "        .option(\"overwriteSchema\", True)\n",
    "        .saveAsTable(f\"{DB}.{name}_predictions\")\n",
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
     "finishTime": 1796125289902,
     "inputWidgets": {},
     "nuid": "271ad57f-59c9-462e-8494-b1b186fbba48",
     "showTitle": false,
     "startTime": 1796125286243,
     "submitTime": 1796125209921,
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
       "</style><div class='table-result-container'><table class='table-result'><thead style='background-color: white'><tr><th>model</th><th>accuracy</th><th>precision_injury</th><th>recall_injury</th><th>f1_injury</th><th>balanced_accuracy</th><th>roc_auc</th><th>pr_auc</th><th>tn</th><th>fp</th><th>fn</th><th>tp</th></tr></thead><tbody><tr><td>majority_baseline</td><td>0.8356090170331941</td><td>0.0</td><td>0.0</td><td>0.0</td><td>0.5</td><td>null</td><td>null</td><td>91002</td><td>0</td><td>17903</td><td>0</td></tr><tr><td>logistic_regression</td><td>0.7030714843211974</td><td>0.2762170542635659</td><td>0.4975702396246439</td><td>0.35523298705959766</td><td>0.6205351912393235</td><td>0.6689440223907063</td><td>0.27635985479602476</td><td>67660</td><td>23342</td><td>8995</td><td>8908</td></tr><tr><td>random_forest</td><td>0.7330701069739681</td><td>0.2914659197012138</td><td>0.43590459699491707</td><td>0.34934419624871305</td><td>0.6137183256177416</td><td>0.6675614911941495</td><td>0.2781794717901225</td><td>72031</td><td>18971</td><td>10099</td><td>7804</td></tr></tbody></table></div>"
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
         "majority_baseline",
         0.8356090170331941,
         0.0,
         0.0,
         0.0,
         0.5,
         null,
         null,
         91002,
         0,
         17903,
         0
        ],
        [
         "logistic_regression",
         0.7030714843211974,
         0.2762170542635659,
         0.4975702396246439,
         0.35523298705959766,
         0.6205351912393235,
         0.6689440223907063,
         0.27635985479602476,
         67660,
         23342,
         8995,
         8908
        ],
        [
         "random_forest",
         0.7330701069739681,
         0.2914659197012138,
         0.43590459699491707,
         0.34934419624871305,
         0.6137183256177416,
         0.6675614911941495,
         0.2781794717901225,
         72031,
         18971,
         10099,
         7804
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
         "name": "model",
         "type": "\"string\""
        },
        {
         "metadata": "{}",
         "name": "accuracy",
         "type": "\"double\""
        },
        {
         "metadata": "{}",
         "name": "precision_injury",
         "type": "\"double\""
        },
        {
         "metadata": "{}",
         "name": "recall_injury",
         "type": "\"double\""
        },
        {
         "metadata": "{}",
         "name": "f1_injury",
         "type": "\"double\""
        },
        {
         "metadata": "{}",
         "name": "balanced_accuracy",
         "type": "\"double\""
        },
        {
         "metadata": "{}",
         "name": "roc_auc",
         "type": "\"double\""
        },
        {
         "metadata": "{}",
         "name": "pr_auc",
         "type": "\"double\""
        },
        {
         "metadata": "{}",
         "name": "tn",
         "type": "\"long\""
        },
        {
         "metadata": "{}",
         "name": "fp",
         "type": "\"long\""
        },
        {
         "metadata": "{}",
         "name": "fn",
         "type": "\"long\""
        },
        {
         "metadata": "{}",
         "name": "tp",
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
      "image/png": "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Q5Lxn//8xyyLjY01fHx8jNatW6fpHAzj7t9S7dq1/3G71J5vWs6lc+fOKf6djB8/3ixLSEgwatasaUgy5s6d+4/1bNGiheHi4mKcOHHCLPv7778NDw8Po1atWsnO5373f2YMwzBeeOGFVL1GD3LlyhUjV65cRs2aNW3KX3jhBaNevXrJtj906JAhyZg5c+YDjxkbG2sEBgYahQoVMuLj483y06dPGw0aNDBmzJhhrFq1ypgyZYqRP39+w8HBwfjhhx/+sa4vvviiUapUKePOnTtmmdVqNapVq2YULVrULBs8eLDh7OxsXL161aZOWbNmtfkbSelasmPHjmR/w0mf282bN5tlBQoUMDp37pxs/9q1a9u8HwkJCUZsbKzNNteuXTNy585tU5fLly8bkowRI0YkO+b9fw979+41JBndu3e32e7dd981JBmbNm2yqack48cffzTLLl26ZLi6uhrvvPNOsucCkPFoyQPwxEVFRUlSmlqpJCk4OFiFCxc2fy9durQ8PT1tuoPdb8OGDbp586bef/99ZcqUyeaxe7squbm5mf+Ojo5WZGSkqlWrJsMwtGfPHknS33//rQMHDqhTp05yd3c3t69du7ZKlSplc+w1a9bI0dFR/fv3tyl/5513ZBiGTQvU/R719encubPNeUiSq6urOS4vMTFRV65ckbu7u4oXL67du3eb22XNmlV//fWXfvvtt398nl69etn8XrNmTV25csWsd2qsWLFCVqtVbdu2VWRkpPnj4+OjokWL2nQ7kyR3d3eb8VYuLi6qVKmSzXuf2nMwDCNNsw3+0/mm9VzutWbNGjk5OenNN980yxwdHdWvX79U1S0xMVHr169XixYt5O/vb5bnyZNHr776qrZt25am9yU9WK1Wvfbaa7p+/bqmTp1q81hMTEyKkyIlfTYfNqNu37599ccff2jatGk2Y8ny58+vdevWqVevXmratKneeust7dmzR97e3nrnnXceWterV69q06ZNZmtt0nt35coVNWzYUMeOHdO5c+ckSe3atVN8fLzNzLbr16/X9evX1a5dO7Ps3s9gfHy8rly5oiJFiihr1qw2n7nH4ejoKBcXF0l3X++rV68qISFBFSpUeOTnWLNmjSQl62mQ9BreP0Y6MDBQNWvWNH/39vZW8eLFH3o9BpBxCHkAnrikrlo3b95M03758+dPVpYtWzZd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TBmtX79eK1eu1IABA2wmkElJu3btdODAAY0ePVp79uxRhw4dVKBAAV25ckVhYWEKDw9PcQ27+zVp0kQffvihQkJCVK1aNR04cEALFy60aRWQ7oZhHx8fVa9eXblz59bhw4c1bdo0NW7cOM0TwCQ5fvy4Pv7442TlZcuWVePGjfXxxx9r8ODBioiIMJeLOHXqlL799lu98cYb5mLZqZXacyhRooRq166dpslXHqZw4cKPfC5NmzZV9erV9f777ysiIkKBgYFasWJFmsZVffzxx9qwYYNq1Kih3r17y8nJSbNmzVJsbKzNWoINGjRQ/vz51a1bNw0cOFCOjo766quv5O3tnSz0li9fXjNmzNDHH3+sIkWKKFeuXDbjzu61c+dOderUSTly5NCLL76ohQsX2jxerVo18++tcuXKeuWVVzR48GBdunRJRYoU0fz58xUREWHT2nz69Gk1a9ZMFotFbdq00dKlS22OWbp0aZUuXVrS3RtGJ06c0IsvvihfX19FRERo1qxZio6OTtWNounTp6tGjRoqVaqUevToIX9/f128eFE7duzQX3/9lWxNyXbt2mn48OHm+n73h88mTZpowYIF8vLyUmBgoHbs2KGNGzcqR44c/1iX7t27a9myZXrppZfUtm1bnThxQl9//XWy60WTJk20YsUKtWzZUo0bN9apU6c0c+ZMBQYG2lyH3NzcFBgYqCVLlqhYsWLKnj27SpYsmeIY5TJlyqhz586aPXu2rl+/rtq1a2vnzp2aP3++WrRoobp16/5j/QE8w57WNJ4AYBiG8eeffxo9evQwChYsaLi4uBgeHh5G9erVjalTp9pMaS7J6NOnT7L9759yPKXp4A3DMFatWmVUq1bNcHNzMzw9PY1KlSoZ//3vf83H//jjDyM4ONhwd3c3cubMafTo0cNcouH+aewXL15sBAQEGK6urkbJkiWNVatWGa1btzYCAgJstrt586bx9ttvG76+voazs7NRtGhRY8KECTZLN/yT8PBwo3nz5kauXLkMJycnw9vb22jatKmxcuVKc5ukqdiXLl2abP87d+4Y77zzjpEnTx7Dzc3NqF69urFjx45kU7LPmjXLqFWrlpEjRw7D1dXVKFy4sDFw4EDjxo0b5jZJU65fvnzZ5jlSes2TplhP6adbt27mdsuXLzdq1KhhZMmSxciSJYsREBBg9OnTxzh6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q3Xr1jp9+rTWrl2rBg0aKD4+Xj4+PgoKCtK333771M8Bj46QBzxn3NzcdOfOHZ07d04XL16Uo6OjqlatKkm6ffu2JGnYsGF66aWXNHXqVOXNm1fjx4/XqVOn1LNnT507d04JCQm6deuWjhw5onbt2ilHjhwqWbKkrFarxowZoxIlSmTkKQJIJ4mJieaXvKQxddLdngArVqzQqVOnzLJZs2Zp7969CgsL044dO+Tv769Ro0Zp0aJFkqTatWsrPj7eJsg1adJEERER5nEYowNkvKQbOveGOkk6f/68evXqpaxZsyo4OFht27bV119/LUnauHGjbty4odatW8vb21uurq4qVKiQnJ2dJUkvvfSStmzZQqv9c4SQBzzj7v2SlnThrlSpkm7fvq1du3ZJkn744QdVrVpVP/zwgySpYsWK2rp1q44fP65hw4bptdde04IFC3TlyhWtXbtWTk5OcnNz09mzZ1WgQAF99913On78uDZs2KCuXbsqa9asGXKuAB6dYRjJpjh3dHSUo6Oj4uPjFR4erp9++kmSdObMGfXp00fTpk2TJP3999/auHGjatSooVq1ail//vyaPn26goKCNG/ePElS06ZNdenSJZ0+fdo8frly5eTm5qb9+/c/tBsYgMeXkJBg83tKn3npbrgzDEN79+5V48aNNX78eEnSl19+qSNHjmjVqlXav3+/ateurS+++EJr165V7dq1lSdPHjVs2FBNmjTR+++/r759+2rdunWSpIYNG+rUqVP666+/nvyJIl0Q8oBnXNKXNOl/d+JLly4tV1dXs/ulv7+/EhISzC9fSRfr8uXLK0uWLOY2RYoU0W+//SbDMBQQECAvLy+FhISoZs2a5mQr69ato0sG8By5dza8e1vrJGnfvn2qX7++smXLpm7dumn16tW6dOmS8uTJo+bNm5vXkNjYWEVERJi9AqS74/Dq1KmjkydP6tq1aypYsKBy5syp7du326yTV7FiRW3evFlXr159SmcM/Hvs3r1bzZo1k4ODg3755RdJ/+sWndJnPi4uTp06ddKrr76q5cuXy8vLS7Vr19aePXu0fv16TZgwQbVq1ZLFYlHu3Ll14MABzZgxQ0WKFNGkSZP0wQcfqEGDBsqcObMOHDigrl276sKFC6pcubIyZ86sGTNmKCIiQuvXrzdb8Omm/Wwi5AEZzDCMBy4sHB0dra+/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pEHSha9KlSpau3attmzZokmTJmnJkiXKly+fXFxcNHnyZL344ovKmzevevfurVy5cmnPnj1asWKF1q5dq+joaK1evVpNmjRRSEiIunTponPnzunKlSs6f/68evfurfnz56tfv37auXOn3n//fS1YsEDR0dH6888/FRQUpPbt20uSGjVqpEaNGtnU0Wq12nQD404c8HQ8bO0qi8Wia9euqWfPnlq/fr0aNWqk6Oho7dy5U4GBgZKkUqVKyc/PT5GRkcqXL5+kuzPiubu7K2vWrBo3bpxeeuklubu7m8eNi4uTJK1fv14xMTHKnDmz2VqXdJ3o3r27XnnlFZUtWzbFL2/3BlAAqfOwroyRkZE6efKkevTooXPnzqljx44qUqSIYmJidPbsWW3ZskVDhw7VzJkzNW7cuIc+T+bMmVW6dGktXrxYERERKliwoPz9/TVw4EANGTJE4eHhypQpk8LCwvThhx+aQzp8fX3NMfr3un9YiZMTUcBecTsfuMe9k6WkJOmLW8WKFWWxWPTVV1/J0dHRXBi0cOHC6tevn/7++285OTkpV65ceu+99/TKK69o165dCgkJUWBgoDmbnaOjo5ycnFSgQAGVK1dO+fLlk7u7u9n9YsyYMdq2bZvq1aunDh066LffflN4eLjq1q37wDo/aJIXAOnr3tnl7r25cv78ef3nP//RkiVLFBMTY24fHh6udevWacuWLVq0aJEmTZqkSpUq6bffflNsbKxy5MihwMBAubq66q+//jL3K126tKxWq1xcXGwC3rx58zRnzhw5Ojrq8uXLGjp0qHr16qULFy5o7Nixqlu3rgzDUOHChVWuXDlZLBZzcqV7cb0AUhYWFqZXX33VbA27d1KypJa6e1mtVoWGhiogIEDff/+93njjDX366adavXq1Ro8erc6dOyt79uxq1aqVWrVqpY0bNyouLu6BvWuSnq9YsWLKkSOHNm3aZD728ccfa968eTIMQzExMfr888/19ttvJzsGM2D+ixnAv4DVak1TeWqEhIQYDg4OxtatW82yo0ePGoUKFTImTpxoGIZhzJ8/3/D19TVWrFhhbtOxY0ejbNmyxp07d4xLly4Zw4YNMyZPnmx06tTJKFKkiPHaa68ZcXFxD33uxMTER643gPR169YtwzAMIy4uzujbt6+RLVs2o3Tp0kb16tWNEiVKGH///bdhGIbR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",
      "text/plain": [
       "<Figure size 900x400 with 1 Axes>"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    }
   ],
   "source": [
    "schema = \"\"\"\n",
    "model string,\n",
    "accuracy double,\n",
    "precision_injury double,\n",
    "recall_injury double,\n",
    "f1_injury double,\n",
    "balanced_accuracy double,\n",
    "roc_auc double,\n",
    "pr_auc double,\n",
    "tn long,\n",
    "fp long,\n",
    "fn long,\n",
    "tp long\n",
    "\"\"\"\n",
    "\n",
    "metrics = spark.createDataFrame(results, schema=schema)\n",
    "\n",
    "display(metrics)\n",
    "\n",
    "(\n",
    "    metrics.write.format(\"delta\").mode(\"overwrite\")\n",
    "    .option(\"overwriteSchema\", True)\n",
    "    .saveAsTable(f\"{DB}.model_metrics\")\n",
    ")\n",
    "\n",
    "# Only three summary rows are collected for plotting.\n",
    "rows = metrics.collect()\n",
    "\n",
    "fig, ax = plt.subplots(figsize=(9, 4))\n",
    "ax.bar(\n",
    "    [row[\"model\"] for row in rows],\n",
    "    [row[\"f1_injury\"] for row in rows]\n",
    ")\n",
    "ax.set_ylim(0, 1)\n",
    "ax.set_ylabel(\"Injury-class F1\")\n",
    "ax.set_title(\"Chicago CrashLens: held-out 2025 evaluation\")\n",
    "ax.tick_params(axis=\"x\", labelrotation=15)\n",
    "plt.tight_layout()\n",
    "plt.show()\n",
    "plt.close(fig)"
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
   "notebookName": "spark_modeling",
   "widgets": {}
  },
  "language_info": {
   "name": "python"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 0
}