# Taller 3 — MLOps | Universidad EIA 2025
## Company Bankruptcy Prediction (Taiwan)

**Dataset:** [Kaggle — Company Bankruptcy Prediction](https://www.kaggle.com/datasets/fedesoriano/company-bankruptcy-prediction/data)  
**Metodología:** CRISP-DM

---

## Estructura del repositorio

```
├── taller3_01_eda.ipynb              # Puntos 1 y 2: Business Understanding + EDA
├── taller3_03_preparacion.ipynb      # Punto 3: Preparación de datos
├── taller3_04_modelacion.ipynb       # Punto 4: Modelación (referencia)
├── 1_experiments.py                  # Punto 4: Experimento baseline con MLflow
├── 2_optuna.py                       # Punto 4: 5 modelos + Optuna + MLflow
├── 3_pipeline.py                     # Punto 6: Construcción del pipeline final
├── 4_pipeline_save.py                # Punto 6: Guardado del pipeline desde MLflow
├── 5_pipeline_use.py                 # Punto 6: Uso del pipeline + curl ejemplo
├── main.py                           # Punto 6: API FastAPI
├── prepared_data.pkl                 # Datos procesados (generado por notebook 3)
├── best_model.pkl                    # Mejor modelo serializado (generado por 2_optuna.py)
└── README.md
```

---

## Punto 1 — Entendimiento de Negocio

**Objetivo de negocio:** Desarrollar un sistema de alerta temprana de riesgo de quiebra empresarial que permita a una institución financiera identificar proactivamente contrapartes con alta probabilidad de insolvencia, con el fin de gestionar la exposición crediticia antes de que el deterioro sea irreversible. Esto soporta decisiones de provisiones bajo IFRS 9 y la gestión de pérdidas esperadas (EL = PD × LGD × EAD).

**Objetivo analítico:** Construir un modelo de clasificación binaria supervisado que estime `P(bankrupt = 1)` para cada empresa usando sus indicadores financieros, optimizando AUC-ROC y el recall de la clase positiva, dado el alto costo asimétrico del error Falso Negativo.

---

## Punto 2 — Entendimiento de los Datos

**Notebook:** `taller3_01_eda.ipynb`

- 6.819 empresas taiwanesas, 95 variables financieras, target binario `bankrupt`
- Desbalance severo: 96.77% solventes vs 3.23% en quiebra (ratio 30:1)
- Sin valores nulos
- Análisis univariante: histogramas, boxplots, skewness y kurtosis por feature
- Análisis bivariante: distribuciones por clase, boxplots comparativos con test Mann-Whitney U
- Correlaciones: top 20 features vs target, heatmap de multicolinealidad entre features
- Skewness: 44 features con |skew| > 3 requieren transformación

---

## Punto 3 — Preparación de Datos

**Notebook:** `taller3_03_preparacion.ipynb`

### Transformaciones más usadas en esta etapa

| Proceso | Descripción | Cuándo aplicar |
|---|---|---|
| Imputación de nulos | Media, mediana, moda, KNN | Cuando hay valores faltantes |
| Winsorizing / Clipping | Recorta outliers extremos a percentil p1-p99 | Skewness alto por valores extremos |
| Transformación log1p | Reduce asimetría en distribuciones sesgadas | Skewness > 1, valores >= 0 |
| RobustScaler | Escala usando mediana e IQR | Cuando hay outliers residuales |
| StandardScaler | Media 0, desviación estándar 1 | Modelos lineales sin outliers |
| Eliminación por correlación | Quitar una de cada par con \|r\| > umbral | Multicolinealidad entre features |
| Selección por correlación con target | Ranking de features por correlación con y | Selección supervisada simple |
| Train/Test Split estratificado | Preserva proporción de clases en cada split | Siempre con clases desbalanceadas |
| SMOTE | Genera muestras sintéticas de la clase minoritaria | Desbalance severo de clases |

### Transformaciones aplicadas

**Selección de variables:** Las 95 features se redujeron a 12 mediante dos pasos:
1. Top 20 por correlación absoluta con el target
2. Eliminación de multicolinealidad (|r| > 0.85): se eliminaron los 3 ROAs redundantes, `debt_ratio_pct` (correlación = -1.0 con `networth_to_assets`), `persistent_eps_4q` y `net_profit_per_share_before_tax`, y dos de las tres variantes de `net_value_per_share`

**Features finales (12):**
- `net_income_to_total_assets`, `networth_to_assets`, `net_profit_before_tax_to_paidin_capital`
- `retained_earnings_to_total_assets`, `current_liability_to_assets`, `working_capital_to_total_assets`
- `net_income_to_stockholders_equity`, `borrowing_dependency`, `current_liability_to_current_assets`
- `liability_to_equity`, `net_value_per_share_a`, `current_liabilities_to_equity`

**Variable de salida:** `bankrupt` ya es binaria (0/1), no requiere transformación.

**Pipeline de preparación:**
1. Winsorizing p1-p99 (10 de 12 features con skewness alto)
2. Train/Test split 80/20 estratificado
3. RobustScaler — fit solo en train
4. SMOTE solo en train → balanceó de 30:1 a 1:1 (5.279 por clase)

---

## Punto 4 — Modelación

**Scripts:** `1_experiments.py`, `2_optuna.py`  
**Tracking:** MLflow — experimento `Bankruptcy Prediction`

Se entrenaron 5 modelos con búsqueda de hiperparámetros usando **Optuna** (30 trials por modelo) y tracking completo en **MLflow** con runs anidados:

| Modelo | Tipo | AUC-ROC | Recall clase 1 | Precision clase 1 | F1 |
|---|---|---|---|---|---|
| **Logistic Regression** | Lineal | **0.935** | **0.886** | 0.187 | 0.308 |
| XGBoost | Ensamble (boosting) | 0.929 | 0.864 | 0.180 | 0.298 |
| Random Forest ✅ | Ensamble (bagging) | 0.925 | 0.705 | 0.256 | 0.376 |
| Decision Tree | Árbol | 0.915 | 0.864 | 0.169 | 0.283 |
| KNN | Distancia | 0.899 | 0.795 | 0.149 | 0.251 |

Para ver los experimentos en MLflow UI:
```bash
mlflow ui
# Abrir http://localhost:5000
```

---

## Punto 5 — Evaluación

### ¿Cuál es la métrica de mayor importancia?

**Recall de la clase 1 (quiebra).** En este problema el error más costoso es el Falso Negativo: predecir que una empresa es solvente cuando en realidad va a quebrar. Eso significa que la institución financiera no toma acción, no provisiona y termina perdiendo toda la exposición crediticia. Un Falso Positivo (alarma innecesaria) cuesta mucho menos — a lo sumo una revisión adicional. Por eso se prioriza Recall sobre Precision o Accuracy.

La Precision baja (≈18%) es esperada y aceptable dado el desbalance real del negocio: las quiebras son eventos raros (3.23% del total), por lo que incluso un buen modelo genera muchas alarmas por cada quiebra real detectada.

### ¿Cuál es el mejor modelo?

**Logistic Regression** con AUC-ROC = 0.935 y Recall = 0.886. Detecta el 88.6% de las empresas que efectivamente quiebran en el set de prueba.

### ¿Cuáles son las variables que más afectan al modelo?

Ordenadas por |coeficiente| en la Regresión Logística:

| Variable | |Coeficiente| | Interpretación |
|---|---|---|
| `borrowing_dependency` | 1.028 | Mayor dependencia de deuda externa → mayor riesgo |
| `networth_to_assets` | 0.738 | Menor patrimonio relativo → mayor riesgo |
| `current_liability_to_assets` | 0.602 | Mayor deuda corriente sobre activos → mayor riesgo |
| `net_profit_before_tax_to_paidin_capital` | 0.600 | Menor utilidad sobre capital → mayor riesgo |
| `current_liabilities_to_equity` | 0.560 | Mayor deuda corriente vs patrimonio → mayor riesgo |

El modelo captura el patrón fundamental de insolvencia: **empresas que dependen mucho de deuda externa y no generan utilidades suficientes para cubrirla**.

### ¿Valdría la pena usar el modelo en el día a día?

Sí, como **sistema de priorización**, no como decisión automática. El modelo detecta el 88.6% de las quiebras reales, lo que permite a un equipo de analistas concentrar sus revisiones en las empresas de mayor probabilidad en lugar de revisar toda la cartera. No se recomienda usar la predicción binaria directamente para tomar decisiones de crédito sin revisión humana, dado el nivel de Precision actual.

---

## Punto 6 — Despliegue

**Scripts:** `3_pipeline.py`, `4_pipeline_save.py`, `5_pipeline_use.py`, `main.py`

### Pipeline

El pipeline recibe los datos crudos de las 12 features (sin transformaciones previas) y aplica internamente:
1. Winsorizing (límites calculados en entrenamiento)
2. RobustScaler
3. Predicción con Logistic Regression

### API FastAPI

**Endpoint:** `POST /predict`  
**Input:** lista de listas con las 12 features  
**Output:** predicción (0/1) + probabilidad de quiebra

### Despliegue en EC2

- **Instancia:** AWS EC2 `c7i-flex.large`
- **IP pública:** `54.90.108.88`
- **Puerto:** `8000`
- **Daemon:** systemd service `taller3_srv`

```bash
# Levantar servicio permanente
sudo systemctl enable taller3_srv
sudo systemctl start taller3_srv
```

### Ejemplo curl

```bash
curl -X POST "http://54.90.108.88:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"data_to_predict": [[0.82, 0.88, 0.05, 0.79, 0.09, 0.79, 0.06, 0.05, 0.10, 0.14, 1.20, 0.10]]}'
```

**Respuesta esperada:**
```json
{
  "predictions": [
    {"bankrupt": 0, "probability": 0.2099}
  ]
}
```

### Swagger UI

Disponible en: `http://54.90.108.88:8000/docs` {Ip dinamica, esta ip es la ip que tenia al momentod el desarrollo}

---

## Dependencias

```bash
pip install scikit-learn==1.8.0 fastapi uvicorn joblib pandas numpy xgboost imbalanced-learn mlflow optuna matplotlib seaborn scipy
```

---

*Universidad EIA — MLOps 2025*
