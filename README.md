# 🧠 Neural Networks for Customer Satisfaction Prediction
### MLP Classification with Sklearn & TensorFlow | Santander Dataset

![Python](https://img.shields.io/badge/Python-3.9-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.x-f7931e?logo=scikit-learn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

---

## 📌 Overview

This project explores **Multi-Layer Perceptron (MLP)** architectures to predict customer dissatisfaction using the [Santander Customer Satisfaction dataset from Kaggle](https://www.kaggle.com/competitions/santander-customer-satisfaction). The target variable is **highly imbalanced** (~4% positive events), making this a challenging real-world classification problem.

The notebook covers the complete machine learning pipeline: from exploratory analysis and feature engineering to hyperparameter comparison and deep learning implementation with TensorFlow/Keras.

---

## 🗂️ Project Structure

```
├── 05_Redes_Neuronales.ipynb   # Main notebook
└── README.md
```

> **Dataset:** Available on [Kaggle](https://www.kaggle.com/competitions/santander-customer-satisfaction) (not included in this repo)

---

## 🔬 Methodology

### 1. Univariate Analysis
- Statistical profiling of all variables: skewness, kurtosis, cardinality, and data type classification
- Normality testing using **D'Agostino-Pearson K² test**
- Outlier capping at P1/P99 percentiles
- Distribution comparison across transformations: log, sqrt, cubic root, inverse

### 2. Feature Engineering — Weight of Evidence (WoE) & IV
- All continuous variables are **binned into percentile-based intervals**
- **WoE transformation** applied to encode the relationship between each bin and the binary target
- **Information Value (IV > 0.02)** used as filter criteria to select predictive variables from a ~370-feature space

### 3. Dimensionality Reduction
| Method | Applied to | Purpose |
|---|---|---|
| VIF (< 5) | Continuous variables | Remove multicollinearity |
| Chi-squared test (p < 0.01) | Ordinal/integer variables | Select independent features |
| Variable Clustering (`varclushi`) | All selected features | Cluster correlated variables and pick best representative |

Final dataset: **~24 predictive features** from an original 370+.

### 4. MLP Models — Sklearn (`MLPClassifier`)

| Model | Architecture | Activation | Solver | Early Stopping | Notes |
|---|---|---|---|---|---|
| NNC (1.0) | 1 layer × 200 neurons | tanh | SGD | ✅ Yes | Baseline with ES |
| NNC (1.1) | 1 layer × 100 neurons | tanh | SGD | ❌ No | Reduced size without ES |
| NNC2 | 2 layers × 50×50 | tanh | L-BFGS | ✅ Yes | Adaptive quasi-Newton method |
| NNC3 | 2 layers × 100×100 | ReLU | Adam | ❌ No | Adaptive learning rate |

Key finding: **Early stopping with SGD was not beneficial** on this dataset — the model failed to detect any positive events despite 95% accuracy, exposing the class imbalance problem.

### 5. TensorFlow / Keras Implementation
To overcome the computational limitations of sklearn's MLP (no GPU/tensor acceleration), the model was re-implemented using **TensorFlow's Sequential API**:

```python
model = Sequential([
    Flatten(input_shape=(24,)),
    Dense(50, activation='relu'),
    Dense(50, activation='relu'),
    Dense(1, activation='sigmoid')   # Binary classification
])

model.compile(
    optimizer='adam',
    loss='BinaryCrossentropy',
    metrics=['accuracy']
)
```

Training: **1,000 epochs**, batch size 4,000, 30% validation split.

---

## 🛠️ Tech Stack

- **Python 3.9**
- `numpy`, `pandas` — data manipulation
- `matplotlib`, `seaborn` — visualization
- `scipy.stats` — normality testing
- `statsmodels` — VIF calculation
- `scikit-learn` — MLP, preprocessing, train/test split
- `varclushi` — variable clustering
- `tensorflow` / `keras` — deep learning implementation

---

## ⚙️ How to Run

1. Clone this repository:
```bash
git clone https://github.com/your-username/neural-networks-customer-satisfaction.git
cd neural-networks-customer-satisfaction
```

2. Install dependencies:
```bash
pip install numpy pandas matplotlib seaborn scipy statsmodels scikit-learn varclushi tensorflow
```

3. Download the dataset from [Kaggle](https://www.kaggle.com/competitions/santander-customer-satisfaction) and place it in your working directory.

4. Update the data path in the notebook:
```python
# Replace with your local path
df = pd.read_csv('your_path/train_santander_satisfaccion.csv')
```

5. Run the notebook cell by cell in Jupyter or Google Colab.

---

## 💡 Key Takeaways

- **Class imbalance** is the central challenge — a 95% accurate model can still be useless if it never detects the minority class.
- **WoE + IV** is a powerful combination for feature selection in binary classification problems with many features.
- **Early stopping alone is not enough** when the learning dynamics don't allow the model to find the minority class.
- **TensorFlow** significantly speeds up hyperparameter exploration compared to sklearn's sequential approach.
- A good **feature selection pipeline** (VIF → Chi² → Variable Clustering) can reduce a 370-feature dataset to ~24 highly informative variables.

---

---

## 📌 Descripción General

Este proyecto explora arquitecturas de **Perceptrón Multicapa (MLP)** para predecir la insatisfacción de clientes usando el [dataset de Santander Customer Satisfaction de Kaggle](https://www.kaggle.com/competitions/santander-customer-satisfaction). La variable objetivo está **altamente desbalanceada** (~4% de eventos positivos), lo que convierte este en un problema de clasificación realista y desafiante.

El notebook cubre el pipeline completo de machine learning: desde el análisis exploratorio y la ingeniería de variables hasta la comparación de hiperparámetros y la implementación de redes profundas con TensorFlow/Keras.

---

## 🔬 Metodología

### 1. Análisis Univariado
- Perfilado estadístico de todas las variables: sesgo, kurtosis, cardinalidad y tipo
- Prueba de normalidad con el **test K² de D'Agostino-Pearson**
- Acotamiento de valores extremos en P1/P99
- Comparación de distribuciones bajo transformaciones: logarítmica, raíz cuadrada, raíz cúbica, inversa

### 2. Ingeniería de Variables — WoE e IV
- Variables continuas **discretizadas en intervalos por percentiles**
- **Transformación WoE** para codificar la relación entre cada intervalo y el target binario
- **Information Value (IV > 0.02)** como criterio de selección, reduciendo el espacio de ~370 variables

### 3. Reducción de Dimensionalidad
| Método | Aplicado a | Propósito |
|---|---|---|
| VIF (< 5) | Variables continuas | Eliminar multicolinealidad |
| Chi-cuadrado (p < 0.01) | Variables ordinales/enteras | Seleccionar variables independientes |
| Variable Clustering (`varclushi`) | Todas las seleccionadas | Agrupar variables correlacionadas y elegir representativa |

Dataset final: **~24 variables predictoras** de las 370+ originales.

### 4. Modelos MLP — Sklearn (`MLPClassifier`)

| Modelo | Arquitectura | Activación | Solver | Early Stopping | Notas |
|---|---|---|---|---|---|
| NNC (1.0) | 1 capa × 200 neuronas | tanh | SGD | ✅ Sí | Baseline con ES |
| NNC (1.1) | 1 capa × 100 neuronas | tanh | SGD | ❌ No | Sin ES, tamaño reducido |
| NNC2 | 2 capas × 50×50 | tanh | L-BFGS | ✅ Sí | Método cuasi-Newton adaptativo |
| NNC3 | 2 capas × 100×100 | ReLU | Adam | ❌ No | Tasa de aprendizaje adaptativa |

Hallazgo clave: **El early stopping con SGD fue contraproducente** — el modelo alcanzó 95% de precisión pero no detectó ningún evento positivo, evidenciando el problema del desbalance de clases.

### 5. Implementación con TensorFlow / Keras
Para superar las limitaciones de cómputo de sklearn (sin aceleración GPU/tensorial), el modelo fue reimplementado usando la **API Sequential de TensorFlow**:

```python
modelo = Sequential([
    Flatten(input_shape=(24,)),
    Dense(50, activation='relu'),
    Dense(50, activation='relu'),
    Dense(1, activation='sigmoid')   # Clasificación binaria
])

modelo.compile(
    optimizer='adam',
    loss='BinaryCrossentropy',
    metrics=['accuracy']
)
```

Entrenamiento: **1,000 épocas**, batch size de 4,000, 30% de validación.

---

## 💡 Conclusiones Clave

- El **desbalance de clases** es el desafío central — un modelo con 95% de precisión puede ser completamente inútil si nunca detecta la clase minoritaria.
- **WoE + IV** es una combinación poderosa para selección de variables en clasificación binaria con muchas features.
- El **early stopping por sí solo no es suficiente** cuando la dinámica de aprendizaje no le permite al modelo encontrar la clase minoritaria.
- **TensorFlow** acelera significativamente la exploración de hiperparámetros respecto al enfoque secuencial de sklearn.
- Un buen pipeline de **selección de variables** (VIF → Chi² → Variable Clustering) puede reducir 370 features a ~24 altamente informativas.

---

## ⚙️ Cómo Ejecutarlo

1. Clonar el repositorio:
```bash
git clone https://github.com/your-username/neural-networks-customer-satisfaction.git
cd neural-networks-customer-satisfaction
```

2. Instalar dependencias:
```bash
pip install numpy pandas matplotlib seaborn scipy statsmodels scikit-learn varclushi tensorflow
```

3. Descargar el dataset desde [Kaggle](https://www.kaggle.com/competitions/santander-customer-satisfaction) y actualizar la ruta en el notebook:
```python
df = pd.read_csv('tu_ruta/train_santander_satisfaccion.csv')
```

4. Ejecutar el notebook celda por celda en Jupyter o Google Colab.

---

*Project developed for educational and portfolio purposes.*

---

## 🔍 Findings & Key Discoveries / Hallazgos y Descubrimientos Clave

### 🇬🇧 English

**1. Accuracy is a completely misleading metric for imbalanced problems**
The first MLP (1 layer × 200 neurons, SGD + early stopping) reached **~95% accuracy but predicted zero positive events** — a completely useless model. With only ~4% positive class, a model that always predicts "no dissatisfaction" achieves high accuracy by default. This is the most critical lesson of the project.

**2. Early stopping backfired without class balancing**
Using early stopping with a 50% validation split and SGD caused the optimizer to converge to the majority-class trivial solution before ever learning to detect the minority class. The network never saw enough positive examples to build a meaningful representation.

**3. WoE + IV dramatically cleaned the feature space**
Starting from 370+ raw features, the pipeline (WoE binning → IV filter → VIF → Chi² → Variable Clustering) retained only **~24 truly independent, predictive features** — a 94% reduction. The model trained on this reduced set converged faster and more stably.

**4. Adam + ReLU was the best sklearn configuration**
Among all tested solvers, Adam's adaptive gradient approach navigated the loss landscape most effectively in the presence of class imbalance. L-BFGS converged faster but provided no loss curve visibility. SGD required careful tuning and was the most sensitive to early stopping.

**5. sklearn MLP becomes a bottleneck for hyperparameter search**
Sequential training with `MLPClassifier` makes grid search impractical for large tables. Migrating to **TensorFlow/Keras with batching and GPU support** is necessary for serious experimentation.

---

## 💡 Hypotheses Tested / Hipótesis Probadas

| Hypothesis | Result | Evidence |
|---|---|---|
| Accuracy is valid for this problem | ❌ Rejected | 95% acc. with 0% recall on positive class |
| Early stopping improves generalization | ❌ Rejected | Model stopped before learning minority class |
| WoE + IV effectively reduces noise | ✅ Confirmed | 370+ → 24 clean features |
| Deeper = better for minority detection | ⚠️ Inconclusive | Architecture matters less than optimizer |
| Adam outperforms SGD for imbalanced data | ✅ Confirmed | Adaptive LR handles sparse gradients better |
| TensorFlow accelerates experimentation | ✅ Confirmed | GPU batching dramatically faster |

---

## 🚀 Next Steps / Próximos Pasos

**1. Tackle class imbalance directly**
- Use `class_weight='balanced'` in sklearn / Keras `class_weight` parameter
- Apply **SMOTE** (Synthetic Minority Oversampling) to generate synthetic positives
- Explore **cost-sensitive learning** — penalize minority class misclassification more heavily

**2. Replace accuracy with meaningful metrics**
- Use **AUC-ROC** as the primary optimization target
- Track **Precision-Recall curves** and **F1-score** for the minority class specifically
- Add `classification_report` output for every model comparison

**3. Systematic hyperparameter optimization**
- Run **Bayesian optimization** (Optuna or keras-tuner) over architecture depth, neuron count, dropout, and learning rate
- Test learning rate schedules: ReduceLROnPlateau, cosine annealing

**4. Architecture improvements**
- Add **Dropout layers** (0.2–0.4) to reduce overfitting on the majority class
- Add **Batch Normalization** after dense layers for training stability
- Experiment with residual connections for deeper networks

**5. Benchmark against non-neural baselines**
- Compare against **XGBoost** and **LightGBM** with `scale_pos_weight` for imbalance
- Neural networks are not always the best tool for tabular data — verify complexity is justified

**6. Model interpretability**
- Apply **SHAP values** to explain which features drive positive predictions
- Build **confusion matrix breakdowns** by variable bucket to find systematic misclassification patterns

---

## 📌 Final Conclusion / Conclusión Final

> **EN:** The core lesson of this project is that building a performant neural network goes far beyond choosing the right architecture. **Understanding the data problem first** — especially class imbalance, feature quality, and metric choice — is what separates a functional model from a misleading one. A 95% accurate model that never detects a dissatisfied customer is worse than no model at all.

> **ES:** La lección central de este proyecto es que construir una red neuronal funcional va mucho más allá de elegir la arquitectura correcta. **Entender el problema de datos primero** — especialmente el desbalance de clases, la calidad de las variables y la elección de métricas — es lo que separa un modelo funcional de uno engañoso. Un modelo con 95% de precisión que nunca detecta un cliente insatisfecho es peor que no tener modelo.

---

*Project developed for educational and portfolio purposes.*
