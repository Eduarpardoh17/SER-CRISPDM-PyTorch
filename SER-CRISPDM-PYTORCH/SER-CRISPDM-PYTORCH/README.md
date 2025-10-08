
# Speech Emotion Recognition (SER) – PyTorch (CRISP-DM)

**Metodología:** CRISP-DM → Comprensión del negocio → Comprensión de datos → Preparación → Modelado → Evaluación → Despliegue.

**Dominio:** call centers, educación, salud.

**Dataset:** Kaggle *Speech Emotion Recognition (English)* — Dmitry Babko (alegría, tristeza, ira, miedo, asco, sorpresa).

## Hallazgos clave (resumen)
- **Log-Mel > MFCC**: referencia ≈ *accuracy* 88.4%, *F1* 0.882.
- **CNN+LSTM** supera a CNN/RNN/LSTM/GRU individuales.
- **Data augmentation** (ruido, *pitch shift*, *time-stretch*) mejora *accuracy* y *F1*.
- Clases más difíciles: **miedo** y **asco** (confusiones frecuentes).
- Futuro: **Transformers/attention**, datasets más balanceados, ensambles, validación en producción.

## Tabla (CRISP-DM aplicado)
| Fase | Aplicación |
|---|---|
| Comprensión del Negocio | Objetivos, métricas y aplicaciones (call centers, educación, salud). |
| Comprensión de los Datos | EDA del corpus, balance de clases, calidad de audio. |
| Preparación | Extracción MFCC / Log-Mel, normalización, segmentación, reducción de ruido. |
| Modelado | CNN, RNN, LSTM, GRU, CNN+LSTM (+BatchNorm/Dropout). |
| Evaluación | Accuracy, Precisión, Recall, F1 macro, matriz de confusión. |
| Despliegue | Propuesta de integración y consideraciones MLOps. |

## Hardware/Software
- **Local**: CPU multinúcleo, GPU NVIDIA RTX 30xx, 16–32GB RAM, SSD NVMe.
- **Nube**: Google Colab Pro+/Kaggle (GPU T4/TPU).
- **Stack**: Python 3.10+, PyTorch, torchaudio, librosa, scikit-learn, matplotlib, PyYAML.

## Instalación
```bash
# venv
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -U pip
pip install -r requirements.txt
# ó conda
conda env create -f environment.yml
conda activate ser
pre-commit install
```

## Dataset

1. Crea `data/raw/ser_kaggle/` y coloca allí el dataset descargado de Kaggle (no se descarga automáticamente).
2. Configura `data.root` en los YAML de `src/configs/` si usas otra ruta.
3. Etiquetas esperadas: `["angry","disgust","fear","happy","neutral","sad","surprise"]`.

## Ejecutar (ejemplos)

```bash
# Entrenar (CNN+LSTM por defecto)
python -m src.train --config src/configs/cnn_lstm.yaml
# Evaluar y generar figuras
python -m src.evaluate --config src/configs/cnn_lstm.yaml
# Cambiar a MFCC
python -m src.train --config src/configs/cnn.yaml features.type=mfcc
```

## Resultados (ejemplo de tablas)

**Tabla Modelos (similar a Tabla 4):**

| Modelo       |       Acc |      Prec |       Rec |        F1 |
| ------------ | --------: | --------: | --------: | --------: |
| CNN          |     0.725 |     0.708 |     0.713 |     0.710 |
| RNN (GRU)    |     0.741 |     0.726 |     0.730 |     0.728 |
| LSTM         |     0.763 |     0.752 |     0.746 |     0.749 |
| **CNN+LSTM** | **0.798** | **0.785** | **0.781** | **0.783** |

**MFCC vs Log-Mel (similar a Tabla 5):**

| Feat        |       Acc |      Prec |       Rec |        F1 |
| ----------- | --------: | --------: | --------: | --------: |
| MFCC        |     0.821 |     0.810 |     0.800 |     0.805 |
| **Log-Mel** | **0.884** | **0.885** | **0.880** | **0.882** |

## Figuras

* Comparación de modelos (barras)
* Matriz de confusión (CNN+LSTM)
* Curvas de entrenamiento (loss/accuracy)
* Impacto de augmentación (sin vs con)

Se guardan en `experiments/reports/` como `.png`/`.csv`.

## Comandos útiles

```bash
# Generar notebooks .ipynb base
python tools/generate_notebooks.py
# Lint/format
ruff check .
black --check .
pytest -q
```

## Referencias clave

* Steidl, S. (2009). *Automatic Classification of Emotion-Related User States in Spontaneous Children’s Speech.*
* Batliner, A., Fischer, K., Huber, R., Spilker, J., & Nöth, E. (2003).
* Osgood, C. E., May, W. H., & Miron, M. S. (1975). *Cross-Cultural Universals of Affective Meaning*.
* Ragab, M. (2021); Reggiswarashari et al.; CNN/MFCC/ViT trabajos relacionados.
