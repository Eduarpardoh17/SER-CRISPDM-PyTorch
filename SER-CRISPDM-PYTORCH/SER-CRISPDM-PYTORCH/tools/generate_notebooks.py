
from pathlib import Path
import nbformat as nbf

NB_DIR = Path("notebooks")
NB_DIR.mkdir(parents=True, exist_ok=True)

def nb(*cells):
    n = nbf.v4.new_notebook()
    n.cells = [nbf.v4.new_markdown_cell("# Auto-generated notebook"), *cells]
    return n

common_imports = nbf.v4.new_code_cell(
    """
from pathlib import Path
import yaml
from src.train import main as train_main
from src.evaluate import main as eval_main
print('Imports OK')
"""
)

train_cell = nbf.v4.new_code_cell(
    """
# Entrenamiento rápido (2 épocas) para demo
import yaml
from copy import deepcopy
cfg_path = 'src/configs/cnn_lstm.yaml'
with open(cfg_path,'r',encoding='utf-8') as f:
    cfg = yaml.safe_load(f)
cfg['train']['epochs'] = 2
Path('tmp').mkdir(exist_ok=True)
with open('tmp/demo.yaml','w',encoding='utf-8') as f:
    yaml.safe_dump(cfg,f)
from src.train import main as train_main
train_main('tmp/demo.yaml')
"""
)

eval_cell = nbf.v4.new_code_cell(
    """
# Evaluación
from src.evaluate import main as eval_main
eval_main('tmp/demo.yaml')
"""
)

names = [
"00_exploracion_dataset.ipynb",
"01_creacion_datasets.ipynb",
"02_extraccion_de_caracteristicas.ipynb",
"01_Experimento_A_CNN_n_mel_64.ipynb",
"01_Experimento_A_RNN_n_mel_64.ipynb",
"01_Experimento_A_LSTM_n_mel_64.ipynb",
"01_Experimento_A_GRU_n_mel_64.ipynb",
"01_Experimento_B1_GRU_n_mel_64.ipynb",
"02_Experimento_A_CNN_n_mel_128.ipynb",
"02_Experimento_A_RNN_n_mel_128.ipynb",
"02_Experimento_A_LSTM_n_mel_128.ipynb",
"02_Experimento_A_GRU_n_mel_128.ipynb",
"02_Experimento_B_GRU_n_mel_64.ipynb",
"03_Experimento_A_CNN_mfcc_25.ipynb",
"03_resultados_graficos.ipynb",
]

for nm in names:
    nbpath = NB_DIR / nm
    content = nb(common_imports, train_cell, eval_cell)
    nbf.write(content, nbpath)
print(f"Generados {len(names)} notebooks en {NB_DIR}")
