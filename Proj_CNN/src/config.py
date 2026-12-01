"""Hiperparâmetros e caminhos do projeto. Altere aqui."""
from pathlib import Path

import torch

# ---------------- Caminhos ----------------
RAIZ = Path(__file__).resolve().parent.parent
DIR_DADOS = RAIZ / "database" / "cifar-10-batches-py"
DIR_MODELOS = RAIZ / "output" / "modelos"
DIR_FIGURAS = RAIZ / "output" / "figuras"
DIR_RESULTADOS = RAIZ / "output" / "resultados"

# ---------------- Geral ----------------
SEED = 42
def escolher_device():
    """Prioridade: GPU NVIDIA (cuda) > GPU Apple (mps) > CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


DEVICE = escolher_device()
NUM_WORKERS = 2

# ---------------- Dados ----------------
FRAC_VALIDACAO = 0.1    # 10% do treino vira validação (5.000 imagens)
AUMENTO_DADOS = True    # flip horizontal + recorte aleatório (só no treino)

# ---------------- Treino padrão ----------------
EPOCAS = 30
EPOCAS_MLP = 100        # só a MLP no treino final (converge mais devagar; early stopping corta antes)
BATCH_SIZE = 128
TAXA_APRENDIZADO = 1e-3
OTIMIZADOR = "adam"     # "adam" ou "sgd"
MOMENTUM = 0.9          # usado só com SGD
WEIGHT_DECAY = 5e-4
PACIENCIA = 5           # early stopping (épocas sem melhora na validação)

# ---------------- Topologias CNN ----------------
# "conv": lista de blocos; cada bloco = convs 3x3 seguidas de MaxPool 2x2
# "fc": neurônios das camadas densas antes da saída
TOPOLOGIAS_CNN = {
    "CNN_1": {"conv": [[32]],                          "fc": [128], "batchnorm": False, "dropout": 0.25},
    "CNN_2": {"conv": [[32], [64]],                    "fc": [256], "batchnorm": False, "dropout": 0.25},
    "CNN_3": {"conv": [[32], [64], [128]],             "fc": [256], "batchnorm": False, "dropout": 0.25},
    "CNN_4": {"conv": [[32, 32], [64, 64], [128, 128]], "fc": [256], "batchnorm": False, "dropout": 0.25},
    "CNN_5": {"conv": [[32, 32], [64, 64], [128, 128]], "fc": [256], "batchnorm": True,  "dropout": 0.25},
    "CNN_6": {"conv": [[64, 64], [128, 128], [256, 256]], "fc": [512], "batchnorm": True, "dropout": 0.5},
}

# ---------------- Busca de hiperparâmetros ----------------
EPOCAS_BUSCA = 10       # menos épocas para a busca ser viável

# Escolha da topologia vencedora (só ela vai para a busca em grade):
# entre as topologias com acurácia até TOLERANCIA_ACC abaixo da melhor,
# vence a de menor tempo por época (custo-benefício)
TOLERANCIA_ACC = 0.01   # 1 ponto percentual
TOPOLOGIA_FIXA = None   # ex.: "CNN_5" para escolher manualmente (ignora a regra acima)

# "otimizador": {nome: [taxas de aprendizado]} -> cada otimizador com suas taxas
# (SGD precisa de taxas maiores que o Adam)
BUSCA_CNN = {
    "otimizador": {"adam": [1e-3, 5e-4], "sgd": [5e-2, 1e-2]},
    "batch_size": [64, 128],
    "dropout": [0.25, 0.5],
}   # 4 x 2 x 2 = 16 combinações (só na vencedora)

BUSCA_MLP = {
    "camadas": [[512], [1024, 512], [1024, 512, 256]],
    "otimizador": {"adam": [1e-3, 5e-4]},
    "batch_size": [64, 128],
    "dropout": [0.2, 0.5],
}   # 3 x 2 x 2 x 2 = 24 combinações