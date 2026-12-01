"""Definição das redes: CNN configurável e MLP."""
import torch.nn as nn

import config

N_CLASSES = 10
TAM_IMAGEM = 32
CANAIS_ENTRADA = 3


class CNN(nn.Module):
    """CNN montada a partir de uma topologia do config.TOPOLOGIAS_CNN."""

    def __init__(self, conv, fc, batchnorm=False, dropout=0.25):
        super().__init__()

        # Extrator de características: blocos [conv3x3 (+BN) + ReLU]* + MaxPool
        camadas = []
        c_in = CANAIS_ENTRADA
        for bloco in conv:
            for c_out in bloco:
                camadas.append(nn.Conv2d(c_in, c_out, kernel_size=3, padding=1))
                if batchnorm:
                    camadas.append(nn.BatchNorm2d(c_out))
                camadas.append(nn.ReLU(inplace=True))
                c_in = c_out
            camadas.append(nn.MaxPool2d(2))  # reduz a resolução pela metade
        self.features = nn.Sequential(*camadas)

        # Tamanho após os poolings: 32 -> 16 -> 8 -> 4 ...
        lado = TAM_IMAGEM // (2 ** len(conv))
        n_entrada = c_in * lado * lado

        # Classificador: densas + Dropout
        self.classificador = criar_densas(n_entrada, fc, dropout)

    def forward(self, x):
        x = self.features(x)
        return self.classificador(x.flatten(1))


class MLP(nn.Module):
    """MLP que recebe a imagem achatada (3*32*32 = 3072 entradas)."""

    def __init__(self, camadas, dropout=0.2):
        super().__init__()
        n_entrada = CANAIS_ENTRADA * TAM_IMAGEM * TAM_IMAGEM
        self.rede = criar_densas(n_entrada, camadas, dropout)

    def forward(self, x):
        return self.rede(x.flatten(1))


def criar_densas(n_entrada, camadas, dropout):
    """Camadas densas ocultas (Linear + ReLU + Dropout) e a camada de saída."""
    blocos = []
    for n in camadas:
        blocos += [nn.Linear(n_entrada, n), nn.ReLU(inplace=True), nn.Dropout(dropout)]
        n_entrada = n
    blocos.append(nn.Linear(n_entrada, N_CLASSES))  # saída: logits (softmax fica na loss)
    return nn.Sequential(*blocos)


def criar_cnn(nome, dropout=None):
    """Cria a CNN pelo nome da topologia; dropout opcional sobrescreve o do config."""
    topo = dict(config.TOPOLOGIAS_CNN[nome])
    if dropout is not None:
        topo["dropout"] = dropout
    return CNN(**topo)


def criar_mlp(camadas, dropout=0.2):
    return MLP(camadas, dropout)


def contar_parametros(modelo):
    """Número de parâmetros treináveis."""
    return sum(p.numel() for p in modelo.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Teste rápido: python src/modelos.py
    import torch

    x = torch.randn(2, 3, 32, 32)
    for nome in config.TOPOLOGIAS_CNN:
        m = criar_cnn(nome)
        print(f"{nome}: saída {tuple(m(x).shape)} | {contar_parametros(m):>10,} parâmetros")
    for camadas in config.BUSCA_MLP["camadas"]:
        m = criar_mlp(camadas)
        print(f"MLP {camadas}: saída {tuple(m(x).shape)} | {contar_parametros(m):>10,} parâmetros")