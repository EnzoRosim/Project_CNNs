"""Loop de treino, avaliação e early stopping."""
import copy
import random
import time

import numpy as np
import torch
import torch.nn as nn

import config


def fixar_seed(seed=config.SEED):
    """Reprodutibilidade (aproximada na GPU)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def criar_otimizador(modelo, nome, lr):
    if nome == "adam":
        # AdamW: weight decay desacoplado, funciona melhor que L2 no Adam
        return torch.optim.AdamW(modelo.parameters(), lr=lr, weight_decay=config.WEIGHT_DECAY)
    if nome == "sgd":
        return torch.optim.SGD(modelo.parameters(), lr=lr, momentum=config.MOMENTUM,
                               weight_decay=config.WEIGHT_DECAY)
    raise ValueError(f"Otimizador desconhecido: {nome}")


def treinar_epoca(modelo, loader, criterio, otimizador):
    """Uma passada pelo treino. Retorna (loss, acurácia)."""
    modelo.train()
    soma_loss, acertos, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(config.DEVICE), y.to(config.DEVICE)

        otimizador.zero_grad()
        saida = modelo(x)
        loss = criterio(saida, y)
        loss.backward()
        otimizador.step()

        soma_loss += loss.item() * len(y)
        acertos += (saida.argmax(1) == y).sum().item()
        total += len(y)
    return soma_loss / total, acertos / total


@torch.no_grad()
def avaliar(modelo, loader, criterio):
    """Avalia sem atualizar pesos. Retorna (loss, acurácia)."""
    modelo.eval()
    soma_loss, acertos, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(config.DEVICE), y.to(config.DEVICE)
        saida = modelo(x)
        soma_loss += criterio(saida, y).item() * len(y)
        acertos += (saida.argmax(1) == y).sum().item()
        total += len(y)
    return soma_loss / total, acertos / total


@torch.no_grad()
def prever(modelo, loader):
    """Retorna rótulos reais e previstos (para a matriz de confusão)."""
    modelo.eval()
    reais, previstos = [], []
    for x, y in loader:
        saida = modelo(x.to(config.DEVICE))
        previstos.append(saida.argmax(1).cpu())
        reais.append(y)
    return torch.cat(reais).numpy(), torch.cat(previstos).numpy()


def treinar(modelo, loader_tr, loader_val, epocas=None, lr=None, otimizador=None,
            paciencia=None, nome_salvar=None, verbose=True):
    """
    Treina com early stopping pela acurácia de validação.
    Ao final, o modelo fica com os pesos da melhor época.
    Retorna o histórico (curvas, melhor época, tempo).
    """
    epocas = epocas or config.EPOCAS
    lr = lr or config.TAXA_APRENDIZADO
    otimizador = otimizador or config.OTIMIZADOR
    paciencia = paciencia or config.PACIENCIA

    modelo = modelo.to(config.DEVICE)
    criterio = nn.CrossEntropyLoss()
    otim = criar_otimizador(modelo, otimizador, lr)

    hist = {"loss_treino": [], "acc_treino": [], "loss_val": [], "acc_val": []}
    melhor_acc, melhor_epoca, melhores_pesos = 0.0, 0, None
    sem_melhora = 0
    inicio = time.time()

    for ep in range(1, epocas + 1):
        loss_tr, acc_tr = treinar_epoca(modelo, loader_tr, criterio, otim)
        loss_val, acc_val = avaliar(modelo, loader_val, criterio)

        for k, v in zip(hist, (loss_tr, acc_tr, loss_val, acc_val)):
            hist[k].append(v)

        if verbose:
            print(f"  época {ep:3d}/{epocas} | treino: loss {loss_tr:.4f} acc {acc_tr:.4f} "
                  f"| val: loss {loss_val:.4f} acc {acc_val:.4f}")

        # Guarda os pesos da melhor época
        if acc_val > melhor_acc:
            melhor_acc, melhor_epoca = acc_val, ep
            melhores_pesos = copy.deepcopy(modelo.state_dict())
            sem_melhora = 0
        else:
            sem_melhora += 1
            if sem_melhora >= paciencia:
                if verbose:
                    print(f"  early stopping na época {ep} (melhor: {melhor_epoca})")
                break

    modelo.load_state_dict(melhores_pesos)
    hist.update(melhor_acc_val=melhor_acc, melhor_epoca=melhor_epoca,
                tempo_s=round(time.time() - inicio, 1))

    if nome_salvar:
        config.DIR_MODELOS.mkdir(parents=True, exist_ok=True)
        torch.save(modelo.state_dict(), config.DIR_MODELOS / f"{nome_salvar}.pt")

    return hist


if __name__ == "__main__":
    # Teste rápido: python src/treino.py (CNN_1 por 2 épocas)
    from dados import criar_dataloaders
    from modelos import criar_cnn

    fixar_seed()
    print("Dispositivo:", config.DEVICE)
    tr, val, te, _ = criar_dataloaders()
    modelo = criar_cnn("CNN_1")
    hist = treinar(modelo, tr, val, epocas=2)
    _, acc_te = avaliar(modelo, te, nn.CrossEntropyLoss())
    print(f"Acurácia no teste: {acc_te:.4f} | tempo: {hist['tempo_s']} s")