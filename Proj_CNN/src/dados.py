"""Carregamento, divisão e normalização do CIFAR-10."""
import pickle

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import config


def carregar_batch(arquivo):
    """Lê um batch do CIFAR-10 -> imagens (N, 3, 32, 32) uint8 e rótulos."""
    with open(arquivo, "rb") as f:
        d = pickle.load(f, encoding="bytes")
    x = d[b"data"].reshape(-1, 3, 32, 32)
    y = np.array(d[b"labels"], dtype=np.int64)
    return x, y


def carregar_cifar10():
    """Retorna treino (50k), teste (10k) e nomes das classes."""
    if not config.DIR_DADOS.exists():
        raise FileNotFoundError("Rode antes: python database/download_dataset.py")

    partes = [carregar_batch(config.DIR_DADOS / f"data_batch_{i}") for i in range(1, 6)]
    x_treino = np.concatenate([p[0] for p in partes])
    y_treino = np.concatenate([p[1] for p in partes])
    x_teste, y_teste = carregar_batch(config.DIR_DADOS / "test_batch")

    with open(config.DIR_DADOS / "batches.meta", "rb") as f:
        classes = [c.decode() for c in pickle.load(f, encoding="bytes")[b"label_names"]]

    return x_treino, y_treino, x_teste, y_teste, classes


def dividir_validacao(x, y, frac, seed):
    """Separa uma fração do treino para validação (estratificado por classe)."""
    rng = np.random.default_rng(seed)
    idx_val = []
    for c in np.unique(y):
        idx_c = rng.permutation(np.where(y == c)[0])
        idx_val.extend(idx_c[: int(len(idx_c) * frac)])
    mascara = np.zeros(len(y), dtype=bool)
    mascara[idx_val] = True
    return x[~mascara], y[~mascara], x[mascara], y[mascara]


class CIFAR10Dataset(Dataset):
    """Dataset em memória, já normalizado; aumento de dados opcional."""

    def __init__(self, x, y, media, desvio, aumentar=False):
        x = torch.from_numpy(x).float() / 255.0
        self.x = (x - media) / desvio
        self.y = torch.from_numpy(y)
        self.aumentar = aumentar

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        img = self.x[i]
        if self.aumentar:
            if torch.rand(1) < 0.5:  # flip horizontal
                img = img.flip(-1)
            img = F.pad(img, (4, 4, 4, 4), mode="reflect")  # recorte aleatório 32x32
            dx, dy = torch.randint(0, 9, (2,))
            img = img[:, dy:dy + 32, dx:dx + 32]
        return img, self.y[i]


def criar_dataloaders(batch_size=None):
    """Retorna loaders de treino, validação e teste + lista de classes."""
    batch_size = batch_size or config.BATCH_SIZE
    x_tr, y_tr, x_te, y_te, classes = carregar_cifar10()
    x_tr, y_tr, x_val, y_val = dividir_validacao(x_tr, y_tr, config.FRAC_VALIDACAO, config.SEED)

    # Média e desvio por canal calculados só no treino (evita vazamento)
    x_norm = x_tr / 255.0
    media = torch.tensor(x_norm.mean(axis=(0, 2, 3)), dtype=torch.float32).view(3, 1, 1)
    desvio = torch.tensor(x_norm.std(axis=(0, 2, 3)), dtype=torch.float32).view(3, 1, 1)

    ds_tr = CIFAR10Dataset(x_tr, y_tr, media, desvio, aumentar=config.AUMENTO_DADOS)
    ds_val = CIFAR10Dataset(x_val, y_val, media, desvio)
    ds_te = CIFAR10Dataset(x_te, y_te, media, desvio)

    kw = dict(batch_size=batch_size, num_workers=config.NUM_WORKERS,
              pin_memory=config.DEVICE == "cuda")
    loader_tr = DataLoader(ds_tr, shuffle=True, **kw)
    loader_val = DataLoader(ds_val, shuffle=False, **kw)
    loader_te = DataLoader(ds_te, shuffle=False, **kw)
    return loader_tr, loader_val, loader_te, classes


if __name__ == "__main__":
    # Teste rápido: python src/dados.py
    tr, val, te, classes = criar_dataloaders()
    x, y = next(iter(tr))
    print("Classes:", classes)
    print(f"Treino: {len(tr.dataset)} | Validação: {len(val.dataset)} | Teste: {len(te.dataset)}")
    print("Batch:", tuple(x.shape), "| média ~", round(x.mean().item(), 3), "| desvio ~", round(x.std().item(), 3))