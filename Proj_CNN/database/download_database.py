"""Baixa e extrai o CIFAR-10 (versão Python) para a pasta database/."""
import tarfile
import urllib.request
from pathlib import Path

URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
RAIZ = Path(__file__).resolve().parent.parent
DB = RAIZ / "database"
ARQUIVO = DB / "cifar-10-python.tar.gz"
PASTA_FINAL = DB / "cifar-10-batches-py"


def progresso(blocos, tam_bloco, total):
    # Barra de progresso simples
    pct = min(blocos * tam_bloco / total * 100, 100)
    print(f"\rBaixando: {pct:5.1f}%", end="")


def main():
    DB.mkdir(exist_ok=True)

    if PASTA_FINAL.exists():
        print("CIFAR-10 já está em database/.")
        return

    if not ARQUIVO.exists():
        urllib.request.urlretrieve(URL, ARQUIVO, progresso)
        print()

    print("Extraindo...")
    with tarfile.open(ARQUIVO, "r:gz") as tar:
        tar.extractall(DB, filter="data")  # filter evita caminhos maliciosos

    ARQUIVO.unlink()  # remove o .tar.gz após extrair
    print(f"Pronto: {PASTA_FINAL}")


if __name__ == "__main__":
    main()