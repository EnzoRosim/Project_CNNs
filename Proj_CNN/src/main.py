"""
Pipeline completo do projeto.
Uso:
  python main.py                  # tudo: busca -> treino final -> análise
  python main.py --etapa busca    # só a busca de hiperparâmetros
  python main.py --etapa final    # treino final (usa a busca já salva)
  python main.py --etapa analise  # só gráficos e tabelas
  python main.py --mlp            # retreina só a MLP e atualiza os resultados salvos
                                  # (as CNNs não são retreinadas; depois rode --etapa analise)
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np
import pandas as pd
import torch.nn as nn

import config
from dados import criar_dataloaders
from modelos import contar_parametros, criar_cnn, criar_mlp
from search import busca_mlp, melhor_config, rodar_busca_completa
from treino import avaliar, fixar_seed, prever, treinar


def treino_final(melhores, atualizar=False):
    """
    Treina os melhores modelos com EPOCAS completas e avalia no teste.
    atualizar=True: junta o resultado aos arquivos já salvos (substitui só esses modelos).
    """
    config.DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)
    resumo, historicos = [], {}

    for nome, cfg in melhores.items():
        print(f"\n=== Treino final: {nome} ===")
        fixar_seed()
        tr, val, te, classes = criar_dataloaders(int(cfg["batch_size"]))

        if nome == "MLP":
            modelo = criar_mlp(cfg["camadas"], dropout=float(cfg["dropout"]))
        else:
            modelo = criar_cnn(nome, dropout=float(cfg["dropout"]))

        epocas = config.EPOCAS_MLP if nome == "MLP" else config.EPOCAS
        hist = treinar(modelo, tr, val, epocas=epocas, lr=float(cfg["taxa_aprendizado"]),
                       otimizador=cfg["otimizador"], nome_salvar=nome)

        # Avaliação no teste (só aqui o teste é usado)
        _, acc_teste = avaliar(modelo, te, nn.CrossEntropyLoss())
        y_real, y_prev = prever(modelo, te)
        np.savez(config.DIR_RESULTADOS / f"predicoes_{nome}.npz", y_real=y_real, y_prev=y_prev)

        historicos[nome] = hist
        resumo.append({
            "modelo": nome,
            "papel": cfg["papel"],  # vencedora, rival ou mlp
            "tipo": "MLP" if nome == "MLP" else "CNN",
            "parametros": contar_parametros(modelo),
            "acc_val": round(hist["melhor_acc_val"], 4),
            "acc_teste": round(acc_teste, 4),
            "melhor_epoca": hist["melhor_epoca"],
            "tempo_s": hist["tempo_s"],
            "tempo_por_epoca_s": round(hist["tempo_s"] / len(hist["acc_val"]), 2),
            "otimizador": cfg["otimizador"],
            "taxa_aprendizado": float(cfg["taxa_aprendizado"]),
            "batch_size": int(cfg["batch_size"]),
            "dropout": float(cfg["dropout"]),
        })
        print(f"Acurácia no teste: {acc_teste:.4f}")

    # Salva tudo para o analise.py
    df = pd.DataFrame(resumo)
    caminho_csv = config.DIR_RESULTADOS / "resultados_finais.csv"
    caminho_hist = config.DIR_RESULTADOS / "historicos.json"
    if atualizar and caminho_csv.exists():
        antigo = pd.read_csv(caminho_csv)
        df = pd.concat([antigo[~antigo["modelo"].isin(df["modelo"])], df], ignore_index=True)
        with open(caminho_hist) as f:
            historicos = {**json.load(f), **historicos}
    df = df.sort_values("acc_teste", ascending=False)
    df.to_csv(caminho_csv, index=False)
    with open(caminho_hist, "w") as f:
        json.dump(historicos, f)
    with open(config.DIR_RESULTADOS / "classes.json", "w") as f:
        json.dump(classes, f)

    print("\n=== Resultados finais (teste) ===")
    print(df[["modelo", "papel", "parametros", "acc_val", "acc_teste", "tempo_por_epoca_s"]].to_string(index=False))


def etapa_analise():
    try:
        from analise import gerar_analises
    except ImportError:
        print("analise.py ainda não implementado.")
        return
    gerar_analises()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--etapa", choices=["tudo", "busca", "final", "analise"], default="tudo")
    parser.add_argument("--mlp", action="store_true",
                        help="retreina só a MLP (usa a busca já salva) e atualiza os resultados")
    args = parser.parse_args()
    etapa = args.etapa

    print(f"Dispositivo: {config.DEVICE}")

    if args.mlp:
        cfg = {**melhor_config(busca_mlp()), "papel": "mlp"}  # reaproveita o CSV da busca
        treino_final({"MLP": cfg}, atualizar=True)
        print("\nMLP atualizada. Rode `python main.py --etapa analise` para refazer os gráficos.")
        return

    if etapa in ("tudo", "busca", "final"):
        # Se a busca já foi feita, os CSVs são reaproveitados (nada é retreinado)
        melhores = rodar_busca_completa()
    if etapa in ("tudo", "final"):
        treino_final(melhores)
    if etapa in ("tudo", "analise"):
        etapa_analise()


if __name__ == "__main__":
    main()