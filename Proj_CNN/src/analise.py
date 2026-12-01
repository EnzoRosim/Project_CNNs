"""
Análise dos resultados (lê os arquivos salvos pelo main.py):
  - comparação das topologias (etapa 1 da busca)
  - curvas de treino (acurácia e perda) e comparação dos modelos finais
  - matriz de confusão do top-2 (vencedora x rival)
  - diferença entre o top-2 (por classe, tempo + teste de McNemar)
  - CNN vencedora x MLP: acurácia e nº de parâmetros
  - confusões mais frequentes e exemplos de erros
"""
import json
from math import comb

import matplotlib

matplotlib.use("Agg")  # salva sem abrir janela
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

import config

# ---------------- Estilo ----------------
AZUL, LARANJA, VERDE = "#257de0", "#f47230", "#008a17"
TEXTO, TEXTO_2, GRADE = "#191919", "#666666", "#e6e6e6"
CMAP_AZUL = LinearSegmentedColormap.from_list(
    "azul", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96", "#0e3d7e"])

plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.edgecolor": TEXTO_2, "axes.labelcolor": TEXTO, "text.color": TEXTO,
    "xtick.color": TEXTO_2, "ytick.color": TEXTO_2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRADE, "axes.axisbelow": True,
    "legend.frameon": False,
})


# ---------------- Leitura ----------------
def carregar_resultados():
    r = config.DIR_RESULTADOS
    finais = pd.read_csv(r / "resultados_finais.csv")
    with open(r / "historicos.json") as f:
        historicos = json.load(f)
    with open(r / "classes.json") as f:
        classes = json.load(f)
    predicoes = {}
    for nome in finais["modelo"]:
        d = np.load(r / f"predicoes_{nome}.npz")
        predicoes[nome] = (d["y_real"], d["y_prev"])
    return finais, historicos, classes, predicoes


def salvar(fig, nome):
    config.DIR_FIGURAS.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.DIR_FIGURAS / nome)
    plt.close(fig)
    print(f"  figura: output/figuras/{nome}")


# ---------------- 1) Topologias ----------------
def grafico_topologias():
    """Acurácia de validação e nº de parâmetros das topologias (etapa 1)."""
    caminho = config.DIR_RESULTADOS / "etapa1_topologias.csv"
    if not caminho.exists():
        return
    df = pd.read_csv(caminho).sort_values("modelo")

    # Três painéis lado a lado (escalas diferentes -> eixos separados)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4))
    ax1.bar(df["modelo"], df["acc_val"] * 100, color=AZUL, width=0.6)
    ax1.set_title("Acurácia de validação (hiperparâmetros padrão)")
    ax1.set_ylabel("Acurácia (%)")
    ax1.set_ylim(0, 100)
    for x, v in zip(df["modelo"], df["acc_val"] * 100):
        ax1.text(x, v + 1, f"{v:.1f}", ha="center", fontsize=9)

    ax2.bar(df["modelo"], df["parametros"] / 1e6, color=AZUL, width=0.6)
    ax2.set_title("Número de parâmetros")
    ax2.set_ylabel("Milhões")
    for x, v in zip(df["modelo"], df["parametros"] / 1e6):
        ax2.text(x, v + 0.03, f"{v:.2f}", ha="center", fontsize=9)

    if "tempo_por_epoca_s" in df:
        ax3.bar(df["modelo"], df["tempo_por_epoca_s"], color=AZUL, width=0.6)
        ax3.set_title("Tempo por época")
        ax3.set_ylabel("Segundos")
        topo = df["tempo_por_epoca_s"].max()
        for x, v in zip(df["modelo"], df["tempo_por_epoca_s"]):
            ax3.text(x, v + topo * 0.02, f"{v:.1f}", ha="center", fontsize=9)
    else:
        ax3.set_visible(False)

    salvar(fig, "topologias.png")


# ---------------- 2) Curvas de treino ----------------
def grafico_curvas(historicos):
    """Acurácia de treino x validação por época, um painel por modelo."""
    n = len(historicos)
    fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 3.8), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, (nome, h) in zip(axes, historicos.items()):
        ep = range(1, len(h["acc_treino"]) + 1)
        ax.plot(ep, np.array(h["acc_treino"]) * 100, color=AZUL, lw=2, label="Treino")
        ax.plot(ep, np.array(h["acc_val"]) * 100, color=LARANJA, lw=2, label="Validação")
        ax.axvline(h["melhor_epoca"], color=TEXTO_2, lw=1, ls="--")
        ax.set_title(nome)
        ax.set_xlabel("Época")
    axes[0].set_ylabel("Acurácia (%)")
    axes[0].legend(loc="lower right")
    fig.suptitle("Curvas de treino (tracejado = melhor época)", color=TEXTO_2, fontsize=10)
    salvar(fig, "curvas_treino.png")


# ---------------- 3) Matriz de confusão ----------------
def matriz_confusao(y_real, y_prev, n_classes=10):
    m = np.zeros((n_classes, n_classes), dtype=int)
    np.add.at(m, (y_real, y_prev), 1)  # linhas = real, colunas = previsto
    return m


def grafico_matriz(m, classes, nome, acc):
    m_pct = m / m.sum(axis=1, keepdims=True) * 100  # normalizada por classe real
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(m_pct, cmap=CMAP_AZUL, vmin=0, vmax=100)
    ax.grid(False)
    for i in range(len(classes)):
        for j in range(len(classes)):
            cor = "white" if m_pct[i, j] > 50 else TEXTO
            ax.text(j, i, f"{m_pct[i, j]:.0f}", ha="center", va="center", fontsize=8, color=cor)
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Classe prevista")
    ax.set_ylabel("Classe real")
    ax.set_title(f"Matriz de confusão — {nome} (acurácia {acc * 100:.2f}%)")
    fig.colorbar(im, ax=ax, fraction=0.046, label="% da classe real")
    salvar(fig, f"matriz_confusao_{nome}.png")


# ---------------- 4) Diferença entre o top-2 ----------------
def teste_mcnemar(acerto_a, acerto_b):
    """McNemar exato: os dois modelos erram de forma significativamente diferente?"""
    b = int(np.sum(acerto_a & ~acerto_b))  # só A acerta
    c = int(np.sum(~acerto_a & acerto_b))  # só B acerta
    n = b + c
    if n == 0:
        return b, c, 1.0
    p = 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n  # binomial bilateral
    return b, c, min(1.0, p)


def comparar_top2(nome_a, nome_b, predicoes, classes, finais):
    y, prev_a = predicoes[nome_a]
    _, prev_b = predicoes[nome_b]
    acerto_a, acerto_b = prev_a == y, prev_b == y

    # Acurácia por classe
    por_classe = pd.DataFrame({
        "classe": classes,
        nome_a: [acerto_a[y == c].mean() for c in range(len(classes))],
        nome_b: [acerto_b[y == c].mean() for c in range(len(classes))],
    })
    por_classe["diferenca"] = por_classe[nome_a] - por_classe[nome_b]
    por_classe.round(4).to_csv(config.DIR_RESULTADOS / "top2_por_classe.csv", index=False)

    # Gráfico de barras agrupadas
    x = np.arange(len(classes))
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.bar(x - 0.2, por_classe[nome_a] * 100, width=0.38, color=AZUL, label=nome_a)
    ax.bar(x + 0.2, por_classe[nome_b] * 100, width=0.38, color=LARANJA, label=nome_b)
    ax.set_xticks(x, classes)
    ax.set_ylabel("Acurácia (%)")
    ax.set_ylim(0, 105)
    ax.set_title(f"Acurácia por classe — {nome_a} x {nome_b}")
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    salvar(fig, "top2_por_classe.png")

    # Concordância e McNemar
    b, c, p = teste_mcnemar(acerto_a, acerto_b)
    texto = [
        f"Comparação {nome_a} x {nome_b} (teste, {len(y)} imagens)",
    ]
    for nome, acerto in ((nome_a, acerto_a), (nome_b, acerto_b)):
        r = finais.set_index("modelo").loc[nome]
        texto.append(f"  {nome} ({r.get('papel', '-')}): acurácia {acerto.mean() * 100:.2f}% | "
                     f"{r['parametros']:,} parâmetros | {r.get('tempo_por_epoca_s', '-')} s/época")
    texto += [
        f"  Mesma previsão: {np.mean(prev_a == prev_b) * 100:.2f}% das imagens",
        f"  Ambos acertam: {np.sum(acerto_a & acerto_b)} | ambos erram: {np.sum(~acerto_a & ~acerto_b)}",
        f"  Só {nome_a} acerta: {b} | só {nome_b} acerta: {c}",
        f"  McNemar (exato): p = {p:.4g} -> "
        + ("diferença SIGNIFICATIVA (p < 0,05)" if p < 0.05 else "diferença NÃO significativa (p >= 0,05)"),
        "",
        "Maiores diferenças por classe:",
        por_classe.reindex(por_classe["diferenca"].abs().sort_values(ascending=False).index)
                  .head(5).round(4).to_string(index=False),
    ]
    with open(config.DIR_RESULTADOS / "top2_comparacao.txt", "w") as f:
        f.write("\n".join(texto))
    print("\n".join("  " + t for t in texto))


# ---------------- 5) CNN x MLP ----------------
def comparar_cnn_mlp(finais):
    df = finais.sort_values("acc_teste", ascending=False)
    # Compara a MLP com a CNN vencedora da busca (ou a de maior acurácia, se não houver papel)
    if "papel" in df:
        melhor_cnn = df[df["papel"] == "vencedora"].iloc[0]
    else:
        melhor_cnn = df[df["tipo"] == "CNN"].iloc[0]
    mlp = df[df["tipo"] == "MLP"].iloc[0]

    tabela = pd.DataFrame([melhor_cnn, mlp])[
        ["modelo", "tipo", "parametros", "acc_val", "acc_teste", "tempo_por_epoca_s"]]
    tabela.to_csv(config.DIR_RESULTADOS / "cnn_vs_mlp.csv", index=False)

    razao = mlp["parametros"] / melhor_cnn["parametros"]
    ganho = (melhor_cnn["acc_teste"] - mlp["acc_teste"]) * 100
    print(f"  {melhor_cnn['modelo']}: {melhor_cnn['acc_teste'] * 100:.2f}% com {melhor_cnn['parametros']:,} parâmetros")
    print(f"  MLP: {mlp['acc_teste'] * 100:.2f}% com {mlp['parametros']:,} parâmetros")
    print(f"  Diferença de acurácia (CNN - MLP): {ganho:+.2f} p.p.")
    print(f"  Razão de parâmetros (MLP / CNN): {razao:.2f}x")

    # Dois painéis: acurácia e parâmetros (escalas diferentes)
    nomes = [melhor_cnn["modelo"], "MLP"]
    cores = [AZUL, LARANJA]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.8))
    acc = [melhor_cnn["acc_teste"] * 100, mlp["acc_teste"] * 100]
    par = [melhor_cnn["parametros"] / 1e6, mlp["parametros"] / 1e6]
    ax1.bar(nomes, acc, color=cores, width=0.5)
    ax1.set_ylim(0, 100)
    ax1.set_title("Acurácia no teste")
    ax1.set_ylabel("Acurácia (%)")
    ax2.bar(nomes, par, color=cores, width=0.5)
    ax2.set_title("Número de parâmetros")
    ax2.set_ylabel("Milhões")
    for ax, vals, fmt in ((ax1, acc, "{:.2f}%"), (ax2, par, "{:.2f} M")):
        for x, v in zip(nomes, vals):
            ax.text(x, v + max(vals) * 0.02, fmt.format(v), ha="center", fontsize=9)
    salvar(fig, "cnn_vs_mlp.png")


# ---------------- 6) Curvas extras ----------------
def grafico_perda(historicos):
    """Perda (cross-entropy) de treino x validação por época, um painel por modelo."""
    n = len(historicos)
    fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 3.8), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, (nome, h) in zip(axes, historicos.items()):
        ep = range(1, len(h["loss_treino"]) + 1)
        ax.plot(ep, h["loss_treino"], color=AZUL, lw=2, label="Treino")
        ax.plot(ep, h["loss_val"], color=LARANJA, lw=2, label="Validação")
        ax.axvline(h["melhor_epoca"], color=TEXTO_2, lw=1, ls="--")
        ax.set_title(nome)
        ax.set_xlabel("Época")
    axes[0].set_ylabel("Perda (cross-entropy)")
    axes[0].legend(loc="upper right")
    fig.suptitle("Perda por época (tracejado = melhor época)", color=TEXTO_2, fontsize=10)
    salvar(fig, "curvas_perda.png")


def grafico_comparacao_modelos(historicos):
    """Validação de todos os modelos nos mesmos eixos (acurácia e perda)."""
    cores = [AZUL, LARANJA, VERDE]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    for (nome, h), cor in zip(historicos.items(), cores):
        ep = range(1, len(h["acc_val"]) + 1)
        be = h["melhor_epoca"]
        ax1.plot(ep, np.array(h["acc_val"]) * 100, color=cor, lw=2, label=nome)
        ax1.plot(be, h["acc_val"][be - 1] * 100, "o", color=cor, ms=8, mec="white", mew=2)
        ax2.plot(ep, h["loss_val"], color=cor, lw=2, label=nome)
        ax2.plot(be, h["loss_val"][be - 1], "o", color=cor, ms=8, mec="white", mew=2)
    ax1.set_title("Acurácia de validação")
    ax1.set_ylabel("Acurácia (%)")
    ax2.set_title("Perda de validação")
    ax2.set_ylabel("Perda (cross-entropy)")
    for ax in (ax1, ax2):
        ax.set_xlabel("Época")
    ax1.legend(loc="lower right")
    fig.suptitle("Comparação dos modelos (ponto = melhor época)", color=TEXTO_2, fontsize=10)
    salvar(fig, "comparacao_modelos.png")


# ---------------- 7) Erros ----------------
def grafico_maiores_confusoes(predicoes, classes, k=8):
    """As k confusões mais frequentes (real -> previsto) de cada modelo."""
    n = len(predicoes)
    fig, axes = plt.subplots(1, n, figsize=(5.5 * n, 3.8), squeeze=False, layout="constrained")
    for ax, (nome, (y, prev)) in zip(axes[0], predicoes.items()):
        m = matriz_confusao(y, prev, len(classes))
        np.fill_diagonal(m, 0)
        idx = np.dstack(np.unravel_index(np.argsort(m, axis=None)[::-1][:k], m.shape))[0]
        rotulos = [f"{classes[i]} → {classes[j]}" for i, j in idx][::-1]
        ax.barh(rotulos, [m[i, j] for i, j in idx][::-1], color=AZUL, height=0.6)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
        ax.set_title(nome)
        ax.set_xlabel("Nº de imagens")
    fig.suptitle("Confusões mais frequentes (real → previsto)", color=TEXTO_2, fontsize=10)
    salvar(fig, "maiores_confusoes.png")


def grafico_exemplos_erros(nome, predicoes, classes, n_lin=3, n_col=6):
    """Imagens do teste que o modelo errou, com real -> previsto."""
    try:
        from dados import carregar_batch
        x, _ = carregar_batch(config.DIR_DADOS / "test_batch")  # (N, 3, 32, 32)
    except Exception as e:  # dataset ausente
        print(f"  (exemplos de erros ignorados: {e})")
        return
    y, prev = predicoes[nome]
    erros = np.where(y != prev)[0]
    escolhidos = np.random.default_rng(config.SEED).choice(erros, n_lin * n_col, replace=False)

    fig, axes = plt.subplots(n_lin, n_col, figsize=(1.9 * n_col, 2.2 * n_lin))
    for ax, i in zip(axes.flat, escolhidos):
        ax.imshow(x[i].transpose(1, 2, 0))
        ax.set_title(f"{classes[y[i]]}\n→ {classes[prev[i]]}", fontsize=8)
        ax.axis("off")
    fig.suptitle(f"Erros de {nome} no teste (real → previsto)", color=TEXTO_2, fontsize=10)
    salvar(fig, f"exemplos_erros_{nome}.png")


# ---------------- Execução ----------------
def gerar_analises():
    finais, historicos, classes, predicoes = carregar_resultados()

    print("\n=== Análise ===")
    grafico_topologias()
    grafico_curvas(historicos)
    grafico_perda(historicos)
    grafico_comparacao_modelos(historicos)

    # Top-2: vencedora primeiro, depois a rival
    cnns = finais[finais["tipo"] == "CNN"]
    if "papel" in cnns:
        cnns = cnns.sort_values("papel", key=lambda s: s.map({"vencedora": 0, "rival": 1}))
    top2 = cnns.head(2)["modelo"].tolist()
    for nome in top2:
        y, prev = predicoes[nome]
        grafico_matriz(matriz_confusao(y, prev, len(classes)), classes, nome, np.mean(y == prev))

    if len(top2) == 2:
        print()
        comparar_top2(top2[0], top2[1], predicoes, classes, finais)

    print("\n=== CNN x MLP ===")
    comparar_cnn_mlp(finais)

    print("\n=== Erros ===")
    grafico_maiores_confusoes(predicoes, classes)
    if top2:
        grafico_exemplos_erros(top2[0], predicoes, classes)  # da vencedora


if __name__ == "__main__":
    gerar_analises()