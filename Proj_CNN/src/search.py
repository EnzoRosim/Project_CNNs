"""
Busca de hiperparâmetros em duas etapas:
  1) Treina todas as topologias CNN com os hiperparâmetros padrão
     e escolhe a vencedora (acurácia x tempo, ver config).
  2) Busca em grade só na topologia vencedora e na MLP.
Resultados salvos em CSV a cada experimento (dá para retomar se cair).
"""
import itertools
import json

import pandas as pd

import config
from dados import criar_dataloaders
from modelos import contar_parametros, criar_cnn, criar_mlp
from treino import fixar_seed, treinar

_cache_loaders = {}


def obter_loaders(batch_size):
    """Evita recarregar o dataset para cada experimento."""
    if batch_size not in _cache_loaders:
        _cache_loaders[batch_size] = criar_dataloaders(batch_size)
    return _cache_loaders[batch_size]


def expandir_grade(grade):
    """Gera todas as combinações; 'otimizador' vira pares (otimizador, lr)."""
    grade = dict(grade)
    pares = [(o, lr) for o, lrs in grade.pop("otimizador").items() for lr in lrs]
    chaves = list(grade)
    for (otim, lr), valores in itertools.product(pares, itertools.product(*grade.values())):
        yield {"otimizador": otim, "taxa_aprendizado": lr, **dict(zip(chaves, valores))}


def rodar_experimento(tipo, nome, params, epocas):
    """Treina um modelo com os parâmetros dados e retorna uma linha de resultado."""
    fixar_seed()
    tr, val, _, _ = obter_loaders(params["batch_size"])

    if tipo == "cnn":
        modelo = criar_cnn(nome, dropout=params.get("dropout"))
    else:
        modelo = criar_mlp(params["camadas"], dropout=params["dropout"])

    hist = treinar(modelo, tr, val, epocas=epocas, lr=params["taxa_aprendizado"],
                   otimizador=params["otimizador"], verbose=False)

    return {
        "modelo": nome,
        **{k: json.dumps(v) if isinstance(v, list) else v for k, v in params.items()},
        "parametros": contar_parametros(modelo),
        "acc_val": round(hist["melhor_acc_val"], 4),
        "melhor_epoca": hist["melhor_epoca"],
        "tempo_s": hist["tempo_s"],
        "tempo_por_epoca_s": round(hist["tempo_s"] / len(hist["acc_val"]), 2),
    }


def executar(experimentos, arquivo_csv, epocas):
    """Roda a lista de (tipo, nome, params), pulando os já salvos no CSV."""
    caminho = config.DIR_RESULTADOS / arquivo_csv
    config.DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(caminho) if caminho.exists() else pd.DataFrame()
    feitos = set(df["id"]) if "id" in df else set()

    for i, (tipo, nome, params) in enumerate(experimentos, 1):
        id_exp = f"{nome}|{json.dumps(params, sort_keys=True)}"
        if id_exp in feitos:
            continue
        print(f"[{i}/{len(experimentos)}] {nome} {params}")
        linha = rodar_experimento(tipo, nome, params, epocas)
        print(f"    -> acc_val {linha['acc_val']:.4f} | {linha['tempo_s']} s")

        df = pd.concat([df, pd.DataFrame([{"id": id_exp, **linha}])], ignore_index=True)
        df.to_csv(caminho, index=False)  # salva a cada experimento

    return df.drop(columns="id").sort_values("acc_val", ascending=False).reset_index(drop=True)


def etapa_topologias():
    """Etapa 1: todas as topologias CNN com os hiperparâmetros padrão."""
    padrao = {"otimizador": config.OTIMIZADOR, "taxa_aprendizado": config.TAXA_APRENDIZADO,
              "batch_size": config.BATCH_SIZE}
    exps = [("cnn", nome, {**padrao, "dropout": topo["dropout"]})
            for nome, topo in config.TOPOLOGIAS_CNN.items()]
    return executar(exps, "etapa1_topologias.csv", config.EPOCAS_BUSCA)


def busca_cnn(nome):
    """Etapa 2: busca em grade só na topologia vencedora."""
    exps = [("cnn", nome, p) for p in expandir_grade(config.BUSCA_CNN)]
    return executar(exps, "busca_cnn.csv", config.EPOCAS_BUSCA)


def busca_mlp():
    exps = [("mlp", "MLP", p) for p in expandir_grade(config.BUSCA_MLP)]
    return executar(exps, "busca_mlp.csv", config.EPOCAS_BUSCA)


def escolher_vencedora(df_topo):
    """
    Entre as topologias com acurácia >= melhor - TOLERANCIA_ACC,
    vence a de menor tempo por época (ou a fixada no config).
    """
    if config.TOPOLOGIA_FIXA:
        print(f"Vencedora (manual): {config.TOPOLOGIA_FIXA}")
        return config.TOPOLOGIA_FIXA

    # Tempo por época: justo mesmo se o early stopping parar cada uma numa época diferente
    col_tempo = "tempo_por_epoca_s" if "tempo_por_epoca_s" in df_topo else "tempo_s"
    melhor_acc = df_topo["acc_val"].max()
    empatadas = df_topo[df_topo["acc_val"] >= melhor_acc - config.TOLERANCIA_ACC]
    vencedora = empatadas.sort_values(col_tempo).iloc[0]

    print(f"Topologias a até {config.TOLERANCIA_ACC * 100:.1f} p.p. da melhor: "
          f"{empatadas['modelo'].tolist()}")
    print(f"Vencedora (mais rápida entre elas): {vencedora['modelo']} "
          f"| acc_val {vencedora['acc_val']:.4f} | {vencedora[col_tempo]} s")
    return vencedora["modelo"]


def melhor_config(df, nome=None):
    """Melhor linha do resultado (opcionalmente de um modelo) como dict de parâmetros."""
    if nome is not None:
        df = df[df["modelo"] == nome]
    linha = df.sort_values("acc_val", ascending=False).iloc[0].to_dict()
    if "camadas" in linha:
        linha["camadas"] = json.loads(linha["camadas"])
    return linha


def rodar_busca_completa():
    """
    Executa as duas etapas. Retorna {nome: config} com o 'papel' de cada modelo:
      vencedora -> topologia escolhida, com os hiperparâmetros da busca
      rival     -> maior acurácia entre as outras topologias, hiperparâmetros padrão
      mlp       -> melhor MLP da busca
    """
    print("=== Etapa 1: topologias CNN ===")
    df_topo = etapa_topologias()
    print(df_topo.drop(columns=["otimizador", "taxa_aprendizado", "batch_size"], errors="ignore").to_string(index=False))

    vencedora = escolher_vencedora(df_topo)
    rival = df_topo[df_topo["modelo"] != vencedora].iloc[0]["modelo"]  # df já ordenado por acc
    print(f"Rival (top-2, maior acurácia entre as demais): {rival}")

    print(f"\n=== Etapa 2: busca em grade na {vencedora} ===")
    df_cnn = busca_cnn(vencedora)

    print("\n=== Etapa 2: busca em grade na MLP ===")
    df_mlp = busca_mlp()

    melhores = {
        vencedora: {**melhor_config(df_cnn, vencedora), "papel": "vencedora"},
        rival: {**melhor_config(df_topo, rival), "papel": "rival"},
        "MLP": {**melhor_config(df_mlp), "papel": "mlp"},
    }

    print("\n=== Configurações para o treino final ===")
    for nome, cfg in melhores.items():
        print(f"{nome} ({cfg['papel']}): otimizador={cfg['otimizador']}, lr={cfg['taxa_aprendizado']}, "
              f"batch={cfg['batch_size']}, dropout={cfg['dropout']}")
    return melhores


if __name__ == "__main__":
    print(f"Dispositivo: {config.DEVICE}\n")
    rodar_busca_completa()