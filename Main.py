import csv

import matplotlib
matplotlib.use("Agg")  # salva o gráfico em arquivo, sem abrir janela
import matplotlib.pyplot as plt
import numpy as np

from Data import RESULTS_DIR, loadFeatures, loadGroups, loadNames
from Gabarito import isBat
from Prospection import NEGATIVE_GROUPS, UNVERIFIED, initialSupervision, prospection
from TrainTest import (crossValidation, formatMetrics, metrics, predictProbabilities,
                       setSeed, trainModel)

SEED = 42
FOLDS = 5


def saveHistory(history):
    with open(RESULTS_DIR / "rodadas.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

    rounds = [h["rodada"] for h in history]
    plt.figure(figsize=(7, 4))
    plt.bar(rounds, [h["novos_morcegos"] for h in history], label="morcegos novos na rodada")
    plt.plot(rounds, [h["total_morcegos"] for h in history], "o-", color="black",
             label="total de morcegos na base")
    plt.xlabel("Rodada de prospecção")
    plt.ylabel("Morcegos")
    plt.xticks(rounds)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "rodadas.png", dpi=150)


def main():
    setSeed(SEED)
    RESULTS_DIR.mkdir(exist_ok=True)
    report = []

    features = loadFeatures()
    names = loadNames()
    groups = loadGroups()
    truth = np.array([1 if isBat(name) else 0 for name in names])  # gabarito (GBIF)

    # 1) supervisão inicial
    print("== Supervisão inicial ==")
    for groupName in NEGATIVE_GROUPS:
        batsInGroup = int(truth[groups[groupName]].sum())
        print(f"  {groupName:10s}: {len(groups[groupName]):5d} organismos "
              f"(morcegos no grupo: {batsInGroup})")
    labels = initialSupervision(names, groups)
    print(f"  Positivos iniciais: {np.sum(labels == 1)} | negativos iniciais: "
          f"{np.sum(labels == 0)} | não verificados: {np.sum(labels == UNVERIFIED)}\n")
    report.append(f"Supervisão inicial: {np.sum(labels == 1)} positivos, "
                  f"{np.sum(labels == 0)} negativos, "
                  f"{np.sum(labels == UNVERIFIED)} não verificados\n")

    # 2) enriquecimento da base (prospecção em rodadas)
    print("== Prospecção ==")
    labels, history = prospection(features, names, labels, SEED)
    saveHistory(history)
    checkedNames = sum(h["candidatos"] for h in history)
    report.append(f"Prospecção: {len(history)} rodadas, {checkedNames} nomes conferidos, "
                  f"{history[-1]['total_morcegos']} morcegos na base, "
                  f"{history[-1]['total_verificados']} organismos verificados\n")

    # 3) teste de desempenho: validação cruzada no conjunto supervisionado final
    verified = np.where(labels != UNVERIFIED)[0]
    cvPredictions = crossValidation(features[verified], labels[verified], FOLDS, SEED)
    cvText = formatMetrics(
        f"Validação cruzada estratificada ({FOLDS} partes) no conjunto supervisionado "
        f"({len(verified)} padrões, {np.sum(labels == 1)} morcegos)",
        metrics(labels[verified], cvPredictions))

    # mesma validação olhando só os mamíferos (os negativos mais difíceis)
    isMammal = np.isin(verified, groups["mamiferos"])
    mammalText = formatMetrics(
        f"Mesma validação, só os mamíferos do conjunto supervisionado ({isMammal.sum()} padrões)",
        metrics(labels[verified][isMammal], cvPredictions[isMammal]))

    cvErrors = verified[cvPredictions != labels[verified]]
    errorsText = "Erros da validação cruzada (índice, nome, classe real):\n" + "".join(
        f"  {i + 1:5d} {names[i]} ({labels[i]})\n" for i in cvErrors)

    # 4) aplicação: modelo final treinado com toda a base supervisionada
    finalModel = trainModel(features[verified], labels[verified], SEED, verbose=True)
    probabilities = predictProbabilities(finalModel, features)
    unverified = np.where(labels == UNVERIFIED)[0]
    finalClasses = labels.copy()
    finalClasses[unverified] = (probabilities[unverified] >= 0.5).astype(int)

    np.savetxt(RESULTS_DIR / "classes.txt", finalClasses, fmt="%d")
    batIndices = np.where(finalClasses == 1)[0] + 1  # números de ordem começando em 1
    np.savetxt(RESULTS_DIR / "indices_morcegos.txt", batIndices, fmt="%d")
    with open(RESULTS_DIR / "morcegos.txt", "w", encoding="utf-8") as f:
        for index in batIndices:
            f.write(f"{index}\t{names[index - 1]}\n")

    # 5) comparação com o gabarito (GBIF)
    unverifiedText = (
        f"Organismos nunca conferidos: {len(unverified)} | previstos como morcego pelo modelo: "
        f"{int(finalClasses[unverified].sum())} | morcegos entre eles segundo o GBIF: "
        f"{int(truth[unverified].sum())}\n")
    finalText = formatMetrics(
        "Classificação final dos 8426 comparada com o gabarito (GBIF)",
        metrics(truth, finalClasses))

    report += [cvText, mammalText, errorsText, unverifiedText, finalText]
    text = "\n".join(report)
    print("\n" + text)
    with open(RESULTS_DIR / "metricas.txt", "w", encoding="utf-8") as f:
        f.write(text)


if __name__ == "__main__":
    main()
