import csv
import sys

import matplotlib
matplotlib.use("Agg")  # salva o gráfico em arquivo, sem abrir janela
import matplotlib.pyplot as plt
import numpy as np

from Data import RESULTS_DIR, loadFeatures, loadGroups, loadNames
from Gabarito import isBat
from Prospection import NEGATIVE_GROUPS, UNVERIFIED, initialSupervision, prospection
from TrainTest import (K_NEIGHBORS, crossValidation, formatMetrics, knnClassifier, metrics,
                       mlpClassifier, predictProbabilities, setSeed, trainModel)

# semente padrão 42; outra semente pode ser passada na linha de comando: python Main.py 7
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 42
FOLDS = 5
NEIGHBORS_SHOWN = 5  # vizinhos listados na análise de cada erro


def saveCsv(fileName, rows):
    with open(RESULTS_DIR / fileName, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def saveHistory(history):
    saveCsv("rodadas.csv", history)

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
    plt.close()


def savePcaPlot(features, finalClasses, groups):
    # as colunas do wpc50 já são os componentes principais, basta usar as duas primeiras
    isBat = finalClasses == 1
    isMammal = np.zeros(len(features), dtype=bool)
    isMammal[groups["mamiferos"]] = True
    others = ~isMammal & ~isBat
    mammals = isMammal & ~isBat

    plt.figure(figsize=(8, 6))
    plt.scatter(features[others, 0], features[others, 1], s=4, c="lightgray",
                label="outros organismos")
    plt.scatter(features[mammals, 0], features[mammals, 1], s=6, c="cornflowerblue",
                label="outros mamíferos")
    plt.scatter(features[isBat, 0], features[isBat, 1], s=15, c="red", label="morcegos")
    plt.xlabel("Componente principal 1")
    plt.ylabel("Componente principal 2")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "pca.png", dpi=150)
    plt.close()


def nearestBatDistances(features, labels):
    # escala de referência: distância de cada morcego até o morcego mais próximo dele
    bats = np.where(labels == 1)[0]
    distances = []
    for bat in bats:
        toOtherBats = np.linalg.norm(features[bats] - features[bat], axis=1)
        distances.append(np.sort(toOtherBats)[1])  # a posição 0 é o próprio morcego
    return np.array(distances)


def describeErrors(features, labels, names, errors):
    # para entender cada erro: a que distância está o morcego mais próximo
    # e quem são os vizinhos mais próximos entre os 8426 organismos
    text = ""
    for i in errors:
        distances = np.linalg.norm(features - features[i], axis=1)
        distances[i] = np.inf
        text += (f"  {i + 1:5d} {names[i]}: morcego mais próximo a "
                 f"{distances[labels == 1].min():.2f}; vizinhos mais próximos:\n")
        for j in np.argsort(distances)[:NEIGHBORS_SHOWN]:
            batMark = " (morcego)" if labels[j] == 1 else ""
            text += f"          {distances[j]:.2f}  {j + 1:5d} {names[j]}{batMark}\n"
    return text


def evaluate(classifierName, classifier, features, labels, verified, groups, names):
    # validação cruzada no conjunto supervisionado final, no geral e só nos mamíferos
    trueLabels = labels[verified]
    predictions = crossValidation(features[verified], trueLabels, FOLDS, SEED, classifier)
    isMammal = np.isin(verified, groups["mamiferos"])
    errors = verified[predictions != trueLabels]

    return (
        formatMetrics(f"{classifierName} - validação cruzada estratificada ({FOLDS} partes) "
                      f"no conjunto supervisionado ({len(verified)} padrões, "
                      f"{trueLabels.sum()} morcegos)",
                      metrics(trueLabels, predictions))
        + "\n"
        + formatMetrics(f"{classifierName} - mesma validação, só os mamíferos "
                        f"({isMammal.sum()} padrões)",
                        metrics(trueLabels[isMammal], predictions[isMammal]))
        + f"\n{classifierName} - erros (índice, nome, classe real):\n"
        + "".join(f"  {i + 1:5d} {names[i]} ({labels[i]})\n" for i in errors)
        + f"\n{classifierName} - análise dos erros:\n"
        + describeErrors(features, labels, names, errors)
    )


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
    print(f"== Prospecção (semente {SEED}) ==")
    labels, history, checked = prospection(features, names, labels, SEED)
    saveHistory(history)
    saveCsv("conferidos.csv", checked)
    batDistances = nearestBatDistances(features, labels)
    report.append(f"Prospecção (semente {SEED}): {len(history)} rodadas, "
                  f"{len(checked)} nomes conferidos, "
                  f"{history[-1]['total_morcegos']} morcegos na base, "
                  f"{history[-1]['total_verificados']} organismos verificados\n")
    report.append(f"Distância de cada morcego ao morcego mais próximo: mediana "
                  f"{np.median(batDistances):.2f}, máxima {batDistances.max():.2f}\n")

    # 3) teste de desempenho: MLP comparada com um classificador simples (k-NN)
    verified = np.where(labels != UNVERIFIED)[0]
    mlpText = evaluate("MLP", mlpClassifier, features, labels, verified, groups, names)
    knnText = evaluate(f"k-NN (k={K_NEIGHBORS})", knnClassifier,
                       features, labels, verified, groups, names)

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
    savePcaPlot(features, finalClasses, groups)

    # 5) comparação com o gabarito (GBIF)
    unverifiedText = (
        f"Organismos nunca conferidos: {len(unverified)} | previstos como morcego pelo modelo: "
        f"{int(finalClasses[unverified].sum())} | morcegos entre eles segundo o GBIF: "
        f"{int(truth[unverified].sum())}\n")
    finalText = formatMetrics(
        "Classificação final dos 8426 comparada com o gabarito (GBIF)",
        metrics(truth, finalClasses))

    report += [mlpText, knnText, unverifiedText, finalText]
    text = "\n".join(report)
    print("\n" + text)
    with open(RESULTS_DIR / "metricas.txt", "w", encoding="utf-8") as f:
        f.write(text)


if __name__ == "__main__":
    main()
