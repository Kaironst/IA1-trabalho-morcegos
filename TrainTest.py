import random

import numpy as np
import torch
from torch import nn
import torch.optim as optim
from torch.utils.data import DataLoader

from SpeciesDataset import SpeciesDataset
from NeuralNetwork import NeuralNetwork

device = torch.accelerator.current_accelerator(
).type if torch.accelerator.is_available() else "cpu"

EPOCHS = 40
BATCH_SIZE = 64
LEARNING_RATE = 0.001


def setSeed(seed):
    # mesma semente em todas as bibliotecas = resultados reproduzíveis
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def trainingLoop(dataloader, model, lossFunction, optimizer):
    model.train()
    totalLoss = 0

    for features, labels in dataloader:
        features = features.to(device)
        # saída da rede é [batch_size, 1], então a classe também precisa ser [batch_size, 1]
        labels = labels.to(device).unsqueeze(1)

        prediction = model(features)
        loss = lossFunction(prediction, labels)

        # backpropagation: zera gradiente, calcula o novo e atualiza os pesos
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        totalLoss += loss.item()

    return totalLoss / len(dataloader)


def trainModel(features, labels, seed, verbose=False):
    setSeed(seed)
    model = NeuralNetwork().to(device)

    # desbalanceamento: há muito mais negativos que morcegos.
    # pos_weight = negativos / positivos faz cada erro em um morcego pesar mais na loss
    positives = labels.sum()
    negatives = len(labels) - positives
    posWeight = torch.tensor([negatives / positives], dtype=torch.float32).to(device)
    lossFunction = nn.BCEWithLogitsLoss(pos_weight=posWeight)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    loader = DataLoader(SpeciesDataset(features, labels),
                        batch_size=BATCH_SIZE, shuffle=True)

    for epoch in range(EPOCHS):
        avgLoss = trainingLoop(loader, model, lossFunction, optimizer)
        if verbose:
            print(f"Época {epoch + 1:2d} | loss médio: {avgLoss:.4f}")

    return model


def predictProbabilities(model, features):
    # modo de avaliação, sem gradientes (só são necessários no treino)
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(features, dtype=torch.float32).to(device))
        # sigmoid transforma o logit em probabilidade de ser morcego (0 a 1)
        return torch.sigmoid(logits).squeeze(1).cpu().numpy()


def confusionMatrix(trueLabels, predictions):
    tp = int(np.sum((predictions == 1) & (trueLabels == 1)))
    tn = int(np.sum((predictions == 0) & (trueLabels == 0)))
    fp = int(np.sum((predictions == 1) & (trueLabels == 0)))
    fn = int(np.sum((predictions == 0) & (trueLabels == 1)))
    return tp, tn, fp, fn


def safeDivision(a, b):
    return a / b if b > 0 else 0.0


def metrics(trueLabels, predictions):
    tp, tn, fp, fn = confusionMatrix(trueLabels, predictions)
    sensitivity = safeDivision(tp, tp + fn)   # dos morcegos reais, quantos foram achados
    precision = safeDivision(tp, tp + fp)     # dos previstos como morcego, quantos são
    return {
        "VP": tp, "VN": tn, "FP": fp, "FN": fn,
        "acuracia": safeDivision(tp + tn, tp + tn + fp + fn),
        "sensibilidade": sensitivity,
        "especificidade": safeDivision(tn, tn + fp),
        "precisao": precision,
        "f1": safeDivision(2 * precision * sensitivity, precision + sensitivity),
    }


def formatMetrics(title, m):
    return (
        f"{title}\n"
        f"  Matriz de confusão:          previsto 1   previsto 0\n"
        f"    real 1 (morcego)          {m['VP']:10d}   {m['FN']:10d}\n"
        f"    real 0 (outro)            {m['FP']:10d}   {m['VN']:10d}\n"
        f"  Acurácia:       {m['acuracia']:.4f}\n"
        f"  Sensibilidade:  {m['sensibilidade']:.4f}\n"
        f"  Especificidade: {m['especificidade']:.4f}\n"
        f"  Precisão:       {m['precisao']:.4f}\n"
        f"  F1-score:       {m['f1']:.4f}\n"
    )


def stratifiedFolds(labels, k, seed):
    # divide os índices em k partes mantendo a mesma proporção de morcegos em cada uma
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(k)]
    for classValue in (0, 1):
        indices = np.where(labels == classValue)[0]
        rng.shuffle(indices)
        for position, index in enumerate(indices):
            folds[position % k].append(index)
    return [np.array(fold) for fold in folds]


def mlpClassifier(trainFeatures, trainLabels, testFeatures, seed):
    model = trainModel(trainFeatures, trainLabels, seed)
    return (predictProbabilities(model, testFeatures) >= 0.5).astype(int)


K_NEIGHBORS = 3


def knnClassifier(trainFeatures, trainLabels, testFeatures, seed):
    # classificador simples, usado para comparar com a MLP:
    # cada padrão recebe a classe da maioria dos seus K vizinhos mais próximos no treino
    predictions = np.zeros(len(testFeatures), dtype=int)
    for i, pattern in enumerate(testFeatures):
        distances = np.linalg.norm(trainFeatures - pattern, axis=1)
        nearest = np.argsort(distances)[:K_NEIGHBORS]
        predictions[i] = int(trainLabels[nearest].sum() > K_NEIGHBORS / 2)
    return predictions


def crossValidation(features, labels, k, seed, classifier):
    # cada padrão é testado por um modelo que não o viu no treino
    predictions = np.zeros(len(labels), dtype=int)
    for foldNumber, testIdx in enumerate(stratifiedFolds(labels, k, seed)):
        trainIdx = np.setdiff1d(np.arange(len(labels)), testIdx)
        predictions[testIdx] = classifier(features[trainIdx], labels[trainIdx],
                                          features[testIdx], seed + foldNumber)
    return predictions
