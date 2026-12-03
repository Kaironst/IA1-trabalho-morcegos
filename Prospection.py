import numpy as np

from Gabarito import genus, isBat
from TrainTest import trainModel, predictProbabilities

UNVERIFIED = -1

# pesquisa preliminar: gêneros de morcegos bem conhecidos
#   Pteropus (raposas-voadoras), Rhinolophus (morcego-ferradura),
#   Artibeus (morcego-frugívoro comum no Brasil), Desmodus (morcego-vampiro)
SEED_GENERA = {"Pteropus", "Rhinolophus", "Artibeus", "Desmodus"}

# grupos do .mat do professor que com certeza não contêm morcegos
NEGATIVE_GROUPS = ["aves", "peixes", "plantas", "repteis1", "repteis2"]

TOP_MLP = 20     # candidatos com maior probabilidade na MLP, por rodada
NEIGHBORS = 3    # vizinhos mais próximos de cada morcego conhecido, por rodada
MAX_ROUNDS = 30


def initialSupervision(names, groups):
    # -1 = não verificado, 1 = morcego, 0 = outro
    labels = np.full(len(names), UNVERIFIED, dtype=int)

    for groupName in NEGATIVE_GROUPS:
        labels[groups[groupName]] = 0

    for index, name in enumerate(names):
        if genus(name) in SEED_GENERA:
            labels[index] = 1

    return labels


def topMlpCandidates(features, labels, seed):
    # treina com tudo que já foi verificado e pontua os não verificados
    verified = np.where(labels != UNVERIFIED)[0]
    model = trainModel(features[verified], labels[verified], seed)
    probabilities = predictProbabilities(model, features)

    unverified = np.where(labels == UNVERIFIED)[0]
    ranking = unverified[np.argsort(-probabilities[unverified])]
    return set(ranking[:TOP_MLP].tolist())


def nearestNeighborCandidates(features, labels):
    # para cada morcego conhecido, os organismos não verificados mais próximos
    # dele no espaço das 50 características (distância euclidiana)
    unverifiedMask = labels == UNVERIFIED
    candidates = set()
    for bat in np.where(labels == 1)[0]:
        distances = np.linalg.norm(features - features[bat], axis=1)
        distances[~unverifiedMask] = np.inf
        nearest = np.argsort(distances)[:NEIGHBORS]
        candidates.update(i for i in nearest.tolist() if unverifiedMask[i])
    return candidates


def suggestedBy(index, mlpCandidates, knnCandidates):
    if index in mlpCandidates and index in knnCandidates:
        return "MLP e vizinhos"
    return "MLP" if index in mlpCandidates else "vizinhos"


def prospection(features, names, labels, seed):
    labels = labels.copy()
    history = []
    checked = []  # registro de cada nome conferido: rodada, quem sugeriu e resultado

    for roundNumber in range(1, MAX_ROUNDS + 1):
        mlpCandidates = topMlpCandidates(features, labels, seed + roundNumber)
        knnCandidates = nearestNeighborCandidates(features, labels)
        candidates = mlpCandidates | knnCandidates

        # conferência pelo nome: o gênero está na lista de morcegos do GBIF?
        newBats = []
        for index in sorted(candidates):
            labels[index] = 1 if isBat(names[index]) else 0
            if labels[index] == 1:
                newBats.append(index)
            checked.append({
                "rodada": roundNumber,
                "indice": index + 1,
                "nome": names[index],
                "sugerido_por": suggestedBy(index, mlpCandidates, knnCandidates),
                "classe": int(labels[index]),
            })

        record = {
            "rodada": roundNumber,
            "candidatos": len(candidates),
            "novos_morcegos": len(newBats),
            "novos_via_mlp": sum(1 for i in newBats if i in mlpCandidates),
            "novos_via_vizinhos": sum(1 for i in newBats if i in knnCandidates),
            "total_morcegos": int(np.sum(labels == 1)),
            "total_verificados": int(np.sum(labels != UNVERIFIED)),
        }
        history.append(record)
        print(f"Rodada {roundNumber:2d}: {record['candidatos']:3d} candidatos conferidos, "
              f"{record['novos_morcegos']:2d} morcegos novos "
              f"(MLP {record['novos_via_mlp']}, vizinhos {record['novos_via_vizinhos']}) "
              f"-> total {record['total_morcegos']} morcegos")
        for index in newBats:
            print(f"    + {index + 1:5d} {names[index]}")

        # critério de parada: rodada sem nenhum morcego novo
        if not newBats:
            break

    return labels, history, checked
