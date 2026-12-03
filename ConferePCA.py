# Confere de onde vêm as 50 características do wpc50.dat.
# Hipótese: são a projeção dos vetores SWeeP de 600 dimensões (W600.dat, do material da
# disciplina, pasta Conjuntos_Padrões/Sweep_Mitocondrial) nos 50 primeiros componentes
# principais, calculados sem centralizar os dados (SVD da própria matriz W600).
#
# Uso: python ConferePCA.py caminho/para/W600.dat
import sys

import numpy as np

from Data import loadFeatures

COMPONENTS = 50


def main():
    if len(sys.argv) < 2:
        sys.exit("Uso: python ConferePCA.py caminho/para/W600.dat")

    w600 = np.loadtxt(sys.argv[1])
    wpc50 = loadFeatures().astype(np.float64)

    # componentes principais = vetores singulares à direita da matriz W600
    _, singularValues, components = np.linalg.svd(w600, full_matrices=False)
    projection = w600 @ components[:COMPONENTS].T

    # o sinal de cada componente é arbitrário: alinha com o sinal do wpc50 antes de comparar
    signs = np.sign(np.sum(projection * wpc50, axis=0))
    difference = np.abs(projection * signs - wpc50).max()

    columnNorms = np.linalg.norm(wpc50, axis=0)
    gram = wpc50.T @ wpc50
    offDiagonal = np.abs(gram - np.diag(np.diag(gram))).max() / np.diag(gram).max()

    print(f"W600: {w600.shape[0]} x {w600.shape[1]} | wpc50: {wpc50.shape[0]} x {wpc50.shape[1]}")
    print(f"Maior diferença entre a projeção do W600 e o wpc50: {difference:.1e}")
    print(f"Colunas do wpc50 ortogonais (maior produto interno relativo): {offDiagonal:.1e}")
    print(f"Normas das colunas em ordem decrescente: {bool(np.all(np.diff(columnNorms) <= 0))} "
          f"(primeiras: {np.round(columnNorms[:3], 1)}, valores singulares: "
          f"{np.round(singularValues[:3], 1)})")


if __name__ == "__main__":
    main()
