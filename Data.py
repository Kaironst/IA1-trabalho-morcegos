from pathlib import Path

import h5py
import numpy as np

# caminhos relativos a este arquivo: os scripts funcionam de qualquer pasta
ROOT_DIR = Path(__file__).parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "resultados"

# grupos do arquivo RSMmitosmpsinds.mat (material do professor, pasta Sweep_Mitocondrial)
GROUPS = {
    "mamiferos": "Imam1",
    "aves": "Iaves1",
    "peixes": "Ipeix1",
    "plantas": "Iplan1",
    "repteis1": "Irept1",
    "repteis2": "Irept2",
}


def loadFeatures():
    # 8426 linhas x 50 características (componentes principais do SWeeP)
    return np.loadtxt(DATA_DIR / "wpc50.dat", dtype=np.float32)


def loadNames():
    with open(DATA_DIR / "Names.txt", "r", encoding="utf-8") as f:
        return [line.strip() for line in f]


def loadGroups():
    # o .mat é versão 7.3 (formato HDF5), por isso é lido com h5py.
    # os índices vêm do MATLAB (começam em 1) e são convertidos para começar em 0.
    groups = {}
    with h5py.File(DATA_DIR / "RSMmitosmpsinds.mat", "r") as f:
        struct = f["RSMmitosmpsinds"]
        for groupName, field in GROUPS.items():
            indices = np.array(struct[field]).astype(int).ravel() - 1
            groups[groupName] = indices
    return groups
