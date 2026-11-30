# É morcego?

Trabalho de Reconhecimento de Padrões (DS803 - UFPR): encontrar os morcegos entre os 8426 organismos de `data/wpc50.dat`.

## Como rodar

Precisa de Python 3.10 ou mais novo.

```
pip install torch numpy h5py matplotlib
python Main.py
```

Leva cerca de 40 segundos. Os resultados ficam na pasta `resultados/`:

- `classes.txt`: classe de cada um dos 8426 organismos (1 = morcego, 0 = outro)
- `indices_morcegos.txt`: números de ordem dos morcegos (começando em 1)
- `morcegos.txt`: número e nome de cada morcego
- `rodadas.csv` e `rodadas.png`: morcegos encontrados em cada rodada
- `pca.png`: organismos nos 2 primeiros componentes principais, com os morcegos destacados
- `metricas.txt`: matriz de confusão, acurácia, sensibilidade, precisão etc., da MLP e do k-NN usado para comparação

Se no Windows o torch der erro ao carregar uma DLL, instale o [Microsoft Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe).

## Arquivos

- `Main.py`: roda tudo
- `Prospection.py`: supervisão inicial e rodadas de busca por novos morcegos
- `TrainTest.py`: treino da rede, k-NN para comparação, métricas e validação cruzada
- `NeuralNetwork.py` / `SpeciesDataset.py`: a rede (MLP) e o dataset
- `Data.py`: leitura dos dados
- `Gabarito.py`: lista de gêneros de morcegos (GBIF), usada para conferir os candidatos pelo nome
