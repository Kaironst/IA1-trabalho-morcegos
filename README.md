# É morcego?

Trabalho de Reconhecimento de Padrões (DS803 - UFPR): encontrar os morcegos entre os 8426 organismos de `data/wpc50.dat`. O relatório está em [relatorio.md](relatorio.md).

## Como rodar

Precisa de Python 3.10 ou mais novo.

```
pip install torch numpy h5py matplotlib
python Main.py
```

Leva cerca de 40 segundos e usa a semente 42. Para repetir com outra semente: `python Main.py 7` (os arquivos de `resultados/` são sobrescritos).

Os resultados ficam na pasta `resultados/`:

- `classes.txt`: classe de cada um dos 8426 organismos (1 = morcego, 0 = outro)
- `indices_morcegos.txt`: números de ordem dos morcegos (começando em 1)
- `morcegos.txt`: número e nome de cada morcego
- `rodadas.csv` e `rodadas.png`: morcegos encontrados em cada rodada
- `conferidos.csv`: cada nome conferido na prospecção, com a rodada, a estratégia que o sugeriu (MLP, vizinhos ou as duas) e a classe
- `pca.png`: organismos nos 2 primeiros componentes principais, com os morcegos destacados
- `metricas.txt`: matriz de confusão, acurácia, sensibilidade, precisão etc., da MLP e do k-NN usado para comparação, e a análise dos erros (vizinhos mais próximos de cada organismo classificado errado)

Se no Windows o torch der erro ao carregar uma DLL, instale o [Microsoft Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe).

### Conferência do PCA (opcional)

`ConferePCA.py` confere que o `wpc50.dat` é a projeção dos vetores SWeeP de 600 dimensões nos 50 primeiros componentes principais. Precisa do `W600.dat` do material da disciplina (pasta `Conjuntos_Padrões/Sweep_Mitocondrial`, 80 MB, não incluído aqui):

```
python ConferePCA.py caminho/para/W600.dat
```

## Arquivos

- `Main.py`: roda tudo
- `Prospection.py`: supervisão inicial e rodadas de busca por novos morcegos
- `TrainTest.py`: treino da rede, k-NN para comparação, métricas e validação cruzada
- `NeuralNetwork.py` / `SpeciesDataset.py`: a rede (MLP) e o dataset
- `Data.py`: leitura dos dados
- `Gabarito.py`: lista de gêneros de morcegos (GBIF), usada para conferir os candidatos pelo nome
- `ConferePCA.py`: conferência de que o `wpc50.dat` vem do PCA do `W600.dat`
