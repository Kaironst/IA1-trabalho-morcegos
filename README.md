# É morcego?

**Reconhecimento de padrões em genomas mitocondriais**

DS803 - Inteligência Computacional Aplicada I · TADS/UFPR · Prof. Roberto Tadeu Raittz

Encontrar os morcegos entre 8426 organismos usando só 50 características extraídas dos seus genomas mitocondriais (SWeeP + PCA). Os dados chegam sem classe: a maior parte do trabalho é montar o conjunto supervisionado, em rodadas de prospecção que combinam uma rede neural MLP e a busca pelos vizinhos mais próximos.

O relatório completo está em [relatorio.md](relatorio.md).

## Resultados

| | |
|---|---|
| Morcegos encontrados | **79 de 79**, em 3 rodadas |
| Nomes conferidos | **176** (cerca de 2% da lista) |
| Sensibilidade (validação cruzada) | **100%** |
| Precisão (validação cruzada) | **97,53%** |
| Acurácia (validação cruzada) | **99,95%** |

<p align="center">
  <img src="resultados/pca.png" alt="Organismos nos 2 primeiros componentes principais, com os morcegos em vermelho" width="560">
</p>

## Como funciona

1. **Supervisão inicial:** 17 morcegos de 4 gêneros conhecidos (*Pteropus*, *Rhinolophus*, *Artibeus* e *Desmodus*) como positivos, e aves, peixes, plantas e répteis (índices do `RSMmitosmpsinds.mat`) como negativos.
2. **Prospecção em rodadas:** a cada rodada, a MLP sugere os 20 organismos com maior probabilidade de serem morcegos, e a busca por vizinhos sugere os 3 mais próximos de cada morcego já conhecido. Os candidatos são conferidos pelo nome (gêneros da ordem Chiroptera no GBIF) e entram na base.
3. **Parada:** quando uma rodada não traz nenhum morcego novo.
4. **Teste:** validação cruzada estratificada com 5 partes no conjunto supervisionado, comparando a MLP com um k-NN (k = 3), e análise dos erros.
5. **Aplicação:** o modelo final classifica os organismos que nunca foram conferidos.

## Como rodar

Precisa de Python 3.10 ou mais novo.

```bash
pip install torch numpy h5py matplotlib
python Main.py
```

Leva cerca de 40 segundos e usa a semente 42. Para repetir com outra semente, passe o número na linha de comando, por exemplo `python Main.py 7`. Os arquivos de `resultados/` são sobrescritos.

> Se no Windows o torch der erro ao carregar uma DLL, instale o [Microsoft Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe).

### Conferência do PCA (opcional)

`ConferePCA.py` confere que o `wpc50.dat` é a projeção dos vetores SWeeP de 600 dimensões nos seus 50 primeiros componentes principais. Precisa do `W600.dat` do material da disciplina (pasta `Conjuntos_Padrões/Sweep_Mitocondrial`, 80 MB, não incluído aqui):

```bash
python ConferePCA.py caminho/para/W600.dat
```

## Resultados gerados

Ficam na pasta `resultados/`:

| Arquivo | Conteúdo |
|---|---|
| `classes.txt` | classe de cada um dos 8426 organismos (1 = morcego, 0 = outro) |
| `indices_morcegos.txt` | números de ordem dos morcegos (começando em 1) |
| `morcegos.txt` | número e nome de cada morcego |
| `conferidos.csv` | cada nome conferido na prospecção, com a rodada, a estratégia que o sugeriu (MLP, vizinhos ou as duas) e a classe |
| `rodadas.csv`, `rodadas.png` | morcegos encontrados em cada rodada |
| `pca.png` | organismos nos 2 primeiros componentes principais, com os morcegos destacados |
| `metricas.txt` | matrizes de confusão e medidas (acurácia, sensibilidade, especificidade, precisão e F1) da MLP e do k-NN, e a análise dos erros |

## Estrutura do código

| Arquivo | Papel |
|---|---|
| `Main.py` | roda o processo inteiro e salva os resultados |
| `Prospection.py` | supervisão inicial e rodadas de prospecção |
| `TrainTest.py` | treino da MLP, k-NN, métricas e validação cruzada |
| `NeuralNetwork.py` | a rede MLP (50 → 128 → 64 → 1) |
| `SpeciesDataset.py` | dataset do PyTorch |
| `Data.py` | leitura dos dados |
| `Gabarito.py` | gêneros de morcegos (GBIF), usados para conferir os candidatos pelo nome |
| `ConferePCA.py` | conferência de que o `wpc50.dat` vem do PCA do `W600.dat` |

## Equipe

- Bruno Kussen
- Felyppe Marcelo da Silva
- Pedro Novak Wosch
