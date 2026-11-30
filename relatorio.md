# Reconhecimento de padrões: é morcego?

**DS803 - Inteligência Computacional Aplicada I - TADS/UFPR - Prof. Roberto Tadeu Raittz**

**Equipe:** Bruno, Felyppe e Pedro

> Rascunho. O que ainda falta ajustar está na lista no final do documento.

## Resumo

O objetivo do trabalho é identificar quais dos 8426 organismos do conjunto fornecido são morcegos, usando apenas 50 características obtidas dos genomas mitocondriais. Partimos de uma base pequena: 17 morcegos de 4 gêneros conhecidos e 3542 organismos que com certeza não são morcegos (aves, peixes, plantas e répteis). A partir dela, fizemos rodadas de prospecção. Em cada rodada, uma rede neural MLP e uma busca pelos vizinhos mais próximos sugeriam candidatos, que eram conferidos pelo nome e adicionados à base. Em 3 rodadas encontramos os 79 morcegos do conjunto, conferindo 176 nomes. Na validação cruzada, o classificador final teve sensibilidade de 100%, precisão de 97,5% e acurácia de 99,95%.

## 1. Apresentação e introdução

Reconhecimento de padrões supervisionado consiste em treinar um modelo com exemplos já classificados para depois classificar padrões novos. O processo passa por quatro etapas: extração de características, treinamento, teste e aplicação.

Neste trabalho, a extração de características já foi feita. Cada organismo é representado por um vetor de 50 valores (`wpc50.dat`), obtido a partir das proteínas do genoma mitocondrial com o método SWeeP apresentado em aula. Os 50 valores são os 50 primeiros componentes principais (PCA) da representação SWeeP. Conferimos isso nos dados: as colunas são ortogonais entre si e estão ordenadas da mais para a menos importante. O arquivo `Names.txt` traz o nome científico de cada organismo, na mesma ordem.

A dificuldade é que os dados não vêm classificados. Só 79 dos 8426 organismos são morcegos (menos de 1%). Por isso, a parte principal do trabalho é montar o conjunto supervisionado: decidir quais exemplos usar no treino e como encontrar os morcegos restantes sem precisar conferir a lista inteira.

## 2. Estratégias utilizadas para a classificação dos padrões

### 2.1 Supervisão inicial

A base de treino começa com o que se sabe antes de usar qualquer modelo:

- **Positivos:** os organismos dos gêneros *Pteropus* (raposas-voadoras), *Rhinolophus* (morcego-ferradura), *Artibeus* (morcego frugívoro) e *Desmodus* (morcego-vampiro). São 17 organismos.
- **Negativos:** aves, peixes, plantas e répteis, identificados pelos índices do arquivo `RSMmitosmpsinds.mat`, do material da disciplina. São 3542 organismos.
- **Não verificados:** os 4867 restantes, entre eles todos os mamíferos, insetos, fungos etc.

Os mamíferos não foram usados como negativos porque é entre eles que estão os morcegos.

### 2.2 Enriquecimento da base (prospecção em rodadas)

Em cada rodada:

1. A MLP é treinada com todos os organismos já verificados e calcula a probabilidade de cada não verificado ser morcego. Os 20 com maior probabilidade viram candidatos.
2. Para cada morcego já conhecido, os 3 organismos não verificados mais próximos dele no espaço das 50 características (distância euclidiana) também viram candidatos. A ideia é que organismos parecidos geneticamente tendem a ser parentes, como foi mostrado em aula com a busca de vizinhos do felino e do *Homo sapiens*.
3. Cada candidato é conferido pelo nome, verificando se o gênero pertence à ordem Chiroptera segundo a lista do GBIF (gbif.org). Ele entra na base como morcego (1) ou outro (0).
4. O processo para quando uma rodada não traz nenhum morcego novo.

A lista do GBIF é consultada apenas para os candidatos sugeridos. Ela não é usada para rotular a base inteira.

| Rodada | Candidatos conferidos | Morcegos novos | Achados pela MLP | Achados pelos vizinhos | Total de morcegos |
|---|---|---|---|---|---|
| 1 | 31 | 29 | 20 | 9 | 46 |
| 2 | 36 | 29 | 20 | 17 | 75 |
| 3 | 42 | 4 | 4 | 4 | 79 |
| 4 | 67 | 0 | 0 | 0 | 79 |

Um mesmo morcego pode ter sido sugerido pelas duas estratégias, por isso as colunas da MLP e dos vizinhos não somam o total.

![Morcegos encontrados por rodada](resultados/rodadas.png)

No total foram conferidos 176 nomes, cerca de 2% dos organismos. Ao final, o conjunto supervisionado tinha 3735 organismos, sendo 79 morcegos e 109 mamíferos que não são morcegos.

A figura abaixo mostra todos os organismos nos 2 primeiros componentes principais. Os morcegos encontrados ficam agrupados dentro da região dos mamíferos e separados dos demais organismos. Isso explica por que a busca pelos vizinhos mais próximos funciona e por que os outros mamíferos são os casos mais difíceis de separar.

![Organismos nos 2 primeiros componentes principais](resultados/pca.png)

## 3. Escolha do classificador

Usamos uma rede neural do tipo MLP (Multi Layer Perceptron), implementada em Python com PyTorch:

- 50 entradas (as características), duas camadas intermediárias com 128 e 64 neurônios (ativação ReLU) e 1 saída;
- a saída passa por uma sigmoide e vira a probabilidade de ser morcego; acima de 0,5 o organismo é classificado como morcego;
- treino com o otimizador Adam (taxa de aprendizado 0,001), 40 épocas e lotes de 64 padrões;
- função de erro `BCEWithLogitsLoss` com peso maior para os morcegos (`pos_weight` = negativos / positivos). Como há muito mais negativos, sem esse peso a rede poderia aprender a responder "não é morcego" para tudo e ainda assim errar pouco.

Escolhemos a MLP porque consegue separar classes que não são linearmente separáveis e funciona bem com vetores de poucas dimensões como estes.

Para comparar, testamos também um classificador simples, o k-NN (k vizinhos mais próximos) com k = 3. Ele não tem treinamento: cada organismo recebe a classe da maioria dos seus 3 vizinhos mais próximos entre os exemplos de treino. A comparação está na seção 4.

A busca pelos vizinhos mais próximos não é o classificador final. Ela foi usada como estratégia complementar para sugerir candidatos durante a prospecção.

## 4. Testes de performance

Para que nenhum organismo fosse testado por um modelo que o viu no treino, usamos validação cruzada estratificada com 5 partes no conjunto supervisionado final. O conjunto é dividido em 5 partes com a mesma proporção de morcegos. Cada parte é testada por um modelo treinado com as outras 4.

**Conjunto supervisionado completo (3735 organismos, 79 morcegos):**

| | Previsto morcego | Previsto outro |
|---|---|---|
| **Morcego** | 79 | 0 |
| **Outro** | 2 | 3654 |

| Medida | Valor |
|---|---|
| Acurácia | 99,95% |
| Sensibilidade | 100% |
| Especificidade | 99,95% |
| Precisão | 97,53% |
| F1-score | 98,75% |

**Só os mamíferos (188 organismos):** sensibilidade de 100%, precisão de 98,75% e acurácia de 99,47%. É o teste mais difícil, porque os outros mamíferos são os organismos mais parecidos com morcegos.

Os dois erros foram falsos positivos: *Clistocoeloma sinense* (um caranguejo) e *Scapanulus oweni* (uma toupeira). Nenhum morcego deixou de ser encontrado.

A acurácia sozinha não é uma boa medida aqui: um modelo que respondesse "não é morcego" para todos os 8426 acertaria 99,1%. Por isso, sensibilidade e precisão são as medidas mais importantes neste problema.

**Comparação com o k-NN (k = 3), na mesma validação cruzada:**

| Medida | MLP | k-NN |
|---|---|---|
| Acurácia | 99,95% | 99,95% |
| Sensibilidade | 100% | 98,73% |
| Especificidade | 99,95% | 99,97% |
| Precisão | 97,53% | 98,73% |
| F1-score | 98,75% | 98,73% |

Os dois classificadores ficaram muito próximos, o que confirma que os morcegos estão bem agrupados no espaço das características. A diferença é o tipo de erro. O k-NN deixou de reconhecer um morcego (*Hipposideros armiger*) e marcou um falso positivo (*Hylomys suillus*, um parente do ouriço). A MLP encontrou todos os morcegos, ao custo de um falso positivo a mais. Como o objetivo do trabalho é encontrar todos os morcegos, a sensibilidade é a medida mais importante, e por isso mantivemos a MLP.

**Aplicação nos organismos nunca conferidos:** o modelo final, treinado com todo o conjunto supervisionado, classificou os 4691 organismos que nunca foram conferidos. Nenhum foi classificado como morcego, e segundo o GBIF realmente não havia morcegos entre eles.

**Reprodutibilidade:** o experimento usa semente fixa. Repetimos com outras duas sementes e, nas três execuções, os 79 morcegos foram encontrados em 3 rodadas.

A classificação final dos 8426 organismos está em `resultados/classes.txt` e os índices dos morcegos estão em `resultados/indices_morcegos.txt`.

## 5. Conclusão

Partindo de 17 morcegos e de grupos que sabidamente não são morcegos, a prospecção em rodadas encontrou todos os 79 morcegos do conjunto. Para isso, foi preciso conferir só 176 nomes. As duas estratégias se complementaram: a MLP foi mais eficiente nas primeiras rodadas, e a busca pelos vizinhos encontrou espécies de gêneros que ainda não estavam na base. O classificador final teve sensibilidade de 100% e precisão acima de 97% em dados que não foram usados no treino. Comparado a um k-NN simples, o resultado geral foi parecido, mas só a MLP não deixou escapar nenhum morcego.

Limitações:

- a conferência depende da lista de gêneros do GBIF estar completa e atualizada;
- os negativos iniciais (aves, peixes etc.) são fáceis de separar. A avaliação mais exigente é a dos mamíferos, que mostrou resultados parecidos.

## Referências

- RAITTZ, R. T. Material da disciplina DS803 (slides de Reconhecimento de Padrões e Redes Neurais).
- SCHALKOFF, R. J. *Pattern Recognition: Statistical, Structural and Neural Approaches*. John Wiley & Sons, 1992.
- HAYKIN, S. *Neural Networks: A Comprehensive Foundation*. Macmillan, 1994.
- DE PIERRI, C. R. et al. SWeeP: representing large biological sequences datasets in compact vectors. *Scientific Reports*, 10, 91 (2020). https://www.nature.com/articles/s41598-019-55627-4
- GBIF - Global Biodiversity Information Facility. Ordem Chiroptera. https://www.gbif.org

---

## O que falta ajustar

- [x] Introdução: confirmar se os 50 valores do `wpc50.dat` são os primeiros componentes principais (PCA) da representação SWeeP e, se forem, dizer isso no texto
- [x] Escolha do classificador: comparar a MLP com outro classificador (k-NN) e justificar melhor a escolha
- [ ] Testes: investigar por que *Clistocoeloma sinense* (caranguejo) e *Scapanulus oweni* (toupeira) foram confundidos com morcegos
- [ ] Conclusão: escrever o que aprendemos e possíveis melhorias
- [ ] Referências: conferir os autores e os dados da referência do SWeeP
- [ ] Revisar o texto inteiro e o Resumo depois dos ajustes
- [ ] Apagar esta lista e o aviso de rascunho no topo antes de entregar
