# Reconhecimento de padrões: É morcego?

**DS803 - Inteligência Computacional Aplicada I - TADS/UFPR - Prof. Roberto Tadeu Raittz**

**Equipe:** Bruno Kussen, Felyppe Marcelo da Silva e Pedro Novak Wosch

## Resumo

O objetivo do trabalho é identificar quais dos 8426 organismos do conjunto fornecido são morcegos, usando apenas 50 características obtidas dos genomas mitocondriais. Partimos de uma base pequena: 17 morcegos de 4 gêneros conhecidos e 3542 organismos que com certeza não são morcegos (aves, peixes, plantas e répteis). A partir dela, fizemos rodadas de prospecção. Em cada rodada, uma rede neural MLP e uma busca pelos vizinhos mais próximos sugeriam candidatos, que eram conferidos pelo nome e adicionados à base. Em 3 rodadas encontramos os 79 morcegos do conjunto, conferindo 176 nomes (cerca de 2% da lista). Na validação cruzada, o classificador final teve sensibilidade de 100%, precisão de 97,5% e acurácia de 99,95%, e também não deixou escapar nenhum morcego quando repetimos o experimento com outras duas sementes aleatórias. Analisamos os dois erros: um caranguejo, que estava numa região do espaço sem exemplos de treino, e uma toupeira, de um grupo de mamíferos que fica misturado com os morcegos nessas características.

## 1. Apresentação e introdução

Reconhecimento de padrões supervisionado consiste em treinar um modelo com exemplos já classificados para depois classificar padrões novos. O processo passa por quatro etapas: extração de características, treinamento, teste e aplicação.

Neste trabalho, a extração de características já foi feita. Cada organismo é representado por um vetor de 50 valores (`wpc50.dat`), obtido a partir das proteínas do genoma mitocondrial com o método SWeeP (De Pierri et al., 2020), apresentado em aula. O SWeeP resume as proteínas de cada organismo em um vetor de 600 dimensões (arquivo `W600.dat` do material da disciplina), e os 50 valores do `wpc50.dat` são a projeção desses vetores nos seus 50 primeiros componentes principais (PCA). Conferimos isso com o script `ConferePCA.py`: projetando o `W600.dat` nos 50 primeiros componentes principais, calculados sem centralizar os dados, chegamos ao `wpc50.dat` com diferença máxima de 3,5·10⁻⁷, que é só erro de arredondamento. Por isso, as colunas são ortogonais entre si e estão ordenadas da mais para a menos importante. O arquivo `Names.txt` traz o nome científico de cada organismo, na mesma ordem.

A dificuldade é que os dados não vêm classificados. Só 79 dos 8426 organismos são morcegos (menos de 1%). Por isso, a parte principal do trabalho é montar o conjunto supervisionado: decidir quais exemplos usar no treino e como encontrar os morcegos restantes sem precisar conferir a lista inteira.

## 2. Estratégias utilizadas para a classificação dos padrões

### 2.1 Supervisão inicial

A base de treino começa com o que se sabe antes de usar qualquer modelo:

- **Positivos:** os organismos dos gêneros *Pteropus* (raposas-voadoras), *Rhinolophus* (morcego-ferradura), *Artibeus* (morcego frugívoro) e *Desmodus* (morcego-vampiro). São 17 organismos.
- **Negativos:** aves, peixes, plantas e répteis, identificados pelos índices do arquivo `RSMmitosmpsinds.mat`, do material da disciplina. São 3542 organismos.
- **Não verificados:** os 4867 restantes, entre eles todos os mamíferos, insetos, crustáceos, fungos etc.

Os mamíferos não foram usados como negativos porque é entre eles que estão os morcegos. Os invertebrados e os fungos ficaram fora dos negativos porque o arquivo do professor não traz índices para esses grupos. Essa escolha tem consequências, discutidas na seção 4.3.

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

No total foram conferidos 176 nomes, cerca de 2% dos organismos: 68 sugeridos só pela MLP, 96 só pelos vizinhos e 12 pelas duas estratégias. A lista completa, com a rodada e a estratégia de cada nome, está em `resultados/conferidos.csv`. Ao final, o conjunto supervisionado tinha 3735 organismos, sendo 79 morcegos e 109 mamíferos que não são morcegos.

A figura abaixo mostra todos os organismos nos 2 primeiros componentes principais. Os morcegos encontrados ficam agrupados dentro da região dos mamíferos e separados dos demais organismos. Isso explica por que a busca pelos vizinhos mais próximos funciona e por que os outros mamíferos são os casos mais difíceis de separar.

![Organismos nos 2 primeiros componentes principais](resultados/pca.png)

## 3. Escolha do classificador

Usamos uma rede neural do tipo MLP (Multi Layer Perceptron), implementada em Python com PyTorch:

- 50 entradas (as características), duas camadas intermediárias com 128 e 64 neurônios (ativação ReLU) e 1 saída;
- a saída passa por uma sigmoide e vira a probabilidade de ser morcego; acima de 0,5 o organismo é classificado como morcego;
- treino com o otimizador Adam (taxa de aprendizado 0,001), 40 épocas e lotes de 64 padrões;
- função de erro `BCEWithLogitsLoss` com peso maior para os morcegos (`pos_weight` = negativos / positivos). Como há muito mais negativos, sem esse peso a rede poderia aprender a responder "não é morcego" para tudo e ainda assim errar pouco.

Escolhemos a MLP porque consegue separar classes que não são linearmente separáveis e funciona bem com vetores de poucas dimensões como estes.

Para comparar, testamos também um classificador simples, o k-NN (k vizinhos mais próximos) com k = 3. Ele não tem treinamento: cada organismo recebe a classe da maioria dos seus 3 vizinhos mais próximos entre os exemplos de treino. A comparação está na seção 4.2.

A busca pelos vizinhos mais próximos não é o classificador final. Ela foi usada como estratégia complementar para sugerir candidatos durante a prospecção.

## 4. Testes de performance

### 4.1 Validação cruzada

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

Os dois erros foram falsos positivos: *Clistocoeloma sinense* (um caranguejo) e *Scapanulus oweni* (uma toupeira). Nenhum morcego deixou de ser encontrado. A seção 4.3 explica por que esses dois foram confundidos com morcegos.

A acurácia sozinha não é uma boa medida aqui: um modelo que respondesse "não é morcego" para todos os 8426 acertaria 99,1%. Por isso, sensibilidade e precisão são as medidas mais importantes neste problema.

### 4.2 Comparação com o k-NN

Na mesma validação cruzada, com k = 3:

| Medida | MLP | k-NN |
|---|---|---|
| Acurácia | 99,95% | 99,95% |
| Sensibilidade | 100% | 98,73% |
| Especificidade | 99,95% | 99,97% |
| Precisão | 97,53% | 98,73% |
| F1-score | 98,75% | 98,73% |

Os dois classificadores ficaram muito próximos, o que confirma que os morcegos estão bem agrupados no espaço das características. A diferença é o tipo de erro. O k-NN deixou de reconhecer um morcego (*Hipposideros armiger*) e marcou um falso positivo (*Hylomys suillus*, um parente do ouriço). A MLP encontrou todos os morcegos, ao custo de um falso positivo a mais. Como o objetivo do trabalho é encontrar todos os morcegos, a sensibilidade é a medida mais importante, e por isso mantivemos a MLP. A diferença se repetiu com outras sementes (seção 4.4): o k-NN deixou escapar 1 ou 2 morcegos em todas as execuções, e a MLP nenhum.

### 4.3 Análise dos erros

Para entender os erros, o programa lista os vizinhos mais próximos de cada organismo classificado errado, entre os 8426, no espaço das 50 características (`resultados/metricas.txt`). Como escala, a distância de cada morcego até o morcego mais próximo dele tem mediana 0,47 e máximo 0,97.

**Caranguejo (*Clistocoeloma sinense*): falta de exemplos de treino.** O caranguejo está longe de todos os morcegos. O mais próximo fica a 2,64, quase três vezes a maior distância entre dois morcegos vizinhos. Os seus 5 vizinhos mais próximos são outros caranguejos (*Parasesarma tripectinis*, *Sesarmops sinensis*, *Sesarma neglectum*, *Pachygrapsus crassipes* e *Cyclograpsus granulosus*). Ou seja, o erro não vem de uma semelhança com morcegos.

A causa está na base de treino. Os negativos iniciais são só aves, peixes, plantas e répteis, sem nenhum invertebrado. Na rodada 4, quando todos os morcegos já estavam na base, a própria MLP sugeriu como candidatos esse caranguejo e três carrapatos (`resultados/conferidos.csv`). Isso mostra que ela dava probabilidade alta a organismos de regiões onde nunca tinha visto exemplos. O caranguejo foi o único da base. Na validação cruzada, quando ele está na parte de teste, os exemplos de treino mais próximos dele são os três carrapatos, a mais de 2,1 de distância. Numa região sem exemplos, a saída da rede é uma extrapolação e pode dar qualquer valor. É o problema de "obtenção enviesada dos padrões" visto em aula: o conjunto de treino não representa todas as regiões do problema. O k-NN não errou esse caso porque decide pelos vizinhos, e nenhum vizinho do caranguejo é morcego.

As outras sementes confirmam essa explicação (seção 4.4). Com a semente 1, o mesmo tipo de erro aconteceu com um carrapato que era o único da base naquela execução. Com a semente 7, a MLP sugeriu mais invertebrados na rodada 4 (18, entre caranguejos, carrapatos e lulas), e a validação cruzada não teve nenhum erro.

**Toupeira (*Scapanulus oweni*): parente próximo.** Aqui a confusão tem explicação nos próprios dados. Os 3 vizinhos mais próximos são outras toupeiras (*Talpa europaea*, *Mogera wogura* e *Mogera robusta*), mas o 4º e o 5º são morcegos (*Hipposideros armiger* e *Pteropus alecto*), a 0,78, uma distância comum entre dois morcegos. Toupeiras e ouriços formam a ordem Eulipotyphla, que pertence, junto com os morcegos (ordem Chiroptera), à superordem Laurasiatheria. Nesta representação, as duas ordens ficam misturadas.

A mesma região explica os erros do k-NN. Os 3 vizinhos de treino mais próximos do morcego *Hipposideros armiger* são um morcego (*Cynopterus brachyotis*) e duas toupeiras (*Mogera wogura* e *Talpa europaea*), por isso o k-NN votou "não é morcego". Já *Hylomys suillus*, da família dos ouriços, tinha dois morcegos entre os 3 vizinhos de treino mais próximos e foi marcado como morcego. Com as outras sementes, o falso positivo do k-NN foi *Galemys pyrenaicus*, também da ordem Eulipotyphla.

Há, portanto, dois tipos de erro. O do caranguejo vem da forma como a base de treino foi montada e pode ser corrigido com negativos mais variados. O da toupeira vem da proximidade real entre os grupos e é a fronteira mais difícil do problema.

### 4.4 Aplicação e reprodutibilidade

**Classificação final dos 8426 organismos:** o modelo final, treinado com todo o conjunto supervisionado, classificou os 4691 organismos que nunca foram conferidos. Nenhum foi classificado como morcego. Os outros 3735 ficaram com a classe obtida na conferência. Comparando o resultado final com a lista do GBIF:

| | Previsto morcego | Previsto outro |
|---|---|---|
| **Morcego** | 79 | 0 |
| **Outro** | 0 | 8347 |

| Medida | Valor |
|---|---|
| Acurácia | 100% |
| Sensibilidade | 100% |
| Especificidade | 100% |
| Precisão | 100% |
| F1-score | 100% |

Essa tabela mostra que a classificação entregue está correta, mas ela não é um teste independente do modelo, porque a classe dos 3735 organismos conferidos veio da própria consulta ao GBIF. A parte que de fato testa o modelo são os 4691 organismos nunca conferidos, e entre eles realmente não havia nenhum morcego. A estimativa do desempenho do classificador em padrões novos é a da validação cruzada (seção 4.1).

A classificação final está em `resultados/classes.txt` e os índices dos morcegos estão em `resultados/indices_morcegos.txt`.

**Reprodutibilidade:** o experimento usa semente fixa (42). Repetimos com as sementes 1 e 7 (`python Main.py 1` e `python Main.py 7`). Nas três execuções, os 79 morcegos foram encontrados em 3 rodadas, e a MLP não deixou de reconhecer nenhum morcego na validação cruzada. Os falsos positivos mudam de uma execução para outra:

| Semente | Nomes conferidos | MLP: morcegos perdidos | MLP: falsos positivos | k-NN: morcegos perdidos | k-NN: falsos positivos |
|---|---|---|---|---|---|
| 42 | 176 | 0 | 2 (caranguejo, toupeira) | 1 | 1 |
| 1 | 175 | 0 | 2 (lêmure, carrapato) | 2 | 1 |
| 7 | 170 | 0 | 0 | 2 | 1 |

## 5. Conclusão

Partindo de 17 morcegos e de grupos que sabidamente não são morcegos, a prospecção em rodadas encontrou todos os 79 morcegos do conjunto. Para isso, foi preciso conferir só 176 nomes. As duas estratégias se complementaram: a MLP foi mais eficiente nas primeiras rodadas, e a busca pelos vizinhos encontrou espécies de gêneros que ainda não estavam na base. O classificador final teve sensibilidade de 100% e precisão acima de 97% em dados que não foram usados no treino. Comparado a um k-NN simples, o resultado geral foi parecido, mas só a MLP não deixou escapar nenhum morcego, nas três sementes testadas.

**O que aprendemos:**

- A parte mais importante foi montar o conjunto supervisionado, não treinar a rede. Com uma base inicial pequena, mas confiável, e conferindo só os candidatos sugeridos pelos modelos, foi possível rotular o que importava sem olhar a lista inteira.
- Em dados desbalanceados, a acurácia engana. Sensibilidade e precisão mostram o que interessa: quantos morcegos foram achados e quanto se pode confiar em quem foi marcado como morcego.
- O modelo só é confiável nas regiões do espaço onde houve exemplos de treino. O erro do caranguejo não veio de semelhança com morcegos, e sim de não haver nenhum outro caranguejo no treino.
- Os casos realmente difíceis são os parentes próximos: toupeiras e ouriços ficam misturados com os morcegos no espaço das características e causaram erros nos dois classificadores.

**Possíveis melhorias:**

- Variar mais os negativos desde o início, incluindo invertebrados, fungos e outros grupos, ou conferindo uma pequena amostra aleatória dos não verificados. Assim a rede teria exemplos em todas as regiões do espaço. A execução com a semente 7, em que mais invertebrados entraram na base, não teve nenhum erro.
- Usar a distância ao morcego conhecido mais próximo como filtro de segurança. O caranguejo estava a 2,64 do morcego mais próximo, bem acima da maior distância entre dois morcegos vizinhos (0,97).
- Treinar várias redes com sementes diferentes e usar a média das probabilidades, para reduzir a variação dos falsos positivos de uma execução para outra.
- Conferir mais organismos da ordem Eulipotyphla (toupeiras e ouriços) como negativos, para a rede aprender melhor a fronteira com os morcegos.

**Limitações:**

- a conferência depende da lista de gêneros do GBIF estar completa e atualizada;
- os negativos iniciais (aves, peixes etc.) são fáceis de separar. A avaliação mais exigente é a dos mamíferos, que mostrou resultados parecidos;
- o conjunto supervisionado final foi montado pela própria prospecção e tem mais exemplos perto dos morcegos do que longe deles. As medidas de desempenho valem para esse conjunto, e não para uma amostra aleatória dos 8426 organismos.

## Referências

- RAITTZ, R. T. Material da disciplina DS803 - Inteligência Computacional Aplicada I (slides de Reconhecimento de Padrões e de Redes Neurais). UFPR.
- SCHALKOFF, R. J. *Pattern Recognition: Statistical, Structural and Neural Approaches*. John Wiley & Sons, 1992.
- HAYKIN, S. *Neural Networks: A Comprehensive Foundation*. New York: Macmillan College Publishing Company, 1994.
- DE PIERRI, C. R.; VOYCEIK, R.; SANTOS DE MATTOS, L. G. C.; KULIK, M. G.; CAMARGO, J. O.; REPULA DE OLIVEIRA, A. M.; DE LIMA NICHIO, B. T.; MARCHAUKOSKI, J. N.; DA SILVA FILHO, A. C.; GUIZELINI, D.; ORTEGA, J. M.; PEDROSA, F. O.; RAITTZ, R. T. SWeeP: representing large biological sequences datasets in compact vectors. *Scientific Reports*, v. 10, art. 91, 2020. DOI: https://doi.org/10.1038/s41598-019-55627-4
- PASZKE, A. et al. PyTorch: An Imperative Style, High-Performance Deep Learning Library. In: *Advances in Neural Information Processing Systems 32* (NeurIPS 2019), 2019.
- GBIF - Global Biodiversity Information Facility. Ordem Chiroptera. https://www.gbif.org
