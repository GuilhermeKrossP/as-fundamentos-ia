# Trabalho Final – Redes Neurais com Dados Reais

**Disciplina:** Fundamentos de Inteligência Artificial – ADS – ULBRA Torres  
**Integrantes:** Guilherme Kross Pinho e Ruhan Bolzan

## 1. Problema e base de dados
O trabalho utiliza a base **Bank Marketing**, disponibilizada pelo UCI Machine Learning Repository. Os dados descrevem campanhas de marketing telefônico de uma instituição bancária portuguesa. O objetivo é classificar se um cliente assinou um depósito a prazo (variável `y`: sim ou não). A base possui 45,211 registros e 17 colunas, sendo 15 variáveis de entrada após a retirada da variável-alvo e da duração da ligação. A duração foi excluída porque só é conhecida após o contato e poderia gerar vazamento de informação em uma previsão feita antes da ligação.

**Fonte:** https://archive.ics.uci.edu/dataset/222/bank+marketing  
**Licença:** Creative Commons Attribution 4.0 International (CC BY 4.0).  
**Referência:** Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing*. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306.

## 2. Preparação dos dados
A variável alvo foi convertida para formato binário (0 = não; 1 = sim). A base foi dividida de forma estratificada em treino (70%), validação (15%) e teste (15%). Valores numéricos ausentes são tratados pela mediana e variáveis categóricas pela categoria mais frequente. As variáveis categóricas são codificadas com One-Hot Encoding e as numéricas padronizadas com StandardScaler. O pré-processador foi ajustado somente com o conjunto de treino e depois aplicado aos demais conjuntos, evitando vazamento de dados. Foram encontrados 0 valores ausentes explícitos na leitura inicial. A distribuição original do alvo foi: {'no': 39922, 'yes': 5289}.

## 3. Modelos e configurações
O modelo de referência foi a Regressão Logística com pesos balanceados. A rede neural possui duas camadas ocultas Dense, com 64 e 32 neurônios e ativação ReLU, e uma saída sigmoid. Foi utilizada a perda binary crossentropy e otimizador Adam. A primeira configuração não utiliza Dropout; a segunda utiliza Dropout de 30% e 20%. Ambas utilizam EarlyStopping com paciência de 12 épocas e restauração dos melhores pesos. A semente aleatória foi fixada em 42.

## 4. Resultados no conjunto de teste
| Modelo | Acurácia | Precisão | Recall | F1 |
|---|---:|---:|---:|---:|
| Regressão Logística (referência) | 0.7552 | 0.2666 | 0.6242 | 0.3736 |
| Rede sem Dropout | 0.8932 | 0.5983 | 0.2648 | 0.3671 |
| Rede com Dropout | 0.8935 | 0.6047 | 0.2585 | 0.3622 |

A matriz de confusão da rede regularizada foi: `[[5855, 134], [588, 205]]`.

### Análise dos resultados
A comparação deve considerar principalmente precisão, recall e F1, pois as classes são desbalanceadas. A acurácia isolada pode transmitir uma impressão excessivamente positiva quando a classe majoritária é muito mais frequente. As curvas de perda de treino e validação estão nos arquivos `curva_configuracao_1.png` e `curva_configuracao_2.png`. Uma diferença crescente entre as curvas pode indicar overfitting; curvas próximas sugerem melhor generalização. A matriz de confusão permite observar falsos positivos e falsos negativos. O desempenho obtido deve ser interpretado no contexto da base e não como garantia de comportamento em campanhas atuais.

## 5. Ética, limites e usos não recomendados
O modelo poderia apoiar equipes de marketing na priorização de contatos, mas suas previsões não devem ser usadas como decisão automática sobre concessão de crédito, acesso a serviços ou tratamento diferenciado de clientes. Os dados representam clientes e campanhas de uma instituição e período específicos, podendo conter vieses históricos e não representar adequadamente outros públicos. Erros de classificação podem levar a contatos desnecessários ou à exclusão de pessoas que poderiam ter interesse no produto. Embora a base disponibilizada não apresente identificadores pessoais diretos, dados de clientes exigem cuidado com finalidade, acesso, segurança e princípios da LGPD. Não recomendamos utilizar o modelo sem validação com dados atuais, avaliação de impactos, transparência e supervisão humana.

## 6. Ficha do modelo
**Finalidade:** estimar a probabilidade de assinatura de depósito a prazo em campanhas telefônicas.  
**Dados:** Bank Marketing (UCI), com 45,211 registros.  
**Arquitetura:** rede densa com duas camadas ocultas (64 e 32 neurônios), ReLU, Dropout e saída sigmoid.  
**Métricas no teste:** acurácia 0.8935, precisão 0.6047, recall 0.2585 e F1 0.3622.  
**Limitações:** desbalanceamento de classes, dados históricos, contexto de uma instituição e variáveis que podem não representar campanhas atuais.  
**Usos não recomendados:** decisões automáticas com impacto financeiro ou exclusão de clientes, sem validação, supervisão e avaliação de vieses.

## 7. Declaração de uso de IA
Foi utilizado o ChatGPT como assistente para estruturar o projeto, sugerir organização do código e apoiar a elaboração inicial do relatório. O grupo deve executar o notebook, conferir os resultados, revisar o texto e compreender as decisões e o funcionamento do código, assumindo a responsabilidade pelo trabalho entregue.
