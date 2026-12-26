# Detecção de Fraude em Cartão de Crédito

Classificação de transações como legítimas (0) ou fraudulentas (1), com Regressão Logística, Random Forest e XGBoost, além de análise das variáveis mais importantes.

**Resumo do projeto**

O problema

O objetivo é identificar fraudes em transações de cartão de crédito. Só 0,17% das transações são fraudes, então a acurácia engana: um modelo que classificasse tudo como legítimo acertaria 99,83% e não detectaria nenhuma fraude. Por isso a avaliação usa a classe de fraude:

Recall: quantas das fraudes reais foram detectadas.
Precisão: quantos dos alertas eram mesmo fraude.
F1: equilíbrio entre os dois.

A curva Precision-Recall é mais informativa que a ROC neste caso, pois não é influenciada pelo grande volume de transações legítimas corretamente classificadas.

Preparação dos dados
Criação de Amount_log com np.log1p, para reduzir a assimetria dos valores.
Divisão em 70% treino e 30% teste com stratify, mantendo a proporção de fraudes.
Padronização com StandardScaler, ajustado apenas no treino.
Comparação dos modelos (classe fraude, corte 0,5)
Modelo	Precision	Recall	F1
Regressão Logística (baseline)	0,86	0,61	0,72
Random Forest (class_weight="balanced")	0,84	0,76	0,79
XGBoost (scale_pos_weight=10)	0,94	0,78	0,85

O XGBoost foi o melhor nas três métricas.

Limiar de decisão e SHAP

Na Regressão Logística, o limiar foi reduzido de 0,5 para 0,3. O recall subiu de 0,61 para 0,66 e a precisão caiu de 0,86 para 0,79, com F1 igual (0,72). A troca vale a pena quando deixar passar uma fraude custa mais que investigar um alarme falso. O limiar foi avaliado no próprio teste; o ideal seria escolhê-lo em um conjunto de validação.

No SHAP do XGBoost (100 primeiras transações do teste), as variáveis de maior peso foram V4 (1,60) e V14 (1,43), seguidas de V12 (0,52) e V10 (0,40). Como V1 a V28 são anonimizadas, não é possível dizer o que representam.

Correções e acréscimos em relação à primeira versão do notebook:

O limiar passou a ser aplicado às probabilidades (antes era aplicado às classes e não tinha efeito).
A Regressão Logística principal passou a usar dados padronizados.
A padronização de Amount passou a ser ajustada só no treino.
O melhor modelo do GridSearchCV passou a ser avaliado no teste (recall 0,72, abaixo do XGBoost com peso na fraude).
Foram incluídas a comparação das curvas Precision-Recall e a explicação SHAP de uma fraude individual.

## Dados

- Fonte: https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv
- Colunas originais: `Time`, `V1` a `V28`, `Amount` e `Class`
- Base muito desbalanceada: **99,8273%** legítimas e **0,1727%** fraudes
- Divisão: 70% treino e 30% teste, estratificada (`random_state=42`)
- Teste: 85.443 transações (85.295 legítimas e 148 fraudes)

 **Célula 1**: carregamento e primeiras linhas

![Primeiras linhas](github-screenshots/print_celula01.png)

 **Célula 2**: proporção das classes

![Proporção das classes](github-screenshots/print_celula02.png)

## Pré-processamento (células 3 a 5)

- `Amount_log = log1p(Amount)`
- `Amount_scaled`: `Amount` padronizado com `StandardScaler`
- Separação entre treino e teste

## Resultados (classe fraude)

| Modelo | Precision | Recall | F1 |
|---|---|---|---|
| Regressão Logística (corte 0,5) | 0,86 | 0,61 | 0,72 |
| Regressão Logística (corte 0,3) | 0,79 | 0,66 | 0,72 |
| Random Forest | 0,84 | 0,76 | 0,79 |
| **XGBoost** | **0,94** | **0,78** | **0,85** |
| XGBoost (GridSearch) | 0,84 | 0,72 | 0,78 |

**AUC-ROC (Regressão Logística): 0,9563**

- O **XGBoost** com `scale_pos_weight=10` teve o melhor resultado nas três métricas.
- Baixar o corte de 0,5 para 0,3 aumentou o recall (0,61 para 0,66) e reduziu a precisão (0,86 para 0,79), com F1 igual.
- O modelo do GridSearch ficou abaixo do XGBoost anterior no teste. A busca não usou `scale_pos_weight`, o que provavelmente explica parte da diferença.

 **Célula 7**: Regressão Logística

![Relatório da Regressão Logística](github-screenshots/print_celula07.png)

 **Célula 10**: Random Forest

![Relatório do Random Forest](github-screenshots/print_celula10.png)

 **Célula 12**: Regressão Logística com corte 0,3

![Relatório com corte 0,3](github-screenshots/print_celula12.png)

 **Célula 14**: XGBoost

![Relatório do XGBoost](github-screenshots/print_celula14.png)

## Curvas e importância das variáveis

 **Célula 8**: curva ROC

![Curva ROC](github-screenshots/print_celula08.png)

 **Célula 9**: curva Precision-Recall

![Curva Precision-Recall](github-screenshots/print_celula09.png)

 **Célula 15**: importância das variáveis (XGBoost)

![Importância](github-screenshots/print_celula15.png)

 **Célula 17**: SHAP

![SHAP](github-screenshots/print_celula17.png)

 **Célula 20**: curva Precision-Recall dos três modelos

![Comparação](github-screenshots/print_celula20.png)

 **Célula 21**: SHAP de uma fraude detectada

![SHAP de uma decisão](github-screenshots/print_celula21.png)

## Busca de hiperparâmetros

- 3 folds, métrica recall
- Testado: `max_depth` em {3, 5} e `n_estimators` em {50, 100}

 **Célula 16**: melhores parâmetros

![GridSearch](github-screenshots/print_celula16.png)

 **Célula 18**: melhor modelo avaliado no teste

![GridSearch no teste](github-screenshots/print_celula18.png)

 **Célula 19**: resumo dos resultados

![Resumo](github-screenshots/print_celula19.png)

## Como executar

```bash
pip install pandas numpy scikit-learn matplotlib xgboost shap
```

Abra `deteccao_fraude_cartao_corrigido.ipynb` no Colab ou no Jupyter e execute as células em ordem.

