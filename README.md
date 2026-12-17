# Desafio LLM - DIO + Bradesco 2026

## Detecção de fraude em base desbalanceada com `LogisticRegression` e `RandomForestClassifier`

Documentação técnica pronta para repositório cobrindo leitura direta de CSV com `pandas`, ponderação apenas no treino, comparação entre `LogisticRegression` e `RandomForestClassifier` sem `SMOTE`, `CalibratedClassifierCV`, `Pipeline` ou `shap`, classificação direta com `predict` e geração das curvas ROC e Precisão × Revocação com `seaborn`.

## 1. O problema e por que o desbalanceamento muda a forma de avaliar

Quando a classe de fraude (`Class == 1`) representa uma fração pequena das transações, um modelo que sempre prevê classe legítima (`0`) alcança acurácia elevada sem detectar nenhuma fraude.

* **Curva ROC:** Cruza a taxa de verdadeiros positivos (`Recall`) com a taxa de falsos positivos (`FP / (FP + TN)`). Como o total de transações legítimas (`TN`) é muito alto, centenas de falsos alarmes alteram pouco o eixo horizontal.
* **Curva Precisão × Revocação:** Coloca a precisão (`TP / (TP + FP)`) no eixo vertical e expõe imediatamente quando o volume de alertas indevidos cresce demais para cada fraude encontrada.
* **Escore de Brier (`brier_score_loss`):** Mede o erro quadrático entre a probabilidade prevista e o desfecho observado, revelando se a reponderação do treino deslocou as probabilidades acima da frequência real.

## 2. Preparação dos dados

1. Leitura direta do arquivo `creditcard.csv` com `pandas.read_csv`, separando `Class` como alvo inteiro.
2. Divisão estratificada (`train_test_split(..., stratify=rotulos)`) antes de qualquer cálculo de escala ou peso, preservando a proporção real de fraudes no conjunto de teste.
3. Aplicação de peso maior apenas nas amostras de fraude do treino (`pesos_treino = np.where(rotulos_treino == 1, 3.0, 1.0)`), mantendo todas as transações legítimas sem descarte nem criação de exemplos sintéticos.
4. Ajuste do `RobustScaler` somente sobre `atributos_treino` e aplicação da transformação em `atributos_teste` para alimentar a `LogisticRegression`, enquanto o `RandomForestClassifier` recebe os atributos originais.

## 3. Comparação entre os modelos e regra de decisão

Ambos os modelos usam `class_weight=None` para não duplicar o efeito de `pesos_treino` e classificam o teste intocado diretamente com `modelo.predict(entrada_teste)`, exibindo para a classe de fraude (`1`):

* `precision` (precisão)
* `recall` (revocação)
* `f1-score` (média harmônica entre precisão e revocação)
* `brier_score_loss` (aderência probabilística)
* `roc_auc_score` (área sob a curva ROC)
* `average_precision_score` (área sob a curva Precisão × Revocação)

## 4. O que mudou em relação à abordagem inicial da Expert

| Etapa | Abordagem inicial da Expert | Abordagem adotada neste repositório |
| :--- | :--- | :--- |
| Classe legítima (`0`) | Undersampling 1:1 com `.sample()`, descartando a maioria das transações normais | Todas as transações legítimas mantidas no treino com peso `1.0` |
| Classe de fraude (`1`) | Oversampling sintético com `SMOTE` antes do split | Ponderação via `sample_weight = 3.0` aplicada somente após o split estratificado |
| Estrutura do código | Fluxo com base 50/50 | Código direto sem `SMOTE`, `CalibratedClassifierCV`, `Pipeline`, `shap` ou comentários |
| Comparação de modelos | Apenas um modelo avaliado | Comparação direta entre `LogisticRegression` e `RandomForestClassifier` |
| Avaliação e gráficos | Avaliação em base reamostrada | Classificação direta com `predict`, métricas completas da classe `1` e curvas ROC e Precisão × Revocação salvas via `seaborn` |

## 5. Requisitos e execução

```bash
pip install numpy pandas seaborn scikit-learn
python avaliacao_fraude_csv.py
```


