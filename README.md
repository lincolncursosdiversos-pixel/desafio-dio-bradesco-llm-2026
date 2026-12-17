# Desafio LLM - DIO + Bradesco 2026

## Detecção de fraude em base desbalanceada com `LogisticRegression` e `RandomForestClassifier`

Documentação técnica pronta para repositório cobrindo leitura direta de CSV via `pandas`, ponderação apenas no treino, recalibração fora da dobra, escolha de limiar pela curva Precisão × Revocação, explicabilidade via SHAP e visualização conjunta das curvas ROC e Precisão × Revocação.

## 1. O problema e por que o desbalanceamento muda a forma de avaliar

Quando a classe de fraude (`Class == 1`) representa uma fração pequena das transações, um modelo que sempre prevê classe legítima (`0`) alcança acurácia elevada sem detectar nenhuma fraude.

* **Curva ROC:** Cruza a taxa de verdadeiros positivos (`Recall`) com a taxa de falsos positivos (`FP / (FP + TN)`). Como o total de transações legítimas (`TN`) é muito alto, centenas de falsos alarmes alteram pouco o eixo horizontal.
* **Curva Precisão × Revocação:** Coloca a precisão (`TP / (TP + FP)`) no eixo vertical e expõe imediatamente quando o volume de alertas indevidos cresce demais para cada fraude encontrada.
* **Escore de Brier (`brier_score_loss`):** Mede o erro quadrático entre a probabilidade prevista e o desfecho observado, revelando se a reponderação do treino inflou as probabilidades acima da frequência real.

## 2. Preparação dos dados

1. Leitura direta do arquivo CSV com `pandas.read_csv(caminho_arquivo_csv)`, usando `coluna_alvo = "Class"`.
2. Divisão estratificada (`train_test_split(..., stratify=rotulos)`) antes de qualquer cálculo de escala, peso ou calibração, preservando a proporção real de fraudes no conjunto de teste.
3. Aplicação de peso maior apenas nas amostras de fraude do treino (`pesos_treino = np.where(rotulos_treino == 1, 3.0, 1.0)`), mantendo todas as transações legítimas sem descarte nem criação de pontos sintéticos.
4. Uso de `RobustScaler` encapsulado dentro do `Pipeline` apenas no ramo da `LogisticRegression`, enquanto o `RandomForestClassifier` recebe os atributos originais.

## 3. Comparação entre os modelos

Os dois modelos usam `class_weight=None` (para não duplicar o efeito de `pesos_treino`) e passam por recalibração sigmoide fora da dobra (`CalibratedClassifierCV(method="sigmoid", cv=5)`). No conjunto de teste intocado, o relatório imprime para a classe de fraude (`1`):

* `precision` (precisão)
* `recall` (revocação)
* `f1-score` (média harmônica entre precisão e revocação)
* `brier_score_loss` (qualidade da calibração probabilística)
* `roc_auc_score` (área sob a curva ROC)
* `average_precision_score` (área sob a curva Precisão × Revocação)

## 4. Limiar de decisão escolhido e papel do SHAP

* **Limiar de decisão:** Em vez do corte fixo `0.50`, cada modelo calcula probabilidades fora da dobra no treino via `cross_val_predict` e escolhe na `precision_recall_curve` o limiar que maximiza o F1 da classe de fraude (`1`) antes de avaliar o teste.
* **Interpretação com SHAP:** `shap.TreeExplainer` calcula a contribuição de cada atributo na floresta treinada com pesos sobre uma amostra do conjunto de teste. A média dos valores absolutos (`np.mean(np.abs(valores_shap_fraude), axis=0)`) ordena os cinco atributos que mais deslocam a previsão na direção da classe de fraude.

## 5. O que mudou em relação à abordagem inicial da Expert

| Etapa | Abordagem inicial da Expert | Abordagem adotada neste repositório |
| :--- | :--- | :--- |
| Classe legítima (`0`) | Undersampling 1:1 com `.sample()`, descartando a maioria das transações normais | Todas as transações legítimas mantidas no treino com peso `1.0` |
| Classe de fraude (`1`) | Oversampling sintético com `SMOTE` antes do split | Ponderação via `sample_weight = 3.0` aplicada somente após o split estratificado |
| Regularização e calibração | `RandomForestClassifier` em base 50/50 sem recalibração | `min_samples_leaf=8`, `class_weight=None` e `CalibratedClassifierCV(method="sigmoid", cv=5)` |
| Comparação de modelos | Apenas um modelo avaliado | Comparação direta entre `LogisticRegression` e `RandomForestClassifier` |
| Avaliação e limiar | Corte padrão `0.50` | Limiar escolhido no treino pela curva Precisão × Revocação, mais `brier_score_loss`, SHAP, curva ROC e curva Precisão × Revocação no teste intocado |

## 6. Requisitos e execução

```bash
pip install numpy pandas matplotlib scikit-learn shap
python avaliacao_fraude_csv.py
```

