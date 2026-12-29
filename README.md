# Detecção de Fraude em Cartão de Crédito

Projeto completo de Machine Learning aplicado a transações reais de cartão de crédito, focado no desafio de **classificação altamente desbalanceada** — da exploração e preparação sem *data leakage* à comparação de modelos, ajuste de limiar de decisão, busca de hiperparâmetros e explicabilidade com **SHAP**.

> **Notebook executado com todas as saídas, tabelas e gráficos salvos:** [`deteccao_fraude_cartao_credito.ipynb`](deteccao_fraude_cartao_credito.ipynb)

---

## 1. O Problema e Por que o Desbalanceamento Muda Tudo

A base oficial (`creditcard.csv`, carregada diretamente via URL sem versionar o arquivo de ~150 MB) contém **284.807 transações**, sendo:
- **284.315 normais (`Class = 0`)** — **99,8273%**
- **492 fraudes (`Class = 1`)** — **0,1727%**

As variáveis `V1` a `V28` são componentes principais (**PCA**) para preservar a privacidade bancária, acompanhadas por `Time` (segundos desde a primeira transação) e `Amount` (valor financeiro).

### Por que a acurácia engana aqui?
Um modelo trivial que responda **"não é fraude (`0`)"** para 100% das transações alcança **99,83% de acurácia**, mas deixa escapar **100% das fraudes** (`Recall = 0%`).

Por isso, a avaliação sai da acurácia global e foca na **classe de fraude (`1`)**:
- **Recall (Revocação):** entre todas as fraudes reais, quantas o modelo conseguiu capturar? *(Prioridade principal: cada fraude perdida vira prejuízo direto.)*
- **Precisão (*Precision*):** entre todas as transações bloqueadas como fraude, quantas eram realmente fraude? *(Controla falsos alarmes e atrito com clientes legítimos.)*
- **F1-Score:** equilíbrio harmônico entre Precisão e Recall.
- **Curva Precision–Recall (PR-AUC / Average Precision):** muito mais informativa que a Curva ROC nesse cenário, pois a ROC se mantém artificialmente alta (~0,97) devido ao volume gigantesco de verdadeiros negativos.

![Exploração e Desbalanceamento das Classes](images/eda_desbalanceamento.png)

---

## 2. Preparação dos Dados e Engenharia de Atributos

Todo o pré-processamento foi estruturado para **eliminar *data leakage***:
1. **Auditoria e remoção de duplicatas exatas:** identificadas **0** células `NaN` e **1.081 linhas 100% duplicadas**, removidas **antes** da divisão treino/teste (restaram **283.726** transações únicas), impedindo que registros idênticos vazem entre treino e teste.
2. **Transformação de `Amount`:** criada `Amount_log = np.log1p(Amount)` para reduzir a assimetria à direita dos valores financeiros sem gerar erro quando `Amount = 0`.
3. **Engenharia de atributos temporais:** criadas `Hour = (Time // 3600) % 24` (ciclo diário aproximado) e `Time_diff` (intervalo em segundos desde a transação imediatamente anterior).
4. **Divisão estratificada (`stratify=y`):** 80% treino (**226.980** transações | **378** fraudes = 0,1665%) e 20% teste (**56.746** transações | **95** fraudes = 0,1674%).
5. **Padronização e reamostragem dentro de `Pipeline` / `ImbPipeline`:** `StandardScaler`, `RandomUnderSampler` e `SMOTE` são ajustados **exclusivamente no conjunto de treino** (nunca tocando o teste).

---

## 3. Comparação entre os Modelos (Classe de Fraude — Limiar `0.50`)

| Modelo | Recall (Fraude) | Precisão (Fraude) | F1-Score (Fraude) | PR-AUC | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (`scale_pos_weight`)** | **0,7895** | 0,6198 | 0,6944 | **0,8060** | **0,9736** |
| **Random Forest (`balanced`)** | 0,7789 | **0,8132** | **0,7957** | 0,7956 | 0,9661 |
| Logistic Regression + SMOTE | 0,8737 | 0,0505 | 0,0955 | 0,6827 | 0,9675 |
| Logistic Regression (`balanced`) | 0,8632 | 0,0524 | 0,0989 | 0,6752 | 0,9678 |
| Logistic Regression + Undersampling | 0,8737 | 0,0490 | 0,0927 | 0,5788 | 0,9605 |

### Principais achados da comparação
- **ROC-AUC quase empata todos (~0,96–0,97), mas PR-AUC revela a realidade:** os modelos lineares (mesmo com `balanced`, **SMOTE** ou **Undersampling**) atingem alto Recall (~86%–87%), porém com **Precisão de apenas ~5%** (quase 19 falsos alarmes para cada fraude real!).
- Entre Undersampling e SMOTE na baseline linear, o **SMOTE** preservou melhor a distribuição e atingiu **PR-AUC = 0,6827** contra **0,5788** do Undersampling.
- **XGBoost** (`PR-AUC = 0,8060`) e **Random Forest** (`F1 = 0,7957`, `PR-AUC = 0,7956`) dominam com folga ao combinar alta captura de fraudes com baixíssima taxa de falsos alarmes.

![Curva ROC vs Curva Precision-Recall](images/curvas_roc_pr.png)

---

## 4. Ajuste Fino: `GridSearchCV`, Limiar de Decisão (`0.50 → 0.30`) e Explicabilidade (SHAP)

### Busca de hiperparâmetros e ajuste de limiar
Com `GridSearchCV` + `StratifiedKFold(n_splits=3)` otimizando **Recall**, o melhor **Random Forest no Pipeline** foi `max_depth=8, min_samples_leaf=5` (Recall médio em CV = **0,8386**). Abaixo está o impacto direto de baixar o limiar de decisão de **`0.50` para `0.30`** no conjunto de teste (95 fraudes reais):

| Modelo | Limiar | Recall | Precisão | F1-Score | Fraudes Pegadas (TP) | Fraudes Perdidas (FN) | Falsos Alarmes (FP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest (`GridSearch`) | `0.50` | 0,8000 | 0,6387 | 0,7103 | 76 | 19 | 43 |
| Random Forest (`GridSearch`) | `0.30` | **0,8316** | 0,2762 | 0,4147 | **79** | **16** | 207 |
| XGBoost (`scale_pos_weight`) | `0.50` | 0,7895 | 0,6198 | 0,6944 | 75 | 20 | 46 |
| **XGBoost (`scale_pos_weight`)** | **`0.30`** | **0,8105** | **0,4477** | **0,5768** | **77** | **18** | **95** |

**Limiar escolhido (`0.30` no XGBoost):** baixar o corte de `0.50` para `0.30` elevou o **Recall de 78,95% para 81,05%** (capturando **77 de 95 fraudes**), mantendo **44,77% de precisão** (apenas **95 falsos alarmes** em **56.651 transações normais** — taxa de falso alarme de **0,17%**). Caso a política do negócio priorize captura máxima mesmo com fila maior de revisão manual, o **Random Forest (GridSearch) em `0.30`** chega a **83,16% de Recall (79/95 fraudes)** com 207 alertas.

![Trade-off de Limiar e Matrizes de Confusão](images/limiar_decisao.png)

### O que o SHAP mostrou (Global e Individual)
Aplicando `shap.TreeExplainer` sobre o modelo **XGBoost** (amostra estratificada com todas as 95 fraudes do teste + 900 transações normais):
- **Variáveis de maior impacto médio absoluto (`Mean |SHAP|`):**
  1. **`V14` (`1,8423`)** — principal sinal de fraude disparado: valores **baixos/negativos** empurram fortemente a probabilidade para fraude.
  2. **`V4` (`0,9731`)** — comportamento inverso: valores **altos/positivos** aumentam o risco de fraude.
  3. **`V12` (`0,7368`)**, **`V11` (`0,6463`)** e **`V10` (`0,5276`)** — completam o núcleo dos 5 componentes mais decisivos.
- Na **explicação individual (*waterfall*)** de uma fraude real corretamente detectada (índice `534`, probabilidade prevista = **`0,9991`**), o gráfico mostra exatamente quanto cada variável somou ou subtraiu até empurrar o modelo para o alerta de fraude — permitindo auditoria transparente pelo time antifraude.

![SHAP Summary Plot](images/shap_summary.png)

![SHAP Waterfall de uma Fraude Real](images/shap_waterfall_fraude.png)

---

## 5. Evoluções Implementadas em Relação à Aula Base

1. **Remoção de 1.081 duplicatas exatas antes do split**, eliminando vazamento silencioso entre treino e teste.
2. **Engenharia de atributos temporais** (`Hour` e `Time_diff`) extraídos da coluna `Time` para capturar padrões de horário e sequência entre transações.
3. **Experimento comparativo de reamostragem (`RandomUnderSampler` vs. `SMOTE`)** encapsulado dentro de `ImbPipeline` (evitando vazamento de exemplos sintéticos no conjunto de teste).
4. **Random Forest dentro de `Pipeline` + `GridSearchCV` com `StratifiedKFold`** otimizado por `recall` e comparado lado a lado com o **XGBoost** nos limiares `0.50` e `0.30`.
5. **Curva completa de 19 limiares (`0.05` a `0.95`)** + **explicação individual *waterfall* com SHAP**, tornando o *trade-off* operacional e a justificativa de cada alerta visíveis para áreas de negócio.

---

## Estrutura do Repositório

```text
deteccao-fraude-cartao-credito/
├── deteccao_fraude_cartao_credito.ipynb  # Notebook completo com todas as saídas salvas
├── images/                               # Gráficos gerados durante a execução do notebook
│   ├── eda_desbalanceamento.png
│   ├── curvas_roc_pr.png
│   ├── limiar_decisao.png
│   ├── importancia_variaveis.png
│   ├── shap_summary.png
│   └── shap_waterfall_fraude.png
├── requirements.txt                      # Dependências Python para reprodução
├── .gitignore                            # Ignora .venv, CSVs pesados e cache
└── README.md                             # Documentação completa do projeto
```

## Como Executar Localmente ou no Google Colab

- **Google Colab:** faça upload de `deteccao_fraude_cartao_credito.ipynb` e execute **Ambiente de execução → Executar tudo** (o dataset é lido direto pela URL oficial).
- **Localmente:**
  ```bash
  python -m venv .venv
  # Windows: .venv\Scripts\activate | Linux/Mac: source .venv/bin/activate
  pip install -r requirements.txt
  jupyter notebook deteccao_fraude_cartao_credito.ipynb
  ```
