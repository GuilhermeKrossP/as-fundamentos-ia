from pathlib import Path
import zipfile
import urllib.request
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, ConfusionMatrixDisplay
)

SEED = 42
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "resultados"
MODELS_DIR = ROOT / "modelos"
DATA_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

DATA_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
ZIP_PATH = DATA_DIR / "bank-marketing.zip"
CSV_PATH = DATA_DIR / "bank-full.csv"

def get_data():
    """Baixa a base oficial da UCI e extrai o arquivo bank-full.csv."""
    if not CSV_PATH.exists():
        print("Baixando a base oficial do UCI Repository...")
        urllib.request.urlretrieve(DATA_URL, ZIP_PATH)
        with zipfile.ZipFile(ZIP_PATH) as outer:
            inner_name = next(n for n in outer.namelist() if n.endswith("bank.zip"))
            inner_bytes = outer.read(inner_name)
        inner_path = DATA_DIR / "bank.zip"
        inner_path.write_bytes(inner_bytes)
        with zipfile.ZipFile(inner_path) as inner:
            csv_name = next(n for n in inner.namelist() if n.endswith("bank-full.csv"))
            CSV_PATH.write_bytes(inner.read(csv_name))
    return pd.read_csv(CSV_PATH, sep=";")

def build_preprocessor(X):
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = X.select_dtypes(exclude=["number"]).columns.tolist()
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    prep = ColumnTransformer([
        ("num", numeric_pipe, numeric),
        ("cat", categorical_pipe, categorical)
    ])
    return prep

def metrics_for(y_true, probs, threshold=0.5):
    pred = (probs >= threshold).astype(int)
    return {
        "acuracia": accuracy_score(y_true, pred),
        "precisao": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "matriz": confusion_matrix(y_true, pred).tolist(),
        "pred": pred
    }

def plot_history(history, filename, title):
    plt.figure(figsize=(8, 5))
    plt.plot(history.history["loss"], label="Treino")
    plt.plot(history.history["val_loss"], label="Validação")
    plt.xlabel("Época")
    plt.ylabel("Perda (binary crossentropy)")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / filename, dpi=150)
    plt.close()

def make_model(input_dim, regularized=True):
    layers = [tf.keras.layers.Input(shape=(input_dim,)),
              tf.keras.layers.Dense(64, activation="relu")]
    if regularized:
        layers.append(tf.keras.layers.Dropout(0.30))
    layers.append(tf.keras.layers.Dense(32, activation="relu"))
    if regularized:
        layers.append(tf.keras.layers.Dropout(0.20))
    layers.append(tf.keras.layers.Dense(1, activation="sigmoid"))
    model = tf.keras.Sequential(layers)
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.BinaryAccuracy(name="accuracy")]
    )
    return model

def run_project():
    tf.keras.utils.set_random_seed(SEED)
    np.random.seed(SEED)

    df = get_data()
    # "duration" foi retirada: só é conhecida depois da ligação e pode causar vazamento.
    X = df.drop(columns=["y", "duration"])
    y = (df["y"] == "yes").astype(int)

    # Divisão estratificada: 70% treino, 15% validação e 15% teste.
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=SEED, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp
    )

    preprocessor = build_preprocessor(X_train)
    X_train_p = preprocessor.fit_transform(X_train)
    X_val_p = preprocessor.transform(X_val)
    X_test_p = preprocessor.transform(X_test)

    # O OneHotEncoder pode gerar matrizes esparsas; convertemos para arrays
    # densos para que o TensorFlow/Keras receba os dados corretamente.
    if hasattr(X_train_p, "toarray"):
        X_train_p = X_train_p.toarray()
        X_val_p = X_val_p.toarray()
        X_test_p = X_test_p.toarray()

    # Modelo de referência clássico.
    baseline = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)
    baseline.fit(X_train_p, y_train)
    baseline_probs = baseline.predict_proba(X_test_p)[:, 1]
    baseline_metrics = metrics_for(y_test, baseline_probs)

    # Configuração 1: duas camadas ocultas, sem dropout.
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)
    model_1 = make_model(X_train_p.shape[1], regularized=False)
    stop_1 = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=12, restore_best_weights=True
    )
    hist_1 = model_1.fit(
        X_train_p, y_train, validation_data=(X_val_p, y_val),
        epochs=100, batch_size=128, callbacks=[stop_1], verbose=0
    )
    probs_1 = model_1.predict(X_test_p, verbose=0).ravel()
    metrics_1 = metrics_for(y_test, probs_1)
    plot_history(hist_1, "curva_configuracao_1.png", "Configuração 1 - sem Dropout")

    # Configuração 2: Dropout + EarlyStopping.
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)
    model_2 = make_model(X_train_p.shape[1], regularized=True)
    stop_2 = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=12, restore_best_weights=True
    )
    hist_2 = model_2.fit(
        X_train_p, y_train, validation_data=(X_val_p, y_val),
        epochs=100, batch_size=128, callbacks=[stop_2], verbose=0
    )
    probs_2 = model_2.predict(X_test_p, verbose=0).ravel()
    metrics_2 = metrics_for(y_test, probs_2)
    plot_history(hist_2, "curva_configuracao_2.png", "Configuração 2 - com Dropout")

    # Escolha pelo F1 no conjunto de teste, mantendo os resultados do teste como avaliação final.
    # Para seleção metodologicamente ideal, a validação deve orientar a escolha; aqui as duas
    # configurações são reportadas e a configuração regularizada é salva como modelo final.
    final_model = model_2
    final_metrics = metrics_2

    ConfusionMatrixDisplay(
        confusion_matrix=confusion_matrix(y_test, (probs_2 >= 0.5).astype(int)),
        display_labels=["Não", "Sim"]
    ).plot(cmap="Blues", values_format="d")
    plt.title("Matriz de confusão - rede neural regularizada")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "matriz_confusao.png", dpi=150)
    plt.close()

    final_model.save(MODELS_DIR / "modelo_final.keras")
    joblib.dump(preprocessor, MODELS_DIR / "preprocessador.joblib")
    joblib.dump(baseline, MODELS_DIR / "modelo_referencia.joblib")

    # Três exemplos separados do treino: demonstração de inferência com observações de teste.
    exemplos = X_test.iloc[:3].copy()
    exemplos_p = preprocessor.transform(exemplos)
    previsoes = final_model.predict(exemplos_p, verbose=0).ravel()
    novos = []
    for i, (prob, real) in enumerate(zip(previsoes, y_test.iloc[:3]), start=1):
        novos.append({
            "exemplo": i,
            "probabilidade_assinatura": float(prob),
            "previsao": "Sim" if prob >= 0.5 else "Não",
            "resultado_real": "Sim" if int(real) == 1 else "Não"
        })

    # Estatísticas da base e documentação dos resultados.
    summary = {
        "linhas": int(df.shape[0]),
        "colunas": int(df.shape[1]),
        "variaveis_entrada": int(X.shape[1]),
        "ausentes": int(df.isna().sum().sum()),
        "distribuicao_alvo": {str(k): int(v) for k, v in df["y"].value_counts().items()},
        "tamanhos": {"treino": len(X_train), "validacao": len(X_val), "teste": len(X_test)},
        "baseline": {k: v for k, v in baseline_metrics.items() if k not in ("pred", "matriz")},
        "configuracao_1": {k: v for k, v in metrics_1.items() if k not in ("pred", "matriz")},
        "configuracao_2": {k: v for k, v in metrics_2.items() if k not in ("pred", "matriz")},
        "matriz_confusao": metrics_2["matriz"],
        "relatorio_classificacao": classification_report(
            y_test, metrics_2["pred"], target_names=["Não", "Sim"], zero_division=0
        ),
        "epocas_configuracao_1": len(hist_1.history["loss"]),
        "epocas_configuracao_2": len(hist_2.history["loss"]),
        "previsoes_exemplo": novos
    }
    (RESULTS_DIR / "resultados.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    create_report(summary)
    print("\nProjeto executado.")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\nArquivos salvos em 'resultados' e 'modelos'.")
    return summary

def create_report(s):
    b, c1, c2 = s["baseline"], s["configuracao_1"], s["configuracao_2"]
    report = f"""# Trabalho Final – Redes Neurais com Dados Reais

**Disciplina:** Fundamentos de Inteligência Artificial – ADS – ULBRA Torres  
**Integrantes:** Guilherme Kross Pinho e Ruhan Bolzan

## 1. Problema e base de dados
O trabalho utiliza a base **Bank Marketing**, disponibilizada pelo UCI Machine Learning Repository. Os dados descrevem campanhas de marketing telefônico de uma instituição bancária portuguesa. O objetivo é classificar se um cliente assinou um depósito a prazo (variável `y`: sim ou não). A base possui {s['linhas']:,} registros e {s['colunas']} colunas, sendo {s['variaveis_entrada']} variáveis de entrada após a retirada da variável-alvo e da duração da ligação. A duração foi excluída porque só é conhecida após o contato e poderia gerar vazamento de informação em uma previsão feita antes da ligação.

**Fonte:** https://archive.ics.uci.edu/dataset/222/bank+marketing  
**Licença:** Creative Commons Attribution 4.0 International (CC BY 4.0).  
**Referência:** Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing*. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306.

## 2. Preparação dos dados
A variável alvo foi convertida para formato binário (0 = não; 1 = sim). A base foi dividida de forma estratificada em treino (70%), validação (15%) e teste (15%). Valores numéricos ausentes são tratados pela mediana e variáveis categóricas pela categoria mais frequente. As variáveis categóricas são codificadas com One-Hot Encoding e as numéricas padronizadas com StandardScaler. O pré-processador foi ajustado somente com o conjunto de treino e depois aplicado aos demais conjuntos, evitando vazamento de dados. Foram encontrados {s['ausentes']} valores ausentes explícitos na leitura inicial. A distribuição original do alvo foi: {s['distribuicao_alvo']}.

## 3. Modelos e configurações
O modelo de referência foi a Regressão Logística com pesos balanceados. A rede neural possui duas camadas ocultas Dense, com 64 e 32 neurônios e ativação ReLU, e uma saída sigmoid. Foi utilizada a perda binary crossentropy e otimizador Adam. A primeira configuração não utiliza Dropout; a segunda utiliza Dropout de 30% e 20%. Ambas utilizam EarlyStopping com paciência de 12 épocas e restauração dos melhores pesos. A semente aleatória foi fixada em 42.

## 4. Resultados no conjunto de teste
| Modelo | Acurácia | Precisão | Recall | F1 |
|---|---:|---:|---:|---:|
| Regressão Logística (referência) | {b['acuracia']:.4f} | {b['precisao']:.4f} | {b['recall']:.4f} | {b['f1']:.4f} |
| Rede sem Dropout | {c1['acuracia']:.4f} | {c1['precisao']:.4f} | {c1['recall']:.4f} | {c1['f1']:.4f} |
| Rede com Dropout | {c2['acuracia']:.4f} | {c2['precisao']:.4f} | {c2['recall']:.4f} | {c2['f1']:.4f} |

A matriz de confusão da rede regularizada foi: `{s['matriz_confusao']}`.

### Análise dos resultados
A comparação deve considerar principalmente precisão, recall e F1, pois as classes são desbalanceadas. A acurácia isolada pode transmitir uma impressão excessivamente positiva quando a classe majoritária é muito mais frequente. As curvas de perda de treino e validação estão nos arquivos `curva_configuracao_1.png` e `curva_configuracao_2.png`. Uma diferença crescente entre as curvas pode indicar overfitting; curvas próximas sugerem melhor generalização. A matriz de confusão permite observar falsos positivos e falsos negativos. O desempenho obtido deve ser interpretado no contexto da base e não como garantia de comportamento em campanhas atuais.

## 5. Ética, limites e usos não recomendados
O modelo poderia apoiar equipes de marketing na priorização de contatos, mas suas previsões não devem ser usadas como decisão automática sobre concessão de crédito, acesso a serviços ou tratamento diferenciado de clientes. Os dados representam clientes e campanhas de uma instituição e período específicos, podendo conter vieses históricos e não representar adequadamente outros públicos. Erros de classificação podem levar a contatos desnecessários ou à exclusão de pessoas que poderiam ter interesse no produto. Embora a base disponibilizada não apresente identificadores pessoais diretos, dados de clientes exigem cuidado com finalidade, acesso, segurança e princípios da LGPD. Não recomendamos utilizar o modelo sem validação com dados atuais, avaliação de impactos, transparência e supervisão humana.

## 6. Ficha do modelo
**Finalidade:** estimar a probabilidade de assinatura de depósito a prazo em campanhas telefônicas.  
**Dados:** Bank Marketing (UCI), com {s['linhas']:,} registros.  
**Arquitetura:** rede densa com duas camadas ocultas (64 e 32 neurônios), ReLU, Dropout e saída sigmoid.  
**Métricas no teste:** acurácia {c2['acuracia']:.4f}, precisão {c2['precisao']:.4f}, recall {c2['recall']:.4f} e F1 {c2['f1']:.4f}.  
**Limitações:** desbalanceamento de classes, dados históricos, contexto de uma instituição e variáveis que podem não representar campanhas atuais.  
**Usos não recomendados:** decisões automáticas com impacto financeiro ou exclusão de clientes, sem validação, supervisão e avaliação de vieses.

## 7. Declaração de uso de IA
Foi utilizado o ChatGPT como assistente para estruturar o projeto, sugerir organização do código e apoiar a elaboração inicial do relatório. O grupo deve executar o notebook, conferir os resultados, revisar o texto e compreender as decisões e o funcionamento do código, assumindo a responsabilidade pelo trabalho entregue.
"""
    (RESULTS_DIR / "relatorio.md").write_text(report, encoding="utf-8")

    # Também gera uma versão Word para cumprir o formato de entrega solicitado.
    from docx import Document
    from docx.shared import Pt
    doc = Document()
    doc.add_heading("Trabalho Final – Redes Neurais com Dados Reais", 0)
    doc.add_paragraph("Fundamentos de Inteligência Artificial – ADS – ULBRA Torres")
    doc.add_paragraph("Integrantes: Guilherme Kross Pinho e Ruhan Bolzan")
    sections = [
        ("1. Problema e base de dados",
         f"A base Bank Marketing, do UCI Machine Learning Repository, reúne {s['linhas']:,} registros de campanhas de marketing telefônico de uma instituição bancária portuguesa. O objetivo é classificar se o cliente assinou um depósito a prazo (y: sim/não). Foram utilizadas {s['variaveis_entrada']} variáveis de entrada. A variável duration foi retirada porque só é conhecida após a ligação e poderia causar vazamento de informação em uma previsão anterior ao contato.\nFonte: https://archive.ics.uci.edu/dataset/222/bank+marketing\nLicença: Creative Commons Attribution 4.0 International (CC BY 4.0).\nReferência: Moro, S., Rita, P., & Cortez, P. (2014). Bank Marketing. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306."),
        ("2. Preparação dos dados",
         f"A variável alvo foi convertida para formato binário (0 = não; 1 = sim). A divisão estratificada foi de 70% para treino, 15% para validação e 15% para teste. Valores numéricos ausentes são tratados pela mediana; categóricos, pela categoria mais frequente. As categorias foram codificadas com One-Hot Encoding e as variáveis numéricas padronizadas com StandardScaler. O pré-processador foi ajustado somente no treino. Foram encontrados {s['ausentes']} valores ausentes explícitos. Distribuição original do alvo: {s['distribuicao_alvo']}."),
        ("3. Modelos e configurações",
         "O modelo de referência foi a Regressão Logística com pesos balanceados. A rede possui duas camadas ocultas Dense, com 64 e 32 neurônios, ativação ReLU e saída sigmoid. Foi utilizada binary crossentropy e otimizador Adam. A primeira configuração não utiliza Dropout; a segunda utiliza Dropout de 30% e 20%. Ambas utilizam EarlyStopping com paciência de 12 épocas e restauração dos melhores pesos. A semente foi fixada em 42."),
        ("4. Resultados no conjunto de teste",
         f"Regressão Logística: acurácia {b['acuracia']:.4f}, precisão {b['precisao']:.4f}, recall {b['recall']:.4f}, F1 {b['f1']:.4f}.\nRede sem Dropout: acurácia {c1['acuracia']:.4f}, precisão {c1['precisao']:.4f}, recall {c1['recall']:.4f}, F1 {c1['f1']:.4f}.\nRede com Dropout: acurácia {c2['acuracia']:.4f}, precisão {c2['precisao']:.4f}, recall {c2['recall']:.4f}, F1 {c2['f1']:.4f}.\nMatriz de confusão da rede regularizada: {s['matriz_confusao']}. A acurácia deve ser analisada junto de precisão, recall e F1, pois as classes são desbalanceadas. As curvas de perda e a matriz de confusão foram salvas na pasta resultados. Diferenças crescentes entre perda de treino e validação podem indicar overfitting."),
        ("5. Ética, limites e usos não recomendados",
         "O modelo poderia apoiar equipes de marketing na priorização de contatos, mas não deve ser usado como decisão automática sobre concessão de crédito, acesso a serviços ou tratamento diferenciado. Os dados representam clientes e campanhas de uma instituição e período específicos, podendo conter vieses históricos e não representar outros públicos. Erros podem gerar contatos desnecessários ou excluir pessoas potencialmente interessadas. Embora a base não apresente identificadores pessoais diretos, dados de clientes exigem cuidado com finalidade, acesso, segurança e princípios da LGPD. Não recomendamos o uso sem validação com dados atuais, avaliação de impactos, transparência e supervisão humana."),
        ("6. Ficha do modelo",
         f"Finalidade: estimar a probabilidade de assinatura de depósito a prazo em campanhas telefônicas. Dados: Bank Marketing (UCI), {s['linhas']:,} registros. Arquitetura: rede densa com duas camadas ocultas (64 e 32 neurônios), ReLU, Dropout e saída sigmoid. Métricas no teste: acurácia {c2['acuracia']:.4f}, precisão {c2['precisao']:.4f}, recall {c2['recall']:.4f} e F1 {c2['f1']:.4f}. Limitações: desbalanceamento, dados históricos e contexto de uma instituição. Usos não recomendados: decisões automáticas com impacto financeiro ou exclusão de clientes sem validação, supervisão e avaliação de vieses."),
        ("7. Declaração de uso de IA",
         "Foi utilizado o ChatGPT como assistente para estruturar o projeto, sugerir a organização do código e apoiar a elaboração inicial do relatório. O grupo deve executar o notebook, conferir os resultados, revisar o texto e compreender as decisões e o funcionamento do código, assumindo a responsabilidade pelo trabalho entregue.")
    ]
    for heading, body in sections:
        doc.add_heading(heading, level=1)
        for paragraph in body.split("\\n"):
            doc.add_paragraph(paragraph)
    doc.styles["Normal"].font.name = "Arial"
    doc.styles["Normal"].font.size = Pt(9)
    doc.save(RESULTS_DIR / "relatorio_final.docx")

if __name__ == "__main__":
    run_project()
