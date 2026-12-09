
# Trabalho Final – Fundamentos de IA

Projeto de classificação binária com a base Bank Marketing, do UCI Machine Learning Repository.

## Como executar no VS Code

1. Abra esta pasta no VS Code.
2. Crie e ative um ambiente virtual:
   - Windows: `py -m venv .venv`
   - Windows PowerShell: `.venv\Scripts\Activate.ps1`
3. Instale as bibliotecas: `pip install -r requirements.txt`
4. Execute: `python main.py`

Na primeira execução, o programa baixa a base oficial da UCI. É necessário estar conectado à internet.

## Notebook

Abra `Trabalho_Fundamentos_IA.ipynb` e execute as células em ordem. O notebook chama o mesmo pipeline do `main.py`. Para usar no Colab, envie a pasta/arquivos ao ambiente e execute as células; a base é baixada automaticamente.

## Arquivos gerados

- `resultados/`: métricas em JSON, curvas, matriz de confusão, relatório em Markdown e relatório Word (`relatorio_final.docx`).
- `modelos/modelo_final.keras`: rede neural treinada.
- `modelos/preprocessador.joblib`: codificação e padronização.
- `modelos/modelo_referencia.joblib`: regressão logística de referência.

## Base de dados

UCI Machine Learning Repository – Bank Marketing

https://archive.ics.uci.edu/dataset/222/bank+marketing

45.211 registros, 15 variáveis preditoras e alvo binário. Licença CC BY 4.0.
