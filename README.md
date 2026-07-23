# Análise de Clustering de Textos com Bag of Words e TF-IDF

Projeto desenvolvido para comparar duas técnicas de representação textual (**Bag of Words** e **TF-IDF**) aplicadas ao problema de agrupamento de textos utilizando o algoritmo **K-Means**.

## Objetivo

Realizar o pré-processamento de documentos textuais, transformá-los em representações vetoriais e identificar grupos de textos semelhantes utilizando técnicas de Machine Learning não supervisionado.

## Tecnologias utilizadas

- Python 3.12
- Pandas
- NumPy
- spaCy
- Scikit-learn
- Matplotlib

## Estrutura do projeto

```
analise-clustering-textos/
│
├── data/
│   └── Base_dia_3.csv
│
├── notebooks/
│   └── analise_textos.ipynb
│
├── src/
│   ├── bag_of_words.py
│   └── tfidf.py
│
├── results/
│   ├── BoW_numero_ideal_grupos.png
│   ├── BoW_resultado_clustering.csv
│   ├── TFIDF_numero_ideal_grupos.png
│   └── TFIDF_resultado_clustering.csv
│
├── README.md
├── requirements.txt
└── .gitignore
```

## Funcionalidades

- Pré-processamento de textos
- Remoção de stopwords
- Limpeza dos documentos
- Vetorização utilizando Bag of Words
- Vetorização utilizando TF-IDF
- Clusterização com K-Means
- Escolha do número ideal de clusters utilizando:
  - Método do Cotovelo
  - Silhouette Score
- Exportação dos resultados
- Geração automática dos gráficos

## Como executar

Clone o repositório:

```bash
git clone https://github.com/SEU-USUARIO/analise-clustering-textos.git
```

Entre na pasta:

```bash
cd analise-clustering-textos
```

Crie um ambiente virtual:

```bash
python -m venv .venv
```

Ative o ambiente virtual.

Windows:

```bash
.venv\Scripts\activate
```

Instale as dependências:

```bash
pip install -r requirements.txt
```

Execute:

Bag of Words

```bash
python src/bag_of_words.py
```

TF-IDF

```bash
python src/tfidf.py
```

## Resultados

Os resultados são armazenados automaticamente na pasta `results`, incluindo:

- Gráficos do Método do Cotovelo
- Gráficos do Silhouette Score
- Arquivos CSV contendo o agrupamento dos documentos

## Autor

Roberto Bastos de Oliveira Neto

- Engenharia da Computação – UNISAL
- Bacharelado em Ciência e Tecnologia – UNIFEI