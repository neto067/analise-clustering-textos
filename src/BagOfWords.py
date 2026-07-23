import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import spacy
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import (
    CountVectorizer,
    ENGLISH_STOP_WORDS,
)
from sklearn.metrics import silhouette_score


ARQUIVO = "data/Base_dia_3.csv"
ARQUIVO_GRAFICO = "results/BoW_numero_ideal_grupos.png"
ARQUIVO_RESULTADO = "results/BoW_resultado_clustering.csv"

RANDOM_STATE = 42
N_INIT = 10


df = pd.read_csv(
    ARQUIVO,
    encoding="utf-8"
)

corpus = (
    df.iloc[:, 0]
    .dropna()
    .astype(str)
    .tolist()
)

print(f"Quantidade de textos: {len(corpus)}")


# CONFIGURAÇÃO DO SPACY E STOPWORDS
nlp = spacy.blank("pt")

stopwords = nlp.Defaults.stop_words.union(
    ENGLISH_STOP_WORDS
)

# Stopwords específicas da base
stopwords = stopwords.union({
    "disse",
    "ano",
    "anos",
    "brasil",
    "brasileiro",
    "brasileira",
    "paulo",
    "rio",
    "pode",
    "ser",
    "sobre",
    "segundo",
    "após",
    "ainda",
    "ter",
    "vai",
    "caso",
    "dia",
    "dias",
    "mundo",
})


# PRÉ-PROCESSAMENTO DOS TEXTOS
def preprocessar(texto):

  
    texto = texto.lower()

    texto = re.sub(
        r"http\S+|www\S+",
        "",
        texto
    )

    texto = re.sub(
        r"\d+",
        "",
        texto
    )

    texto = re.sub(
        r"[^\w\s]",
        " ",
        texto
    )

    texto = re.sub(
        r"\s+",
        " ",
        texto
    ).strip()

    # Tokenização
    doc = nlp.make_doc(texto)

    palavras = [
        token.text
        for token in doc
        if (
            token.is_alpha
            and token.text not in stopwords
            and len(token.text) > 2
        )
    ]

    return " ".join(palavras)

corpus_limpo = [
    preprocessar(texto)
    for texto in corpus
]

# REPRESENTAÇÃO DOS TEXTOS - BAG OF WORDS
vectorizer = CountVectorizer(
    min_df=5,
    max_df=0.8
)

X = vectorizer.fit_transform(
    corpus_limpo
)

vocabulario = vectorizer.get_feature_names_out()

print(
    "\nFormato da matriz BoW:",
    X.shape
)


# BUSCA DO NÚMERO IDEAL DE CLUSTERS
k_max = min(
    8,
    len(corpus)
)

ks = range(
    2,
    k_max
)

inercias = []
silhuetas = []

for k in ks:

    modelo = KMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        n_init=N_INIT
    )

    grupos = modelo.fit_predict(X)

    inercias.append(
        modelo.inertia_
    )

    silhuetas.append(
        silhouette_score(
            X,
            grupos
        )
    )


# RESULTADOS DA AVALIAÇÃO
print(
    "\nNúmero ideal de grupos\n"
)

for k, inercia, silhueta in zip(
    ks,
    inercias,
    silhuetas
):

    print(
        f"k={k} | "
        f"Inércia={inercia:.2f} | "
        f"Silhueta={silhueta:.3f}"
    )


k_ideal = list(ks)[
    np.argmax(silhuetas)
]

print(
    f"\nMelhor k (automático): {k_ideal}"
)

# GERAÇÃO DOS GRÁFICOS
fig, (ax1, ax2) = plt.subplots(1,2,figsize=(12, 4))

ax1.plot(list(ks),inercias, "o-")
ax1.axvline(k_ideal,color="red",linestyle="--")
ax1.set_title("Método do Cotovelo")
ax1.set_xlabel("Número de grupos")
ax1.set_ylabel("Inércia")


ax2.plot(list(ks),silhuetas,"o-")
ax2.axvline(k_ideal,color="red",linestyle="--")
ax2.set_title("Silhouette Score")
ax2.set_xlabel("Número de grupos")
ax2.set_ylabel("Silhueta")

plt.tight_layout()

plt.savefig(
    ARQUIVO_GRAFICO,
    dpi=300
)

plt.close()


# MODELO FINAL - K-MEANS
modelo_final = KMeans(
    n_clusters=k_ideal,
    random_state=RANDOM_STATE,
    n_init=N_INIT
)

grupos = modelo_final.fit_predict(
    X
)


# ORGANIZAÇÃO DOS RESULTADOS
resultado = pd.DataFrame({
    "Grupo": grupos,
    "Texto": corpus
})

resultado = resultado.sort_values(
    by="Grupo"
)

resultado.to_csv(
    ARQUIVO_RESULTADO,
    index=False,
    encoding="utf-8-sig"
)

# PALAVRAS MAIS REPRESENTATIVAS DE CADA GRUPO
print(
    "\nTópicos dos grupos"
)

centros = modelo_final.cluster_centers_

for grupo in range(k_ideal):

    print(f"\nGrupo {grupo}")

    melhores_indices = (
        centros[grupo]
        .argsort()[::-1][:10]
    )

    palavras = [
        vocabulario[indice]
        for indice in melhores_indices
    ]

    print(
        ", ".join(palavras)
    )


# ARQUIVOS GERADOS
print("\nArquivos gerados:")
print(f"- {ARQUIVO_GRAFICO}")
print(f"- {ARQUIVO_RESULTADO}")