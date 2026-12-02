# NLTK #

import re
import unicodedata

import pandas as pd
import spacy
#from spacy.lang.pt.stop_words import 

import nltk
from nltk.corpus import stopwords

nltk.download("stopwords")
STOP_WORDS = set(stopwords.words("portuguese"))

# Palavras que mudam o sentido de uma pergunta: não remover
MANTER = {"não", "nem", "sem", "nunca", "como", "quando", "onde",
          "qual", "quais", "quem", "quanto", "quantos", "quanta",
          "quantas", "que", "porque", "porquê", "quê"}
STOPWORDS = STOP_WORDS - MANTER

nlp = spacy.blank("pt")  # só o tokenizador; não precisa baixar modelo


def normalizar(texto):
    texto = unicodedata.normalize("NFC", str(texto)).lower()
    return re.sub(r"\s+", " ", texto).strip()


def tokenizar(texto):
    # descarta tokens sem nenhuma letra ou número (pontuação, símbolos)
    return [t.text for t in nlp(texto) if any(c.isalnum() for c in t.text)]


def preprocessar(texto, remover_stopwords=True):
    tokens = tokenizar(normalizar(texto))
    if remover_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return " ".join(tokens)


if __name__ == "__main__":
    for split in ("train", "dev"):
        df = pd.read_csv(f"{split}.csv", encoding="utf-8-sig",
                         keep_default_na=False)
        df["pergunta_norm"] = df["pergunta"].apply(
            preprocessar, remover_stopwords=False)
        df["pergunta_limpa"] = df["pergunta"].apply(preprocessar)
        df.to_csv(f"{split}_preprocessado.csv", index=False,
                  encoding="utf-8-sig")

        vazias = (df["pergunta_limpa"] == "").sum()
        repetidas = df["pergunta_limpa"].duplicated().sum()
        print(f"{split}: {len(df)} linhas, {vazias} vazias, "
              f"{repetidas} repetidas")
        print(df[["pergunta", "pergunta_limpa"]].head(10).to_string())