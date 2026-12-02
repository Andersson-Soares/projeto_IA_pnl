import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from preprocessar import preprocessar

# 1) Base de FAQ: cada linha é uma entrada (id + pergunta)
faq = pd.read_csv("train.csv", encoding="utf-8-sig", keep_default_na=False)
faq["pergunta_limpa"] = faq["pergunta"].apply(preprocessar)

# 2) Consultas de teste: paráfrases, cada uma apontando para o id da FAQ
#    Colunas esperadas: id_faq, pergunta_alt
teste = pd.read_csv("parafrases.csv", encoding="utf-8-sig", keep_default_na=False)
teste["consulta_limpa"] = teste["pergunta_alt"].apply(preprocessar)

# 3) TF-IDF ajustado só na base da FAQ
vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
X_faq = vec.fit_transform(faq["pergunta_limpa"])
X_q = vec.transform(teste["consulta_limpa"])

# 4) Similaridade de cosseno (vetores já normalizados -> produto escalar)
sim = linear_kernel(X_q, X_faq)
ranking = np.argsort(-sim, axis=1)

# 5) Métricas: top-k e MRR
ids = faq["id"].to_numpy()
alvo = teste["id_faq"].to_numpy()
posicoes = np.array([
    np.where(ids[ranking[i]] == alvo[i])[0][0] + 1 for i in range(len(alvo))
])
for k in (1, 3, 5):
    print(f"Top-{k}: {(posicoes <= k).mean():.3f}")
print(f"MRR:   {(1 / posicoes).mean():.3f}")

# 6) Erros para inspecionar
teste["rank_correto"] = posicoes
teste["top1_id"] = ids[ranking[:, 0]]
teste[teste["rank_correto"] > 1].to_csv("erros_tfidf.csv", index=False,
                                        encoding="utf-8-sig")