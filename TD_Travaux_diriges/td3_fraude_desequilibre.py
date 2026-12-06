#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TD 3 – Détection de fraude
(1) Exemple du cours : une transaction de 15 000 après des transactions de 50 – 100 – 80 – 120
    (z-score, z-score robuste, règle de l'écart interquartile).
(2) Simulation de 100 000 transactions (0,4 % de fraudes) pour illustrer :
      - le piège de l'accuracy quand les classes sont déséquilibrées ;
      - l'effet des poids de classes ; la différence entre ROC-AUC et PR-AUC ;
      - la différence entre ANOMALIE et FRAUDE (détection non supervisée par Isolation Forest).
Les données de la partie (2) sont SIMULÉES (graine fixe) : elles servent à illustrer les concepts.
Sorties : figures/fig_td3_desequilibre.png, resultats/td3_*.csv, resultats/td3_resume.json
"""
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
BASE = Path(__file__).resolve().parent
FIG, RES = BASE / "figures", BASE / "resultats"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)
GRAINE = 2026
plt.rcParams.update({"savefig.dpi": 160, "font.size": 10, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})
BLEU, ORANGE, VERT, ROUGE, GRIS = "#1f77b4", "#d95f02", "#2ca02c", "#c0392b", "#7f7f7f"


def virgule(v, d=1):
    return f"{v:.{d}f}".replace(".", ",")


# ======================================================================================================
# (1) Exemple du cours : transaction atypique
# ======================================================================================================
hist = np.array([50, 100, 80, 120], dtype=float)
lignes = []
for nouveau in (110.0, 15000.0):
    mu, sd = hist.mean(), hist.std(ddof=1)
    med = np.median(hist)
    mad = np.median(np.abs(hist - med))
    q1, q3 = np.percentile(hist, [25, 75])
    borne = q3 + 1.5 * (q3 - q1)
    lignes.append({"montant": nouveau, "moyenne_historique": mu, "ecart_type": sd, "z_score": (nouveau - mu) / sd,
                   "mediane": med, "mad": mad, "z_robuste": 0.6745 * (nouveau - med) / mad,
                   "borne_haute_iqr": borne, "au_dessus_borne": bool(nouveau > borne), "rapport_a_la_moyenne": nouveau / mu})
zs = pd.DataFrame(lignes)
zs.round(3).to_csv(RES / "td3_exemple_zscore.csv", index=False)
print(zs.round(2).T)

# ======================================================================================================
# (2) Simulation de transactions
# ======================================================================================================
N, TAUX = 100_000, 0.004
rng = np.random.default_rng(GRAINE)
n_clients = 5000
moy_client = rng.lognormal(np.log(70), 0.5, n_clients)               # montant habituel de chaque client
id_client = rng.integers(0, n_clients, N)
fraude = rng.random(N) < TAUX
exceptionnel = (~fraude) & (rng.random(N) < 0.012)                    # achats exceptionnels LÉGITIMES (≈ 1,2 % des légitimes)
nf, ne = int(fraude.sum()), int(exceptionnel.sum())
ratio = rng.lognormal(0, 0.6, N)                                      # montant / habitude du client
ratio[exceptionnel] = rng.lognormal(np.log(14), 0.45, ne)
petit = rng.random(nf) < 0.30                                         # 30 % des fraudes : petits montants « discrets »
ratio[fraude] = np.where(petit, rng.lognormal(np.log(0.9), 0.5, nf), rng.lognormal(np.log(6), 0.7, nf))
montant = moy_client[id_client] * ratio

heure = np.where(rng.random(N) < 0.88, np.clip(rng.normal(14, 4, N), 6, 23.99), rng.uniform(0, 24, N))
nuit_f = rng.random(nf) < 0.45
heure[fraude] = np.where(nuit_f, rng.uniform(0, 5, nf), rng.uniform(6, 24, nf))
pays_etranger = rng.random(N) < 0.05
pays_etranger[fraude] = rng.random(nf) < 0.35

TYPES = ["paiement_magasin", "retrait_distributeur", "paiement_en_ligne", "virement"]
MOYENS = ["carte", "mobile_money", "virement_bancaire"]
type_tr = rng.choice(TYPES, N, p=[0.52, 0.22, 0.21, 0.05])
type_tr[fraude] = rng.choice(TYPES, nf, p=[0.15, 0.18, 0.55, 0.12])
moyen = rng.choice(MOYENS, N, p=[0.62, 0.30, 0.08])
moyen[fraude] = rng.choice(MOYENS, nf, p=[0.70, 0.24, 0.06])

rad = 2 * np.pi * heure / 24
X = pd.DataFrame({"log_montant": np.log(montant), "log_ratio_habitude": np.log(ratio), "heure_sin": np.sin(rad),
                  "heure_cos": np.cos(rad), "nuit": (heure < 6).astype(int), "pays_etranger": pays_etranger.astype(int)})
X = pd.concat([X, pd.get_dummies(pd.Series(type_tr), prefix="type").astype(int),
               pd.get_dummies(pd.Series(moyen), prefix="moyen").astype(int)], axis=1)
y = fraude.astype(int)
categorie = np.where(fraude, "fraude", np.where(exceptionnel, "achat exceptionnel légitime", "légitime ordinaire"))
print(f"\nTransactions simulées : {N} ; fraudes : {nf} ({nf / N * 100:.2f} %) ; achats exceptionnels légitimes : {ne}")

X_app, X_test, y_app, y_test, cat_app, cat_test = train_test_split(X, y, categorie, test_size=0.30, stratify=y, random_state=GRAINE)
print(f"Apprentissage : {len(X_app)} ({y_app.sum()} fraudes) | Test : {len(X_test)} ({y_test.sum()} fraudes)")

modeles = {
    "Référence : « toujours normale »": DummyClassifier(strategy="most_frequent"),
    "Régression logistique (sans poids)": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "Régression logistique (classes pondérées)": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
    "Random Forest (classes pondérées)": RandomForestClassifier(n_estimators=150, min_samples_leaf=5, class_weight="balanced_subsample",
                                                                random_state=GRAINE, n_jobs=-1),
}
lignes, courbes = [], {}
for nom, m in modeles.items():
    m.fit(X_app, y_app)
    proba = m.predict_proba(X_test)[:, 1] if hasattr(m, "predict_proba") else np.zeros(len(y_test))
    pred = m.predict(X_test)
    if nom.startswith("Référence"):
        roc, pr = 0.5, float(y_test.mean())
    else:
        roc, pr = roc_auc_score(y_test, proba), average_precision_score(y_test, proba)
        courbes[nom] = precision_recall_curve(y_test, proba)
    tp = int(((pred == 1) & (y_test == 1)).sum()); fp = int(((pred == 1) & (y_test == 0)).sum()); fn = int(((pred == 0) & (y_test == 1)).sum())
    lignes.append({"modele": nom, "accuracy": accuracy_score(y_test, pred), "precision": precision_score(y_test, pred, zero_division=0),
                   "rappel": recall_score(y_test, pred), "f1": f1_score(y_test, pred, zero_division=0), "roc_auc": roc, "pr_auc": pr,
                   "fraudes_detectees": tp, "fausses_alertes": fp, "fraudes_manquees": fn})
mod = pd.DataFrame(lignes)
mod.round(4).to_csv(RES / "td3_modeles.csv", index=False)
print("\n", mod.round(3).to_string(index=False))

# --- anomalie ≠ fraude : détection non supervisée (aucune étiquette utilisée à l'entraînement)
num = ["log_montant", "log_ratio_habitude", "heure_sin", "heure_cos", "nuit", "pays_etranger"]
iso = IsolationForest(n_estimators=200, random_state=GRAINE, n_jobs=-1).fit(X_app[num])
score = -iso.score_samples(X_test[num])
k = int(round(0.01 * len(X_test)))                       # on examine les 1 % de transactions les plus atypiques
idx = np.argsort(score)[::-1][:k]
comp = pd.Series(cat_test[idx]).value_counts()
total_fraudes = int(y_test.sum())
fraudes_signalees = int(comp.get("fraude", 0))
anom = pd.DataFrame({"categorie": ["fraude", "achat exceptionnel légitime", "légitime ordinaire"]})
anom["nb_dans_les_1pct_les_plus_atypiques"] = [int(comp.get(c, 0)) for c in anom["categorie"]]
anom["part_%"] = anom["nb_dans_les_1pct_les_plus_atypiques"] / k * 100
anom.round(2).to_csv(RES / "td3_anomalies_vs_fraude.csv", index=False)
print("\nTransactions examinées :", k, "\n", anom.round(1).to_string(index=False))
print(f"Fraudes du jeu de test : {total_fraudes} ; signalées parmi les 1 % : {fraudes_signalees} ; non signalées : {total_fraudes - fraudes_signalees}")

# ======================================================================================================
# Figure : accuracy vs rappel, et courbes précision-rappel
# ======================================================================================================
fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.0))
ax = axes[0]
noms_courts = ["Toujours\nnormale", "Rég. log.\n(sans poids)", "Rég. log.\n(pondérée)", "Random Forest\n(pondérée)"]
x = np.arange(4); w = 0.38
b1 = ax.bar(x - w / 2, mod["accuracy"] * 100, w, color=GRIS, label="Accuracy")
b2 = ax.bar(x + w / 2, mod["rappel"] * 100, w, color=ROUGE, label="Rappel (fraudes détectées)")
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{virgule(b.get_height(), 0)} %", ha="center", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(noms_courts, fontsize=8); ax.set_ylim(0, 115); ax.set_ylabel("%")
ax.set_title("Accuracy et rappel (jeu de test)"); ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
ax = axes[1]
for (nom, (p, r, _)), c in zip(courbes.items(), [BLEU, ORANGE, VERT]):
    ax.plot(r, p, color=c, lw=2, label=f"{nom.replace('classes pondérées', 'pondérée')}")
ax.axhline(y_test.mean(), color="black", ls="--", lw=1, label=f"Hasard (taux de fraude {virgule(y_test.mean() * 100, 1)} %)")
ax.set_xlabel("Rappel"); ax.set_ylabel("Précision"); ax.set_ylim(0, 1.02); ax.set_xlim(0, 1)
ax.set_title("Courbes précision–rappel"); ax.legend(frameon=False, fontsize=7.5, loc="upper right")
fig.tight_layout(); fig.savefig(FIG / "fig_td3_desequilibre.png"); plt.close(fig)

resume = {"n": N, "taux_fraude": TAUX, "nb_fraudes": nf, "nb_exceptionnels": ne, "n_app": int(len(X_app)), "n_test": int(len(X_test)),
          "fraudes_test": total_fraudes, "k_examines": k, "fraudes_signalees": fraudes_signalees,
          "zscore": zs.round(3).to_dict("records")}
json.dump(resume, open(RES / "td3_resume.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
print("\nTerminé.")
