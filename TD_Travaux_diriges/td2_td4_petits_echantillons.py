#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TD 2 (Risque de crédit) et TD 4 (Diagnostic médical)
Illustrations chiffrées sur les deux petits jeux de données de l'énoncé (5 observations chacun).

Ce que le script montre :
  - les classes et la précision d'un classifieur « naïf » ;
  - les règles à un seul seuil qui classent parfaitement les 5 observations (plusieurs règles équivalentes) ;
  - l'instabilité d'un arbre de décision (rééchantillonnage bootstrap) et la validation « un contre tous » ;
  - la divergence des coefficients d'une régression logistique sur des données parfaitement séparables ;
  - le nombre d'observations nécessaire (règle empirique : 10 événements par variable) ;
  - le piège de l'accuracy (exemple de dépistage avec 5 % de malades).
Sorties : donnees/*.csv, figures/*.png, resultats/td2_td4_resume.json
"""
import json
import warnings
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
BASE = Path(__file__).resolve().parent
DON, FIG, RES = BASE / "donnees", BASE / "figures", BASE / "resultats"
for d in (DON, FIG, RES):
    d.mkdir(exist_ok=True)
GRAINE = 42
plt.rcParams.update({"savefig.dpi": 160, "font.size": 10, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})
BLEU, ROUGE, VERT, GRIS = "#1f77b4", "#c0392b", "#2ca02c", "#7f7f7f"


def virgule(v, d=1):
    return f"{v:.{d}f}".replace(".", ",")


# ------------------------------------------------------------------------------------ données de l'énoncé
td2 = pd.DataFrame({"client": ["C1", "C2", "C3", "C4", "C5"], "revenu": [3000, 1800, 5000, 2000, 4200],
                    "credit": [10000, 15000, 20000, 18000, 12000], "retard": [0, 4, 0, 3, 0], "defaut": [0, 1, 0, 1, 0]})
td4 = pd.DataFrame({"patient": ["P1", "P2", "P3", "P4", "P5"], "age": [25, 55, 40, 62, 35], "tension": [110, 150, 130, 160, 120],
                    "cholesterol": [160, 240, 190, 260, 170], "antecedent": ["Non", "Oui", "Non", "Oui", "Non"],
                    "maladie": ["Non", "Oui", "Non", "Oui", "Non"]})
td2.to_csv(DON / "td2_clients.csv", index=False)
td4.to_csv(DON / "td4_patients.csv", index=False)


def meilleure_regle(x, y):
    """Meilleure règle à un seul seuil (x > s ou x <= s ⇒ classe 1) : renvoie (précision, seuil, sens)."""
    vals = np.sort(np.unique(x))
    meilleur = (0.0, None, None)
    for s in (vals[:-1] + vals[1:]) / 2:
        for sens in (">", "<="):
            pred = (x > s) if sens == ">" else (x <= s)
            acc = float((pred.astype(int) == y).mean())
            if acc > meilleur[0] + 1e-12:
                meilleur = (acc, float(s), sens)
    return meilleur


def analyser(X, y):
    sortie = {"n": int(len(y)), "classes": {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))}}
    sortie["precision_reference"] = max(sortie["classes"].values()) / len(y)
    sortie["regles"] = {}
    for c in X.columns:
        acc, s, sens = meilleure_regle(X[c].to_numpy(float), y)
        sortie["regles"][c] = {"precision": acc, "seuil": s, "sens": sens}
    # validation « un contre tous » (leave-one-out)
    loo = LeaveOneOut()
    p_lr = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression()), X, y, cv=loo)
    p_arbre = cross_val_predict(DecisionTreeClassifier(max_depth=1, random_state=0), X, y, cv=loo)
    sortie["loo"] = {"regression_logistique": float((p_lr == y).mean()), "arbre_profondeur_1": float((p_arbre == y).mean())}
    # instabilité : variable choisie par un arbre de profondeur 1 sur 2 000 échantillons bootstrap
    rng = np.random.default_rng(GRAINE)
    freq, valides = Counter(), 0
    Xv = X.to_numpy(float)
    for _ in range(2000):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        arbre = DecisionTreeClassifier(max_depth=1, random_state=int(rng.integers(1_000_000))).fit(Xv[idx], y[idx])
        freq[X.columns[arbre.tree_.feature[0]]] += 1
        valides += 1
    sortie["bootstrap"] = {"echantillons_valides": valides, "frequences": {k: v / valides for k, v in freq.items()}}
    # coefficients de la régression logistique (variables normalisées) selon la régularisation C
    normes = {}
    for C in [0.01, 0.1, 1, 10, 100, 1e3, 1e4, 1e6]:
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=100000)).fit(X, y)
        normes[C] = float(np.linalg.norm(m[-1].coef_[0]))
    sortie["normes_coefficients"] = {str(k): v for k, v in normes.items()}
    return sortie, normes


# ------------------------------------------------------------------------------------ TD 2
y2 = td2["defaut"].to_numpy()
X2 = td2[["revenu", "credit", "retard"]]
res2, normes2 = analyser(X2, y2)
td2["ratio_credit_revenu"] = td2["credit"] / td2["revenu"]
res2["ratio_credit_revenu"] = {c: float(r) for c, r in zip(td2["client"], td2["ratio_credit_revenu"])}
res2["moyennes_par_classe"] = td2.groupby("defaut")[["revenu", "credit", "retard", "ratio_credit_revenu"]].mean().round(2).to_dict("index")
regle_ratio = meilleure_regle(td2["ratio_credit_revenu"].to_numpy(), y2)
res2["regle_ratio"] = {"precision": regle_ratio[0], "seuil": regle_ratio[1], "sens": regle_ratio[2]}
# nombre d'observations nécessaires : règle empirique de 10 événements (défauts) par variable explicative
taux = [0.02, 0.05, 0.10, 0.40]
nb_var = [3, 5, 10, 20]
res2["epv"] = {str(p): {str(t): int(round(10 * p / t)) for t in taux} for p in nb_var}
print("=== TD 2 ===")
print(json.dumps(res2, indent=1, ensure_ascii=False)[:2500])

# ------------------------------------------------------------------------------------ TD 4
y4 = (td4["maladie"] == "Oui").astype(int).to_numpy()
X4 = td4[["age", "tension", "cholesterol"]].copy()
X4["antecedent"] = (td4["antecedent"] == "Oui").astype(int)
res4, normes4 = analyser(X4, y4)
print("\n=== TD 4 ===")
print(json.dumps(res4, indent=1, ensure_ascii=False)[:2500])


def metriques(tp, fn, fp, tn):
    n = tp + fn + fp + tn
    return {"VP": tp, "FN": fn, "FP": fp, "VN": tn, "accuracy": (tp + tn) / n, "rappel": tp / (tp + fn),
            "precision": tp / (tp + fp) if tp + fp else 0.0, "specificite": tn / (tn + fp)}


# piège de l'accuracy : 1 000 patients dont 50 malades (5 %)
modele_a = metriques(0, 50, 0, 950)        # répond toujours « sain »
modele_b = metriques(45, 5, 100, 850)      # détecte 45 malades sur 50 mais 100 fausses alertes
res4["piege_accuracy"] = {"A_toujours_sain": modele_a, "B_detecteur": modele_b}
# exemple de matrice de confusion sur les 5 patients du TD (prédictions fictives d'un modèle imparfait)
pred_fictive = np.array([0, 1, 1, 0, 0])
tn, fp, fn, tp = [int(v) for v in np.array([[((y4 == 0) & (pred_fictive == 0)).sum(), ((y4 == 0) & (pred_fictive == 1)).sum()],
                                            [((y4 == 1) & (pred_fictive == 0)).sum(), ((y4 == 1) & (pred_fictive == 1)).sum()]]).ravel()]
res4["exemple_confusion_5_patients"] = metriques(tp, fn, fp, tn)
res4["exemple_confusion_5_patients"]["predictions"] = dict(zip(td4["patient"], ["Non" if p == 0 else "Oui" for p in pred_fictive]))

# ------------------------------------------------------------------------------------ figures
# Fig. 1 – TD 2 : nuage de points et ratio crédit / revenu
fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.9))
ax = axes[0]
for _, r in td2.iterrows():
    ax.scatter(r["revenu"], r["credit"], s=90 + 80 * r["retard"], color=ROUGE if r["defaut"] else BLEU, edgecolor="black", zorder=3)
    ax.annotate(f"{r['client']} (retard {int(r['retard'])})", (r["revenu"], r["credit"]), textcoords="offset points", xytext=(7, 6), fontsize=8.5)
ax.set_xlabel("Revenu"); ax.set_ylabel("Montant du crédit"); ax.set_title("Clients du TD 2")
ax.scatter([], [], color=ROUGE, edgecolor="black", label="Défaut (1)"); ax.scatter([], [], color=BLEU, edgecolor="black", label="Pas de défaut (0)")
ax.legend(frameon=False, fontsize=8.5, loc="lower right"); ax.set_xlim(1000, 6200); ax.set_ylim(8000, 22500)
ax = axes[1]
couleurs = [ROUGE if d else BLEU for d in td2["defaut"]]
barres = ax.bar(td2["client"], td2["ratio_credit_revenu"], color=couleurs, edgecolor="black")
for b, v in zip(barres, td2["ratio_credit_revenu"]):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.15, virgule(v, 1), ha="center", fontsize=9)
seuil = res2["regle_ratio"]["seuil"]
ax.axhline(seuil, color="black", ls="--", lw=1); ax.text(4.45, seuil + 0.2, f"seuil ≈ {virgule(seuil, 1)}", ha="right", fontsize=8.5)
ax.set_ylabel("Crédit ÷ revenu"); ax.set_title("Variable construite : ratio crédit / revenu"); ax.set_ylim(0, 10.5)
fig.tight_layout(); fig.savefig(FIG / "fig_td2_clients.png"); plt.close(fig)

# Fig. 2 – divergence des coefficients (données parfaitement séparables)
fig, ax = plt.subplots(figsize=(7.2, 3.8))
ax.plot(list(normes2.keys()), list(normes2.values()), "o-", color=ROUGE, lw=2, label="TD 2 – risque de crédit (5 clients)")
ax.plot(list(normes4.keys()), list(normes4.values()), "s-", color=BLEU, lw=2, label="TD 4 – diagnostic (5 patients)")
ax.set_xscale("log"); ax.set_xlabel("Paramètre de régularisation C (grand C = peu de régularisation)")
ax.set_ylabel("Norme des coefficients (variables normalisées)")
ax.set_title("Données séparables : les coefficients croissent quand la régularisation diminue", fontsize=10)
ax.legend(frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "fig_td_coefficients_divergent.png"); plt.close(fig)

# Fig. 3 – TD 4 : le piège de l'accuracy
fig, ax = plt.subplots(figsize=(7.4, 3.8))
noms = ["Accuracy", "Rappel\n(sensibilité)", "Précision", "Spécificité"]
cles = ["accuracy", "rappel", "precision", "specificite"]
x = np.arange(len(noms)); w = 0.36
va = [modele_a[c] * 100 for c in cles]; vb = [modele_b[c] * 100 for c in cles]
b1 = ax.bar(x - w / 2, va, w, color=GRIS, label="Modèle A : répond toujours « sain »")
b2 = ax.bar(x + w / 2, vb, w, color=VERT, label="Modèle B : détecte 45 malades sur 50 (100 fausses alertes)")
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{virgule(b.get_height(), 1)} %", ha="center", fontsize=8.5)
ax.set_xticks(x); ax.set_xticklabels(noms); ax.set_ylim(0, 118); ax.set_ylabel("Valeur (%)")
ax.set_title("Dépistage de 1 000 patients dont 50 malades (5 %)")
ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)
fig.tight_layout(); fig.savefig(FIG / "fig_td4_piege_accuracy.png"); plt.close(fig)

json.dump({"td2": res2, "td4": res4}, open(RES / "td2_td4_resume.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
print("\nTerminé : figures et résultats enregistrés.")
