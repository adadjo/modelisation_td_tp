#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TP 4 – Mini-projet Machine Learning Santé
Prédiction du diabète à partir de mesures cliniques (jeu de données « Pima Indians Diabetes »).

Étapes de l'énoncé :
  1. charger un dataset                    6. séparer apprentissage / test
  2. explorer les données                  7. entraîner deux modèles
  3. identifier les variables              8. calculer les métriques
  4. traiter les valeurs manquantes        9. comparer les résultats
  5. identifier la variable cible         10. interpréter les erreurs

Exécution :  python tp4_ml_sante.py
Dépendances : pandas, numpy, matplotlib, scikit-learn
Sorties     : figures/*.png, resultats/*.csv, resultats/tp4_resume.json
"""
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

BASE = Path(__file__).resolve().parent
DONNEES = BASE / "donnees" / "diabetes_pima.csv"
FIG = BASE / "figures"
RES = BASE / "resultats"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

GRAINE = 42
URL_SOURCE = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
COLONNES = ["grossesses", "glucose", "tension_diastolique", "pli_cutane", "insuline", "imc",
            "pedigree_diabete", "age", "diabete"]
LIBELLES = {"grossesses": "Grossesses", "glucose": "Glucose (2 h)", "tension_diastolique": "Tension diastolique",
            "pli_cutane": "Pli cutané", "insuline": "Insuline (2 h)", "imc": "IMC",
            "pedigree_diabete": "Antécédents familiaux", "age": "Âge", "diabete": "Diabète"}
# variables pour lesquelles un 0 est physiologiquement impossible : il code en réalité une valeur manquante
ZERO_MANQUANT = ["glucose", "tension_diastolique", "pli_cutane", "insuline", "imc"]
BLEU, ORANGE, VERT, ROUGE, GRIS = "#1f77b4", "#d95f02", "#2ca02c", "#c0392b", "#7f7f7f"

plt.rcParams.update({"savefig.dpi": 160, "font.size": 10, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})


def virgule(v, d=1):
    return f"{v:.{d}f}".replace(".", ",")


# ===================================================================================================
# 1. CHARGEMENT DU DATASET
# ===================================================================================================
if not DONNEES.exists():                                    # première exécution : téléchargement
    DONNEES.parent.mkdir(exist_ok=True)
    brut = pd.read_csv(URL_SOURCE, header=None, names=COLONNES)
    brut.to_csv(DONNEES, index=False)
df = pd.read_csv(DONNEES)
print("=== 1. Chargement ===")
print(df.head(), "\n")
print("Dimensions :", df.shape)

# ===================================================================================================
# 2-3. EXPLORATION ET IDENTIFICATION DES VARIABLES
# ===================================================================================================
print("\n=== 2-3. Exploration ===")
print(df.dtypes, "\n")
print(df.describe().T.round(2), "\n")
effectifs = df["diabete"].value_counts().sort_index()
print("Répartition de la cible :\n", effectifs, "\n", (effectifs / len(df) * 100).round(1).astype(str) + " %", "\n")
zeros = (df[ZERO_MANQUANT] == 0).sum()
print("Zéros physiologiquement impossibles (= valeurs manquantes) :\n", zeros, "\n")
df.describe().T.round(3).to_csv(RES / "tp4_statistiques_descriptives.csv", index_label="variable")

# ===================================================================================================
# 4. VALEURS MANQUANTES : les 0 deviennent NaN (l'imputation est faite plus loin, DANS le pipeline,
#    afin que les médianes soient calculées sur les données d'apprentissage uniquement)
# ===================================================================================================
df_nan = df.copy()
df_nan[ZERO_MANQUANT] = df_nan[ZERO_MANQUANT].replace(0, np.nan)
manquants = pd.DataFrame({"nb_manquants": df_nan.isna().sum(),
                          "pourcentage": (df_nan.isna().mean() * 100).round(2)})
manquants = manquants[manquants["nb_manquants"] > 0].sort_values("nb_manquants", ascending=False)
print("=== 4. Valeurs manquantes après recodage des 0 ===\n", manquants, "\n")
print("Lignes complètes :", int(df_nan.dropna().shape[0]), "sur", len(df_nan),
      "(supprimer les lignes incomplètes ferait perdre", len(df_nan) - df_nan.dropna().shape[0], "patientes)\n")
manquants.to_csv(RES / "tp4_valeurs_manquantes.csv", index_label="variable")

# ===================================================================================================
# 5-6. CIBLE ET SÉPARATION APPRENTISSAGE / TEST (80 % / 20 %, stratifiée)
# ===================================================================================================
y = df_nan["diabete"].to_numpy()
X = df_nan.drop(columns="diabete")
X_app, X_test, y_app, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=GRAINE)
print("=== 5-6. Séparation ===")
print(f"Apprentissage : {len(X_app)} patientes ({y_app.mean() * 100:.1f} % de diabétiques)")
print(f"Test          : {len(X_test)} patientes ({y_test.mean() * 100:.1f} % de diabétiques)\n")

# ===================================================================================================
# 7. DEUX MODÈLES (+ référence naïve), réglés par validation croisée stratifiée à 5 plis sur l'apprentissage
# ===================================================================================================
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=GRAINE)
modeles = {
    "Régression logistique": (
        Pipeline([("imputation", SimpleImputer(strategy="median")),
                  ("normalisation", StandardScaler()),
                  ("clf", LogisticRegression(max_iter=2000))]),
        {"clf__C": [0.01, 0.1, 1, 10, 100]}),
    "Random Forest": (
        Pipeline([("imputation", SimpleImputer(strategy="median")),
                  ("clf", RandomForestClassifier(n_estimators=300, random_state=GRAINE, n_jobs=-1))]),
        {"clf__max_depth": [3, 5, 8, None], "clf__min_samples_leaf": [1, 3, 5, 10]}),
}
recherches, cv_tableau = {}, []
for nom, (pipe, grille) in modeles.items():
    gs = GridSearchCV(pipe, grille, scoring="roc_auc", cv=cv, n_jobs=-1, refit=True)
    gs.fit(X_app, y_app)
    recherches[nom] = gs
    i = gs.best_index_
    cv_tableau.append({"modele": nom, "meilleurs_parametres": str({k.replace("clf__", ""): v for k, v in gs.best_params_.items()}),
                       "auc_cv_moyenne": gs.cv_results_["mean_test_score"][i], "auc_cv_ecart_type": gs.cv_results_["std_test_score"][i]})
    print(f"{nom:22s} meilleurs paramètres : {gs.best_params_}  | AUC validation croisée = "
          f"{gs.cv_results_['mean_test_score'][i]:.3f} ± {gs.cv_results_['std_test_score'][i]:.3f}")
pd.DataFrame(cv_tableau).round(4).to_csv(RES / "tp4_validation_croisee.csv", index=False)

reference = DummyClassifier(strategy="most_frequent").fit(X_app, y_app)

# ===================================================================================================
# 8. MÉTRIQUES SUR LE JEU DE TEST
# ===================================================================================================
def metriques(y_vrai, y_pred, proba=None):
    tn, fp, fn, tp = confusion_matrix(y_vrai, y_pred, labels=[0, 1]).ravel()
    m = {"accuracy": accuracy_score(y_vrai, y_pred),
         "precision": precision_score(y_vrai, y_pred, zero_division=0),
         "rappel": recall_score(y_vrai, y_pred),
         "specificite": tn / (tn + fp),
         "f1": f1_score(y_vrai, y_pred, zero_division=0),
         "VP": int(tp), "FP": int(fp), "FN": int(fn), "VN": int(tn)}
    m["auc"] = roc_auc_score(y_vrai, proba) if proba is not None else np.nan
    return m


proba_test = {nom: gs.predict_proba(X_test)[:, 1] for nom, gs in recherches.items()}
pred_05 = {nom: (p >= 0.5).astype(int) for nom, p in proba_test.items()}
lignes = [{"modele": "Référence (classe majoritaire)", **metriques(y_test, reference.predict(X_test), np.full(len(y_test), 0.5))}]
lignes += [{"modele": nom, **metriques(y_test, pred_05[nom], proba_test[nom])} for nom in modeles]
metr = pd.DataFrame(lignes)
print("\n=== 8. Métriques sur le jeu de test (seuil 0,5) ===")
print(metr.round(3).to_string(index=False))
metr.round(4).to_csv(RES / "tp4_metriques_test.csv", index=False)

# --- incertitude : intervalles de confiance par bootstrap (2 000 rééchantillonnages du jeu de test)
rng = np.random.default_rng(GRAINE)
B = 2000
boot = {nom: {"auc": [], "rappel": [], "accuracy": []} for nom in modeles}
diff_auc, diff_rappel = [], []
for _ in range(B):
    idx = rng.integers(0, len(y_test), len(y_test))
    yb = y_test[idx]
    if yb.min() == yb.max():
        continue
    for nom in modeles:
        boot[nom]["auc"].append(roc_auc_score(yb, proba_test[nom][idx]))
        boot[nom]["rappel"].append(recall_score(yb, pred_05[nom][idx]))
        boot[nom]["accuracy"].append(accuracy_score(yb, pred_05[nom][idx]))
    diff_auc.append(boot["Random Forest"]["auc"][-1] - boot["Régression logistique"]["auc"][-1])
    diff_rappel.append(boot["Random Forest"]["rappel"][-1] - boot["Régression logistique"]["rappel"][-1])
ic = []
for nom in modeles:
    for mtr in ["auc", "rappel", "accuracy"]:
        lo, hi = np.percentile(boot[nom][mtr], [2.5, 97.5])
        ic.append({"modele": nom, "metrique": mtr, "ic95_bas": lo, "ic95_haut": hi})
ic = pd.DataFrame(ic)
print("\nIntervalles de confiance à 95 % (bootstrap) :\n", ic.round(3).to_string(index=False))
d_auc = np.percentile(diff_auc, [2.5, 97.5])
d_rap = np.percentile(diff_rappel, [2.5, 97.5])
print(f"Différence d'AUC (RF − LR) : IC95 % = [{d_auc[0]:.3f} ; {d_auc[1]:.3f}]")
print(f"Différence de rappel (RF − LR) : IC95 % = [{d_rap[0]:.3f} ; {d_rap[1]:.3f}]")
ic.round(4).to_csv(RES / "tp4_intervalles_confiance.csv", index=False)

# ===================================================================================================
# 9. COMPARAISON : seuil de décision adapté au contexte médical
#    Le seuil est choisi par validation croisée sur l'APPRENTISSAGE (jamais sur le test) :
#    plus grand seuil permettant un rappel ≥ 80 % (on limite les faux négatifs en gardant la meilleure précision).
# ===================================================================================================
CIBLE_RAPPEL = 0.80
seuils_grille = np.linspace(0.05, 0.95, 181)
oof, seuil_med, courbes_seuil = {}, {}, {}
for nom, gs in recherches.items():
    oof[nom] = cross_val_predict(gs.best_estimator_, X_app, y_app, cv=cv, method="predict_proba")[:, 1]
    rap = np.array([recall_score(y_app, oof[nom] >= t) for t in seuils_grille])
    pre = np.array([precision_score(y_app, oof[nom] >= t, zero_division=0) if (oof[nom] >= t).any() else np.nan
                    for t in seuils_grille])
    f1c = np.array([f1_score(y_app, oof[nom] >= t, zero_division=0) for t in seuils_grille])
    seuil_med[nom] = float(seuils_grille[rap >= CIBLE_RAPPEL].max())
    courbes_seuil[nom] = (rap, pre, f1c)
pred_med = {nom: (proba_test[nom] >= seuil_med[nom]).astype(int) for nom in modeles}
lignes = []
for nom in modeles:
    for etiquette, pred, s in [("seuil 0,5", pred_05[nom], 0.5), ("seuil médical", pred_med[nom], seuil_med[nom])]:
        lignes.append({"modele": nom, "regle": etiquette, "seuil": round(s, 3), **metriques(y_test, pred)})
seuils_df = pd.DataFrame(lignes).drop(columns="auc")
print("\n=== 9. Effet du seuil (choisi sur l'apprentissage, évalué sur le test) ===")
print(seuils_df.round(3).to_string(index=False))
seuils_df.round(4).to_csv(RES / "tp4_effet_du_seuil.csv", index=False)

# --- modèle retenu : meilleur AUC en validation croisée ; à égalité (écart < 0,01) le plus simple
cv_auc = {n: recherches[n].best_score_ for n in modeles}
retenu = "Random Forest" if cv_auc["Random Forest"] - cv_auc["Régression logistique"] >= 0.01 else "Régression logistique"
print(f"\nModèle retenu (règle : AUC de validation croisée, à égalité le plus simple) : {retenu}")

# ===================================================================================================
# 10. INTERPRÉTATION DES ERREURS
# ===================================================================================================
test_df = X_test.copy()
test_df["diabete"] = y_test
for nom in modeles:
    test_df["proba_" + nom] = proba_test[nom]
    test_df["pred_" + nom] = pred_05[nom]
test_df.round(4).to_csv(RES / "tp4_predictions_test.csv", index_label="index_origine")

p = pred_05[retenu]
groupe = np.select([(y_test == 1) & (p == 1), (y_test == 0) & (p == 0), (y_test == 0) & (p == 1), (y_test == 1) & (p == 0)],
                   ["Vrais positifs", "Vrais négatifs", "Faux positifs", "Faux négatifs"], default="")
test_df["groupe"] = groupe
profil = test_df.groupby("groupe").agg(effectif=("diabete", "size"), glucose=("glucose", "mean"), imc=("imc", "mean"),
                                       age=("age", "mean"), pedigree=("pedigree_diabete", "mean"),
                                       insuline_manquante=("insuline", lambda s: s.isna().mean() * 100)).round(2)
profil = profil.loc[["Vrais positifs", "Vrais négatifs", "Faux positifs", "Faux négatifs"]]
print(f"\n=== 10. Profil moyen selon le type de prédiction ({retenu}, seuil 0,5) ===\n", profil)
profil.to_csv(RES / "tp4_profil_des_erreurs.csv", index_label="groupe")

erreur_lr = pred_05["Régression logistique"] != y_test
erreur_rf = pred_05["Random Forest"] != y_test
communes = int((erreur_lr & erreur_rf).sum())
print(f"Erreurs : LR = {erreur_lr.sum()}, RF = {erreur_rf.sum()}, communes aux deux modèles = {communes}")
ins_nan = test_df["insuline"].isna().to_numpy()
err_ret = (p != y_test)
taux_err_nan = err_ret[ins_nan].mean() * 100
taux_err_obs = err_ret[~ins_nan].mean() * 100
print(f"Taux d'erreur ({retenu}) : insuline imputée = {taux_err_nan:.1f} % (n={ins_nan.sum()}) | insuline mesurée = {taux_err_obs:.1f} % (n={(~ins_nan).sum()})")
tranches = pd.cut(test_df["age"], [20, 29, 39, 100], labels=["21-29 ans", "30-39 ans", "40 ans et plus"])
err_age = pd.DataFrame({"tranche": tranches, "erreur": err_ret}).groupby("tranche", observed=True)["erreur"].agg(["size", "mean"])
err_age["mean"] = (err_age["mean"] * 100).round(1)
print("Taux d'erreur par tranche d'âge :\n", err_age)

# ===================================================================================================
# GRAPHIQUES
# ===================================================================================================
# Fig 1 : répartition de la cible et valeurs manquantes
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8))
ax = axes[0]
barres = ax.bar(["Non diabétique\n(0)", "Diabétique\n(1)"], effectifs.values, color=[BLEU, ORANGE], width=0.6)
for b, v in zip(barres, effectifs.values):
    ax.text(b.get_x() + b.get_width() / 2, v + 8, f"{v}  ({virgule(v / len(df) * 100)} %)", ha="center", fontsize=9)
ax.set_ylabel("Nombre de patientes"); ax.set_ylim(0, 580); ax.set_title("Répartition de la variable cible")
ax = axes[1]
ordre = manquants.sort_values("pourcentage")
barres = ax.barh([LIBELLES[v] for v in ordre.index], ordre["pourcentage"], color=ROUGE, alpha=0.85)
for b, v, n in zip(barres, ordre["pourcentage"], ordre["nb_manquants"]):
    ax.text(v + 0.8, b.get_y() + b.get_height() / 2, f"{virgule(v)} %  ({n})", va="center", fontsize=9)
ax.set_xlim(0, 65); ax.set_xlabel("Part de valeurs manquantes (zéros recodés)")
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{virgule(v, 0)} %")); ax.set_title("Valeurs manquantes par variable")
fig.tight_layout(); fig.savefig(FIG / "fig_tp4_1_cible_manquants.png"); plt.close(fig)

# Fig 2 : distributions selon la classe
fig, axes = plt.subplots(2, 2, figsize=(8.6, 5.6))
for ax, v in zip(axes.ravel(), ["glucose", "imc", "age", "insuline"]):
    bornes = np.nanpercentile(df_nan[v], [0, 99])
    for classe, couleur, nom in [(0, BLEU, "Non diabétique"), (1, ORANGE, "Diabétique")]:
        ax.hist(df_nan.loc[df_nan["diabete"] == classe, v].dropna(), bins=24, range=(bornes[0], bornes[1]), alpha=0.6,
                color=couleur, label=nom, density=True)
    ax.set_title(LIBELLES[v]); ax.set_ylabel("Densité"); ax.set_yticks([])
axes[0, 0].legend(frameon=False, fontsize=8.5)
fig.suptitle("Distribution des variables clés selon la classe (valeurs manquantes exclues)", fontsize=10.5)
fig.tight_layout(); fig.savefig(FIG / "fig_tp4_2_distributions.png"); plt.close(fig)

# Fig 3 : corrélations
corr = df_nan.corr(numeric_only=True)
fig, ax = plt.subplots(figsize=(7.2, 5.8))
im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
noms = [LIBELLES[c] for c in corr.columns]
ax.set_xticks(range(len(noms))); ax.set_yticks(range(len(noms)))
ax.set_xticklabels(noms, rotation=40, ha="right"); ax.set_yticklabels(noms); ax.grid(False)
for i in range(len(noms)):
    for j in range(len(noms)):
        ax.text(j, i, virgule(corr.values[i, j], 2), ha="center", va="center", fontsize=8.5,
                color="white" if abs(corr.values[i, j]) > 0.6 else "black")
cb = fig.colorbar(im, ax=ax, shrink=0.8); cb.set_label("Corrélation de Pearson")
ax.set_title("Matrice de corrélation (valeurs manquantes exclues par paire)")
fig.tight_layout(); fig.savefig(FIG / "fig_tp4_3_correlation.png"); plt.close(fig)

# Fig 4 : matrices de confusion (seuil 0,5)
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.9))
for ax, nom in zip(axes, modeles):
    cm = confusion_matrix(y_test, pred_05[nom], labels=[0, 1])
    pct = cm / cm.sum(axis=1, keepdims=True) * 100
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.25); ax.grid(False)
    etiquettes = [["Vrais négatifs", "Faux positifs"], ["Faux négatifs", "Vrais positifs"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{etiquettes[i][j]}\n{cm[i, j]}  ({virgule(pct[i, j], 0)} %)", ha="center", va="center", fontsize=9,
                    color="white" if cm[i, j] > cm.max() * 0.6 else "black")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Prédit :\nnon diabétique", "Prédit :\ndiabétique"]); ax.set_yticklabels(["Réel :\nnon diabétique", "Réel :\ndiabétique"])
    ax.set_title(nom)
fig.suptitle("Matrices de confusion sur le jeu de test (seuil 0,5 ; pourcentages par ligne)", fontsize=10.5)
fig.tight_layout(); fig.savefig(FIG / "fig_tp4_4_matrices_confusion.png"); plt.close(fig)

# Fig 5 : courbes ROC
fig, ax = plt.subplots(figsize=(6.2, 5.2))
couleurs = {"Régression logistique": BLEU, "Random Forest": ORANGE}
for nom in modeles:
    fpr, tpr, _ = roc_curve(y_test, proba_test[nom])
    ax.plot(fpr, tpr, color=couleurs[nom], lw=2, label=f"{nom} (AUC = {virgule(roc_auc_score(y_test, proba_test[nom]), 3)})")
    for pred, marque in [(pred_05[nom], "o"), (pred_med[nom], "*")]:
        tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
        ax.scatter(fp / (fp + tn), tp / (tp + fn), marker=marque, s=170 if marque == "*" else 60, color=couleurs[nom],
                   edgecolor="black", zorder=5)
ax.plot([0, 1], [0, 1], "--", color=GRIS, label="Hasard (AUC = 0,500)")
ax.scatter([], [], marker="o", color="white", edgecolor="black", s=60, label="Point de fonctionnement : seuil 0,5")
ax.scatter([], [], marker="*", color="white", edgecolor="black", s=150, label="Point de fonctionnement : seuil médical")
ax.set_xlabel("Taux de faux positifs (1 − spécificité)"); ax.set_ylabel("Taux de vrais positifs (rappel)")
ax.set_title("Courbes ROC sur le jeu de test"); ax.legend(loc="lower right", fontsize=8, frameon=True)
fig.tight_layout(); fig.savefig(FIG / "fig_tp4_5_roc.png"); plt.close(fig)

# Fig 6 : importance des variables
lr = recherches["Régression logistique"].best_estimator_
coefs = pd.Series(lr.named_steps["clf"].coef_[0], index=X.columns).sort_values()
rf = recherches["Random Forest"].best_estimator_
perm = permutation_importance(rf, X_test, y_test, n_repeats=30, random_state=GRAINE, scoring="roc_auc")
imp = pd.DataFrame({"moyenne": perm.importances_mean, "ecart_type": perm.importances_std}, index=X.columns).sort_values("moyenne")
fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.9))
axes[0].barh([LIBELLES[c] for c in coefs.index], coefs.values, color=[BLEU if v > 0 else ROUGE for v in coefs.values])
axes[0].axvline(0, color="black", lw=0.8); axes[0].set_xlabel("Coefficient standardisé"); axes[0].margins(x=0.1)
axes[0].set_title("Régression logistique")
axes[1].barh([LIBELLES[c] for c in imp.index], imp["moyenne"], xerr=imp["ecart_type"], color=ORANGE, alpha=0.9, capsize=3)
axes[1].axvline(0, color="black", lw=0.8); axes[1].set_xlabel("Baisse d'AUC après permutation"); axes[1].margins(x=0.1)
axes[1].set_title("Random Forest")
fig.tight_layout(); fig.savefig(FIG / "fig_tp4_6_importance_variables.png"); plt.close(fig)
coefs.sort_values(ascending=False).round(4).to_csv(RES / "tp4_coefficients_regression_logistique.csv", header=["coefficient_standardise"], index_label="variable")
imp.sort_values("moyenne", ascending=False).round(4).to_csv(RES / "tp4_importance_permutation_rf.csv", index_label="variable")

# Fig 7 : compromis précision / rappel selon le seuil (prédictions de validation croisée sur l'apprentissage)
fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.1), sharey=True)
for ax, nom in zip(axes, modeles):
    rap, pre, f1c = courbes_seuil[nom]
    ax.plot(seuils_grille, rap, color=ROUGE, lw=2, label="Rappel")
    ax.plot(seuils_grille, pre, color=BLEU, lw=2, label="Précision")
    ax.plot(seuils_grille, f1c, color=GRIS, lw=1.4, ls="--", label="F1-score")
    ax.axvline(0.5, color="black", lw=0.8, ls=":"); ax.axvline(seuil_med[nom], color=VERT, lw=1.6)
    ax.text(seuil_med[nom] - 0.012, 0.03, f"seuil médical = {virgule(seuil_med[nom], 3)}", color=VERT, rotation=90, ha="right",
            va="bottom", fontsize=8.5, bbox=dict(fc="white", ec="none", pad=1))
    ax.text(0.512, 0.03, "seuil 0,5", rotation=90, ha="left", va="bottom", fontsize=8.5, bbox=dict(fc="white", ec="none", pad=1))
    ax.set_xlabel("Seuil de décision"); ax.set_title(nom); ax.set_xlim(0.05, 0.95); ax.set_ylim(0, 1.02)
axes[0].set_ylabel("Valeur de la métrique")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9)
fig.suptitle("Compromis précision / rappel (validation croisée sur l'apprentissage)", fontsize=10.5)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(FIG / "fig_tp4_7_seuil.png"); plt.close(fig)

# ===================================================================================================
# RÉSUMÉ JSON (réutilisé pour le rapport)
# ===================================================================================================
resume = {
    "n": len(df), "n_app": len(X_app), "n_test": len(X_test),
    "effectifs": {int(k): int(v) for k, v in effectifs.items()},
    "zeros": {k: int(v) for k, v in zeros.items()},
    "lignes_completes": int(df_nan.dropna().shape[0]),
    "cv": cv_tableau, "retenu": retenu, "seuil_medical": seuil_med, "cible_rappel": CIBLE_RAPPEL,
    "diff_auc_ic": [float(x) for x in d_auc], "diff_rappel_ic": [float(x) for x in d_rap],
    "erreurs": {"lr": int(erreur_lr.sum()), "rf": int(erreur_rf.sum()), "communes": communes},
    "taux_err_insuline_imputee": float(taux_err_nan), "taux_err_insuline_mesuree": float(taux_err_obs),
    "n_insuline_imputee_test": int(ins_nan.sum()),
}
json.dump(resume, open(RES / "tp4_resume.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\nTerminé : figures et résultats enregistrés.")
