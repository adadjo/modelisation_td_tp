#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TP 2 – Analyse d'un portefeuille financier  (Python / Pandas)

Travail demandé :
  1. importer les données ;            2. calculer le rendement moyen ;
  3. calculer la volatilité ;          4. comparer plusieurs actifs ;
  5. calculer la matrice de corrélation ;
  6. produire des graphiques ;         7. identifier les actifs aux comportements différents.

Exécution :  python tp2_analyse_portefeuille.py      (après tp2_generer_donnees.py)
Sorties   :  figures/*.png   et   resultats/*.csv
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial.distance import squareform

BASE = Path(__file__).resolve().parent
FICHIER = BASE / "donnees" / "portefeuille.csv"
DOSSIER_FIG = BASE / "figures"
DOSSIER_RES = BASE / "resultats"
DOSSIER_FIG.mkdir(exist_ok=True)
DOSSIER_RES.mkdir(exist_ok=True)

JOURS_AN = 252
ORDRE = ["ACTION_TECH", "ACTION_BANQUE", "FONDS_ACTIONS", "OBLIGATION_ETAT", "OR", "DEVISE_USD"]
NOMS = {"ACTION_TECH": "Action Tech", "ACTION_BANQUE": "Action Banque", "FONDS_ACTIONS": "Fonds Actions",
        "OBLIGATION_ETAT": "Obligation d'État", "OR": "Or", "DEVISE_USD": "Devise USD"}
COULEURS = {"ACTION_TECH": "#1f77b4", "ACTION_BANQUE": "#ff7f0e", "FONDS_ACTIONS": "#2ca02c",
            "OBLIGATION_ETAT": "#7f7f7f", "OR": "#c9a227", "DEVISE_USD": "#9467bd"}

plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 160, "font.size": 10, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False})


def virgule(valeur, decimales=1):
    """Formate un nombre à la française (virgule décimale)."""
    return f"{valeur:.{decimales}f}".replace(".", ",")


def fmt_pct_axe(v, _):
    return f"{virgule(v, 0)} %"


MOIS = ["janv.", "févr.", "mars", "avr.", "mai", "juin", "juil.", "août", "sept.", "oct.", "nov.", "déc."]


def axe_dates_fr(ax):
    """Axe des dates : un repère par mois, libellés en français."""
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(
        lambda x, _: f"{MOIS[mdates.num2date(x).month - 1]} {mdates.num2date(x).year}"))


# %% 1. IMPORTATION ET CONTRÔLE QUALITÉ -------------------------------------------------------------
df = pd.read_csv(FICHIER, parse_dates=["date"])
df = df.sort_values(["actif", "date"]).reset_index(drop=True)
print("=== 1. Importation ===")
print(df.head(), "\n")
print("Dimensions :", df.shape)
print(df.dtypes, "\n")
print("Valeurs manquantes :\n", df.isna().sum(), "\n")
print("Doublons (actif, date) :", df.duplicated(["actif", "date"]).sum())
print("Observations par actif :\n", df.groupby("actif").size(), "\n")

# cohérence : le rendement du fichier doit correspondre aux prix (tolérance d'arrondi)
recalcul = df.groupby("actif")["prix"].pct_change()
ecart_max = (recalcul - df["rendement"]).abs().max()
print(f"Écart maximal rendement(fichier) vs rendement(prix) : {ecart_max:.2e}\n")

# %% 2. RENDEMENT MOYEN ----------------------------------------------------------------------------
rdt_moyen_jour = df.groupby("actif")["rendement"].mean()
rdt_annualise = rdt_moyen_jour * JOURS_AN                      # approximation arithmétique

# %% 3. VOLATILITÉ ---------------------------------------------------------------------------------
vol_jour = df.groupby("actif")["rendement"].std()               # écart-type des rendements journaliers
vol_annuelle = vol_jour * np.sqrt(JOURS_AN)
vol_glissante_moy = df.groupby("actif")["volatilite"].mean() * np.sqrt(JOURS_AN)

# %% 4. COMPARAISON DES ACTIFS ---------------------------------------------------------------------
def perte_maximale(prix):
    """Plus forte baisse entre un sommet et le creux suivant (drawdown maximal)."""
    return (prix / prix.cummax() - 1).min()


comparaison = pd.DataFrame({
    "rendement_moyen_jour_%": rdt_moyen_jour * 100,
    "rendement_annualise_%": rdt_annualise * 100,
    "volatilite_jour_%": vol_jour * 100,
    "volatilite_annualisee_%": vol_annuelle * 100,
    "rendement_sur_risque": rdt_annualise / vol_annuelle,       # « Sharpe » simplifié (taux sans risque = 0)
    "performance_periode_%": df.groupby("actif")["prix"].apply(lambda p: (p.iloc[-1] / p.iloc[0] - 1) * 100),
    "perte_maximale_%": df.groupby("actif")["prix"].apply(lambda p: perte_maximale(p) * 100),
    "var_95_jour_%": df.groupby("actif")["rendement"].quantile(0.05) * 100,
    "pire_jour_%": df.groupby("actif")["rendement"].min() * 100,
    "meilleur_jour_%": df.groupby("actif")["rendement"].max() * 100,
}).loc[ORDRE].round(4)
print("=== 2-4. Comparaison des actifs ===")
print(comparaison.round(2), "\n")
comparaison.to_csv(DOSSIER_RES / "tp2_comparaison_actifs.csv", index_label="actif")

# %% 5. MATRICE DE CORRÉLATION ---------------------------------------------------------------------
rendements = df.pivot(index="date", columns="actif", values="rendement")[ORDRE]
corr = rendements.corr()
print("=== 5. Matrice de corrélation (rendements journaliers) ===")
print(corr.round(2), "\n")
corr.round(4).to_csv(DOSSIER_RES / "tp2_matrice_correlation.csv", index_label="actif")

# %% 7. ACTIFS AUX COMPORTEMENTS DIFFÉRENTS --------------------------------------------------------
corr_moyenne_autres = (corr.sum() - 1) / (len(corr) - 1)         # corrélation moyenne avec les autres actifs
distance = np.sqrt(2 * (1 - corr))                                # distance de corrélation
liens = linkage(squareform(distance.values, checks=False), method="average")
groupes = pd.Series(fcluster(liens, t=3, criterion="maxclust"), index=corr.index, name="groupe")
comportement = pd.DataFrame({
    "corr_moyenne_autres": corr_moyenne_autres,
    "volatilite_annualisee_%": vol_annuelle * 100,
    "groupe_cluster": groupes,
}).loc[ORDRE].round(3)
comportement["profil"] = np.where(
    comportement["corr_moyenne_autres"] < 0.20,
    "diversifiant : peu corrélé aux autres actifs",
    "évolue avec le marché actions")
trop_volatil = comportement["volatilite_annualisee_%"] > 1.5 * vol_annuelle.median() * 100
comportement.loc[trop_volatil, "profil"] += " ; très volatil"

# corrélations moyennes au sein du bloc « actions » et entre blocs
BLOC_ACTIONS = ["ACTION_TECH", "ACTION_BANQUE", "FONDS_ACTIONS"]
AUTRES = [a for a in ORDRE if a not in BLOC_ACTIONS]
paires_actions = [corr.loc[a, b] for i, a in enumerate(BLOC_ACTIONS) for b in BLOC_ACTIONS[i + 1:]]
paires_croisees = [corr.loc[a, b] for a in BLOC_ACTIONS for b in AUTRES]
paires_autres = [corr.loc[a, b] for i, a in enumerate(AUTRES) for b in AUTRES[i + 1:]]
blocs = pd.DataFrame({
    "corr_moyenne_dans_bloc_actions": [np.mean(paires_actions)],
    "corr_moyenne_actions_vs_autres": [np.mean(paires_croisees)],
    "corr_moyenne_entre_autres_actifs": [np.mean(paires_autres)],
}).round(3)
blocs.to_csv(DOSSIER_RES / "tp2_correlation_blocs.csv", index=False)
print(blocs.T, "\n")
print("=== 7. Comportements différents ===")
print(comportement, "\n")
comportement.to_csv(DOSSIER_RES / "tp2_comportements.csv", index_label="actif")

# Effet de diversification : portefeuille équipondéré (rééquilibré chaque jour)
def vol_portefeuille(colonnes):
    r = rendements[colonnes].mean(axis=1)
    return r.std() * np.sqrt(JOURS_AN), r.mean() * JOURS_AN


actions = ["ACTION_TECH", "ACTION_BANQUE", "FONDS_ACTIONS"]
vol_actions, rdt_actions = vol_portefeuille(actions)
vol_tous, rdt_tous = vol_portefeuille(ORDRE)
vol_moy_actions = vol_annuelle[actions].mean()
vol_moy_tous = vol_annuelle[ORDRE].mean()
diversification = pd.DataFrame({
    "portefeuille": ["3 actifs actions (équipondéré)", "6 actifs (équipondéré)"],
    "rendement_annualise_%": [rdt_actions * 100, rdt_tous * 100],
    "volatilite_portefeuille_%": [vol_actions * 100, vol_tous * 100],
    "moyenne_volatilites_actifs_%": [vol_moy_actions * 100, vol_moy_tous * 100],
})
diversification["reduction_du_risque_%"] = (1 - diversification["volatilite_portefeuille_%"]
                                            / diversification["moyenne_volatilites_actifs_%"]) * 100
print("=== Effet de diversification ===")
print(diversification.round(2), "\n")
diversification.round(4).to_csv(DOSSIER_RES / "tp2_diversification.csv", index=False)

# %% 6. GRAPHIQUES ---------------------------------------------------------------------------------
# 6.1 Prix normalisés (base 100)
fig, ax = plt.subplots(figsize=(8, 4.4))
for a in ORDRE:
    s = df[df["actif"] == a].set_index("date")["prix"]
    ax.plot(s.index, s / s.iloc[0] * 100, label=NOMS[a], color=COULEURS[a], lw=1.6)
ax.axhline(100, color="black", lw=0.8, ls="--")
ax.set_title("Évolution des prix (base 100 à la première séance)")
ax.set_ylabel("Indice (base 100)")
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: virgule(v, 0)))
axe_dates_fr(ax)
ax.legend(ncol=6, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.09),
          handlelength=1.2, columnspacing=1.0)
fig.tight_layout()
fig.savefig(DOSSIER_FIG / "fig_tp2_1_prix_base100.png")
plt.close(fig)

# 6.2 Rendement annualisé vs volatilité annualisée
fig, ax = plt.subplots(figsize=(8, 4.4))
for a in ORDRE:
    ax.scatter(vol_annuelle[a] * 100, rdt_annualise[a] * 100, s=110, color=COULEURS[a], zorder=3)
    decalage = {"OR": (8, -14), "FONDS_ACTIONS": (8, 7)}.get(a, (8, 6))
    ax.annotate(NOMS[a], (vol_annuelle[a] * 100, rdt_annualise[a] * 100), textcoords="offset points",
                xytext=decalage, fontsize=9)
ax.axhline(0, color="black", lw=0.8)
ax.set_xlabel("Volatilité annualisée (risque)")
ax.set_ylabel("Rendement annualisé")
ax.xaxis.set_major_formatter(FuncFormatter(fmt_pct_axe))
ax.yaxis.set_major_formatter(FuncFormatter(fmt_pct_axe))
ax.set_title("Rendement et risque par actif")
fig.tight_layout()
fig.savefig(DOSSIER_FIG / "fig_tp2_2_risque_rendement.png")
plt.close(fig)

# 6.3 Matrice de corrélation (carte thermique)
fig, ax = plt.subplots(figsize=(7, 5.6))
im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(ORDRE)))
ax.set_yticks(range(len(ORDRE)))
ax.set_xticklabels([NOMS[a] for a in ORDRE], rotation=35, ha="right")
ax.set_yticklabels([NOMS[a] for a in ORDRE])
ax.grid(False)
for i in range(len(ORDRE)):
    for j in range(len(ORDRE)):
        v = corr.values[i, j]
        ax.text(j, i, virgule(v, 2), ha="center", va="center", fontsize=9,
                color="white" if abs(v) > 0.6 else "black")
cb = fig.colorbar(im, ax=ax, shrink=0.8)
cb.set_label("Corrélation de Pearson")
ax.set_title("Matrice de corrélation des rendements journaliers")
fig.tight_layout()
fig.savefig(DOSSIER_FIG / "fig_tp2_3_correlation.png")
plt.close(fig)

# 6.4 Volatilité glissante (20 séances, annualisée)
fig, ax = plt.subplots(figsize=(8, 4.4))
for a in ORDRE:
    s = df[df["actif"] == a].set_index("date")["volatilite"] * np.sqrt(JOURS_AN) * 100
    ax.plot(s.index, s, label=NOMS[a], color=COULEURS[a], lw=1.6)
ax.set_title("Volatilité glissante sur 20 séances (annualisée)")
ax.set_ylabel("Volatilité annualisée")
ax.yaxis.set_major_formatter(FuncFormatter(fmt_pct_axe))
axe_dates_fr(ax)
ax.legend(ncol=6, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.09),
          handlelength=1.2, columnspacing=1.0)
fig.tight_layout()
fig.savefig(DOSSIER_FIG / "fig_tp2_4_volatilite_glissante.png")
plt.close(fig)

# 6.5 Distribution des rendements journaliers
fig, ax = plt.subplots(figsize=(8, 4.4))
boite = ax.boxplot([rendements[a] * 100 for a in ORDRE], tick_labels=[NOMS[a] for a in ORDRE],
                   patch_artist=True, widths=0.6, flierprops={"markersize": 3})
for patch, a in zip(boite["boxes"], ORDRE):
    patch.set_facecolor(COULEURS[a])
    patch.set_alpha(0.7)
for med in boite["medians"]:
    med.set_color("black")
ax.axhline(0, color="black", lw=0.8)
ax.set_ylabel("Rendement journalier")
ax.yaxis.set_major_formatter(FuncFormatter(fmt_pct_axe))
ax.set_title("Distribution des rendements journaliers")
plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
fig.tight_layout()
fig.savefig(DOSSIER_FIG / "fig_tp2_5_distribution_rendements.png")
plt.close(fig)

# 6.6 Dendrogramme (regroupement d'actifs aux comportements proches)
fig, ax = plt.subplots(figsize=(7, 3.8))
dendrogram(liens, labels=[NOMS[a] for a in corr.index], ax=ax, color_threshold=0, above_threshold_color="#444444")
ax.set_ylabel("Distance de corrélation")
ax.set_title("Regroupement hiérarchique des actifs")
ax.grid(False)
plt.setp(ax.get_xticklabels(), rotation=25, ha="right", fontsize=9)
fig.tight_layout()
fig.savefig(DOSSIER_FIG / "fig_tp2_6_dendrogramme.png")
plt.close(fig)

# 6.7 Effet de diversification (volatilité annualisée)
etiquettes = [NOMS[a] for a in ORDRE] + ["Portefeuille\n3 actions", "Portefeuille\n6 actifs"]
valeurs = [vol_annuelle[a] * 100 for a in ORDRE] + [vol_actions * 100, vol_tous * 100]
couleurs = [COULEURS[a] for a in ORDRE] + ["#222222", "#d62728"]
fig, ax = plt.subplots(figsize=(8, 4.4))
barres = ax.bar(range(len(valeurs)), valeurs, color=couleurs)
for b, v in zip(barres, valeurs):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{virgule(v, 1)} %", ha="center", fontsize=8)
ax.set_xticks(range(len(valeurs)))
ax.set_xticklabels(etiquettes, fontsize=8, rotation=20, ha="right")
ax.set_ylabel("Volatilité annualisée")
ax.yaxis.set_major_formatter(FuncFormatter(fmt_pct_axe))
ax.set_title("Volatilité des actifs et des portefeuilles équipondérés")
fig.tight_layout()
fig.savefig(DOSSIER_FIG / "fig_tp2_7_diversification.png")
plt.close(fig)

print("Figures enregistrées dans :", DOSSIER_FIG)
