#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TP 2 – Analyse d'un portefeuille financier
Étape 0 : création du fichier CSV « donnees/portefeuille.csv »  (DONNÉES SIMULÉES)

Format demandé par l'énoncé :  actif,date,prix,rendement,volatilite   (au moins 50 observations)

Définition des colonnes
  actif       : code de l'actif
  date        : séance de bourse (jours ouvrés, format AAAA-MM-JJ)
  prix        : prix de clôture (unité monétaire simulée)
  rendement   : rendement journalier simple  = prix_t / prix_(t-1) - 1   (décimal : 0.01 = 1 %)
  volatilite  : écart-type glissant sur 20 séances des rendements journaliers (décimal)

Méthode de simulation (à but pédagogique)
  - 6 actifs : 2 actions, 1 fonds actions, 1 obligation d'État, 1 devise, 1 autre actif (or) ;
  - rendements = mouvement brownien géométrique, chocs corrélés (décomposition de Cholesky)
    et queues épaisses (loi de Student à 5 degrés de liberté) ;
  - un épisode de « stress de marché » de 13 séances : les actions baissent et deviennent plus
    volatiles, tandis que l'or, l'obligation et le dollar progressent légèrement
    (comportements différents à repérer à l'étape d'analyse) ;
  - 120 séances par actif, soit 720 observations ;
  - graine aléatoire fixe (2170, sélectionnée parmi plusieurs tirages pour obtenir des profils
    contrastés et lisibles) : le fichier est reproductible à l'identique.
Les données ne proviennent d'aucune source de marché réelle.
"""
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
SORTIE = BASE / "donnees" / "portefeuille.csv"

GRAINE = 2170        # graine retenue parmi plusieurs tirages : moyennes, volatilités et corrélations
                     # empiriques restent proches des paramètres de conception (profils lisibles)
N_OBS = 120          # séances conservées par actif
CHAUFFE = 20         # séances de « chauffe » (volatilité glissante définie dès la 1re ligne du fichier)
FENETRE_VOL = 20     # fenêtre de la volatilité glissante
JOURS_AN = 252
DATE_FIN = "2026-10-30"
STRESS = (85, 98)    # indices de séance (chauffe incluse) de l'épisode de stress : 13 séances

ACTIFS = ["ACTION_TECH", "ACTION_BANQUE", "FONDS_ACTIONS", "OBLIGATION_ETAT", "OR", "DEVISE_USD"]

# (rendement annuel espéré, volatilité annuelle, prix initial,
#  dérive journalière additionnelle en stress, multiplicateur de volatilité en stress)
PARAMETRES = {
    "ACTION_TECH":     (0.14, 0.32, 5200.0, -0.0035, 1.8),
    "ACTION_BANQUE":   (0.09, 0.24, 3150.0, -0.0025, 1.8),
    "FONDS_ACTIONS":   (0.08, 0.15, 12400.0, -0.0020, 1.8),
    "OBLIGATION_ETAT": (0.04, 0.04, 10000.0, 0.0002, 1.0),
    "OR":              (0.06, 0.15, 1850.0, 0.0010, 1.2),
    "DEVISE_USD":      (0.00, 0.08, 600.0, 0.0006, 1.0),
}

# Matrice de corrélation cible entre les chocs journaliers (ordre : ACTIFS)
CORRELATION = np.array([
    [1.00, 0.55, 0.85, -0.10, 0.05, 0.00],
    [0.55, 1.00, 0.75, 0.05, 0.00, -0.05],
    [0.85, 0.75, 1.00, -0.05, 0.05, 0.00],
    [-0.10, 0.05, -0.05, 1.00, 0.30, 0.10],
    [0.05, 0.00, 0.05, 0.30, 1.00, -0.35],
    [0.00, -0.05, 0.00, 0.10, -0.35, 1.00],
])


def simuler(graine: int = GRAINE) -> pd.DataFrame:
    rng = np.random.default_rng(graine)
    n = len(ACTIFS)
    t_total = CHAUFFE + N_OBS
    assert np.all(np.linalg.eigvalsh(CORRELATION) > 0), "matrice de corrélation non définie positive"
    chol = np.linalg.cholesky(CORRELATION)

    # chocs de variance unitaire, à queues épaisses, puis corrélés
    z = rng.standard_t(df=5, size=(t_total, n)) * np.sqrt(3.0 / 5.0)
    z = z @ chol.T

    mu = np.array([PARAMETRES[a][0] for a in ACTIFS]) / JOURS_AN
    sigma = np.array([PARAMETRES[a][1] for a in ACTIFS]) / np.sqrt(JOURS_AN)
    prix0 = np.array([PARAMETRES[a][2] for a in ACTIFS])
    derive_stress = np.array([PARAMETRES[a][3] for a in ACTIFS])
    mult_stress = np.array([PARAMETRES[a][4] for a in ACTIFS])

    mult = np.ones((t_total, n))
    derive = np.zeros((t_total, n))
    mult[STRESS[0]:STRESS[1], :] = mult_stress
    derive[STRESS[0]:STRESS[1], :] = derive_stress

    log_rdt = (mu - 0.5 * sigma ** 2) + derive + sigma * mult * z
    prix = prix0 * np.exp(np.cumsum(log_rdt, axis=0))

    dates = pd.bdate_range(end=DATE_FIN, periods=N_OBS)
    morceaux = []
    for j, actif in enumerate(ACTIFS):
        p = pd.Series(np.round(prix[:, j], 2))              # prix arrondis à 2 décimales
        rdt = p.pct_change()                                  # rendements recalculés sur les prix arrondis
        vol = rdt.rolling(FENETRE_VOL).std()
        morceaux.append(pd.DataFrame({
            "actif": actif,
            "date": dates.strftime("%Y-%m-%d"),
            "prix": p.iloc[CHAUFFE:].to_numpy(),
            "rendement": rdt.iloc[CHAUFFE:].to_numpy(),
            "volatilite": vol.iloc[CHAUFFE:].to_numpy(),
        }))
    return pd.concat(morceaux, ignore_index=True)


if __name__ == "__main__":
    df = simuler()
    assert not df.isna().any().any(), "valeurs manquantes inattendues"
    sortie = df.copy()
    sortie["prix"] = sortie["prix"].map("{:.2f}".format)
    sortie["rendement"] = sortie["rendement"].map("{:.6f}".format)
    sortie["volatilite"] = sortie["volatilite"].map("{:.6f}".format)
    SORTIE.parent.mkdir(parents=True, exist_ok=True)
    sortie.to_csv(SORTIE, index=False, encoding="utf-8")
    print(f"Fichier créé : {SORTIE}")
    print(f"{len(df)} observations ({df['actif'].nunique()} actifs × {N_OBS} séances)")
    print(sortie.head())
