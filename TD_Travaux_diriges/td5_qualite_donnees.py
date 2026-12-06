#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TD 5 – Analyse clinique : contrôles de qualité des données (illustration sur un EXEMPLE FICTIF de 14 lignes)
Colonnes de l'énoncé : patient_id, age, pathologie, traitement, nombre_jours, tension, glycemie, antecedents.
Le jeu d'exemple contient volontairement des défauts classiques ; le script les détecte avec Pandas.
Sorties : donnees/td5_exemple_hopital.csv, resultats/td5_controles_qualite.csv, resultats/td5_resume.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
DON, RES = BASE / "donnees", BASE / "resultats"
DON.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

LIGNES = [  # patient_id, age, pathologie, traitement, nombre_jours, tension, glycemie, antecedents
    (101, 54, "Diabète type 2", "Insuline", 6, 150, 1.8, "Oui"),
    (102, 67, "Hypertension", "Amlodipine", 4, 165, 0.95, "Oui"),
    (103, 45, "Diabète type 2", "Metformine", 3, 135, 126, "Non"),            # glycémie en mg/dL (unité différente)
    (104, 71, "Insuffisance cardiaque", "Furosémide", 9, np.nan, 1.1, "Oui"),  # tension manquante
    (105, 38, "Asthme", "Salbutamol", 2, 120, 0.9, "Non"),
    (105, 38, "Asthme", "Salbutamol", 2, 120, 0.9, "Non"),                     # doublon exact
    (106, 59, "HTA", "Amlodipine", 5, 1400, 1.05, "Oui"),                      # tension aberrante ; libellé non standard
    (107, 250, "Pneumonie", "Amoxicilline", 7, 110, 5.4, "Non"),               # âge aberrant ; glycémie en mmol/L
    (108, 63, "diabete T2", "Metformine", -3, 148, 1.7, "Oui"),                # durée négative ; libellé non standard
    (109, 47, "Diabète type 2", "Gliclazide", 4, 138, np.nan, "N/A"),          # glycémie manquante ; antécédents « N/A »
    (110, 52, "Hypertension", "Enalapril", 0, 155, 1.0, "oui"),                # durée nulle ; casse différente
    (111, 74, "Pneumonie", "Amoxicilline", 11, 105, 1.3, "Oui"),
    (112, 29, "Asthme", "Salbutamol", 1, 118, 0.85, "Non"),
    (113, 66, "Insuffisance cardiaque", "Furosémide", 8, 128, 1.15, "Oui"),
]
df = pd.DataFrame(LIGNES, columns=["patient_id", "age", "pathologie", "traitement", "nombre_jours", "tension", "glycemie", "antecedents"])
df.to_csv(DON / "td5_exemple_hopital.csv", index=False)
print(df.to_string(), "\n")

controles = []


def ajouter(probleme, regle, masque, colonne=None):
    lignes = df[masque]
    controles.append({"probleme": probleme, "regle": regle, "nb_valeurs_ou_lignes": int(masque.sum()),
                      "patients_concernes": ", ".join(str(p) for p in sorted(set(lignes["patient_id"]))) or "—"})


# 1. valeurs manquantes (y compris la modalité « N/A »)
manquants = df.isna().sum()
manquants["antecedents"] += int((df["antecedents"] == "N/A").sum())
print("Valeurs manquantes par colonne :\n", manquants[manquants > 0], "\n")
ajouter("Valeur manquante – tension", "tension absente (NaN)", df["tension"].isna())
ajouter("Valeur manquante – glycémie", "glycémie absente (NaN)", df["glycemie"].isna())
ajouter("Valeur manquante – antécédents", "modalité « N/A »", df["antecedents"] == "N/A")
# 2. doublons
ajouter("Doublon", "ligne identique à une ligne précédente", df.duplicated(keep="first"))
# 3. valeurs hors plage plausible
ajouter("Valeur aberrante – âge", "âge hors de [0 ; 120] ans", ~df["age"].between(0, 120))
ajouter("Valeur aberrante – tension", "tension hors de [60 ; 260] mmHg", df["tension"].notna() & ~df["tension"].between(60, 260))
ajouter("Valeur aberrante – durée de séjour", "nombre_jours < 0", df["nombre_jours"] < 0)
ajouter("Valeur à vérifier – durée de séjour", "nombre_jours = 0", df["nombre_jours"] == 0)
# 4. unités hétérogènes (glycémie attendue en g/L : plage usuelle 0,5 – 3)
ajouter("Unité hétérogène – glycémie (mg/dL ?)", "glycémie > 20", df["glycemie"] > 20)
ajouter("Unité hétérogène – glycémie (mmol/L ?)", "3 < glycémie ≤ 20", df["glycemie"].between(3, 20, inclusive="right"))
# 5. libellés non harmonisés
STANDARD_PATHO = {"Diabète type 2", "Hypertension", "Insuffisance cardiaque", "Asthme", "Pneumonie"}
ajouter("Libellé non standard – pathologie", "libellé hors de la liste de référence", ~df["pathologie"].isin(STANDARD_PATHO))
ajouter("Libellé non standard – antécédents", "autre que « Oui » ou « Non »", ~df["antecedents"].isin(["Oui", "Non"]))

ctrl = pd.DataFrame(controles)
ctrl.to_csv(RES / "td5_controles_qualite.csv", index=False)
print(ctrl.to_string(index=False))

# lignes concernées par au moins un problème
masque_pb = (df["tension"].isna() | df["glycemie"].isna() | (df["antecedents"] == "N/A") | df.duplicated(keep="first")
             | ~df["age"].between(0, 120) | (df["tension"].notna() & ~df["tension"].between(60, 260)) | (df["nombre_jours"] <= 0)
             | (df["glycemie"] > 20) | df["glycemie"].between(3, 20, inclusive="right")
             | ~df["pathologie"].isin(STANDARD_PATHO) | ~df["antecedents"].isin(["Oui", "Non", "N/A"]) | (df["antecedents"] == "oui"))
resume = {"n_lignes": int(len(df)), "n_lignes_avec_probleme": int(masque_pb.sum()),
          "patients_avec_probleme": sorted(set(df.loc[masque_pb, "patient_id"].tolist())),
          "libelles_pathologie_distincts": int(df["pathologie"].nunique()), "pathologies_reelles": len(STANDARD_PATHO),
          "manquants": {k: int(v) for k, v in manquants.items() if v > 0}}
print("\n", json.dumps(resume, ensure_ascii=False, indent=1))
json.dump(resume, open(RES / "td5_resume.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
