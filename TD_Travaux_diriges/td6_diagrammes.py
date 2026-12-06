#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TD 6 – Synthèse Finance / Santé (assurance santé) : trois schémas
  1. fig_td6_entites_relations.png : entités et relations (modèle transactionnel) – domaines Finance et Santé
  2. fig_td6_schema_etoile.png      : modèle dimensionnel (schéma en étoile) pour l'analyse décisionnelle
  3. fig_td6_architecture.png       : architecture globale de la plateforme analytique
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)
BLEU, VERT, VIOLET, ORANGE, GRIS = "#1F4E79", "#2E7D32", "#5B2C83", "#C55A11", "#444444"
FS = 8.0
LH, HH = 2.75, 3.6


def figure(w_in, h_in, w_u, h_u):
    fig = plt.figure(figsize=(w_in, h_in))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w_u); ax.set_ylim(0, h_u); ax.set_aspect("equal"); ax.axis("off")
    return fig, ax


def boite(ax, x, y_haut, w, nom, lignes, couleur, premier_gras=True, fs=FS):
    h = HH + len(lignes) * LH + 1.0
    ax.add_patch(Rectangle((x, y_haut - h), w, h, fc="white", ec=couleur, lw=1.3, zorder=3))
    ax.add_patch(Rectangle((x, y_haut - HH), w, HH, fc=couleur, ec=couleur, lw=1.3, zorder=4))
    ax.text(x + w / 2, y_haut - HH / 2, nom, ha="center", va="center", color="white", fontsize=fs + 0.6, fontweight="bold", zorder=5)
    for i, t in enumerate(lignes):
        ax.text(x + 1.0, y_haut - HH - 0.5 - LH * (i + 0.5), t, ha="left", va="center", fontsize=fs,
                fontweight="bold" if (i == 0 and premier_gras) else "normal", zorder=5)
    return dict(g=x, d=x + w, haut=y_haut, bas=y_haut - h, cx=x + w / 2, cy=y_haut - h / 2)


def trait(ax, pts, style="-", couleur=GRIS, lw=1.2):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=couleur, lw=lw, ls=style, zorder=2, solid_joinstyle="round")


def etiquette(ax, x, y, s, ha="center", va="bottom", fs=7.4, couleur="black", gras=True, italique=False):
    ax.text(x, y, s, ha=ha, va=va, fontsize=fs, color=couleur, fontweight="bold" if gras else "normal",
            fontstyle="italic" if italique else "normal", zorder=8, bbox=dict(fc="white", ec="none", pad=0.5))


# =====================================================================================================
# 1. Entités et relations
# =====================================================================================================
fig, ax = figure(7.6, 6.0, 100, 78.9)
ax.add_patch(Rectangle((1, 9), 46, 51, fc="#EEF4FB", ec="#9DB7D5", lw=1.0, zorder=0))
ax.add_patch(Rectangle((53, 9), 46.5, 51, fc="#EEF7EE", ec="#A5CBA7", lw=1.0, zorder=0))
ax.text(2.2, 58.2, "FINANCE : contrats et flux d'argent", fontsize=8.2, fontweight="bold", color=BLEU, va="center")
ax.text(62.5, 58.2, "SANTÉ : soins et dossiers médicaux", fontsize=8.2, fontweight="bold", color=VERT, va="center")

pers = boite(ax, 38, 78, 24, "PERSONNE", ["id_personne", "date_naissance, sexe", "rôles : souscripteur, assuré, patient"], VIOLET)
contrat = boite(ax, 3, 56, 19, "CONTRAT", ["id_contrat", "produit, formule", "date_effet, statut"], BLEU)
sinistre = boite(ax, 28, 56, 18, "SINISTRE", ["id_sinistre", "date_survenance", "montant_réclamé"], BLEU)
prime = boite(ax, 3, 38, 19, "PRIME", ["id_prime", "échéance, montant"], BLEU)
rembours = boite(ax, 28, 38, 18, "REMBOURSEMENT", ["id_remboursement", "date, montant"], BLEU)
paiement = boite(ax, 3, 22, 19, "PAIEMENT", ["id_paiement", "date, montant, mode"], BLEU)

ax.add_patch(FancyBboxPatch((56, 10), 22, 47.5, boxstyle="round,pad=0,rounding_size=1.2", fc="#F6FBF6", ec=VERT, lw=1.1, ls="--", zorder=1))
ax.text(67, 55.6, "ACTES MÉDICAUX", fontsize=7.6, fontweight="bold", color=VERT, ha="center", va="center")
consult = boite(ax, 58, 53, 18, "CONSULTATION", ["id_consultation", "date, motif"], VERT)
hospi = boite(ax, 58, 38, 18, "HOSPITALISATION", ["id_hospitalisation", "date_entrée, sortie"], VERT)
examen = boite(ax, 58, 23, 18, "EXAMEN", ["id_examen", "type, date, résultat"], VERT)
diag = boite(ax, 80, 53, 19.5, "DIAGNOSTIC", ["code_CIM10", "libellé"], VERT)
trait_ = boite(ax, 80, 38, 19.5, "TRAITEMENT", ["id_traitement", "médicament, posologie"], VERT)
presta = boite(ax, 80, 23, 19.5, "PRESTATAIRE", ["id_prestataire", "type, spécialité"], VERT)

# relations – finance
trait(ax, [(39, pers["bas"]), (39, 62.3), (12.5, 62.3), (12.5, contrat["haut"])])
etiquette(ax, 39.8, pers["bas"] - 0.4, "1", ha="left", va="top"); etiquette(ax, 13.3, contrat["haut"] + 0.4, "N", ha="left")
etiquette(ax, 26, 62.9, "souscrit", gras=False, italique=True, couleur=GRIS)
trait(ax, [(44, pers["bas"]), (44, sinistre["haut"])])
etiquette(ax, 44.8, pers["bas"] - 0.4, "1", ha="left", va="top"); etiquette(ax, 44.8, sinistre["haut"] + 0.4, "N", ha="left")
etiquette(ax, 45.2, 62.0, "est concernée par", gras=False, italique=True, couleur=GRIS, ha="left", fs=6.8)
yl = 50
trait(ax, [(contrat["d"], yl), (sinistre["g"], yl)])
etiquette(ax, contrat["d"] + 0.3, yl + 0.5, "1", ha="left"); etiquette(ax, sinistre["g"] - 0.3, yl + 0.5, "N", ha="right")
trait(ax, [(12.5, contrat["bas"]), (12.5, prime["haut"])])
etiquette(ax, 13.3, contrat["bas"] - 0.3, "1", ha="left", va="top"); etiquette(ax, 13.3, prime["haut"] + 0.3, "N", ha="left")
trait(ax, [(12.5, prime["bas"]), (12.5, paiement["haut"])])
etiquette(ax, 13.3, prime["bas"] - 0.3, "1", ha="left", va="top"); etiquette(ax, 13.3, paiement["haut"] + 0.3, "N", ha="left")
trait(ax, [(37, sinistre["bas"]), (37, rembours["haut"])])
etiquette(ax, 37.8, sinistre["bas"] - 0.3, "1", ha="left", va="top"); etiquette(ax, 37.8, rembours["haut"] + 0.3, "N", ha="left")
# relations – santé
trait(ax, [(58, pers["bas"]), (58, 57.5)])
etiquette(ax, 58.8, pers["bas"] - 0.4, "1", ha="left", va="top"); etiquette(ax, 58.8, 58.6, "N", ha="left")
etiquette(ax, 60.2, 61.4, "est le patient de", gras=False, italique=True, couleur=GRIS, ha="left", fs=6.8)
trait(ax, [(consult["d"], 48), (diag["g"], 48)])
etiquette(ax, consult["d"] + 0.3, 48.5, "1", ha="left"); etiquette(ax, diag["g"] - 0.3, 48.5, "N", ha="right")
trait(ax, [(89.7, diag["bas"]), (89.7, trait_["haut"])])
etiquette(ax, 90.5, diag["bas"] - 0.3, "1", ha="left", va="top"); etiquette(ax, 90.5, trait_["haut"] + 0.3, "N", ha="left")
trait(ax, [(presta["g"], 18), (examen["d"], 18)])
etiquette(ax, presta["g"] - 0.3, 18.5, "1", ha="right"); etiquette(ax, examen["d"] + 0.3, 18.5, "N", ha="left")
# pont entre les deux domaines
ax.add_patch(FancyArrowPatch((sinistre["d"], 47), (56, 47), arrowstyle="-|>", mutation_scale=9, color=ORANGE, lw=1.6, ls="--", zorder=6))
etiquette(ax, 51.2, 47.8, "justifié par", gras=False, italique=True, couleur=ORANGE, fs=6.8)
etiquette(ax, 47.2, 44.2, "1,N", couleur=ORANGE, fs=7.2)
# légende
ax.add_patch(Rectangle((1, 0.8), 98.5, 6.2, fc="white", ec="#BBBBBB", lw=0.8))
ax.text(2.2, 5.2, "Lecture : « 1 — N » = un parent, plusieurs enfants ; flèche orange = lien entre les deux domaines (un sinistre est justifié par au moins un acte médical).", fontsize=6.9, va="center")
ax.text(2.2, 2.6, "Le prestataire réalise aussi consultations et hospitalisations ; ces liaisons ne sont pas tracées pour la lisibilité (voir tableau des relations).", fontsize=6.9, va="center")
fig.savefig(OUT / "fig_td6_entites_relations.png", dpi=200); plt.close(fig)

# =====================================================================================================
# 2. Schéma en étoile
# =====================================================================================================
fig, ax = figure(7.6, 5.4, 100, 71.1)
dim_assure = boite(ax, 2, 70, 25, "dim_assure", ["sk_assure (PK)", "sexe, tranche_age, région", "date_debut, date_fin, est_courant"], BLEU, fs=7.6)
dim_contrat = boite(ax, 37.5, 70, 25, "dim_contrat", ["sk_contrat (PK)", "produit, formule", "canal_vente, statut"], BLEU, fs=7.6)
dim_date = boite(ax, 73, 70, 25, "dim_date", ["id_date (PK)", "année, trimestre, mois, jour", "jour_semaine, est_weekend"], BLEU, fs=7.6)
dim_prest = boite(ax, 0.5, 45, 23, "dim_prestataire", ["sk_prestataire (PK)", "type_prestataire, spécialité", "région, conventionné"], BLEU, fs=7.6)
dim_diag = boite(ax, 76.5, 45, 23, "dim_diagnostic", ["sk_diagnostic (PK)", "code_cim10, libellé", "chapitre, maladie_chronique"], BLEU, fs=7.6)
fait = boite(ax, 28, 46, 44, "fait_sinistre", ["Clés étrangères :", "sk_assure · sk_contrat · sk_prestataire · sk_diagnostic", "id_date_survenance · id_date_declaration",
                                              "Mesures :", "montant_reclame · montant_rembourse", "delai_remboursement_jours · jours_hospitalisation", "fraude_confirmee"],
             ORANGE, premier_gras=False, fs=7.3)
for d_, x_fait in [(dim_assure, 36), (dim_contrat, 50), (dim_date, 64)]:
    trait(ax, [(d_["cx"], d_["bas"]), (x_fait, fait["haut"])], couleur=GRIS, lw=1.4)
    etiquette(ax, d_["cx"], d_["bas"] - 0.5, "1", va="top"); etiquette(ax, x_fait, fait["haut"] + 0.4, "N")
trait(ax, [(dim_prest["d"], 36), (fait["g"], 36)], lw=1.4); etiquette(ax, dim_prest["d"] + 0.2, 36.6, "1", ha="left"); etiquette(ax, fait["g"] - 0.2, 36.6, "N", ha="right")
trait(ax, [(dim_diag["g"], 36), (fait["d"], 36)], lw=1.4); etiquette(ax, dim_diag["g"] - 0.2, 36.6, "1", ha="right"); etiquette(ax, fait["d"] + 0.2, 36.6, "N", ha="left")
fait2 = boite(ax, 28, 16.5, 44, "fait_prime (même principe)", ["Clés : sk_contrat · sk_assure · id_date_echeance · id_date_paiement", "Mesures : montant_prime · montant_paye · jours_retard"],
              "#8A8A8A", premier_gras=False, fs=6.5)
ax.text(50, 1.8, "fait_prime partage les dimensions dim_contrat, dim_assure et dim_date avec fait_sinistre (dimensions conformes).",
        ha="center", fontsize=7.0, style="italic", color=GRIS)
ax.text(1.5, 24, "Lecture :", fontsize=7.6, fontweight="bold"); ax.text(1.5, 20.8, "1 dimension — N faits", fontsize=7.2)
ax.text(1.5, 17.8, "Les dimensions décrivent", fontsize=7.2); ax.text(1.5, 15.0, "les axes d'analyse (qui, quoi,", fontsize=7.2); ax.text(1.5, 12.2, "où, quand) ; les faits portent", fontsize=7.2); ax.text(1.5, 9.4, "les mesures chiffrées.", fontsize=7.2)
fig.savefig(OUT / "fig_td6_schema_etoile.png", dpi=200); plt.close(fig)

# =====================================================================================================
# 3. Architecture globale
# =====================================================================================================
fig, ax = figure(7.6, 5.6, 100, 73.7)
etapes = [
    ("1  Sources", ["Gestion des contrats", "Paiements, comptabilité", "Déclarations de sinistres", "Dossiers médicaux (hôpitaux,", "laboratoires, pharmacies)", "Référentiels (CIM-10, actes)"], BLEU),
    ("2  Collecte", ["Extraction planifiée (ETL/ELT)", "Capture des changements (CDC)", "Interfaces API (HL7 FHIR)", "Flux d'événements", "Contrôles à l'entrée"], BLEU),
    ("3  Stockage", ["Zone brute (lac de données)", "Zone nettoyée", "Entrepôt de données", "Chiffrement, zones", "cloisonnées santé / finance"], BLEU),
    ("4  Nettoyage /\n    Transformation", ["Doublons, valeurs manquantes", "Codification CIM-10, unités", "Pseudonymisation", "Historisation (type 2)"], BLEU),
    ("5  Modélisation", ["Schéma en étoile (BI)", "Datamarts finance, santé,", "fraude", "Table de variables pour", "le Machine Learning"], VERT),
    ("6  Analyse /\n    Machine Learning", ["Détection de fraude", "Coût et fréquence des sinistres", "Risque de résiliation", "Suivi des modèles (MLOps)"], VERT),
    ("7  Tableaux de bord", ["Ratio S/P, coût par assuré", "Délai de remboursement", "Taux de fraude détectée", "Durée moyenne de séjour"], VERT),
    ("8  Décision", ["Tarification, souscription", "Alertes fraude → enquêteurs", "Prévention (maladies", "chroniques)", "Provisions, reporting"], ORANGE),
]
W, Hh = 22.0, 26.0
xs = [1.5, 26.8, 52.1, 77.4]
pos = []
for i in range(4):                                  # ligne du haut : gauche → droite
    pos.append((xs[i], 71.5))
for i in range(4):                                  # ligne du bas : droite → gauche
    pos.append((xs[3 - i], 38.5))
boites = []
for (nom, lignes, col), (x, yt) in zip(etapes, pos):
    ax.add_patch(Rectangle((x, yt - Hh), W, Hh, fc="white", ec=col, lw=1.3, zorder=3))
    ax.add_patch(Rectangle((x, yt - 6.4), W, 6.4, fc=col, ec=col, lw=1.3, zorder=4))
    ax.text(x + W / 2, yt - 3.2, nom, ha="center", va="center", color="white", fontsize=7.8, fontweight="bold", zorder=5, linespacing=0.95)
    for k, t in enumerate(lignes):
        ax.text(x + 1.0, yt - 6.4 - 2.5 - 3.0 * k, "• " + t if not t.startswith(("laboratoires", "cloisonnées", "fraude", "le Machine", "chroniques")) else "   " + t,
                ha="left", va="center", fontsize=6.6, zorder=5)
    boites.append((x, yt))
flèches = [((boites[i][0] + W, boites[i][1] - Hh / 2), (boites[i + 1][0], boites[i + 1][1] - Hh / 2)) for i in range(3)]
flèches.append(((boites[3][0] + W / 2, boites[3][1] - Hh), (boites[4][0] + W / 2, boites[4][1])))
flèches += [((boites[i][0], boites[i][1] - Hh / 2), (boites[i + 1][0] + W, boites[i + 1][1] - Hh / 2)) for i in range(4, 7)]
for a, b in flèches:
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13, color=GRIS, lw=2.0, zorder=6, shrinkA=1, shrinkB=1))
ax.add_patch(Rectangle((1.5, 2.0), 98, 8.2, fc="#F4F5F7", ec="#BBBBBB", lw=1.0))
ax.text(50.5, 8.0, "GOUVERNANCE TRANSVERSE", ha="center", fontsize=8.0, fontweight="bold", color=GRIS)
ax.text(50.5, 4.6, "Sécurité (rôles, chiffrement, journalisation)  ·  Conformité (protection des données)  ·  Qualité  ·  Traçabilité (lineage)  ·  Catalogue",
        ha="center", fontsize=6.9, color="#222222")
ax.text(50.5, 11.3, "Retour d'expérience : les décisions et les fraudes confirmées enrichissent les données d'apprentissage", ha="center", fontsize=6.9, style="italic", color=ORANGE)
fig.savefig(OUT / "fig_td6_architecture.png", dpi=200); plt.close(fig)
print("Schémas du TD 6 générés dans", OUT)
