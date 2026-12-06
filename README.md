# Livrables – TD 2 à TD 6 et TP 2 à TP 4

**Modélisation des données (application finance et santé)** – ESMT, formation à distance (FOAD)
Travaux notés : « Choisir 3 TP puis les faire » → les trois TP proposés ont été réalisés, et les cinq TD sont résolus.

Le rapport complet (PDF) est fourni avec ce dossier : `Rapport_TD_TP_Modelisation_des_donnees.pdf`
(chapitre 2 : TP 2 ; chapitre 3 : TP 3 ; chapitre 4 : TP 4 ; chapitre 5 : TD 2 à TD 6).

## Contenu

| Dossier | Travail | Livrables |
|---|---|---|
| `TD_Travaux_diriges/` | TD 2 à TD 6 | `td2_td4_petits_echantillons.py`, `td3_fraude_desequilibre.py`, `td5_qualite_donnees.py`, `td5_historisation_postgresql.sql`, `td6_schema_analytique_postgresql.sql`, `td6_diagrammes.py`, `donnees/`, `figures/` (7), `resultats/` |
| `TP2_Portefeuille_Financier/` | TP 2 – Analyse d'un portefeuille financier | `donnees/portefeuille.csv` (720 observations), `tp2_generer_donnees.py`, `tp2_analyse_portefeuille.py`, `figures/` (7), `resultats/` |
| `TP3_Dossiers_Medicaux/` | TP 3 – Système de gestion des dossiers médicaux | `01_schema_postgresql.sql`, `02_donnees_postgresql.sql`, `03_requetes_postgresql.sql`, version MySQL/MariaDB dans `mysql/`, `dictionnaire_donnees.csv`, `schemas/` (MCD, modèle relationnel) |
| `TP4_ML_Sante/` | TP 4 – Mini-projet Machine Learning santé | `tp4_ml_sante.py`, `donnees/diabetes_pima.csv`, `figures/` (7), `resultats/` |

## Nature des données

- **TD 2 et TD 4** : les cinq observations des énoncés (calculs d'illustration, pas de conclusion statistique).
- **TD 3** : transactions **simulées** (graine fixe) pour illustrer le déséquilibre des classes ; le premier exemple est celui du cours.
- **TD 5 et TD 6** : exemples **fictifs** (14 lignes de dossiers cliniques ; schéma en étoile d'assurance santé).
- **TP 2** : données **simulées** (aucune cotation réelle), reproductibles.
- **TP 3** : données **entièrement fictives** ; les médicaments et posologies ne sont pas des recommandations thérapeutiques.
- **TP 4** : jeu de données **réel et public** (« Pima Indians Diabetes », 768 patientes).

## Prérequis

- Python 3.10 ou plus récent, puis : `pip install -r requirements.txt`
- TP 3 et TD 5/TD 6 : PostgreSQL 12+ (le TP 3 existe aussi pour MySQL 8 / MariaDB 10.5+)
- Versions utilisées pour produire les résultats du rapport : Python 3.12.3, pandas 3.0.2, NumPy 2.4.4, Matplotlib 3.10.8, SciPy 1.17.1, scikit-learn 1.8.0, PostgreSQL 16.15, MariaDB 10.11.14.

## Exécution

**TD** (depuis `TD_Travaux_diriges/`) :
```
python td2_td4_petits_echantillons.py   # TD 2 et TD 4 : règles, instabilité, piège de l'accuracy
python td3_fraude_desequilibre.py       # TD 3 : z-score et simulation de fraude (environ 1 minute)
python td5_qualite_donnees.py           # TD 5 : contrôles de qualité sur l'exemple fictif
python td6_diagrammes.py                # TD 6 : trois schémas
psql -U postgres -d une_base -f td5_historisation_postgresql.sql
psql -U postgres -d une_base -f td6_schema_analytique_postgresql.sql   # crée le schéma « dw » (supprimé et recréé à chaque exécution)
```

**TP 2** (depuis `TP2_Portefeuille_Financier/`) :
```
python tp2_generer_donnees.py          # crée donnees/portefeuille.csv
python tp2_analyse_portefeuille.py     # figures/ et resultats/
```

**TP 3 – PostgreSQL** (depuis `TP3_Dossiers_Medicaux/`) :
```
psql -U postgres -c "CREATE DATABASE dossiers_medicaux ENCODING 'UTF8'"
psql -U postgres -d dossiers_medicaux -f 01_schema_postgresql.sql
psql -U postgres -d dossiers_medicaux -f 02_donnees_postgresql.sql
psql -U postgres -d dossiers_medicaux -f 03_requetes_postgresql.sql
```

**TP 3 – MySQL / MariaDB** :
```
mysql -u root -e "CREATE DATABASE dossiers_medicaux CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
mysql -u root dossiers_medicaux < mysql/01_schema_mysql.sql
mysql -u root dossiers_medicaux < mysql/02_donnees_mysql.sql
mysql -u root dossiers_medicaux < mysql/03_requetes_mysql.sql
```
Les dates de référence des requêtes du TP 3 (âge, « consultation récente ») sont fixées au 3 novembre 2026 pour la reproductibilité ; en exploitation, les remplacer par `CURRENT_DATE` (PostgreSQL) ou `CURDATE()` (MySQL).

**TP 4** (depuis `TP4_ML_Sante/`) :
```
python tp4_ml_sante.py                 # figures/ et resultats/ (environ 1 à 2 minutes)
```

## Résultats principaux

- **TD 2 / TD 4** : sur 5 observations, plusieurs règles différentes classent parfaitement les données (impossible de choisir) ; un arbre de profondeur 1 est instable ; l'accuracy seule est trompeuse (95 % pour un modèle qui ne détecte aucun malade).
- **TD 3** : sur 100 000 transactions simulées (0,4 % de fraudes), « toujours normale » donne 99,6 % d'accuracy sans détecter aucune fraude ; parmi les 1 % de transactions les plus atypiques, seules 17 % sont des fraudes.
- **TD 5** : 8 lignes sur 14 de l'exemple présentent un défaut de qualité ; l'historisation permet de retrouver le traitement suivi à une date donnée.
- **TD 6** : schéma en étoile (5 dimensions, 2 faits) implémenté et testé ; architecture en 8 étapes de la collecte à la décision.
- **TP 2** : un portefeuille équipondéré des six actifs a une volatilité de 11,6 % contre 22,1 % pour les trois actions seules.
- **TP 3** : 6 tables, 20 / 10 / 40 / 30 / 50 lignes, 10 requêtes dont les résultats sont identiques sous PostgreSQL et MariaDB, 7 tests de contraintes d'intégrité.
- **TP 4** : régression logistique et Random Forest, AUC ≈ 0,81 sur le jeu de test (sans différence significative) ; avec un seuil adapté au dépistage, le rappel passe de 48 % à 81 %.
