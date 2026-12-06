-- ============================================================================
-- TP 3 – Système de gestion des dossiers médicaux
-- Étape 5 : Requêtes SQL (MySQL 8 / MariaDB)
-- ============================================================================
-- Date de référence utilisée pour l'âge et la notion de « consultation récente » :
-- 2026-11-03 (jour de rédaction du rapport). En exploitation, la remplacer par CURDATE().
-- ============================================================================

-- ----------------------------------------------------------------------------
-- Q1. Rechercher un patient (par nom ou prénom ; LIKE ignore la casse avec la collation utf8mb4_unicode_ci)
-- ----------------------------------------------------------------------------
SELECT id_patient, nom, prenom, date_naissance, sexe, telephone
FROM   patient
WHERE  nom LIKE '%diop%' OR prenom LIKE '%diop%'
ORDER  BY nom, prenom;

-- ----------------------------------------------------------------------------
-- Q2. Afficher l'historique des consultations d'un patient (ici id_patient = 1, trouvé en Q1)
-- ----------------------------------------------------------------------------
SELECT c.date_consultation,
       CONCAT(m.nom, ' ', m.prenom) AS medecin,
       m.specialite,
       c.motif,
       c.diagnostic
FROM   consultation c
JOIN   medecin m ON m.id_medecin = c.id_medecin
WHERE  c.id_patient = 1
ORDER  BY c.date_consultation DESC;

-- ----------------------------------------------------------------------------
-- Q3. Afficher l'historique des prescriptions d'un patient (id_patient = 1)
-- ----------------------------------------------------------------------------
SELECT p.id_prescription,
       p.date_prescription,
       CONCAT(d.nom, ' ', d.prenom) AS medecin,
       med.nom                      AS medicament,
       med.dosage,
       pm.posologie,
       pm.duree                     AS duree_jours
FROM   prescription p
JOIN   medecin d                  ON d.id_medecin       = p.id_medecin
JOIN   prescription_medicament pm ON pm.id_prescription = p.id_prescription
JOIN   medicament med             ON med.id_medicament  = pm.id_medicament
WHERE  p.id_patient = 1
ORDER  BY p.date_prescription DESC, p.id_prescription, med.nom;

-- ----------------------------------------------------------------------------
-- Q4. Rechercher les consultations d'un médecin (ici le Dr Ndoye)
-- ----------------------------------------------------------------------------
SELECT c.id_consultation,
       c.date_consultation,
       CONCAT(pa.nom, ' ', pa.prenom) AS patient,
       c.motif,
       c.diagnostic
FROM   consultation c
JOIN   medecin m  ON m.id_medecin = c.id_medecin
JOIN   patient pa ON pa.id_patient = c.id_patient
WHERE  m.nom = 'Ndoye'
ORDER  BY c.date_consultation;

-- ----------------------------------------------------------------------------
-- Q5. Compter les consultations par médecin (LEFT JOIN : les médecins sans consultation apparaissent avec 0)
-- ----------------------------------------------------------------------------
SELECT m.id_medecin,
       CONCAT(m.nom, ' ', m.prenom) AS medecin,
       m.specialite,
       COUNT(c.id_consultation)     AS nb_consultations
FROM   medecin m
LEFT JOIN consultation c ON c.id_medecin = m.id_medecin
GROUP  BY m.id_medecin, m.nom, m.prenom, m.specialite
ORDER  BY nb_consultations DESC, m.nom;

-- ----------------------------------------------------------------------------
-- Q6. Compter les patients par tranche d'âge (âge calculé à la date de référence)
-- ----------------------------------------------------------------------------
WITH age_patient AS (
    SELECT id_patient,
           TIMESTAMPDIFF(YEAR, date_naissance, '2026-11-03') AS age
    FROM   patient
)
SELECT CASE
           WHEN age < 18 THEN '0-17 ans'
           WHEN age < 35 THEN '18-34 ans'
           WHEN age < 50 THEN '35-49 ans'
           WHEN age < 65 THEN '50-64 ans'
           ELSE '65 ans et plus'
       END          AS tranche_age,
       COUNT(*)     AS nb_patients,
       MIN(age)     AS age_min,
       MAX(age)     AS age_max
FROM   age_patient
GROUP  BY tranche_age
ORDER  BY MIN(age);

-- ----------------------------------------------------------------------------
-- Q7. Rechercher les médicaments les plus prescrits (top 10)
-- ----------------------------------------------------------------------------
SELECT med.nom,
       med.dosage,
       COUNT(*)                     AS nb_prescriptions,
       COUNT(DISTINCT p.id_patient) AS nb_patients
FROM   prescription_medicament pm
JOIN   medicament med  ON med.id_medicament  = pm.id_medicament
JOIN   prescription p  ON p.id_prescription  = pm.id_prescription
GROUP  BY med.id_medicament, med.nom, med.dosage
ORDER  BY nb_prescriptions DESC, nb_patients DESC, med.id_medicament   -- critères de départage indépendants de la collation
LIMIT  10;

-- ----------------------------------------------------------------------------
-- Q8. Afficher les patients ayant reçu un médicament donné (ici la Métformine)
-- ----------------------------------------------------------------------------
SELECT pa.id_patient,
       pa.nom,
       pa.prenom,
       COUNT(*)                 AS nb_prescriptions,
       MIN(p.date_prescription) AS premiere_prescription,
       MAX(p.date_prescription) AS derniere_prescription
FROM   patient pa
JOIN   prescription p             ON p.id_patient       = pa.id_patient
JOIN   prescription_medicament pm ON pm.id_prescription = p.id_prescription
JOIN   medicament med             ON med.id_medicament  = pm.id_medicament
WHERE  med.nom = 'Métformine'
GROUP  BY pa.id_patient, pa.nom, pa.prenom
ORDER  BY pa.nom, pa.prenom;

-- ----------------------------------------------------------------------------
-- Q9. Calculer le nombre moyen de consultations par patient
-- ----------------------------------------------------------------------------
WITH nb_par_patient AS (
    SELECT pa.id_patient, COUNT(c.id_consultation) AS nb
    FROM   patient pa
    LEFT JOIN consultation c ON c.id_patient = pa.id_patient
    GROUP  BY pa.id_patient
)
SELECT COUNT(*)                                    AS nb_patients,
       SUM(nb)                                     AS nb_consultations,
       ROUND(AVG(nb), 2)                           AS moyenne_tous_patients,
       ROUND(AVG(CASE WHEN nb > 0 THEN nb END), 2) AS moyenne_patients_consultes
FROM   nb_par_patient;

-- ----------------------------------------------------------------------------
-- Q10. Identifier les patients sans consultation récente (aucune consultation depuis 6 mois, ou jamais)
-- ----------------------------------------------------------------------------
SELECT pa.id_patient,
       pa.nom,
       pa.prenom,
       MAX(c.date_consultation)                              AS derniere_consultation,
       DATEDIFF('2026-11-03', MAX(c.date_consultation))      AS jours_depuis
FROM   patient pa
LEFT JOIN consultation c ON c.id_patient = pa.id_patient
GROUP  BY pa.id_patient, pa.nom, pa.prenom
HAVING MAX(c.date_consultation) IS NULL
    OR MAX(c.date_consultation) < DATE_SUB('2026-11-03', INTERVAL 6 MONTH)
ORDER  BY (MAX(c.date_consultation) IS NULL) DESC, MAX(c.date_consultation), pa.nom;
