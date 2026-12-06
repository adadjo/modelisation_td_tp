-- ============================================================================
-- TD 5 – Importance de l'historisation : exemple d'historique daté (type « SCD 2 »)
-- Évolution du traitement d'un patient sans écraser les valeurs précédentes (PostgreSQL 12+)
-- Données fictives.
-- ============================================================================
SET client_min_messages = warning;
DROP TABLE IF EXISTS traitement_patient_hist;

CREATE TABLE traitement_patient_hist (
    id_hist     INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    patient_id  INTEGER      NOT NULL,
    traitement  VARCHAR(100) NOT NULL,
    date_debut  DATE         NOT NULL,
    date_fin    DATE,                                  -- NULL = version courante
    CONSTRAINT ck_periode CHECK (date_fin IS NULL OR date_fin > date_debut)
);
-- une seule version courante par patient
CREATE UNIQUE INDEX ux_une_version_courante ON traitement_patient_hist (patient_id) WHERE date_fin IS NULL;

INSERT INTO traitement_patient_hist (patient_id, traitement, date_debut, date_fin) VALUES
    (101, 'Metformine',              DATE '2025-01-10', DATE '2025-06-30'),
    (101, 'Metformine + Gliclazide', DATE '2025-07-01', DATE '2026-02-28'),
    (101, 'Insulinothérapie',        DATE '2026-03-01', NULL);

-- Changement de traitement SANS perte d'historique : on ferme la version courante puis on ouvre la suivante
BEGIN;
UPDATE traitement_patient_hist SET date_fin = DATE '2026-09-01' WHERE patient_id = 101 AND date_fin IS NULL;
INSERT INTO traitement_patient_hist (patient_id, traitement, date_debut) VALUES (101, 'Insulinothérapie renforcée', DATE '2026-09-01');
COMMIT;

-- (a) Historique complet du patient avec la durée de chaque période (date de référence : 3 novembre 2026)
SELECT traitement, date_debut, date_fin,
       COALESCE(date_fin, DATE '2026-11-03') - date_debut AS jours
FROM   traitement_patient_hist
WHERE  patient_id = 101
ORDER  BY date_debut;

-- (b) Question « à date » : quel traitement le patient 101 suivait-il le 15 septembre 2025 ?
SELECT traitement
FROM   traitement_patient_hist
WHERE  patient_id = 101
  AND  date_debut <= DATE '2025-09-15'
  AND  (date_fin IS NULL OR date_fin > DATE '2025-09-15');

-- (c) Version courante
SELECT traitement FROM traitement_patient_hist WHERE patient_id = 101 AND date_fin IS NULL;
