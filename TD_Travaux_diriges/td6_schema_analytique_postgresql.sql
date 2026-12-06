-- ============================================================================
-- TD 6 – Plateforme analytique d'une compagnie d'assurance santé
-- Modèle dimensionnel (schéma en étoile) pour l'analyse décisionnelle – PostgreSQL 12+
-- Données d'exemple FICTIVES (volumes minimaux, pour tester le schéma et les requêtes).
-- ============================================================================
SET client_min_messages = warning;
DROP SCHEMA IF EXISTS dw CASCADE;
CREATE SCHEMA dw;
SET search_path = dw;

-- ----------------------------------------------------------------------------
-- Dimensions
-- ----------------------------------------------------------------------------
CREATE TABLE dim_date (
    id_date       INTEGER  PRIMARY KEY,                        -- AAAAMMJJ
    date_jour     DATE     NOT NULL UNIQUE,
    annee         SMALLINT NOT NULL,
    trimestre     SMALLINT NOT NULL CHECK (trimestre BETWEEN 1 AND 4),
    mois          SMALLINT NOT NULL CHECK (mois BETWEEN 1 AND 12),
    jour          SMALLINT NOT NULL,
    jour_semaine  SMALLINT NOT NULL CHECK (jour_semaine BETWEEN 1 AND 7),
    est_weekend   BOOLEAN  NOT NULL
);

CREATE TABLE dim_assure (
    sk_assure         INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,   -- clé de substitution
    id_assure_source  VARCHAR(20) NOT NULL,                               -- identifiant pseudonymisé (ni nom, ni adresse)
    sexe              CHAR(1)     NOT NULL CHECK (sexe IN ('F', 'M')),
    tranche_age       VARCHAR(10) NOT NULL,
    region            VARCHAR(40) NOT NULL,
    date_debut        DATE        NOT NULL,                               -- historisation (type 2)
    date_fin          DATE,
    est_courant       BOOLEAN     NOT NULL DEFAULT TRUE
);

CREATE TABLE dim_contrat (
    sk_contrat         INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    id_contrat_source  VARCHAR(20) NOT NULL,
    produit            VARCHAR(40) NOT NULL,
    formule            VARCHAR(20) NOT NULL,
    canal_vente        VARCHAR(30) NOT NULL,
    statut             VARCHAR(15) NOT NULL
);

CREATE TABLE dim_prestataire (
    sk_prestataire         INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    id_prestataire_source  VARCHAR(20) NOT NULL,
    type_prestataire       VARCHAR(30) NOT NULL,                          -- médecin, hôpital, pharmacie, laboratoire
    specialite             VARCHAR(40),
    region                 VARCHAR(40) NOT NULL,
    conventionne           BOOLEAN     NOT NULL
);

CREATE TABLE dim_diagnostic (
    sk_diagnostic      INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    code_cim10         VARCHAR(10)  NOT NULL UNIQUE,
    libelle            VARCHAR(100) NOT NULL,
    chapitre           VARCHAR(80)  NOT NULL,
    maladie_chronique  BOOLEAN      NOT NULL
);

-- ----------------------------------------------------------------------------
-- Tables de faits
-- ----------------------------------------------------------------------------
CREATE TABLE fait_prime (
    sk_contrat        INTEGER NOT NULL REFERENCES dim_contrat,
    sk_assure         INTEGER NOT NULL REFERENCES dim_assure,
    id_date_echeance  INTEGER NOT NULL REFERENCES dim_date,
    id_date_paiement  INTEGER REFERENCES dim_date,
    montant_prime     NUMERIC(12,2) NOT NULL CHECK (montant_prime >= 0),
    montant_paye      NUMERIC(12,2) NOT NULL DEFAULT 0 CHECK (montant_paye >= 0),
    jours_retard      INTEGER       NOT NULL DEFAULT 0 CHECK (jours_retard >= 0),
    PRIMARY KEY (sk_contrat, sk_assure, id_date_echeance)
);

CREATE TABLE fait_sinistre (
    id_sinistre                INTEGER PRIMARY KEY,
    sk_assure                  INTEGER NOT NULL REFERENCES dim_assure,
    sk_contrat                 INTEGER NOT NULL REFERENCES dim_contrat,
    sk_prestataire             INTEGER NOT NULL REFERENCES dim_prestataire,
    sk_diagnostic              INTEGER NOT NULL REFERENCES dim_diagnostic,
    id_date_survenance         INTEGER NOT NULL REFERENCES dim_date,
    id_date_declaration        INTEGER NOT NULL REFERENCES dim_date,
    montant_reclame            NUMERIC(12,2) NOT NULL CHECK (montant_reclame >= 0),
    montant_rembourse          NUMERIC(12,2) NOT NULL CHECK (montant_rembourse >= 0),
    delai_remboursement_jours  INTEGER,
    jours_hospitalisation      INTEGER NOT NULL DEFAULT 0 CHECK (jours_hospitalisation >= 0),
    fraude_confirmee           BOOLEAN NOT NULL DEFAULT FALSE
);
CREATE INDEX ix_sinistre_assure      ON fait_sinistre (sk_assure);
CREATE INDEX ix_sinistre_contrat     ON fait_sinistre (sk_contrat);
CREATE INDEX ix_sinistre_diagnostic  ON fait_sinistre (sk_diagnostic);
CREATE INDEX ix_sinistre_date        ON fait_sinistre (id_date_survenance);

-- ----------------------------------------------------------------------------
-- Données d'exemple
-- ----------------------------------------------------------------------------
INSERT INTO dim_date
SELECT TO_CHAR(d, 'YYYYMMDD')::INT, d::DATE, EXTRACT(YEAR FROM d)::INT, EXTRACT(QUARTER FROM d)::INT, EXTRACT(MONTH FROM d)::INT,
       EXTRACT(DAY FROM d)::INT, EXTRACT(ISODOW FROM d)::INT, EXTRACT(ISODOW FROM d) IN (6, 7)
FROM   generate_series(DATE '2025-01-01', DATE '2026-12-31', INTERVAL '1 day') AS g(d);

INSERT INTO dim_assure (id_assure_source, sexe, tranche_age, region, date_debut) VALUES
    ('A001', 'F', '35-49', 'Nord',   DATE '2025-01-01'),
    ('A002', 'M', '50-64', 'Centre', DATE '2025-01-01'),
    ('A003', 'F', '18-34', 'Sud',    DATE '2025-01-01'),
    ('A004', 'M', '65+',   'Nord',   DATE '2025-01-01'),
    ('A005', 'F', '50-64', 'Centre', DATE '2025-01-01'),
    ('A006', 'M', '35-49', 'Sud',    DATE '2025-01-01');

INSERT INTO dim_contrat (id_contrat_source, produit, formule, canal_vente, statut) VALUES
    ('C100', 'Santé Famille',      'Confort',     'Agence',   'actif'),
    ('C101', 'Santé Famille',      'Essentielle', 'Courtier', 'actif'),
    ('C102', 'Santé Senior',       'Premium',     'Agence',   'actif'),
    ('C103', 'Santé Individuelle', 'Essentielle', 'En ligne', 'résilié');

INSERT INTO dim_prestataire (id_prestataire_source, type_prestataire, specialite, region, conventionne) VALUES
    ('P01', 'médecin',     'Médecine générale', 'Nord',   TRUE),
    ('P02', 'hôpital',     'Cardiologie',       'Centre', TRUE),
    ('P03', 'pharmacie',   NULL,                'Sud',    TRUE),
    ('P04', 'laboratoire', 'Biologie médicale', 'Nord',   FALSE);

INSERT INTO dim_diagnostic (code_cim10, libelle, chapitre, maladie_chronique) VALUES
    ('E11', 'Diabète sucré de type 2',               'Maladies endocriniennes, nutritionnelles et métaboliques', TRUE),
    ('I10', 'Hypertension essentielle (primitive)',  'Maladies de l''appareil circulatoire',                     TRUE),
    ('B50', 'Paludisme à Plasmodium falciparum',     'Certaines maladies infectieuses et parasitaires',          FALSE),
    ('J18', 'Pneumopathie, micro-organisme non précisé', 'Maladies de l''appareil respiratoire',                 FALSE);

INSERT INTO fait_prime (sk_contrat, sk_assure, id_date_echeance, id_date_paiement, montant_prime, montant_paye, jours_retard) VALUES
    (1, 1, 20250101, 20250101, 500.00,  500.00,  0),
    (1, 1, 20250701, 20250703, 500.00,  500.00,  2),
    (1, 1, 20260101, 20260105, 500.00,  500.00,  4),
    (2, 2, 20250101, 20250101, 300.00,  300.00,  0),
    (2, 2, 20250701, 20250701, 300.00,  300.00,  0),
    (2, 2, 20260101, 20260101, 300.00,  300.00,  0),
    (3, 4, 20250101, 20250101, 1500.00, 1500.00, 0),
    (3, 4, 20250701, 20250805, 1500.00, 1500.00, 35),
    (3, 4, 20260101, 20260110, 1500.00, 1500.00, 9),
    (4, 6, 20250101, 20250101, 250.00,  250.00,  0),
    (4, 6, 20250701, 20250730, 250.00,  250.00,  29),
    (4, 6, 20260101, NULL,     250.00,  0.00,    120);

INSERT INTO fait_sinistre (id_sinistre, sk_assure, sk_contrat, sk_prestataire, sk_diagnostic, id_date_survenance, id_date_declaration,
                           montant_reclame, montant_rembourse, delai_remboursement_jours, jours_hospitalisation, fraude_confirmee) VALUES
    (1,  2, 2, 1, 1, 20250210, 20250212,   90.00,   72.00, 14,  0, FALSE),
    (2,  2, 2, 3, 1, 20250610, 20250611,   85.00,   68.00, 12,  0, FALSE),
    (3,  4, 3, 2, 2, 20250315, 20250318,  140.00,  112.00, 20,  0, FALSE),
    (4,  4, 3, 2, 2, 20250920, 20250922,  160.00,  128.00, 18,  0, FALSE),
    (5,  4, 3, 2, 4, 20251105, 20251106, 2400.00, 2100.00, 25,  8, FALSE),
    (6,  1, 1, 1, 3, 20250820, 20250822,  120.00,   96.00, 10,  0, FALSE),
    (7,  1, 1, 2, 4, 20251120, 20251121, 1100.00,  900.00, 22,  5, FALSE),
    (8,  6, 4, 1, 3, 20250715, 20250717,   95.00,   76.00, 11,  0, FALSE),
    (9,  6, 4, 4, 3, 20250716, 20250718, 1800.00,    0.00, NULL, 0, TRUE),
    (10, 2, 2, 1, 2, 20260215, 20260216,   70.00,   56.00,  9,  0, FALSE),
    (11, 4, 3, 2, 1, 20260310, 20260312, 2200.00, 1950.00, 30, 10, FALSE),
    (12, 1, 1, 3, 2, 20260402, 20260403,   60.00,   48.00,  8,  0, FALSE);

-- ----------------------------------------------------------------------------
-- Q1. Ratio sinistres / primes (S/P) par produit et par année
-- ----------------------------------------------------------------------------
WITH primes AS (
    SELECT d.annee, c.produit, SUM(f.montant_prime) AS primes
    FROM   fait_prime f
    JOIN   dim_contrat c ON c.sk_contrat = f.sk_contrat
    JOIN   dim_date d    ON d.id_date    = f.id_date_echeance
    GROUP  BY d.annee, c.produit
), sinistres AS (
    SELECT d.annee, c.produit, SUM(f.montant_rembourse) AS rembourse
    FROM   fait_sinistre f
    JOIN   dim_contrat c ON c.sk_contrat = f.sk_contrat
    JOIN   dim_date d    ON d.id_date    = f.id_date_survenance
    GROUP  BY d.annee, c.produit
)
SELECT p.annee, p.produit, p.primes, COALESCE(s.rembourse, 0) AS rembourse,
       ROUND(100 * COALESCE(s.rembourse, 0) / p.primes, 1) AS ratio_sp_pct
FROM   primes p
LEFT JOIN sinistres s ON s.annee = p.annee AND s.produit = p.produit
ORDER  BY p.annee, p.produit;

-- ----------------------------------------------------------------------------
-- Q2. Coût moyen d'un sinistre : maladies chroniques et autres diagnostics
-- ----------------------------------------------------------------------------
SELECT g.maladie_chronique,
       COUNT(*)                                AS nb_sinistres,
       ROUND(AVG(f.montant_rembourse), 0)      AS cout_moyen,
       ROUND(AVG(f.jours_hospitalisation), 1)  AS jours_hospitalisation_moyens
FROM   fait_sinistre f
JOIN   dim_diagnostic g ON g.sk_diagnostic = f.sk_diagnostic
GROUP  BY g.maladie_chronique
ORDER  BY g.maladie_chronique DESC;
