-- ============================================================================
-- TP 3 – Système de gestion des dossiers médicaux
-- Étape 3 : Implémentation – création des tables (MySQL 8 / MariaDB 10.5 ou plus récent)
-- ============================================================================
-- Création de la base (à faire une seule fois) :
--     CREATE DATABASE dossiers_medicaux CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
--     USE dossiers_medicaux;
-- Ordre d'exécution :  01_schema_mysql.sql → 02_donnees_mysql.sql → 03_requetes_mysql.sql
-- ============================================================================

SET NAMES utf8mb4;

SET FOREIGN_KEY_CHECKS = 0;
DROP TABLE IF EXISTS prescription_medicament;
DROP TABLE IF EXISTS prescription;
DROP TABLE IF EXISTS consultation;
DROP TABLE IF EXISTS medicament;
DROP TABLE IF EXISTS medecin;
DROP TABLE IF EXISTS patient;
SET FOREIGN_KEY_CHECKS = 1;

CREATE TABLE patient (
    id_patient      INT          NOT NULL AUTO_INCREMENT,
    nom             VARCHAR(50)  NOT NULL,
    prenom          VARCHAR(50)  NOT NULL,
    date_naissance  DATE         NOT NULL,
    sexe            CHAR(1)      NOT NULL,
    telephone       VARCHAR(20),
    PRIMARY KEY (id_patient),
    CONSTRAINT uq_patient_identite  UNIQUE (nom, prenom, date_naissance),
    CONSTRAINT ck_patient_sexe      CHECK (sexe IN ('F', 'M')),
    CONSTRAINT ck_patient_naissance CHECK (date_naissance >= '1900-01-01')
) ENGINE = InnoDB DEFAULT CHARSET = utf8mb4 COLLATE = utf8mb4_unicode_ci;

CREATE TABLE medecin (
    id_medecin  INT         NOT NULL AUTO_INCREMENT,
    nom         VARCHAR(50) NOT NULL,
    prenom      VARCHAR(50) NOT NULL,
    specialite  VARCHAR(60) NOT NULL,
    PRIMARY KEY (id_medecin)
) ENGINE = InnoDB DEFAULT CHARSET = utf8mb4 COLLATE = utf8mb4_unicode_ci;

CREATE TABLE consultation (
    id_consultation    INT          NOT NULL AUTO_INCREMENT,
    date_consultation  DATE         NOT NULL,
    motif              VARCHAR(200) NOT NULL,
    diagnostic         VARCHAR(200),
    id_patient         INT          NOT NULL,
    id_medecin         INT          NOT NULL,
    PRIMARY KEY (id_consultation),
    CONSTRAINT fk_consultation_patient FOREIGN KEY (id_patient)
        REFERENCES patient (id_patient) ON UPDATE CASCADE ON DELETE RESTRICT,
    CONSTRAINT fk_consultation_medecin FOREIGN KEY (id_medecin)
        REFERENCES medecin (id_medecin) ON UPDATE CASCADE ON DELETE RESTRICT
) ENGINE = InnoDB DEFAULT CHARSET = utf8mb4 COLLATE = utf8mb4_unicode_ci;

CREATE TABLE medicament (
    id_medicament  INT          NOT NULL AUTO_INCREMENT,
    nom            VARCHAR(100) NOT NULL,
    dosage         VARCHAR(50)  NOT NULL,
    PRIMARY KEY (id_medicament),
    CONSTRAINT uq_medicament_nom_dosage UNIQUE (nom, dosage)
) ENGINE = InnoDB DEFAULT CHARSET = utf8mb4 COLLATE = utf8mb4_unicode_ci;

CREATE TABLE prescription (
    id_prescription    INT  NOT NULL AUTO_INCREMENT,
    date_prescription  DATE NOT NULL,
    id_patient         INT  NOT NULL,
    id_medecin         INT  NOT NULL,
    PRIMARY KEY (id_prescription),
    CONSTRAINT fk_prescription_patient FOREIGN KEY (id_patient)
        REFERENCES patient (id_patient) ON UPDATE CASCADE ON DELETE RESTRICT,
    CONSTRAINT fk_prescription_medecin FOREIGN KEY (id_medecin)
        REFERENCES medecin (id_medecin) ON UPDATE CASCADE ON DELETE RESTRICT
) ENGINE = InnoDB DEFAULT CHARSET = utf8mb4 COLLATE = utf8mb4_unicode_ci;

CREATE TABLE prescription_medicament (
    id_prescription  INT          NOT NULL,
    id_medicament    INT          NOT NULL,
    posologie        VARCHAR(150) NOT NULL,
    duree            INT          NOT NULL,          -- durée du traitement en jours
    PRIMARY KEY (id_prescription, id_medicament),
    CONSTRAINT fk_presmed_prescription FOREIGN KEY (id_prescription)
        REFERENCES prescription (id_prescription) ON UPDATE CASCADE ON DELETE CASCADE,
    CONSTRAINT fk_presmed_medicament   FOREIGN KEY (id_medicament)
        REFERENCES medicament (id_medicament) ON UPDATE CASCADE ON DELETE RESTRICT,
    CONSTRAINT ck_presmed_duree        CHECK (duree > 0)
) ENGINE = InnoDB DEFAULT CHARSET = utf8mb4 COLLATE = utf8mb4_unicode_ci;

CREATE INDEX idx_consultation_patient ON consultation (id_patient, date_consultation);
CREATE INDEX idx_consultation_medecin ON consultation (id_medecin, date_consultation);
CREATE INDEX idx_prescription_patient ON prescription (id_patient, date_prescription);
CREATE INDEX idx_prescription_medecin ON prescription (id_medecin);
CREATE INDEX idx_presmed_medicament   ON prescription_medicament (id_medicament);
