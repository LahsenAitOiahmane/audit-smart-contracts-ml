# Fiche dataset — version v2

**Date de génération** : 2026-12-06
**Script** : `scripts/03_build_dataset_slither.py`
**Seed** : 42

## Source

- Dataset Hugging Face : `mwritescode/slither-audited-smart-contracts`
- Fichiers : `data/raw/contracts0.parquet` (15 000 contrats) et `contracts8.parquet`
  (608 contrats) — stockés localement dans `.tools/`, non versionnés.
- Labels : générés par Slither et fournis dans la colonne `results` du dataset.
- Bytecode : fourni dans la colonne `bytecode` ; pas d'appel Etherscan nécessaire.

## Construction

1. Lecture des parquet avec DuckDB.
2. Conversion bytecode → opcodes avec `pyevmasm` (noms d'opcodes, sans immédiats PUSH).
3. Rejet des séquences vides ou invalides (< 5 instructions).
4. Mapping des détecteurs Slither vers 4 classes cibles.
5. Exclusion des contrats dont tous les détecteurs sont hors classes cibles.
6. Dédoublonnage par hash SHA-256 du bytecode, puis par hash de la séquence d'opcodes.
7. Split 70/10/20 stratifié par classe primaire, par contrat unique, seed 42.

## Chiffres

| Étape | Nombre |
|---|---:|
| Lignes lues | 15 608 |
| Séquences invalides | 64 |
| Exclus (hors classes cibles) | 3 479 |
| Doublons de bytecode | 369 |
| Doublons de séquence | 199 |
| **Contrats retenus** | **11 497** |

| Split | Contrats | clean | vulnerable | reentrance | arithm | unchecked | access_control |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 8 047 | 3 100 | 4 947 | 3 082 | 1 791 | 1 357 | 1 717 |
| val | 1 150 | 443 | 707 | 441 | 244 | 191 | 247 |
| test | 2 300 | 886 | 1 414 | 881 | 499 | 397 | 507 |

- Chevauchement : 0.
- Longueur des séquences : médiane 3 651, moyenne 4 421, p95 10 379, max 18 673.
- Vocabulaire : 142 opcodes.
- Multi-label : 4 429 contrats avec 0 classe, 3 873 avec 1, 2 207 avec 2, 885 avec 3, 103 avec 4.

## Fichiers

- `data/processed/dataset_v2.csv` — une ligne par contrat (labels + features, sans opcodes).
- `data/processed/opcodes_v2/<id>.txt` — séquences d'opcodes.
- `data/splits/{train,val,test}.csv` — splits avec `opcodes_path`.
- `data/splits/split_metadata_v2.json` — métadonnées complètes.
- `data/processed/dataset_v2_stats.json` — statistiques.

## Limites

- **Labels circulaires** : produits par Slither, comme les features statiques. L'accord
  outil/dataset est élevé par construction (`arithm` et `unchecked` à 100 % sur l'échantillon).
- **Quasi-doublons** : le dédoublonnage est exact (hash) ; des contrats très similaires peuvent
  subsister.
- **Déséquilibre** : `reentrance` = 38 % du train ; aucun rééquilibrage appliqué.
- **Couverture statique partielle** : `temps_slither_s` renseigné pour 59 contrats seulement
  (solc 0.4–0.7 indisponible sous Windows).

## Reproduction

```powershell
.venv\Scripts\python.exe scripts\03_build_dataset_slither.py
.venv\Scripts\python.exe scripts\07_dataset_stats.py
```
