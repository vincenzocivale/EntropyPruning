# EAF – Performance Report (aggiornato 2026-09-29)

Materiale per la presentazione al post doc: ogni cartella numerata = uno "slide topic",
con `table*.csv` (numeri puliti) + `plot_*.png` (grafico pronto per lo slide) + `raw/` (i
`summary.json`/`results.csv` originali di `$EAF_WSI_ROOT/results`, per tracciabilità/audit).

Encoder di base: **CONCH v1.5** (tile) + **TITAN** (WSI). Corpus di training: HISTAI (histai_core_v1).

## Indice

| # | Cartella | Contenuto | Stato |
|---|---|---|---|
| 01 | `01_tile_forecaster/` | Forecaster tile: quanto bene prediciamo l'importanza dei tile del teacher | ✅ concluso |
| 02 | `02_tile_distillation/` | Loss di distillazione LoRA a diversi keep_ratio | ✅ concluso |
| 03 | `03_tile_thunder_eval/` | Full vs Efficient Encoder su 15 dataset THUNDER (linear probe) | ✅ concluso |
| 04 | `04_wsi_forecaster/` | Forecaster WSI: quanto bene prediciamo l'attenzione TITAN | ✅ concluso (dopo fix init-collapse) |
| 05 | `05_wsi_distillation/` | Loss di distillazione WSI a keep_ratio=0.15 | ✅ concluso |
| 06 | `06_wsi_downstream_ff_vs_ee/` | Full vs Efficient Encoder su 6 task di mutazione TCGA→CPTAC | ✅ concluso (strict_linear_probe); ⚠️ MLP evaluator ancora rotto su eaf_final |
| 07 | `07_legacy_superseded/` | Run precedenti/obsolete, non citabili | 🗄️ archivio |
| 08 | `08_spatial_biology_signal/` | Test del collega su segnale biologico (hotspot AUROC, local aggregation) | ⚠️ eseguito, risultato negativo |

---

### 01 — Tile-EAF forecaster
`plot_kl_rho.png` — val KL loss per source layer (src01 vs src03), con ρ annotato sopra la barra.
src01: **ρ=0.805**, KL=0.093. È il segnale che guida il pruning dei tile a valle.

### 02 — Tile-EAF distillazione (pruning LoRA)
`plot_loss_by_variant.png` — loss di distillazione per le 8 varianti testate, colorate per keep_ratio
(0.10 rosso, 0.15 arancio, 0.20 verde). **src02_keep15** (loss 0.0359) è la variante congelata come
checkpoint finale "eaf_final" tile-level.

### 03 — Tile-EAF: Full vs Efficient Encoder (THUNDER, 15 dataset)
`plot_full_vs_pruned_auroc.png` — barre appaiate full/pruned per ciascun dataset THUNDER, metrica
**AUROC** (binaria se il task è a 2 classi, altrimenti OvR macro — colonna `auroc_metric` nella
tabella). **Calo medio di AUROC: −1.2 punti** (range: da −0.03 su `crc` a −4.7 punti su `break_his`).
Il calo in AUROC è molto più contenuto di quello in accuracy (§ tabella, colonne `accuracy_full`/
`accuracy_pruned`, incluse per confronto) — l'encoder pruned mantiene bene il ranking delle classi
anche quando la soglia di decisione secca (accuracy) peggiora di più. È il quadro più completo che
abbiamo sul trade-off efficienza/qualità a livello tile — 15 dataset indipendenti, non solo i 6 task
di mutazione del punto 06.

**Un classificatore MLP riduce il gap?** No. È stato implementato un classificatore MLP (1 hidden
layer da 128 unità, stesso protocollo train/val/test della logreg, grid-search su alpha invece che
su C) in `evaluate_tile_thunder.py` (nuovo flag `--classifier {logreg,mlp}`) e rilanciato l'intero
sweep sui 15 dataset THUNDER (risultati grezzi in `raw_mlp/`, confronto in
`table_logreg_vs_mlp_gap.csv` e `plot_logreg_vs_mlp_gap.png`). **Il gap medio full-vs-pruned
peggiora leggermente con l'MLP: da −1.2 a −1.4 punti AUROC**, e l'MLP riduce il gap solo su 7/15
dataset (lo allarga sugli altri 8, in particolare `ccrcc` +4.2pt e `patch_camelyon` +1.5pt).
Conclusione: la perdita di informazione introdotta dal pruning non è un problema di separabilità
lineare recuperabile con un probe non lineare — è un limite della rappresentazione stessa. Non vale
la pena sostituire la logreg con un MLP per questo benchmark.

### 04 — WSI-EAF forecaster
`plot_val_rho.png` — src00 ρ=0.856, **src01 ρ=0.871**. Questo è il numero post-fix del bug di
init-collapse (prima del fix ρ≈0.01).

### 05 — WSI-EAF distillazione
`plot_val_loss.png` — src00_keep15 loss=0.0271, **src01_keep15 loss=0.0196** (checkpoint finale
"eaf_final" WSI-level).

### 06 — WSI-EAF: Full vs Efficient Encoder (downstream mutazioni TCGA→CPTAC)
`plot_auroc_full_vs_eaf.png` — AUROC appaiato per 6 task di mutazione, linea tratteggiata a 0.5
(chance level). Calo medio ~2-6 punti AUROC su 4/6 task, invariato su 2/6, mai superiore al full
encoder. **Nota**: l'evaluator secondario `eagle_fig2_mlp` (classificatore MLP 5-fold) fallisce
silenziosamente (0 righe) sulla variante eaf_final per tutti e 6 i task — bug aperto, quei numeri
non sono in questo plot.

### 07 — Legacy/superseded
Run di linear-probing precedenti (`nsclc_subtyping` via EAGLE-cache) tutte terminate con
`status=skipped` per split/etichette a singola classe; sostituite dal protocollo in `06`. Incluse
solo per audit, non da mostrare in presentazione.

### 08 — Segnale biologico spatial (test suggeriti dal collega)
`plot_spatial_signal.png`, due pannelli:
- **Hotspot AUROC** (l'attenzione TITAN riconosce le regioni ad alta espressione di un pathway?):
  immune_activation 0.514, stromal_ecm 0.536 — **praticamente a livello del caso** (0.5).
- **Local-aggregation regression** (correlazione tra attenzione media locale e score del pathway,
  a diverse scale di vicinato): Pearson r tra −0.015 e 0.070 su HEST breast — **nessuna correlazione
  utile**.

Dataset: HEST breast (spatial transcriptomics), 7663 spot di test. Questo è un **risultato negativo**:
conferma quanto già emerso dall'analisi "mean-hypothesis falsified" — l'attenzione TITAN non cattura
in modo lineare/locale un segnale biologico di pathway interpretabile in questo modo. Da presentare
come limite onesto, non da nascondere: aiuta a giustificare perché il contributo "biologico" del
paper va cercato altrove (o riformulato).

---

### 09 — PathoBench extension, Valentino survival (2026-10-08)
Uno C OS: Full 0.614 vs EAF 0.569 (Δ −0.044, CI −0.081/−0.007); PFS: 0.564 vs 0.527 (Δ −0.037, CI −0.076/+0.003).
EAF sotto Full su entrambi. Dettagli in `docs/pathobench_panel_v1.md`. SURGEN e Valentino-BRAF ancora da estrarre (GPU).

## Cosa manca ancora (non in questa cartella, nessun dato disponibile)

- Benchmark di compute-efficiency (`wsi_efficiency_v1`): solo scaffolding/dry-run.
- Fix del bug `eagle_fig2_mlp` su `eaf_final` (cartella 06).
