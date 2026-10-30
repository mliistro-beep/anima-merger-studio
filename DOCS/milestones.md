# Milestone - Anima Merger Studio

Estratte da [PLAN.md](../PLAN.md) (sessione del 2026-10-30). Impostazione del progetto (regole
ECC, documenti, repository) approvata il 2026-10-30. Regole di progetto in [CLAUDE.md](../CLAUDE.md).
Le durate sono stime iniziali, da rivedere dopo M0.

## M0. Ricognizione del modello (Fase 0, circa mezza giornata)

- Scaricare il checkpoint Anima e 2-3 LoRA reali di trainer diversi.
- Dump delle chiavi, delle forme e dei metadati; scrivere il primo `ArchProfile` in `core/arch/`.
- Rispondere alle questioni aperte di `PLAN.md` (formato dei checkpoint, formati LoRA da supportare).
- Criterio di uscita: il profilo riconosce tutti i file di test e mappa ogni chiave LoRA su una
  chiave del checkpoint.
- Stato: in corso. Ricognizione degli header fatta il 2026-10-30 su 2 checkpoint, il text encoder
  e 293 LoRA: risultati e livelli di controllo per ogni operazione in
  [anima-format.md](anima-format.md). Restano: il primo `ArchProfile` (con codice e test) e le tre
  verifiche con prove reali elencate in fondo ad anima-format.md. Fatto anche: piano, regole ECC in `.claude/rules/ecc/`, `CLAUDE.md`,
  `DOCS/`, repository git e repository GitHub privato `mliistro-beep/anima-merger-studio`
  (primo commit `6b280fc` su `main`, 2026-10-30).

## M1. Core e CLI (Fase 1, circa 1-2 giorni)

- `pyproject.toml` (PySide6, safetensors, pydantic, pytest, pytest-qt, pytest-cov, ruff, mypy, bandit).
- `core/io.py`, `core/weights.py`, `core/merge_ckpt.py` (F1), ricette nei metadati, `cli.py`.
- `core/analyze.py` (F5 su checkpoint): metadati e struttura; confronto tra due modelli con
  differenza per blocco (norma L2 di delta, similarità coseno); controlli di integrità (NaN/Inf,
  tensori a zero, dtype incoerenti); export JSON/CSV.
- Criterio di uscita: merge per blocco da CLI; test numerici (peso 0 = A, peso 1 = B) su modelli
  sintetici; il confronto trova i blocchi modificati in un modello sintetico e l'integrità segnala
  NaN e tensori a zero inseriti apposta; copertura >= 80%.
- Stato: da iniziare.

## M2. LoRA (Fase 2, circa 1-2 giorni)

- `core/lora_apply.py` (F2), `core/lora_merge.py` (F3), `core/lora_extract.py` (F4).
- Analisi LoRA (F5): rank/alpha per modulo, norma effettiva per blocco (dati della heatmap).
- Criterio di uscita: estrazione e poi applicazione al rank pieno restituiscono il modello di
  partenza entro una tolleranza.
- Stato: da iniziare.

## M3. Runtime auto-installato (Fase 3, circa 1 giorno)

- `launcher.py`, `bootstrap/plan.py` (planner puro), `bootstrap/runner.py`, finestra di setup.
- Criterio di uscita: installazione pulita e ripresa corretta dopo un'interruzione.
- Stato: da iniziare.

## M4. GUI (Fase 4, circa 2-3 giorni)

- Pagine F1-F5, widget dei pesi per blocco, coda dei job, heatmap.
- Criterio di uscita: tutte le operazioni utilizzabili dalla GUI; test E2E con pytest-qt.
- Stato: da iniziare.

## M5. Rifinitura e release 0.1 (Fase 5, circa 1 giorno)

- i18n italiano e inglese, preset, file recenti, packaging, `CHANGELOG.md`.
- Criterio di uscita: release 0.1 provata su modelli reali.
- Stato: da iniziare.
