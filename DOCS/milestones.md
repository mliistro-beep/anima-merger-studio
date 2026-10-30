# Milestone - Anima Merger Studio

Estratte da [PLAN.md](../PLAN.md) (sessione del 2026-10-30). Regole di progetto in
[CLAUDE.md](../CLAUDE.md).

## M0. Ricognizione del modello (Fase 0)

- Scaricare il checkpoint Anima e 2-3 LoRA reali di trainer diversi.
- Dump delle chiavi, delle forme e dei metadati; scrivere il primo `ArchProfile` in `core/arch/`.
- Rispondere alle questioni aperte di `PLAN.md` (formato dei checkpoint, formati LoRA da supportare).
- Criterio di uscita: il profilo riconosce tutti i file di test e mappa ogni chiave LoRA su una
  chiave del checkpoint.
- Stato: da iniziare. Fatto finora: piano, regole ECC in `.claude/rules/ecc/`, `CLAUDE.md`,
  repository git.

## M1. Core e CLI (Fase 1)

- `pyproject.toml` (PySide6, safetensors, pydantic, pytest, pytest-qt, pytest-cov, ruff, mypy, bandit).
- `core/io.py`, `core/weights.py`, `core/merge_ckpt.py` (F1), `core/analyze.py` (metadati e
  struttura), ricette nei metadati, `cli.py`.
- Criterio di uscita: merge per blocco da CLI; test numerici (peso 0 = A, peso 1 = B) su modelli
  sintetici; copertura >= 80%.
- Stato: da iniziare.

## M2. LoRA (Fase 2)

- `core/lora_apply.py` (F2), `core/lora_merge.py` (F3), `core/lora_extract.py` (F4), analisi LoRA.
- Criterio di uscita: estrazione e poi applicazione al rank pieno restituiscono il modello di
  partenza entro una tolleranza.
- Stato: da iniziare.

## M3. Runtime auto-installato (Fase 3)

- `launcher.py`, `bootstrap/plan.py` (planner puro), `bootstrap/runner.py`, finestra di setup.
- Criterio di uscita: installazione pulita e ripresa corretta dopo un'interruzione.
- Stato: da iniziare.

## M4. GUI (Fase 4)

- Pagine F1-F5, widget dei pesi per blocco, coda dei job, heatmap.
- Criterio di uscita: tutte le operazioni utilizzabili dalla GUI; test E2E con pytest-qt.
- Stato: da iniziare.

## M5. Rifinitura e release 0.1 (Fase 5)

- i18n italiano e inglese, preset, file recenti, packaging, `CHANGELOG.md`.
- Criterio di uscita: release 0.1 provata su modelli reali.
- Stato: da iniziare.
