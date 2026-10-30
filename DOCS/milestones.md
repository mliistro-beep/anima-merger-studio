# Milestone - Anima Merger Studio

Estratte da [PLAN.md](../PLAN.md) (sessione del 2026-10-30). Impostazione del progetto (regole
ECC, documenti, repository) approvata il 2026-10-30. Il 2026-10-30 il piano è stato esteso con
spiegazioni pratiche dei parametri, compatibilità tra LoRA (F6) e anteprime anticipate (F7).
Regole di progetto in [CLAUDE.md](../CLAUDE.md). Le durate sono stime iniziali, da rivedere dopo M0.

## M0. Ricognizione del modello (Fase 0, circa 1 giorno)

- Dump delle chiavi, delle forme e dei metadati dei file reali.
- Primo `ArchProfile` in `core/arch/` (prefissi `net.` e `model.diffusion_model.`, formati
  kohya e PEFT), con test.
- Mappa dei blocchi ricavata dai dati: norma della modifica per blocco e componente su ogni LoRA,
  confronto tra gruppi (personaggi, stili, concetti, dettaglio). Serve la collezione più varia
  possibile: l'utente sta scaricando altre LoRA da Civitai, perché le sue 262 sono quasi tutte
  personaggi fatti nello stesso modo.
- Criterio di uscita: il profilo riconosce tutti i file di test e mappa ogni chiave LoRA su una
  chiave del checkpoint; prima mappa dei blocchi con le differenze tra gruppi, scritta in
  `anima-format.md` con l'etichetta "probabile" finché F7 non la conferma.
- Stato: in corso.
  - Fatto il 2026-10-30: ricognizione degli header su 2 checkpoint, il text encoder e 293 LoRA
    (262 dell'utente in `~/LoRA/Anima`, 31 da Civitai); risultati e livelli di controllo in
    [anima-format.md](anima-format.md). Verificato anche che l'inferenza di sd-scripts accetta
    più LoRA e un DiT a scelta, ma ignora le LoRA PEFT.
  - Fatto anche: piano, regole ECC in `.claude/rules/ecc/`, `CLAUDE.md`, `DOCS/`, repository git
    e repository GitHub privato `mliistro-beep/anima-merger-studio` (primo commit `6b280fc` su
    `main`).
  - Restano: `ArchProfile` con test, mappa dei blocchi (dopo i nuovi download da Civitai).

## M1. Core e CLI (Fase 1, circa 1-2 giorni)

- `pyproject.toml` (PySide6, safetensors, pydantic, pytest, pytest-qt, pytest-cov, ruff, mypy, bandit).
- `core/io.py`, `core/lora_format.py` (lettura kohya e PEFT, conversione verso kohya),
  `core/weights.py`, `core/merge_ckpt.py` (F1), ricette nei metadati, `cli.py`.
- `core/analyze.py` (F5 su checkpoint): metadati e struttura; confronto tra due modelli con
  differenza per blocco (norma L2 di delta, similarità coseno); controlli di integrità (NaN/Inf,
  tensori a zero, dtype incoerenti); export JSON/CSV.
- Criterio di uscita: merge per blocco da CLI; test numerici (peso 0 = A, peso 1 = B) su modelli
  sintetici; il confronto trova i blocchi modificati in un modello sintetico e l'integrità segnala
  NaN e tensori a zero inseriti apposta; una LoRA PEFT convertita in kohya dà la stessa modifica;
  copertura >= 80%.
- Stato: da iniziare.

## M2. LoRA e compatibilità (Fase 2, circa 2-3 giorni)

- `core/lora_apply.py` (F2), `core/lora_merge.py` (F3), `core/lora_extract.py` (F4).
- Analisi LoRA (F5): rank/alpha per modulo, norma effettiva per blocco (dati della heatmap).
- `core/compat.py` (F6): similarità coseno delle modifiche per modulo, sovrapposizione dei
  sottospazi, norma rispetto al peso originale, peso su `k`/`v` della cross-attention e su
  adaLN; semaforo e suggerimenti.
- Criterio di uscita: estrazione e poi applicazione al rank pieno restituiscono il modello di
  partenza entro una tolleranza; F6 classifica correttamente LoRA sintetiche costruite con
  conflitti noti (stessa direzione, opposte, ortogonali).
- Stato: da iniziare.

## M3. Runtime e anteprime (Fase 3, circa 2 giorni)

- `launcher.py`, `bootstrap/plan.py` (planner puro), `bootstrap/runner.py`, finestra di setup.
- F7 dal codice di Anima LoRA Studio, copiato e adattato con i suoi test: `generate.py`,
  `profile_choice.py`, `samplers.py`, profili VRAM, comando di inferenza, sd-scripts a un commit
  fissato, modelli collegati con verifica SHA-256.
- Estensioni: più LoRA per immagine, DiT a scelta (anche prodotto dall'app), conversione
  automatica delle LoRA PEFT, griglie a seed fisso (A, B, A+B, risultato del merge, forze diverse).
- Criterio di uscita: installazione pulita e ripresa corretta dopo un'interruzione; griglia di
  confronto reale con 2 LoRA e un checkpoint prodotto dall'app (test manuale con limite di memoria).
- Stato: da iniziare.

## M4. GUI e guida (Fase 4, circa 3-4 giorni)

- Pagine F1-F7, widget dei pesi per blocco, coda dei job, heatmap.
- Modalità Semplice e Avanzata; scheda di spiegazione su ogni parametro (cosa fa, effetto tipico,
  quando alzarlo o abbassarlo, etichetta certo / probabile / da verificare); avvisi automatici
  dalle analisi. I testi stanno in `guide/` come dati, tradotti in italiano e inglese.
- Criterio di uscita: tutte le operazioni utilizzabili dalla GUI con spiegazioni; nessun parametro
  senza scheda; test E2E con pytest-qt.
- Stato: da iniziare.

## M5. Rifinitura e release 0.1 (Fase 5, circa 1 giorno)

- i18n italiano e inglese, preset, file recenti, packaging, `CHANGELOG.md`, licenza
  GPL-3.0-or-later (decisa il 2026-10-30) con `THIRD_PARTY_NOTICES.md` per le parti di terzi.
- Criterio di uscita: release 0.1 provata su modelli reali; mappa dei blocchi confermata o
  corretta con F7.
- Stato: da iniziare.
