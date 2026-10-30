# Milestone - Anima Merger Studio

Estratte da [PLAN.md](../PLAN.md) (sessione del 2026-10-30). Impostazione del progetto (regole
ECC, documenti, repository) approvata il 2026-10-30. Lo stesso giorno il piano è stato esteso due
volte: spiegazioni pratiche dei parametri, compatibilità tra LoRA (F6) e anteprime anticipate (F7);
poi, dopo la ricerca su app simili ([ricerca-app-simili-2026-10-30.txt](ricerca-app-simili-2026-10-30.txt),
approvata per intero), generazioni di Anima a 40 e 52 blocchi, rimappatura e conversione (F8),
rimedi ai conflitti, confronto tra epoche, griglie XYZ, Effective Block Analyzer, Libreria LoRA e
Storico. Regole di progetto in [CLAUDE.md](../CLAUDE.md). Le durate sono stime iniziali, da
rivedere dopo M0.

## M0. Ricognizione del modello (Fase 0, circa 1,5-2 giorni)

- Dump delle chiavi, delle forme e dei metadati dei file reali.
- `ArchProfile` multi-generazione in `core/arch/` (28, 40 e 52 blocchi; prefissi `net.` e
  `model.diffusion_model.`; formati kohya e PEFT; chiavi da conservare: `llm_adapter`, Semantic
  Connector), con test.
- Manifest di corrispondenza tra generazioni (28→40, 40→52, composizione 28→52) come file di
  dati: fonte e licenza da chiarire (questione aperta 7), altrimenti ricostruiti confrontando i pesi.
- Scaricare almeno un modello a 40 blocchi e uno a 52 per i test.
- Mappa dei blocchi ricavata dai dati: norma della modifica per blocco e componente su ogni LoRA,
  confronto tra gruppi (personaggi, stili, concetti, dettaglio). Serve la collezione più varia
  possibile: l'utente sta scaricando altre LoRA da Civitai, perché le sue 262 sono quasi tutte
  personaggi fatti nello stesso modo.
- Criterio di uscita: i profili riconoscono tutti i file di test (28, 40 e 52 blocchi) e mappano
  ogni chiave LoRA su una chiave del checkpoint; prima mappa dei blocchi con le differenze tra
  gruppi, scritta in `anima-format.md` con l'etichetta "probabile" finché F7 non la conferma.
- Stato: in corso.
  - Fatto il 2026-10-30: ricognizione degli header su 2 checkpoint, il text encoder e 293 LoRA
    (262 dell'utente in `~/LoRA/Anima`, 31 da Civitai); risultati e livelli di controllo in
    [anima-format.md](anima-format.md). Verificato anche che l'inferenza di sd-scripts accetta
    più LoRA e un DiT a scelta, ma ignora le LoRA PEFT. Sul disco ci sono solo modelli a 28 blocchi.
  - Fatto anche: piano, regole ECC in `.claude/rules/ecc/`, `CLAUDE.md`, `DOCS/`, repository git
    e repository GitHub privato `mliistro-beep/anima-merger-studio` (primo commit `6b280fc` su
    `main`), licenza GPL-3.0-or-later.
  - Restano: profili e manifest con test, modelli a 40 e 52 blocchi, mappa dei blocchi (dopo i
    nuovi download da Civitai).

### Componenti di M0

Suddivisione approvata il 2026-10-30. L'ossatura minima del progetto passa da M1 a M0 (M0.1),
perché i test dei profili la richiedono. In M0 non serve torch: gli header si leggono in Python
puro e la mappa dei blocchi usa numpy (bf16 convertito in fp32 con uno spostamento di bit).
I test sui file reali hanno il marker `integration` e leggono i percorsi da
`ANIMA_MERGER_TEST_MODELS`; senza la variabile vengono saltati.

Ordine: M0.1 → M0.2 → M0.3 → M0.4 → M0.5 → M0.6 → M0.8 → M0.9; M0.7 parte quando ci sono i file
a 40 e 52 blocchi. M0.8 si può iniziare con le LoRA attuali e va ripetuta dopo i nuovi download.

- [x] **M0.1 Ossatura del progetto**: `pyproject.toml`, `src/anima_merger/`, `tests/`,
  configurazione di ruff, mypy strict, bandit e pytest con copertura, `.venv` di sviluppo.
  Fatto quando: tutti i controlli di `CLAUDE.md` passano sul pacchetto vuoto.
  Completata il 2026-10-30: pacchetto `anima-merger` 0.1.0.dev0 senza dipendenze di runtime,
  `README.md`, fixture `real_models_dirs` (`ANIMA_MERGER_TEST_MODELS`) in `tests/conftest.py`,
  2 test (versione uguale in `pyproject.toml`, `__version__` e metadati installati), copertura
  100%; ruff 0.17.1, mypy strict, bandit e pip-audit puliti. Python 3.14.4.
- [x] **M0.2 Lettore degli header safetensors** (`core/io.py`, parte header): header, metadati,
  dtype e forme senza caricare i pesi; rifiuto dei file malformati o con header enorme (input non
  fidato). Fatto quando: test su file validi, troncati, con JSON non valido o header gigante.
  Agenti: `ecc:tdd-guide`, poi `ecc:security-reviewer`.
  Completata il 2026-10-30. `read_header()` in Python puro, strutture immutabili, ogni errore è
  `SafetensorsHeaderError` (OSError solo per file mancanti o permessi). Limiti: header 16 MiB,
  200.000 tensori, rank 8, dimensioni fino a 2**63-1, letterali numerici corti; aperto solo un
  file regolare (FIFO e dispositivi rifiutati senza bloccarsi); nomi dei tensori solo testo
  stampabile; messaggi d'errore sempre brevi. Prima review di sicurezza FAIL (2 HIGH: CPU
  bloccata da forme enormi, eccezioni non tipizzate), corretta; seconda review PASS, con i punti
  minori corretti. 179 test, copertura 100% di `io.py`; integrazione su 298 file reali (LoRA,
  checkpoint di Krita, Anima-2.9B). Rimandati: normalizzazione Unicode dei nomi (milestone di
  confronto tra file) e visualizzazione sicura dei metadati (M4).
- [x] **M0.3 Generatore di modelli sintetici** (fixture): disposizione reale delle chiavi con
  tensori minuscoli; checkpoint a 28, 40 e 52 blocchi con i due prefissi; LoRA kohya e PEFT, con e
  senza adaLN, con text encoder. Fatto quando: i file generati vengono letti da M0.2.
  Agente: `ecc:tdd-guide`.
  Stato al 2026-10-30: implementata in `tests/synthetic/` (layout e writer per checkpoint 28/40/52
  e LoRA kohya/PEFT, dimensioni `TINY_DIMS` e `REAL_DIMS`, valori deterministici da seed); con le
  dimensioni reali le chiavi e le forme coincidono con i file veri (checkpoint 28 `net.` e
  `model.diffusion_model.`, 40 `net.`; LoRA kohya 280, 448, con text encoder; PEFT 448). Il
  layout a 52 blocchi è provvisorio (M0.7). Review `ecc:python-reviewer`: WARNING, 6 punti MEDIUM
  da correggere prima della M0.4 (integrazione che salta in silenzio, copertura parziale delle
  generazioni, generazione dedotta dal numero di blocchi, test di codifica BF16/F16 deboli, opzioni
  come stringhe libere, rank uguale ad adaLN nelle dimensioni ridotte).
  Completata il 2026-10-30 dopo le correzioni (seconda review PASS). Il layout a 52 blocchi è
  confermato sull'header reale di Anima-3.8B (1168 tensori), non più provvisorio. L'integrazione
  confronta tutti i checkpoint reali, con l'insieme esatto {28 `net.`, 28 `model.diffusion_model.`,
  40 `net.`, 52 `net.`}, e 289 LoRA reali con il proprio rank e dtype; se manca un tipo di file
  fallisce invece di saltare; i file vengono classificati dall'header (`tests/real_files.py`) e i
  download parziali (`.part`) non vengono mai letti. `pos_embedder` esplicito, tipi `Literal`,
  layout in sola lettura, test di codifica con valori scelti a mano. 304 test.
  Scoperta: i metadati di Anima-3.8B contengono il manifest 40→52 (posizioni di inserimento
  `[3, 7, …, 47]` e blocco di origine di ogni blocco nuovo), e indicano che è costruito su
  Anima-2.9B preview v1 addestrando solo i blocchi inseriti.
- [x] **M0.4 Profilo Anima a 28 blocchi** (`core/arch/`): riconoscimento, numero di blocchi letto
  dal file, `block_of`, ordine dei blocchi, chiavi da conservare (`llm_adapter`), due prefissi.
  Fatto quando: test sintetici; il test di integrazione riconosce i 4 checkpoint reali.
  Agente: `ecc:tdd-guide`.
  Completata il 2026-10-30. `detect_anima(header)` riconosce Anima dalla chiave dell'`llm_adapter`,
  ricava prefisso, generazione e blocchi, controlla prefisso unico, blocchi senza buchi, insieme
  delle chiavi e forme (dimensioni ricavate dal file, tutte positive), e classifica ogni chiave
  (gruppo, blocco, componente, tipo). Tabella delle generazioni come dati: 28 supportato; 40 e 52
  riconosciuti e rifiutati come "non ancora supportati" (M0.7 li abilita cambiando i dati, già
  provato sui file reali); variante "Semantic Connector" del 52 (gruppo opaco `anima_v2_connector`,
  conservato e mai mescolato). Sette classi di errore, ognuna con problema e cosa fare. File reali:
  base e aesthetic riconosciuti; 2.9B, 3.8B e 3.8B v1.1 rifiutati con il messaggio giusto; Flux e
  Z-Image "non è Anima"; 293 LoRA "è una LoRA". Review `ecc:python-reviewer` PASS, con i punti
  MEDIUM e LOW corretti (prefissi misti segnalati correttamente, dimensioni a zero rifiutate,
  indicazione del tensore da cui sono ricavate le dimensioni). 420 test, copertura 100%.
- [x] **M0.5 Mappa delle chiavi LoRA**: chiave kohya, PEFT o text encoder → chiave del checkpoint;
  alpha da tensore o pari al rank (regola di ComfyUI). Fatto quando: ogni chiave delle 293 LoRA
  reali trova la sua chiave nel checkpoint (test di integrazione). Agenti: `ecc:tdd-guide`,
  `ecc:python-reviewer`.
  Completata il 2026-10-30. Tabella dei target LoRA nei profili (`core/arch/lora_names.py`): 448
  moduli verificati del DiT a 28 blocchi più 67 non verificati (`llm_adapter`, embedder,
  `final_layer`); nomi kohya costruiti come sd-scripts e cercati in tabella, mai interpretati.
  Layout del Qwen3 0.6B (`core/arch/text_encoder.py`, 310 tensori, 196 target `lora_te_`), uguale
  al file reale. `parse_lora` (`core/lora_format/`): formato, coppie down/up, rank, forme
  confrontate con il profilo ricavando le dimensioni dalla LoRA, alpha letto con un'unica apertura
  del file (`core/io_tensor.py`), parte text encoder separata, `ss_network_alpha` solo informativo
  con avviso quando non coincide. Sette errori tipizzati, ognuno con problema e cosa fare.
  Decisione dell'utente: la forza segue ComfyUI (alpha del tensore anche se 0, senza tensore forza
  1, metadati ignorati), così merge e bake corrispondono a Krita; due LoRA PEFT reali hanno metadati
  con forza 0,5 ma vengono applicate a 1. File reali: 293 LoRA lette senza errori (kohya 281
  standard, 6 con adaLN, 1 con text encoder; PEFT 5 con adaLN), forme uguali ai due checkpoint e
  al Qwen3. Review `ecc:python-reviewer` (nessun CRITICAL/HIGH) e `ecc:security-reviewer` (PASS):
  corretti tutti i punti MEDIUM e LOW; seconda review Python PASS, con i cinque LOW corretti
  (DoRA PEFT e LoCon riconosciute come tipi non supportati, errore `FileChanged` se il file cambia
  durante la lettura). Margine del rank nel test di M0.2 portato a +2 dimensioni (un text encoder
  VL ha convoluzioni 3D). 615 test unitari e 26 di integrazione, copertura 100%.
- [ ] **M0.6 Comando `anima-merger inspect`**: censimento di una cartella (una riga per file,
  export CSV) costruito su M0.2–M0.5, al posto dello script provvisorio. Fatto quando: riproduce il
  censimento del 2026-10-30 (293 file, stessi gruppi). Agente: `ecc:tdd-guide`.
- [ ] **M0.7 Profili a 40 e 52 blocchi e manifest**: profili, manifest come file di dati,
  composizione 28→52; fonte e licenza dei manifest (questione aperta 7 di `PLAN.md`) o
  ricostruzione dai pesi. Richiede un modello a 40 e uno a 52 blocchi (chi li scarica: da
  decidere). Fatto quando: i profili riconoscono i file reali; 28→40→52 uguale a 28→52.
  Agenti: `ecc:architect` per la scelta sui manifest, `ecc:tdd-guide`.
- [ ] **M0.8 Mappa dei blocchi**: norma della modifica per blocco e componente per ogni LoRA,
  confronto tra gruppi, dati in CSV, sezione in `anima-format.md` con etichetta "probabile".
  Fatto quando: prima mappa scritta, con le differenze tra gruppi e i loro limiti.
  Agente: `ecc:python-reviewer`.
- [ ] **M0.9 Chiusura**: review finale, `DOCS/CODEMAPS` (`/update-codemaps`), milestone
  aggiornate. Fatto quando: review senza problemi CRITICAL o HIGH.
  Agenti: `ecc:code-reviewer`, `ecc:doc-updater`.

## Spiegazioni per l'utente (da scrivere in `guide/`)

Regola di progetto (`CLAUDE.md`, sezione 4): ogni funzione, opzione, limite, avviso ed errore che
l'utente può incontrare va spiegato in modo pratico. Qui si annota quello che ogni componente lascia
da spiegare, finché i testi non vengono scritti in `guide/` (M4). Una voce si spunta quando il
testo esiste in italiano e in inglese.

- [ ] **M0.2, file non leggibili**: cosa significa quando un file viene rifiutato (non è un
  safetensors valido, è troncato o corrotto, ha un header troppo grande, non è un file normale,
  contiene nomi di tensori non sicuri) e cosa fare (riscaricarlo, controllare la fonte, segnalarlo
  all'autore). I messaggi tecnici di `SafetensorsHeaderError` vanno tradotti in testo comprensibile.
- [ ] **M0.2, limiti**: perché esistono i limiti di sicurezza (header 16 MiB, 200.000 tensori,
  rank 8) e che i modelli normali ne restano molto lontani.
- [ ] **M0.2, metadati**: che i metadati sono testo scritto da chi ha creato il file, mostrato così
  com'è, e non vanno presi come informazioni verificate.
- [ ] **M0.4, generazioni di Anima**: Anima esiste con 28 blocchi (Anima 2B: base, aesthetic,
  turbo), 40 (Anima-2.9B) e 52 (Anima-3.8B); il numero di blocchi si legge dal file, non dal nome;
  generazioni diverse non si mescolano alla cieca. Etichetta: certo per 28/40/52; "probabile" il
  legame tra le versioni (il 52 costruito sul 40).
- [ ] **M0.4, blocchi e componenti**: il modello è una pila di blocchi più parti fisse
  (x_embedder, t_embedder, llm_adapter, final_layer); ogni blocco ha self_attn, cross_attn
  (attenzione al testo), MLP e modulazioni adaLN; ordine dei cursori: x_embedder, t_embedder,
  llm_adapter, blocchi 0..N-1, final_layer. Effetto di ciascuno sull'immagine: "da verificare su
  Anima" finché la mappa dei blocchi (M0.8) e F7 non lo confermano.
- [ ] **M0.4, 40 e 52 blocchi non ancora supportati**: il file è riconosciuto come Anima, ma
  profili e corrispondenze tra generazioni arrivano con M0.7; per ora usare un checkpoint a 28
  blocchi (base o aesthetic). Il testo si aggiorna quando M0.7 li abilita.
- [ ] **M0.4, cosa fare per ogni errore di riconoscimento**: "non è un checkpoint Anima" (Flux,
  Z-Image, SDXL, Cosmos senza llm_adapter) → scegliere un checkpoint Anima; "è una LoRA" → aprirla
  nelle pagine LoRA; "prefissi diversi" → file danneggiato o assemblato a mano, riscaricarlo o
  risalvarlo; "incompleto o alterato" (tensori mancanti o in più, blocchi con buchi) → riscaricarlo
  o usare l'originale se è stato convertito; "forme incoerenti" → file corrotto o variante non
  supportata; "numero di blocchi sconosciuto" → file troncato o variante non conosciuta;
  "dimensione uguale a 0" → un modello Anima ha tutte le dimensioni almeno 1, riscaricare il file;
  "molti tensori non tornano" → il messaggio indica il tensore da cui sono state lette le
  dimensioni (per esempio x_embedder): se è quello sbagliato controllare prima quello, altrimenti
  riscaricare; "prefissi diversi" anche quando solo una parte dei blocchi usa l'altro prefisso.
- [ ] **M0.4, prefissi `net.` e `model.diffusion_model.`**: due modi di scrivere gli stessi nomi;
  vanno bene entrambi, ma uno solo per file; il prefisso di uscita è una scelta di formato
  (default `net.`).
- [ ] **M0.4, chiavi sempre conservate**: `llm_adapter` (ComfyUI riconosce Anima da quelle chiavi,
  senza il file non si apre) e `pos_embedder` (solo 40 e 52 blocchi: tabelle di posizione, si
  copiano e non si mescolano). Etichetta: certo.
- [ ] **M0.4, Semantic Connector (Anima-3.8B v1.1)**: cos'è (un modulo in più, 190 tensori,
  che collega il modello al text encoder Qwen3.5 4B e lavora a ogni passo di generazione), perché
  non si mescola né si rimappa (non ha corrispondenti negli altri modelli), cosa serve per usarlo
  (Qwen3.5 4B e nodi dedicati; quasi certamente non funziona in Krita). Etichetta: certo per la
  struttura, "probabile" per la compatibilità con Krita.
- [ ] **M0.4, dtype**: il programma non lo impone (i file reali sono BF16, alcuni file di comunità
  mescolano F32 nelle normalizzazioni); viene solo riportato; la precisione di uscita è una scelta
  dell'utente.
- [ ] **M0.5, formati di LoRA**: kohya (sd-scripts, nomi `lora_unet_...`) e PEFT (ai-toolkit, nomi
  `diffusion_model....`) contengono la stessa cosa scritta in due modi; il programma li legge
  entrambi e li tratta allo stesso modo. Etichetta: certo.
- [ ] **M0.5, alpha e forza effettiva**: la forza di una LoRA è alpha / rank (per esempio rank 32
  e alpha 16 danno 0,5) moltiplicata per il peso scelto dall'utente. Il programma fa come ComfyUI
  (e quindi Krita), così il risultato di un merge o di un bake è quello che si vede lì: se il file
  ha il tensore alpha si usa quello (anche 0, che vuol dire forza 0); se non ce l'ha la forza è 1.
  Il valore `ss_network_alpha` nei metadati non cambia nulla, ma quando dice una forza diversa la
  UI lo segnala ("lo strumento di addestramento ha scritto alpha X, i loader applicano Y": la LoRA
  potrebbe sembrare più forte di come era in addestramento; abbassare il peso se serve). Mostrare
  da dove viene l'alpha. Etichetta: certo (codice di ComfyUI letto); "probabile" che la forza
  dell'addestramento sia quella dei metadati.
- [ ] **M0.5, set di moduli**: quasi tutte le LoRA toccano solo attenzione e MLP (10 moduli per
  blocco); alcune anche le modulazioni adaLN (16 per blocco). Sulle prime i cursori adaLN non hanno
  effetto e la UI li disattiva. Etichetta: certo.
- [ ] **M0.5, parte text encoder**: alcune LoRA modificano anche il Qwen3 (moduli `lora_te_...`);
  quella parte non può entrare nel checkpoint del DiT: si può cuocere in una copia del Qwen3,
  scartare con un avviso o salvare a parte. Non è verificato che ComfyUI e Krita la applichino per
  Anima (lo script di inferenza di sd-scripts la ignora). Etichetta: certo per la struttura,
  "da verificare su Anima" per i loader.
- [ ] **M0.5, cosa fare per ogni errore di lettura di una LoRA**: "chiavi che non corrispondono"
  → la LoRA non è per Anima (Flux, SDXL...) o per un altro text encoder: usarne una fatta per
  Anima; "fatta per una generazione più grande" (blocchi oltre il 27) → serve un checkpoint della
  stessa generazione, la rimappatura arriva con F8; "tipo non supportato" (LoHa, LoKr, DoRA, OFT,
  differenze piene) → per ora solo LoRA semplici; "formati misti" e "modulo incompleto" → file
  danneggiato o modificato a mano, riscaricarlo o usarlo come l'ha salvato lo strumento di
  addestramento; "forme incoerenti" → file danneggiato o per un altro modello; "alpha non valido"
  (negativo, non numerico, illeggibile) → riscaricare il file o correggere l'alpha nei metadati.

## M1. Core e CLI (Fase 1, circa 2-3 giorni)

- Dipendenze aggiunte all'ossatura di M0.1: torch, PySide6, pytest-qt (e quanto serve al core).
- `core/io.py`, `core/lora_format.py` (kohya e PEFT, conversione nei due sensi),
  `core/precision.py` (lettura di modelli quantizzati in precisione piena, salvataggio fp8
  facoltativo), `core/remap.py` (F8), `core/safety.py`, `core/weights.py`.
- `core/methods.py`: weighted sum, add difference, SLERP, Model Stock, cosine.
- `core/merge_ckpt.py` (F1), anche tra generazioni diverse; ricette nei metadati; `cli.py`.
- `core/analyze.py` (F5 su checkpoint): metadati, generazione rilevata e struttura; confronto tra
  due modelli con differenza per blocco (norma L2 di delta, similarità coseno); controlli di
  integrità (NaN/Inf, tensori a zero, dtype incoerenti); export JSON/CSV.
- Criterio di uscita: merge per blocco e conversioni da CLI; test numerici (peso 0 = A, peso 1 =
  B) su modelli sintetici; rimappatura 28→40→52 uguale a 28→52 e rimappatura all'indietro
  rifiutata; PEFT → kohya → PEFT identico; il confronto trova i blocchi modificati in un modello
  sintetico e l'integrità segnala NaN e tensori a zero inseriti apposta; ogni combinazione
  incompatibile nota viene rifiutata con il suo messaggio; copertura >= 80%.
- Stato: da iniziare.

## M2. LoRA e compatibilità (Fase 2, circa 3-4 giorni)

- `core/lora_apply.py` (F2, forze anche negative), `core/lora_merge.py` (F3: merge, sottrazione,
  resize a rank fisso o dinamico con `sv_ratio`, `sv_cumulative`, `sv_fro`, `sv_knee`; opzioni per
  i metadati), `core/lora_extract.py` (F4).
- Analisi LoRA (F5): rank/alpha per modulo, norma effettiva per blocco (dati della heatmap), tag
  di training e trigger word.
- `core/compat.py` (F6): similarità coseno delle modifiche per modulo, sovrapposizione dei
  sottospazi, norma rispetto al peso originale, peso su `k`/`v` della cross-attention e su
  adaLN; semaforo e suggerimenti; confronto tra le epoche di una LoRA.
- `core/compat_fix.py` (F6): ortogonalizzazione Gram-Schmidt e proiezione nel null space (NP-LoRA).
- Criterio di uscita: estrazione e poi applicazione al rank pieno restituiscono il modello di
  partenza entro una tolleranza; resize al rank pieno ≈ identità; F6 classifica correttamente LoRA
  sintetiche costruite con conflitti noti (stessa direzione, opposte, ortogonali); i rimedi
  riducono il conflitto misurato; il confronto tra epoche ordina correttamente epoche sintetiche
  con norma crescente.
- Stato: da iniziare.

## M3. Runtime e anteprime (Fase 3, circa 3-4 giorni)

- `launcher.py`, `bootstrap/plan.py` (planner puro), `bootstrap/runner.py`, finestra di setup.
- F7 dal codice di Anima LoRA Studio, copiato e adattato con i suoi test: `generate.py`,
  `profile_choice.py`, `samplers.py`, profili VRAM, comando di inferenza, sd-scripts a un commit
  fissato, modelli collegati con verifica SHA-256.
- Estensioni: più LoRA per immagine, DiT a scelta, conversione automatica delle LoRA PEFT,
  generazioni a 40 e 52 blocchi se l'inferenza le supporta (questione aperta 8).
- Merge temporaneo + genera subito: scegliere tra file temporaneo e merge applicato al momento,
  misurando tempi e memoria.
- Griglie XYZ su qualsiasi parametro, con coda; Effective Block Analyzer (un blocco alla volta,
  immagine delle differenze); esplorazione casuale con seed; parametri e ricetta nei metadati PNG.
- Criterio di uscita: installazione pulita e ripresa corretta dopo un'interruzione; griglia XYZ
  reale con 2 LoRA e un merge temporaneo; Effective Block Analyzer reale su una LoRA (test
  manuali con limite di memoria).
- Stato: da iniziare.

## M4. GUI e guida (Fase 4, circa 4-5 giorni)

- Pagine F1-F8, Libreria LoRA, Storico, widget dei pesi per blocco (28, 40 o 52), coda dei job,
  heatmap, griglie di immagini.
- Libreria LoRA: nome reale, trigger word, tag, anteprime, ricerca e filtri, tipo, generazione e
  formato; ricerca su Civitai per hash solo se l'utente la attiva (questione aperta 9).
- Storico: ricerca, richiamo delle impostazioni anche da un'immagine generata, import di ricette
  di altri strumenti dove il formato lo permette.
- Modalità Semplice e Avanzata; scheda di spiegazione su ogni parametro (cosa fa, effetto tipico,
  quando alzarlo o abbassarlo, etichetta certo / probabile / da verificare); avvisi automatici
  dalle analisi e dai controlli di sicurezza. I testi stanno in `guide/` come dati, tradotti in
  italiano e inglese.
- Criterio di uscita: tutte le operazioni utilizzabili dalla GUI con spiegazioni; nessun parametro
  senza scheda; test E2E con pytest-qt.
- Stato: da iniziare.

## M5. Rifinitura e release 0.1 (Fase 5, circa 1-2 giorni)

- i18n italiano e inglese, preset, file recenti, packaging, `CHANGELOG.md`, licenza
  GPL-3.0-or-later (decisa il 2026-10-30) con `THIRD_PARTY_NOTICES.md` per le parti di terzi.
- Criterio di uscita: release 0.1 provata su modelli reali delle tre generazioni; mappa dei
  blocchi confermata o corretta con l'Effective Block Analyzer.
- Stato: da iniziare.

## Dopo la 0.1

- TIES, DARE, DELLA, train difference.
- Ottimizzazione automatica dei pesi per blocco (bayesiana, con punteggio estetico).
- LoRA attiva solo per una parte degli step (richiede di estendere l'inferenza).
- "Adjust" di dettaglio, contrasto e colore, da ricercare con la mappa dei blocchi.
