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
- Stato: completata il 2026-11-01 (dettagli nelle voci M0.1-M0.9).
  - Fatto il 2026-10-30: ricognizione degli header su 2 checkpoint, il text encoder e 293 LoRA
    (262 dell'utente in `~/LoRA/Anima`, 31 da Civitai); risultati e livelli di controllo in
    [anima-format.md](anima-format.md). Verificato anche che l'inferenza di sd-scripts accetta
    più LoRA e un DiT a scelta, ma ignora le LoRA PEFT. Sul disco ci sono solo modelli a 28 blocchi.
  - Fatto anche: piano, regole ECC in `.claude/rules/ecc/`, `CLAUDE.md`, `DOCS/`, repository git
    e repository GitHub privato `mliistro-beep/anima-merger-studio` (primo commit `6b280fc` su
    `main`), licenza GPL-3.0-or-later.
  - Poi fatti anche: profili e manifest con test, modelli a 40 e 52 blocchi scaricati in
    `~/Modelli/Anima/` (M0.7), mappa dei blocchi sulla collezione completa (M0.8).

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
- [x] **M0.6 Comando `anima-merger inspect`**: censimento di una cartella (una riga per file,
  export CSV) costruito su M0.2–M0.5, al posto dello script provvisorio. Fatto quando: riproduce il
  censimento del 2026-10-30 (293 file, stessi gruppi). Agente: `ecc:tdd-guide`.
  Completata il 2026-10-31, in cinque parti (a: analisi; b: CSV; c: comando; d: test sui file
  reali; e: review). `core/inspect/`: `inspect_file` e `inspect_paths(paths, *, recursive,
  progress, cancel, on_report)` (ogni scheda anche man mano, per la futura GUI), otto tipi di file
  (checkpoint, LoRA, text encoder, generazione non supportata, non Anima, LoRA rifiutata,
  checkpoint rifiutato, illeggibile) e un gruppo per i riepiloghi; mai fermarsi a un errore; link
  a cartelle non seguiti, link a file contati una volta; `.ckpt/.pt/.pth/.bin` elencati e mai
  aperti; estensioni senza distinzione di maiuscole. LoRA di altri modelli (anche LoHa/LoKr)
  riconosciute contando i moduli Anima (zero = non Anima); LoRA per più di 28 blocchi come
  generazione non supportata (`unsupported-lora-<n>`); generazione delle LoRA presa dai profili
  (`lora_generation`), non scritta nel codice. Text encoder Qwen3 0.6B riconosciuto da chiavi e
  forme (`text_encoder_matches`). `core/jobs.py` (avanzamento, annullamento). CSV: 24 colonne
  fisse, UTF-8, punto decimale, apostrofo davanti alle celle che sembrano formule, nomi non UTF-8
  con `\xNN`; scritto in un file temporaneo nascosto unico e pubblicato senza sovrascrivere
  (`os.link`) se non richiesto; destinazione controllata prima della lettura
  (`check_csv_destination`). CLI con argparse (`cli.py`, `cli_format.py`, `python -m
  anima_merger`): righe allineate, messaggio sotto ogni file problematico, avvisi sull'alpha,
  riepilogo per gruppo e tipo, caratteri di controllo neutralizzati, avanzamento solo su
  terminale, codici d'uscita 0/1/2/130/141. Review `ecc:python-reviewer` (un HIGH: nome non UTF-8
  che faceva fallire il CSV) e `ecc:security-reviewer` (PASS con lo stesso punto come MEDIUM):
  corretti tutti i punti approvati; lasciati di proposito l'eco degli argomenti sbagliati di
  argparse e i caratteri invisibili non di controllo. Prova d'uscita sui file reali (311 file, 43
  link a cartelle saltati): kohya 289 (le 281 del censimento più 8 aggiunte il 2026-10-31), kohya
  con adaLN 6, kohya con text encoder 1, PEFT con adaLN 5, checkpoint a 28 blocchi 2 (base,
  aesthetic), Qwen3 0.6B 1, non supportati 3 (2.9B a 40, 3.8B e 3.8B v1.1 a 52), non Anima 4
  (Flux Kontext, Z-Image, clip_l, Qwen3-VL 4B); avviso sull'alpha sulle 2 LoRA PEFT attese. 886
  test unitari e 38 di integrazione (`test_inspect_real.py` confronta ogni file con la
  classificazione indipendente, senza conteggi fissi), copertura 100%.
- [x] **M0.7 Profili a 40 e 52 blocchi e manifest**: profili, manifest come file di dati,
  composizione 28→52; fonte e licenza dei manifest (questione aperta 7 di `PLAN.md`) o
  ricostruzione dai pesi. Richiede un modello a 40 e uno a 52 blocchi (chi li scarica: da
  decidere). Fatto quando: i profili riconoscono i file reali; 28→40→52 uguale a 28→52.
  Agenti: `ecc:tdd-guide`, `ecc:python-reviewer` (`ecc:architect` saltato su decisione dell'utente:
  con entrambe le fonti in mano la scelta era semplice).
  Completata il 2026-11-01. Scelte dell'utente: supporto pieno ai tre modelli, v1.1 compreso, con
  avviso sul Semantic Connector; manifest nostri con solo i numeri, senza `zeroed_tensors`, licenza
  da riguardare prima di una pubblicazione; `blockmap` resta a 28 blocchi. La rimappatura dei file
  resta a F8. File: `core/arch/manifest.py`, `manifest_files.py`, `manifests/*.json`.
  Confronto sui pesi di ogni tensore (script fuori repo, risultati in
  `~/.cache/anima-merger-dev/m07-weights/`, 165 s, picco 1,3 GB): base → 2.9B 28 blocchi su 28
  identici al byte, ma 76 tensori su 118 di `llm_adapter` diversi; 2.9B → 3.8B tutto identico;
  3.8B → v1.1 35 blocchi su 52 cambiati (18 dei 28 originali). Manifest quindi certi; effetto sulle
  LoRA rimappate da verificare sulle immagini. Dettagli in `anima-format.md`.
  Review `ecc:python-reviewer`: nessun CRITICAL o HIGH, 6 MEDIUM corretti su decisione dell'utente
  (validazione di `BlockManifest`, generazione di una LoRA come limite minimo con `min_blocks` e
  `min_generation`, avviso in `blockmap`, LoRA senza blocchi senza generazione, messaggio oltre il
  blocco 51, righe scoperte) e il LOW sul controllo del pacchetto. I gruppi `unsupported-lora-40` e
  `-52` diventano `kohya-40` e simili: si può, perché non c'è ancora stato un rilascio.
  **Per F8**: la generazione di partenza di una LoRA non si legge dal file (`ss_base_model_version`
  vale `anima` in 304 file su 306 e manca negli altri 2), quindi va chiesta all'utente.
  1343 test unitari, copertura 100%; integrazione 45 test. `inspect` riconosce i tre modelli reali;
  `blockmap` su 306 LoRA dà tabelle identiche al byte a quelle di M0.8e (228 s, picco 283 MB).
- [x] **M0.8 Mappa dei blocchi**: norma della modifica per blocco e componente per ogni LoRA,
  confronto tra gruppi, dati in CSV, sezione in `anima-format.md` con etichetta "probabile".
  Fatto quando: prima mappa scritta, con le differenze tra gruppi e i loro limiti.
  Agente: `ecc:python-reviewer`.
  Decisioni del 2026-10-31 (dopo una ricerca: ComfyUI, kohya sd-scripts, lora-inspector, sd-mecha
  e il nodo NKD LoRA Control usano torch, e NKD misura proprio la norma di Frobenius della
  modifica per blocco; nessuno ha pubblicato una mappa per un DiT come Anima):
  - torch diventa dipendenza di runtime (era già previsto nel venv dell'app, anche senza
    anteprime); numpy scartato perché non ha il BF16. Per leggere i tensori non serve la
    libreria `safetensors`: si riusa il nostro lettore (header già validato, file aperto senza
    mmap, controllo che il file non sia cambiato) e torch converte i byte; la libreria si
    rivaluta per la scrittura (M1).
  - I tipi delle LoRA (character, style, concept, detail, other) vengono da un file CSV di
    etichette `path,type,note` fuori dal repository (`~/.cache/anima-merger-dev/lora-labels.csv`),
    scritto insieme all'utente cartella per cartella; la riga di una cartella vale per tutti i
    file sotto. Le cartelle con `@` sono stili di un artista (`style`, nota `artist`); la nota per
    ora è ignorata e passerà alla Libreria LoRA (M4). Tipi di 301 LoRA: 42 cartelle character,
    21 style (8 artist), 2 concept, 2 detail, 1 other.
  - [x] **M0.8a** torch nelle dipendenze, lettura di un tensore alla volta in fp32.
    Agenti: `ecc:tdd-guide`, poi `ecc:security-reviewer`.
    Completata il 2026-10-31: dipendenze `torch>=2.9` e `numpy>=2.3.2` (senza numpy torch avvisa
    a ogni import); nel venv di sviluppo torch 2.15.0 CPU e setuptools aggiornato (quello
    dell'indice CPU ha avvisi noti). `core/io_tensor_data.py`: `open_tensors(header)` apre il file
    una volta, senza mmap, con il controllo di file cambiato; `read(key)` restituisce un tensore
    fp32 nuovo da F32/F16/BF16/F64, rifiuta altri dtype, NaN e infiniti, tensori oltre 256 MiB
    (il più grande reale è 132 MB in fp32; picco massimo 896 MiB), e trasforma la memoria
    insufficiente in `TensorReadError`. Limite documentato: un file sostituito con uno della
    stessa dimensione e un header della stessa lunghezza non viene rilevato (solo valori
    sbagliati). Review di sicurezza PASS (0 CRITICAL/HIGH), 2 MEDIUM e 3 LOW corretti, il LOW sulla
    maschera del controllo dei valori lasciato di proposito. Regola ruff TID251 che vieta
    `pickle`, `torch.load`, `torch.jit.load` e `torch.serialization`. 946 test unitari, copertura
    100%; integrazione 41 test sui file reali (3 nuovi: ogni tensore di una LoRA kohya, kohya con
    adaLN e PEFT) sotto limite di memoria 8 GB.
  - [x] **M0.8b** norma della modifica per modulo, somma per blocco e componente, quote.
    Completata il 2026-10-31: pacchetto `core/blockmap/` (7 file, 539 righe). `delta_energy`
    calcola `‖scale · up @ down‖²` in float64 con le matrici rank × rank; `LoraBlockMap` somma per
    energia (caselle blocco × componente più caselle extra per i moduli fuori dai blocchi; quote
    sul totale del DiT, il text encoder a parte); `lora_block_map` per un file, `block_map_paths`
    per le cartelle, con i file non mappabili saltati con il motivo. 1010 test unitari, copertura
    100%; integrazione 42 test. Giro reale: 301 LoRA mappate, 10 file saltati con il motivo giusto
    (3 non LoRA, 4 non Anima, 3 a 40/52 blocchi), circa 0,5 s per file, meno di 300 MB.
    Prima anteprima (non conclusiva: personaggi tutti dello stesso trainer, epoche contate come
    file separati): personaggi con quota MLP più alta (44% contro 38-39% degli stili) e picco nei
    blocchi 15-17; stili più distribuiti sui blocchi.
  - [x] **M0.8c** file delle etichette, gruppi, confronto, CSV dei risultati.
    Completata il 2026-10-31. Scelte dell'utente: l'unità statistica è la cartella (media delle
    epoche casella per casella; una cartella con file di due tipi conta come due unità); gruppi
    per tipo e automatici (formato con le parti presenti, rank massimo) con n, media, mediana,
    p25 e p75 (interpolazione lineare come numpy); la nota artist solo nel CSV per file;
    validazione del file etichette con pydantic (dipendenza `pydantic>=2.14`, plugin mypy);
    file info JSON per la riproducibilità, hash SHA-256 dei LoRA facoltativi.
    File: `core/safe_write.py` (scrittura sicura comune, usata ora anche dal CSV di M0.6, i cui
    test passano senza modifiche), `core/blockmap/labels.py`, `groups.py`, `csv_out.py`,
    `info_out.py`, `hashing.py`; `LoraBlockMap` ha in più `rank_min`, `rank_max` ed `epoch` (da
    `ss_epoch`, vuota se non è un intero valido). Il file etichette: limite 1 MiB e 10.000 righe,
    tipi esatti (minuscoli), percorsi assoluti, niente doppioni né caratteri di controllo, errori
    con il numero di riga; un LoRA prende l'etichetta della cartella elencata più vicina sopra di
    lui. Non si sovrascrivono mai i LoRA né il file etichette, nemmeno tramite link.
    1106 test unitari, copertura 100%; integrazione 43 test (nuovo: il file etichette reale è
    valido e copre ogni LoRA). Giro reale sotto limite di 8 GB: 301 LoRA mappate in 156 s, hash
    in 64 s, picco 290 MB; 72 unità (46 character, 21 style, 2 concept, 2 detail, 1 other).
    Quote mediane per componente: character self 30% cross 26% MLP 44% adaLN 0% (intervallo
    p25-p75 stretto: stesso trainer); style 29/28/39/0 (p75 adaLN 17%); detail con adaLN al 26%.
  - [x] **M0.8d** comando `anima-merger blockmap`.
    Completata il 2026-11-01. Scelte dell'utente: `--out DIR` con nomi fissi (`files.csv`,
    `groups.csv`, `skipped.csv` e per ultimo `info.json`, la cui presenza indica un set completo);
    la cartella deve esistere e non c'è `--overwrite`, così non nasce un set misto di vecchi e
    nuovi risultati; riassunto a una riga per gruppo con le mediane e i 3 blocchi più forti; in
    `info.json` anche `recursive` e i conteggi di link saltati, file ignorati e cartelle
    illeggibili; se non si mappa nessuna LoRA, uscita 0 con riga esplicita e tabelle scritte.
    File: `cli_blockmap.py`, `cli_blockmap_format.py`; `cli.py` importa la parte con torch solo
    per questo comando (`--help` resta a 0,05 s e 22 MB, con un test che lo controlla).
    1167 test unitari, copertura 100%; integrazione 43 test. Giro reale sotto limite di 8 GB:
    306 LoRA, 73 unità, 0 saltate, 239 s con gli hash, picco 282 MB. Le righe dei 301 LoRA già
    presenti in M0.8c sono identiche, hash inclusi; le differenze vengono dai 5 file nuovi di
    `personaggio_b_Anima_Test1`, poi etichettata `character` (persona reale, LoRA da foto).
    I 44 link saltati puntano a cartelle già lette direttamente. L'uscita 141 è provata solo dai
    test unitari. Review rimandata a M0.8e su decisione dell'utente.
  - [x] **M0.8e** prova reale con limite di memoria, sezione in `anima-format.md`, spiegazioni,
    review `ecc:python-reviewer` ed `ecc:security-reviewer`.
    Completata il 2026-11-01. Review: nessun CRITICAL, 3 HIGH e 5 MEDIUM dalla review Python,
    1 MEDIUM e 4 LOW dalla review di sicurezza; la matematica dell'energia è risultata corretta.
    Ripetuti da noi su file sintetici il traceback con terminale non UTF-8, il giro perso per un
    nome con byte non UTF-8 e il processo ucciso con rank enorme (rank 8192 = 2,2 GB; rank 16384
    con limite di 1 GB = uscita 137). Corretti su decisione dell'utente: escape dei caratteri non
    stampabili sul terminale e nelle tabelle (`core/escape.py`), riassunto stampato prima delle
    scritture, limite `MAX_LORA_RANK = 4096` (vale anche per `inspect`) e memoria esaurita trattata
    come file danneggiato, conteggio delle etichette usate, gruppo `rank` sul solo DiT (nuova
    colonna `dit_rank_max` in `files.csv`), "top blocks" senza blocchi a zero, apostrofo davanti
    alle note che sembrano formule, `input_folders` diventa `inputs`, escape dei caratteri
    invisibili, test con valori casuali contro il prodotto completo `up @ down`.
    Lasciati di proposito: hash in una seconda lettura e giro fermato se un file sparisce durante
    gli hash (limiti documentati in `anima-format.md`), percorsi completi nelle tabelle, altri LOW
    con effetti trascurabili.
    1232 test unitari, copertura 100%; integrazione 43 test. Giro finale sotto limite di 8 GB:
    306 LoRA, 73 unità, 0 saltate, 220 s con gli hash, picco 283 MB, output in
    `~/.cache/anima-merger-dev/m08e-final/` con il file etichette usato. Rispetto al giro prima
    delle correzioni, righe per file e gruppi identici; `dit_rank_max` coincide con `rank_max` su
    tutti i file reali. Risultati e limiti in `anima-format.md`, sezione "Block map of LoRAs":
    resta "probabile" finché F7 non la conferma.
- [x] **M0.9 Chiusura**: review finale, `DOCS/CODEMAPS` (`/update-codemaps`), milestone
  aggiornate. Fatto quando: review senza problemi CRITICAL o HIGH.
  Agenti: `ecc:code-reviewer`, `ecc:doc-updater`.
  Completata il 2026-11-01. Review su tutti i moduli: nessun CRITICAL o HIGH, 5 MEDIUM. Corretti
  su decisione dell'utente: base comune `AnimaMergerError` (`core/errors.py`) per le sei famiglie
  di errori, catturata dalla CLI, e tolto l'alias `CsvExportError`; stato di M0 aggiornato; nota in
  `CLAUDE.md` su cosa esiste già. Corretto anche quanto la review aveva dato per buono: quattro
  moduli di test importavano da altri test, ora gli helper stanno in moduli propri. Rimandati a M1
  i due rilievi qui sotto, sezione M1. Lasciati: la scritta "28-block" fissa nei testi e due
  funzioni appena oltre le 50 righe (`read_header`, `scan_keys`).
  1355 test unitari, copertura 100%; integrazione 45 test, nessuno saltato; ruff, mypy, bandit e
  pip-audit puliti. Mappe in `DOCS/CODEMAPS/` (`INDEX.md`, `core.md`, `cli.md`, `tests.md`).

## Spiegazioni per l'utente (da scrivere in `guide/`)

Regola di progetto (`CLAUDE.md`, sezione 4): ogni funzione, opzione, limite, avviso ed errore che
l'utente può incontrare va spiegato in modo pratico. Qui si annota quello che ogni componente lascia
da spiegare, finché i testi non vengono scritti in `guide/` (M4). Una voce si spunta quando il
testo esiste in italiano e in inglese.

- [x] **M4.4c, la pagina Converti**: (1) un file e un'operazione: precisione, formato della LoRA, prefisso delle
  chiavi, rimappatura a una generazione più grande; le operazioni e i valori che il file non può prendere sono spenti
  con il motivo (fp8 solo per i checkpoint, PEFT non per una LoRA con il text encoder, il valore che il file ha già,
  la rimappatura solo per una LoRA e solo verso più blocchi). (2) Un valore che il file scelto non può prendere resta
  selezionato e la lista dice perché e cosa scegliere: la pagina non cambia nulla da sola. (3) "Made for" in
  Avanzata: "Automatic" usa il timbro di una rimappatura fatta dall'app, se c'è, altrimenti la generazione più
  piccola che contiene i blocchi (una stima, da verificare su Anima); il selettore dice "already remapped to N
  blocks". (4) Niente Check e niente ricetta: Start, comando, file scritto e quello che il comando ha stampato.
  (5) Da riscrivere per la GUI in M4.10: le schede `convert.*` e `remap.*` usano le parole della riga di comando.
- [x] **M4.4b, la pagina Bake LoRA**: (1) **Semplice / Avanzata**: in Semplice si scelgono il checkpoint, le LoRA
  con la loro forza (vuota = 1) e il file di uscita; i pesi per blocco e la generazione ("Made for") di ogni LoRA,
  la precisione, il prefisso, niente hash e la cartella del text encoder sono in Avanzata; una nota dice quali
  opzioni nascoste non sono al valore predefinito. (2) **L'elenco delle LoRA**: una riga per LoRA, applicate
  nell'ordine dell'elenco ("Up", "Down", "Remove", "Add LoRA"), al massimo 25 (oltre: incorporare in due passaggi);
  la stessa LoRA due volte è permessa, con una nota. (3) Prima di partire la pagina dice che cosa manca o non va:
  checkpoint, riga senza file, forza non numerica, pesi che non valgono per il checkpoint, una LoRA per più blocchi
  del checkpoint, una generazione scelta più piccola dei blocchi del file o più grande del checkpoint, cartella del
  text encoder che non esiste, uscita che esiste già. (4) **Check**, **Start**, comando equivalente, file scritto e
  file del text encoder (nominati solo se esistono), "Show recipe". (5) **Load recipe** come in Merge: sorgenti
  cercate per nome, hash confrontati in secondo piano, la generazione torna solo se non era una stima. (6) Ogni
  campo ha il suo "?" con la scheda `bake.*` (nuova `bake.limit.lora-list`).
- [x] **M4.4a, la pagina Merge**: (1) **Semplice / Avanzata**: in Semplice si scelgono i modelli (A il più grande, spiegato),
  uno di tre metodi descritti a parole ("Blend", "Automatic: Model Stock", "Automatic: cosine"), un preset a parole con la
  sua forza (valore alto) e il file di uscita; tutto il resto (modo di dare i pesi, pesi per blocco, seme casuale,
  valore basso, precisione, prefisso, nuovi blocchi, niente hash, gli altri tre metodi) è in Avanzata; cambiare modo non
  cancella nulla. Se i pesi non sono un preset (scritti a mano o caricati da una ricetta) la pagina Semplice lo dice e
  offre "Use a preset instead". (2) Prima di partire la pagina elenca in parole semplici che cosa manca o non va (modelli,
  numero di modelli per il metodo, modello più grande per primo, uscita che esiste già: i modelli non si
  sovrascrivono mai, pesi, seme, valori), e finché c'è un problema Check e Start restano spenti. (3) **Check** esegue
  `merge --check` come lavoro: mostra stima, problemi e spazio su disco, non scrive nulla. (4) **Start** mette il
  lavoro in coda, mostra il comando equivalente (copiabile solo se è sicuro incollarlo in un terminale) e, a fine
  lavoro, il percorso scritto e "Show recipe". (5) **Load recipe** legge la ricetta di un modello fatto dall'app
  (solo l'intestazione) e riempie il modulo: i modelli sono cercati per nome accanto al file e nelle cartelle dei
  modelli già scelti, e restano solo trovati per nome (gli hash non sono confrontati); i pesi tornano come testo
  esatto; il seme è mostrato ma non rifà i pesi (si usa il testo); un file senza ricetta, con una ricetta di un'altra
  operazione o rovinata dice che cosa fare. (6) Ogni campo ha il suo "?" con la scheda `merge.*`.
- [x] **M4.3b, i widget comuni**: (1) il pulsante **"?"** accanto a un campo apre la scheda di spiegazione: che cosa
  fa, effetto tipico, quando usarlo, i valori con la loro etichetta e l'affidabilità (certo / probabile / da
  verificare su Anima), nella lingua scelta in Impostazioni; se la scheda manca la finestra lo dice in parole
  semplici. (2) La **scelta del modello** accetta solo file `.safetensors` (gli altri formati si rifiutano perché
  possono eseguire codice) e sotto il campo dice che cos'è: checkpoint o LoRA, generazione, numero di blocchi,
  formato; per una LoRA il numero di blocchi è "almeno" (il file non dice per quale generazione è stata
  addestrata, etichetta probabile); un file rovinato, di un altro modello o del tipo sbagliato dice che cosa
  fare. Legge solo l'intestazione, mai i pesi. (3) I **pesi per blocco**: una casella per ogni blocco e gruppo
  (28, 40 o 52 blocchi dal modello scelto), preset con valore basso e alto (solo la posizione dei blocchi conta,
  non si sa che cosa fa ogni blocco su Anima: da verificare su Anima), e il testo compatto come
  `--weights` (`global=0.5, blocks.0-13=0.2`); i pesi per componente (`mlp=0.8`) si scrivono solo nel testo;
  un testo non valido mostra il messaggio e tiene gli ultimi pesi buoni; copia, incolla e file; se cambia il
  modello e il testo non vale più, i pesi tornano neutri con un avviso. (4) La **mappa del calore nella finestra**:
  come quella del terminale (scala fissa o aperta, `··` = nessun dato, colori leggibili da chi non distingue
  rosso e verde), con il valore esatto, il blocco e la parte al passaggio del mouse. (5) **Semplice / Avanzata**:
  la casella "Advanced mode" nasconde le opzioni da esperti; cambiare modo non cancella quello che hai scritto, e
  il modo si ricorda alla riapertura. (6) Nella Coda un lavoro nuovo si seleziona da solo per mostrare il suo log.
- [x] **M4.3a, la mappa del calore (`--heatmap`)**: su `analyze`, `compare` e `compat` la mappa si aggiunge in
  fondo al rapporto normale. Mostra una misura per blocco del transformer (numerati da 0): per un checkpoint la
  norma dei pesi, per una LoRA la quota di energia dell'aggiornamento (totale e per parte: self_attn,
  cross_attn, mlp, adaln, solo quelle che la LoRA ha), per `compare` la distanza relativa tra A e B, per
  `compat` due mappe della coppia peggiore (o di ogni coppia con `--all-pairs`): chi ha più energia in ogni
  blocco (colori in due direzioni, blu e arancione, "più nella LoRA 1" / "più nella LoRA 2") e la
  sovrapposizione oltre il caso, solo nei blocchi dove entrambe le LoRA pesano davvero. Come leggerla: più
  chiaro o più alto vuol dire più grande (vale per la scala a una sola misura, che si fa più chiara a ogni
  livello; la scala del confronto, blu e arancione, no: è più chiara solo al centro); la scala sotto la mappa
  dice da quale valore a quale e di che tipo è: "0 to the largest value" (aperta: da 0 al valore più grande
  trovato, per norme, distanze e quote di energia, che non hanno un massimo noto) oppure "fixed scale 0 to 1"
  (fissa: per una misura con un intervallo noto, come la sovrapposizione oltre il caso di `compat`, così un
  valore piccolo resta un blocco piccolo e non riempie la scala); `··` è un blocco senza dato (non misurato,
  non è lo zero). Colori o caratteri: su un terminale che li ha si vedono i colori (scelti per essere leggibili
  anche da chi non distingue rosso e verde), e sopra il colore resta il carattere del livello (e A/B nel
  confronto), in nero o bianco a seconda dello sfondo, così copia e incolla, schermate e sfondi chiari non
  perdono l'informazione; altrimenti, o con output su file o pipe, o con `--events`, si vedono i caratteri `▁▂▃▄▅▆▇█` (▁ è zero, █ è il
  massimo) e per il confronto `A▂`..`A█` e `B▂`..`B█` (chi ha di più) e `==` (uguali). Con `NO_COLOR` impostato
  i colori sono spenti sempre. La mappa va a capo alla larghezza del terminale (`COLUMNS` se è un numero positivo, altrimenti la
  larghezza del terminale); i nomi delle righe più lunghi di un terzo della larghezza sono accorciati con "…". Affidabilità:
  i numeri sono certo (misurati sui pesi); la lettura "qui c'è lo stile" o "qui le LoRA litigano" è al massimo
  da verificare su Anima, perché la mappa dice dove sono i pesi, non che cosa fanno alle immagini. Senza pesi
  letti (`--header-only`), per una variante di LoRA o per un checkpoint rifiutato la mappa non si disegna e una
  riga dice perché. `--heatmap` non vale con `compat --epochs`. Le schede di `guide/` per questa opzione si
  scrivono insieme a quelle di `analyze`, `compare` e `compat` (ancora in PENDING_COMMANDS).
- [x] **M4.2b, aprire l'app**: `anima-merger` senza argomenti apre la finestra quando il computer ha uno
  schermo (anche con `ssh -X`: basta che DISPLAY sia impostato), altrimenti stampa l'aiuto; `anima-merger --help`
  stampa sempre l'aiuto; `anima-merger gui` apre sempre la finestra. Una QT_QPA_PLATFORM scelta a mano conta come
  schermo. Se DISPLAY è impostato ma non più valido (per esempio dopo la fine di una sessione), Qt stesso
  scrive "could not connect to display" e chiude il programma prima che Python possa intervenire: non si può
  intercettare, quindi il rimedio è scrivere `unset DISPLAY` (si torna all'aiuto) o riaprire la sessione
  grafica; gli errori che Python vede diventano il codice di uscita 1 con questo consiglio. Ctrl+C nel terminale
  da cui è partita l'app la chiude in modo pulito e ferma i lavori. La finestra ricorda dimensione, posizione e
  ultima pagina in `window.ini`, accanto al file delle impostazioni. Le pagine non ancora fatte lo dicono.
  Etichetta: certo.
- [x] **M4.2b, pagina Coda**: i lavori lunghi (merge, conversioni, anteprime) vanno in coda e girano uno alla
  volta; stati (in attesa, in corso, finito, fallito, annullato); la barra mostra gli elementi o i byte;
  Annulla ferma il lavoro e non lascia file a metà (certo, è il comportamento della riga di comando);
  chiudere la finestra con lavori in corso li annulla, dopo una domanda; se un lavoro non si ferma in tempo la
  finestra resta aperta e dice di aspettare e riprovare (poi, se non si ferma mai, chiudere il processo
  dal task manager); Copia comando dà la riga da incollare
  nel terminale (non offerta se contiene caratteri che il terminale potrebbe leggere male); se un lavoro
  scrive troppo in fretta, il log mostra le righe più recenti e dice quante ne ha saltate.
- [x] **M4.2b, pagina Impostazioni**: cartella dati (dove l'app tiene ambiente Python, modelli e file generati:
  oltre 10 GB, un disco con spazio; il cambio vale al prossimo avvio, quando l'app installa lì quello che
  serve; la variabile ANIMA_MERGER_DATA_DIR, se c'è, vince), cartella delle immagini, scheda grafica (solo per
  le anteprime), modelli collegati (stati: pronto, da ricontrollare, file non trovato, non collegato, e cosa
  fare per ciascuno), file di impostazioni illeggibile o scritto da un'app più nuova (non viene mai
  sostituito: correggerlo a mano o rinominarlo, poi Ricarica).
- [x] **M4.2b, lingua delle spiegazioni**: italiano o inglese; "Automatica" segue la lingua del sistema
  (italiano se è italiana, inglese negli altri casi); vale per le schede di spiegazione accanto alle opzioni.
- [x] **M0.2, file non leggibili**: cosa significa quando un file viene rifiutato (non è un
  safetensors valido, è troncato o corrotto, ha un header troppo grande, non è un file normale,
  contiene nomi di tensori non sicuri) e cosa fare (riscaricarlo, controllare la fonte, segnalarlo
  all'autore). I messaggi tecnici di `SafetensorsHeaderError` vanno tradotti in testo comprensibile.
- [x] **M0.2, limiti**: perché esistono i limiti di sicurezza (header 16 MiB, 200.000 tensori,
  rank 8) e che i modelli normali ne restano molto lontani.
- [x] **M0.2, metadati**: che i metadati sono testo scritto da chi ha creato il file, mostrato così
  com'è, e non vanno presi come informazioni verificate.
- [x] **M0.4, generazioni di Anima**: Anima esiste con 28 blocchi (Anima 2B: base, aesthetic,
  turbo), 40 (Anima-2.9B) e 52 (Anima-3.8B); il numero di blocchi si legge dal file, non dal nome;
  generazioni diverse non si mescolano alla cieca. Etichetta: certo per 28/40/52; "probabile" il
  legame tra le versioni (il 52 costruito sul 40).
- [x] **M0.4, blocchi e componenti**: il modello è una pila di blocchi più parti fisse
  (x_embedder, t_embedder, llm_adapter, final_layer); ogni blocco ha self_attn, cross_attn
  (attenzione al testo), MLP e modulazioni adaLN; ordine dei cursori: x_embedder, t_embedder,
  llm_adapter, blocchi 0..N-1, final_layer. Effetto di ciascuno sull'immagine: "da verificare su
  Anima" finché la mappa dei blocchi (M0.8) e F7 non lo confermano.
- [x] **M0.4, generazioni supportate**: dalla M0.7 i checkpoint a 28, 40 e 52 blocchi sono
  utilizzabili; un numero di blocchi diverso non corrisponde a nessuna generazione nota.
- [x] **M0.4, cosa fare per ogni errore di riconoscimento**: "non è un checkpoint Anima" (Flux,
  Z-Image, SDXL, Cosmos senza llm_adapter) → scegliere un checkpoint Anima; "è una LoRA" → aprirla
  nelle pagine LoRA; "prefissi diversi" → file danneggiato o assemblato a mano, riscaricarlo o
  risalvarlo; "incompleto o alterato" (tensori mancanti o in più, blocchi con buchi) → riscaricarlo
  o usare l'originale se è stato convertito; "forme incoerenti" → file corrotto o variante non
  supportata; "numero di blocchi sconosciuto" → file troncato o variante non conosciuta;
  "dimensione uguale a 0" → un modello Anima ha tutte le dimensioni almeno 1, riscaricare il file;
  "molti tensori non tornano" → il messaggio indica il tensore da cui sono state lette le
  dimensioni (per esempio x_embedder): se è quello sbagliato controllare prima quello, altrimenti
  riscaricare; "prefissi diversi" anche quando solo una parte dei blocchi usa l'altro prefisso.
- [x] **M0.4, prefissi `net.` e `model.diffusion_model.`**: due modi di scrivere gli stessi nomi;
  vanno bene entrambi, ma uno solo per file; il prefisso di uscita è una scelta di formato
  (default `net.`).
- [x] **M0.4, chiavi sempre conservate**: `llm_adapter` (ComfyUI riconosce Anima da quelle chiavi,
  senza il file non si apre) e `pos_embedder` (solo 40 e 52 blocchi: tabelle di posizione, si
  copiano e non si mescolano). Etichetta: certo.
- [x] **M0.4, Semantic Connector (Anima-3.8B v1.1)**: cos'è (un modulo in più, 190 tensori,
  che collega il modello al text encoder Qwen3.5 4B e lavora a ogni passo di generazione), perché
  non si mescola né si rimappa (non ha corrispondenti negli altri modelli), cosa serve per usarlo
  (Qwen3.5 4B e nodi dedicati; quasi certamente non funziona in Krita). Etichetta: certo per la
  struttura, "probabile" per la compatibilità con Krita.
- [x] **M0.4, dtype**: il programma non lo impone (i file reali sono BF16, alcuni file di comunità
  mescolano F32 nelle normalizzazioni); viene solo riportato; la precisione di uscita è una scelta
  dell'utente.
- [x] **M0.5, formati di LoRA**: kohya (sd-scripts, nomi `lora_unet_...`) e PEFT (ai-toolkit, nomi
  `diffusion_model....`) contengono la stessa cosa scritta in due modi; il programma li legge
  entrambi e li tratta allo stesso modo. Etichetta: certo.
- [x] **M0.5, alpha e forza effettiva**: la forza di una LoRA è alpha / rank (per esempio rank 32
  e alpha 16 danno 0,5) moltiplicata per il peso scelto dall'utente. Il programma fa come ComfyUI
  (e quindi Krita), così il risultato di un merge o di un bake è quello che si vede lì: se il file
  ha il tensore alpha si usa quello (anche 0, che vuol dire forza 0); se non ce l'ha la forza è 1.
  Il valore `ss_network_alpha` nei metadati non cambia nulla, ma quando dice una forza diversa la
  UI lo segnala ("lo strumento di addestramento ha scritto alpha X, i loader applicano Y": la LoRA
  potrebbe sembrare più forte di come era in addestramento; abbassare il peso se serve). Mostrare
  da dove viene l'alpha. Etichetta: certo (codice di ComfyUI letto); "probabile" che la forza
  dell'addestramento sia quella dei metadati.
- [x] **M0.5, set di moduli**: quasi tutte le LoRA toccano solo attenzione e MLP (10 moduli per
  blocco); alcune anche le modulazioni adaLN (16 per blocco). Sulle prime i cursori adaLN non hanno
  effetto e la UI li disattiva. Etichetta: certo.
- [x] **M0.5, parte text encoder**: alcune LoRA modificano anche il Qwen3 (moduli `lora_te_...`);
  quella parte non può entrare nel checkpoint del DiT: si può cuocere in una copia del Qwen3,
  scartare con un avviso o salvare a parte. Non è verificato che ComfyUI e Krita la applichino per
  Anima (lo script di inferenza di sd-scripts la ignora). Etichetta: certo per la struttura,
  "da verificare su Anima" per i loader.
- [x] **M0.5, cosa fare per ogni errore di lettura di una LoRA**: "chiavi che non corrispondono"
  → la LoRA non è per Anima (Flux, SDXL...) o per un altro text encoder: usarne una fatta per
  Anima; "non entra in questa generazione" (blocchi oltre quelli del profilo) → usare una LoRA
  fatta per questa generazione; "tipo non supportato" (LoHa, LoKr, DoRA, OFT,
  differenze piene) → per ora solo LoRA semplici; "formati misti" e "modulo incompleto" → file
  danneggiato o modificato a mano, riscaricarlo o usarlo come l'ha salvato lo strumento di
  addestramento; "forme incoerenti" → file danneggiato o per un altro modello; "alpha non valido"
  (negativo, non numerico, illeggibile) → riscaricare il file o correggere l'alpha nei metadati.
- [x] **M0.6, il comando `anima-merger inspect`**: dice cos'è ogni file di modello di una o più
  cartelle; legge solo gli header (veloce, quasi niente memoria) e non modifica nulla, tranne il
  CSV richiesto. Opzioni: `--csv FILE` (tabella per il foglio di calcolo, scritta solo a
  censimento finito), `--overwrite` (sostituisce un CSV esistente; senza, il file esistente è
  rifiutato subito e lasciato com'è; vale solo con `--csv`), `--no-recursive` (solo le cartelle
  indicate, non le sottocartelle), `--summary-only` (solo il riepilogo: i problemi dei singoli
  file restano nel CSV). Etichetta: certo.
- [x] **M0.6, tipi e gruppi**: checkpoint e LoRA utilizzabili; text encoder (il Qwen3 0.6B di
  Anima, non si mescola); checkpoint `checkpoint-28`, `-40`, `-52` e `-52-semantic-connector`;
  LoRA con blocchi oltre il 27 `kohya-40` e simili, cioè "almeno N blocchi"; blocco oltre il 51:
  generazione sconosciuta, probabilmente non è una LoRA per Anima; non Anima (Flux, SDXL, Z-Image, altri text
  encoder, LoRA di altri modelli: sono risultati, non errori); LoRA o checkpoint rifiutati e file
  illeggibili (il messaggio dice cosa fare). Suffissi dei gruppi LoRA: `adaln` (allena anche le
  modulazioni dei blocchi), `te` (ha una parte text encoder), `extra` (moduli fuori dai blocchi).
  Etichetta: certo; "probabile" la generazione attribuita a una LoRA per più blocchi.
- [x] **M0.6, colonne della riga e del CSV**: gruppo, dimensione (potenze di 1000: 1 GB =
  1.000.000.000 byte), dettaglio (blocchi, variante; per le LoRA formato, rank, scala = alpha /
  rank, cioè il fattore per cui viene moltiplicata la modifica), percorso. Nel CSV una cella vuota
  vuol dire "non si applica a questo tipo di file"; virgola come separatore e punto per i decimali.
  Etichetta: certo.
- [x] **M0.6, avvisi sull'alpha**: "i metadati dicono alpha X, ma il file applica la scala Y":
  ComfyUI e Krita applicano Y, quindi la LoRA ha quella forza; strumenti che si fidano dei
  metadati mostrerebbero un altro valore. "Alpha dei metadati illeggibile": ignorato, la forza
  viene dai tensori. Etichetta: certo.
- [x] **M0.6, cosa non viene letto**: link a cartelle non seguiti (creano cicli e doppioni; i file
  si leggono dalla cartella originale), link a file mancanti; file `.ckpt`, `.pt`, `.pth`, `.bin`
  mai aperti per sicurezza (possono eseguire codice: usare la versione `.safetensors`); download a
  metà (`.safetensors.part0`) non elencati; cartelle illeggibili elencate nel riepilogo
  (controllare i permessi); lo stesso file raggiunto da più link contato una volta; estensioni
  riconosciute anche in maiuscolo. Etichetta: certo.
- [x] **M0.6, CSV**: l'apostrofo all'inizio di una cella è messo apposta perché il foglio di
  calcolo non esegua come formula un nome o un messaggio che inizia con `=`, `+`, `-` o `@`; non fa
  parte del nome. Nomi con byte non validi appaiono come `\xNN` (nel terminale `\udcNN`). Il file
  viene scritto in un file visibile `<nome>.<casuale>.partial` nella stessa cartella e rinominato
  alla fine: un residuo di un'interruzione è innocuo e si può cancellare. Errori: estensione non
  `.csv`, cartella inesistente, destinazione che è un link, una cartella, un file speciale o uno
  dei file analizzati, file già esistente, disco pieno o permessi (cosa fare per ciascuno).
  Etichetta: certo.
- [x] **M0.6, codici d'uscita e annullamento**: 0 censimento completato (anche con file non Anima
  o rifiutati), 1 percorso o CSV non validi o CSV non scrivibile, 2 riga di comando sbagliata, 130
  annullato con Ctrl+C (il messaggio dice se il CSV era già stato scritto), 141 il programma che
  leggeva l'output l'ha chiuso prima (per esempio `| head`: non è un errore del censimento). Nomi
  con caratteri di controllo mostrati come `\x1b` e simili, perché un nome costruito apposta non
  possa manovrare il terminale. Etichetta: certo.
- [x] **M0.8a, errori nella lettura dei pesi**: "valori NaN o infiniti" → il file è danneggiato
  (download interrotto o salvataggio sbagliato), riscaricarlo o risalvarlo; "dtype non letto"
  (interi...) → il file non contiene pesi in un formato che l'app usa, probabilmente non è
  un modello o è una variante quantizzata; "oltre il limite di dimensione" → un tensore molto
  più grande di qualsiasi tensore di Anima, il file non è quello che sembra; "memoria
  insufficiente" → chiudere altri programmi e riprovare; "il file è cambiato" → era ancora in
  copia o download, aspettare e riprovare. Etichetta: certo.
- [x] **M0.8c, file delle etichette**: CSV UTF-8 con intestazione `path,type,note`, una riga per
  cartella di addestramento con il percorso completo (virgolette se contiene una virgola); tipo
  tra character, style, concept, detail, other; nota facoltativa (per esempio `artist`) che
  compare solo nella tabella per file e non forma gruppi. Ogni LoRA prende l'etichetta della
  cartella elencata più vicina sopra di lui; senza cartella elencata è "unlabeled". Gli errori
  dicono la riga da correggere. Etichetta: certo.
- [x] **M0.8c, unità e gruppi**: ogni addestramento (cartella) conta una volta, qualunque sia il
  numero di epoche salvate: le epoche si mediano casella per casella. Gruppi per tipo, per
  formato (formato del file più le parti presenti: adaLN, moduli extra, text encoder, per esempio
  `kohya+adaln+te`) e per rank massimo. Una LoRA che non cambia nulla nel DiT resta fuori dai
  gruppi ed è contata a parte. Etichetta: certo.
- [x] **M0.8c, statistiche**: per ogni casella, blocco, componente e per i moduli extra: numero di
  addestramenti (n), media, mediana, 25° e 75° percentile (interpolazione lineare, come numpy).
  Con pochi addestramenti (n = 1, 2 o 3) i numeri sono indicativi, non conclusivi. Un posto senza
  moduli conta 0. Etichetta: certo per il metodo, "da verificare su Anima" per il significato.
- [x] **M0.8c, file info e hash**: JSON con data e ora (UTC), versioni di app, Python, torch, numpy
  e pydantic, SHA-256 del file etichette, cartelle analizzate, conteggi (mappate, saltate per
  motivo, nulle, addestramenti per gruppo) e se sono stati calcolati gli hash: tenerlo accanto
  alle tabelle per poter ripetere il giro. Hash SHA-256 di ogni LoRA facoltativi: lenti su una
  collezione grande (circa 1 minuto per 300 file), ma provano quali file esatti sono stati
  analizzati. Le tabelle si scrivono in un file `.partial` visibile e si rinominano solo a fine
  lavoro; un file esistente si sostituisce solo con il permesso. Etichetta: certo.
- [x] **M0.8d, comando `blockmap`**: cosa fa (quanto ogni LoRA modifica il modello, per blocco e per
  parte) e come leggere il riassunto: mediane per gruppo, `n` = cartelle di addestramento, le
  mediane non sommano a 100%, i gruppi piccoli sono solo indicativi. Etichetta: probabile; i numeri
  dicono dove la LoRA cambia il modello, non cosa si vedrà nell'immagine.
- [x] **M0.8d, opzioni**: `--labels` (senza, tutto è `unlabeled` e contano solo i gruppi per formato
  e rank); `--out` (la cartella deve esistere, niente viene sovrascritto, `info.json` scritto per
  ultimo indica un set completo); `--hash` (più lento, serve `--out`, prova quali file esatti sono
  stati usati); `--no-recursive` (solo le cartelle indicate). Etichetta: certo.
- [x] **M0.8d, risultati senza mappa**: i file saltati sono risultati, non errori (uscita 0), ciascuno
  con motivo e cosa fare; LoRA nulle (non cambiano nulla nel DiT, fuori dai gruppi); nessuna LoRA
  mappata (uscita 0, tabelle vuote scritte); link a cartelle non seguiti, file pickle ignorati,
  cartelle illeggibili elencate. Etichetta: certo.
- [x] **M0.8d, errori e uscite**: cartella `--out` assente o file già presente (scegliere un'altra
  cartella o spostare i vecchi); file etichette non valido (il messaggio dice la riga); hash fallito
  (controllare il file o togliere `--hash`, nessuna tabella scritta); scrittura fallita a metà o
  Ctrl+C (il messaggio elenca i file già scritti, il set è incompleto senza `info.json`). Codici
  0, 1, 2, 130, 141 e avanzamento `map 12/301`, `hash 5/301` su terminale. Etichetta: certo.
- [x] **M0.8e, limite di rank e memoria**: una LoRA con rank oltre 4096 viene rifiutata, in `inspect` e
  in `blockmap`, perché il calcolo richiederebbe troppa memoria; le LoRA normali restano molto sotto
  (qui al massimo 64). Cosa fare: il file è danneggiato o non è una LoRA normale, riscaricarlo o
  usarne un altro. Se la memoria finisce durante il calcolo, il file viene saltato e il giro continua:
  chiudere altri programmi e riprovare. Etichetta: certo.
- [x] **M0.8e, riga delle etichette**: `Labels: N LoRA labeled, M not labeled` e l'elenco delle righe
  che non hanno trovato LoRA. Non è un errore: il file può citare cartelle non analizzate. Se nessuna
  LoRA riceve un'etichetta, controllare i percorsi. Una riga è inutilizzata anche quando una riga più
  vicina ai file ha preso tutte le LoRA della cartella. Etichetta: certo.
- [x] **M0.8e, come leggere le tabelle**: il gruppo `rank` usa il rank massimo del DiT (`dit_rank_max`),
  mentre `rank_min` e `rank_max` valgono per tutto il file; "top blocks" salta i blocchi a zero e può
  mostrarne meno di 3; i nomi con caratteri particolari appaiono con sequenze come `\xff`; una nota che
  inizia con `=`, `+`, `-` o `@` riceve un apostrofo per non diventare una formula nel foglio di calcolo.
  Etichetta: certo.
- [x] **M0.8e, limiti della mappa**: i numeri misurano la grandezza della modifica, non l'effetto
  visibile; con un solo trainer parte delle differenze può venire dal trainer; `--hash` rilegge i file
  dopo la mappa, quindi un file sostituito nel frattempo avrebbe un hash diverso; le tabelle contengono
  i percorsi completi, quindi rivelano nome utente e cartelle se condivise. Etichetta: probabile per il
  significato dei numeri, certo per il resto.
- [x] **M0.7, generazione di una LoRA**: il file non la dichiara, quindi si indica solo il minimo
  ("at least 40 blocks"): una LoRA fatta per 40 blocchi che tocca solo i primi 28 sembra a 28, e una
  con il blocco 30 potrebbe essere per 52. `blockmap` mappa solo le LoRA a 28 blocchi e salta le altre
  col motivo; una LoRA per più blocchi non distinguibile finirebbe sui numeri di blocco sbagliati: se
  si sa che è stata addestrata su 2.9B o 3.8B, va lasciata fuori. Etichetta: probabile.
- [x] **M0.7, Semantic Connector**: Anima-3.8B v1.1 richiede anche il text encoder Qwen3.5 4B e nodi
  dedicati per ComfyUI o Forge; il connector resta com'è nel file, non si unisce né si rimappa.
  Etichetta: certo.
- [x] **M0.7, compatibilità tra generazioni**: i vecchi blocchi di 2.9B e 3.8B sono identici al modello
  base, ma `llm_adapter` di 2.9B è diverso; v1.1 ha cambiato 35 blocchi su 52, 18 dei 28 originali.
  Una LoRA a 28 blocchi rimappata si adatta probabilmente meglio a 2.9B e 3.8B che a v1.1: certo il
  confronto dei pesi, da verificare su Anima l'effetto sulle immagini. Una LoRA o un modello non si
  rimappano mai verso meno blocchi: usare un modello di quella generazione o più grande.
- [x] **M2.2, bake (LoRA dentro il checkpoint)**: cosa fa (la LoRA diventa parte del modello: non serve più caricarla,
  ma non si può più togliere né regolare: tenere l'originale); quando conviene (un modello da condividere, o una
  combinazione di LoRA fissata). Forza negativa: toglie l'effetto di quella LoRA invece di aggiungerlo, per esempio lo
  stile che una LoRA di personaggio si porta dietro (certo il calcolo, da verificare sulle immagini). Pesi per LoRA:
  `--weights` dopo il suo `--lora`, stessa sintassi di `merge`; i blocchi a peso 0 non vengono nemmeno letti. LoRA di
  una generazione più piccola: rimappata in memoria come fa `remap` (corrispondenza certa, effetto da verificare); se
  la generazione è stimata dai blocchi, l'avviso lo dice e `--source-blocks` la corregge (una LoRA fatta per un modello
  più grande che tocca solo i primi blocchi sembra più piccola, e senza correzione finirebbe sui blocchi sbagliati). Una
  LoRA più grande del checkpoint è rifiutata. Parte text encoder: non entra nel checkpoint; senza `--te-dir` è
  scartata con avviso, con `--te-dir` salvata come LoRA a parte da caricare insieme al modello (che Krita la applichi
  per Anima è da verificare). Moduli fuori dai blocchi principali (`llm_adapter` della Turbo): applicati come fa
  ComfyUI, probabile. Arrotondamento: in bf16 si perde la parte della modifica più piccola della risoluzione del peso
  (12% in media per `blb`); la stessa perdita c'è quando Krita applica la LoRA a un modello bf16, quindi il bake bf16
  dovrebbe comportarsi come la LoRA caricata (probabile); fp32 serve solo a chi esegue il modello in fp32 (ComfyUI con
  `--fp32-unet`), altrimenti raddoppia la dimensione. Il risultato è vicino ma non identico bit per bit a ComfyUI con
  la LoRA caricata (ComfyUI somma in fp16 su GPU, il bake in fp32). La ricetta registra checkpoint, LoRA, forze, pesi
  e generazione, si legge con `anima-merger recipe`. Codici di uscita come `merge`; con Ctrl+C non resta niente; se si
  interrompe dopo che il checkpoint è stato scritto, il checkpoint e i file text encoder restano e il messaggio lo dice.
- [x] **M2.3a, merge di LoRA**: cosa fa (più LoRA diventano una sola, ciascuna con forza anche negativa e pesi per
  blocco; con una sola LoRA serve a cambiarle forza, invertirla o azzerare dei blocchi). `concat` (default): affianca i
  rank, non perde niente, il file pesa circa quanto la somma delle LoRA e si comporta come caricarle insieme alle stesse
  forze (certo sui pesi; in Krita, prova di M2.10, il soggetto resta stabile). `svd` a un rank scelto: riduce la somma a quel rank e perde
  le parti più piccole; l'energia conservata (la parte del quadrato della modifica che il rank tiene) è riportata per
  modulo e in totale, con avviso sotto il 90% (certa la misura, l'effetto sulle immagini è da verificare); la misura è
  fatta sui fattori in float32, l'arrotondamento a bf16 o fp16 si aggiunge. Generazioni diverse: la più grande fa da
  destinazione e le altre sono rimappate in memoria con avviso, come nel bake. Parte text encoder: fusa con la sola
  forza (i pesi per blocco sono del DiT); che Krita la applichi per Anima è da verificare; si può lasciare fuori; non
  entra in un'uscita PEFT. Metadati: `merged` (ricetta, chiavi di training vere solo se tutte le LoRA concordano, con
  avviso per quelle tolte, e tag sommati), `minimal` (senza tag), `first` (quelli della prima LoRA, senza hash, rank,
  alpha e argomenti di rete, che non sarebbero più veri), `all` (quelli di tutte sotto `loraN.`); `first` e `all`
  copiano i testi così come sono, tranne le voci con caratteri di controllo o troppo lunghe, saltate con avviso, e non
  controllano cosa dicono. Stessa LoRA due volte: avviso, le modifiche si sommano. Al massimo 26 LoRA per merge.
  Fondere due LoRA dello stesso soggetto (studio del 2026-11-07, probabile): cambiano il modello in direzioni quasi
  diverse (coseno 0,08 contro 0,02 tra soggetti diversi), quindi la media 0,5+0,5 dimezza quasi tutto ciò che ognuna
  ha di suo, la somma 1+1 equivale a caricarle insieme a piena forza; nella prova dell'utente 0,4+0,4 ha dato buoni
  risultati. Errori: rank oltre 4096 in `concat` (usare `svd` o fondere meno LoRA), moduli di dimensioni diverse (LoRA
  fatte per modelli diversi), niente da fondere (forze o blocchi tutti a 0), formato PEFT con parte text encoder,
  metadati troppo grandi (usare `merged` o `minimal`).
- [x] **M2.3b, comando `lora-merge`**: le opzioni di ogni LoRA vanno dopo il suo `--lora` come in `bake` (forza
  default 1; i pesi si scrivono per la generazione in cui finisce il merge, la più grande tra le LoRA, e l'errore lo
  dice quando i pesi erano scritti per la generazione più piccola); `--mode concat|svd`, `--rank N` solo con svd (un
  `--rank` senza `--mode svd`, o svd senza rank, è un errore d'uso, codice 2); `--no-te` toglie la parte text encoder
  (obbligatorio con `--format peft` se una LoRA ce l'ha); `--metadata`, `--format`, `--precision keep|fp32|bf16|fp16`
  (niente fp8), `--no-hash`, `--check`. Il riepilogo dice cosa ha capito (generazione di ogni LoRA, se indovinata o
  rimappata), lo spazio su disco è controllato prima di iniziare sull'intero file (ricetta compresa); il risultato
  dice moduli, rank, moduli delle LoRA lasciati fuori (peso 0) e in svd l'energia totale con i 5 moduli che ne
  tengono meno (certa la misura, l'effetto sulle immagini da verificare). Un valore oltre il float32 di solito viene
  da una forza o da pesi enormi, solo altrimenti da un file danneggiato. Codici di uscita come `bake`; con Ctrl+C non
  resta niente.
- [x] **M2.4a, resize di una LoRA**: cosa fa (porta una LoRA a un rank più piccolo, per avere un file più leggero; il
  rank chiesto fa da massimo e un modulo non sale mai sopra il suo rank). Per ogni modulo tiene la migliore
  approssimazione possibile a quel rank (certo). Regole: `fixed` (lo stesso rank per tutti; un modulo vuoto resta a
  quel rank), `sv_ratio X` (tiene i valori singolari più grandi del massimo diviso X), `sv_cumulative X` (la quota X
  della somma dei valori), `sv_fro X` (la quota X della norma: 0,95 vuol dire il 90,25% dell'energia; come in kohya,
  quindi le guide valgono; valori intorno a 0,9-0,95 sono quelli più usati, probabile), `sv_knee X` (il gomito della
  curva dell'energia, moltiplicato per X; un'euristica, probabile; su una curva piatta dà 1 e solo X può alzarlo).
  Con una regola dinamica un modulo vuoto va a rank 1. L'energia conservata è misurata per modulo e in totale, con
  avviso sotto il 90% (certa la misura; quale regola dia immagini buone su Anima è da verificare). Nella prova su
  `acl` `fixed` 16 tiene l'88% e `sv_fro` 0,95 il 91% con un file un po' più piccolo, perché mette il rank dove
  serve. Al rank pieno il resize restituisce la LoRA (certo). Metadati di default quelli della LoRA di partenza,
  senza hash, rank e alpha.
- [x] **M2.4b, comando `lora-resize` e regole in `lora-merge`**: `--rank N` (da 1 a 4096) con `fixed`, il default;
  con `--rank-method` dinamico serve `--rank-param` e `--rank` diventa il massimo (senza, il rank più alto del file).
  Gli errori d'uso dicono cosa aggiungere (codice 2). `--check` legge tutti i fattori (il tempo cresce con il file:
  circa 2 s per una LoRA di 92 MB, probabile) e non crea la LoRA; con `--csv FILE` scrive una riga per modulo (rank
  prima e dopo, energia da 0 a 1); se c'è già un errore, per esempio la destinazione esiste, si ferma prima di
  leggere. Lo spazio su disco è controllato sulla dimensione più grande possibile ("al massimo circa"). Metadati:
  `first` (default) copia quelli della LoRA senza hash, argomenti di rete, rank e alpha vecchi; `merged` non copia
  testo libero (ricetta, rank e alpha se uniformi, modello base e tipo di rete se testo semplice, tag) ed è la scelta
  più sicura se non ci si fida della sorgente; `minimal` come `merged` senza tag; `all` sotto `lora1.`. Se il CSV non
  si può scrivere dopo la LoRA, la LoRA resta e il messaggio dice come rifare la tabella. In `lora-merge`
  `--rank-method` e `--rank-param` valgono solo con `--mode svd`, `--rank` resta obbligatorio e fa da massimo, e
  `--check` non legge i fattori, quindi rank e dimensione sono i più grandi possibili.
- [x] **M2.5a, estrazione di una LoRA**: cosa fa (da una base A e da un modello addestrato B ricava una LoRA che,
  applicata ad A, avvicina B: per ogni modulo la differenza B − A ridotta a un rank). Di default i 10 moduli di
  attenzione e MLP di ogni blocco; adaLN e `llm_adapter` su richiesta. Rank fisso 32 di default, oppure `sv_ratio` o
  `sv_fro` (l'energia si misura sulla differenza intera); `sv_cumulative` e `sv_knee` non si possono usare qui:
  estrarre a un rank alto (per esempio 128) e poi ridurre con il resize, che li calcola esatti. A e B devono essere
  della stessa generazione e con le stesse forme; prefissi diversi vanno bene; lo stesso file due volte è un errore. I
  moduli identici in A e B non entrano nella LoRA. L'energia conservata dice quanta parte della differenza la LoRA
  tiene (certo la misura); per i moduli grandi si usa una SVD veloce che, su differenze "piatte", tiene un po' meno
  della migliore possibile a quel rank (circa il 90% nel caso peggiore, probabile). Un buon fine-tune non è
  sempre riducibile a una LoRA: tra base e aesthetic il rank 32 tiene il 17% e il rank 128 il 32% della differenza
  (certo la misura; quanto si veda nelle immagini è da verificare su Anima). Per ogni blocco si riporta quanto è
  cambiato rispetto al peso di A. Con il rank fisso la ricetta non registra l'energia (è nel riepilogo). Al rank
  pieno l'estrazione seguita dal bake restituisce B (certo). Una LoRA cotta in un checkpoint bf16 si ritrova a meno
  dell'arrotondamento bf16 del bake, che pesa di più nei moduli dove la LoRA cambia poco il peso.
- [x] **M2.5b, comando `extract`**: `--base` e `--tuned` hanno un nome apposta, perché scambiati danno la LoRA
  opposta (il riepilogo dice la direzione). `--rank` vale 32 e con `sv_ratio` o `sv_fro` fa da massimo: se non lo si
  alza, la regola non può superare 32 (il riepilogo lo ricorda). `sv_cumulative` e `sv_knee` sono rifiutati subito,
  con il consiglio di estrarre a un rank alto e usare `lora-resize`. `--include adaln,llm_adapter` aggiunge quei moduli;
  attenzione e MLP ci sono sempre. `--check` legge solo gli header (pochi secondi) e non può scrivere il CSV, che
  richiede i pesi. Tempo: circa 2 minuti su CPU per due checkpoint da 4 GB a rank 32, hash compresi (probabile);
  `--no-hash` evita una lettura in più; memoria sotto 1 GB (probabile). Il risultato dice anche i 5 blocchi più e
  meno cambiati rispetto alla base; il CSV ha una riga per modulo con blocco, rank, energia e cambiamento. Se il
  CSV non si può scrivere la LoRA resta, e per avere la tabella bisogna rifare l'estrazione con un nuovo nome.
- [x] **M2.6a, analisi di una LoRA**: cosa dice (formato, generazione e come è stata decisa, gruppi di moduli, rank e
  alpha di ogni modulo, dim e alpha dichiarati confrontati con quelli veri, segno Turbo da nome e metadati,
  probabile). Dai pesi: quanto pesa ogni modulo, blocco e componente (la heatmap; certa la misura, cosa faccia ogni
  blocco su Anima è da verificare) e il rank effettivo, cioè quanti rank servono per tenere il 90% e il 95% della
  modifica (certo; quanto si possa ridurre senza danno nelle immagini è da verificare); moduli nulli. Le
  impostazioni di addestramento sono quelle dichiarate dallo strumento, non misurate (probabile; `ss_output_name` si
  è visto sbagliato). I tag sono quelli delle didascalie; le trigger candidate sono i tag presenti in quasi tutte le
  immagini, "probabile trigger" se compaiono anche nel nome di output, del file o della cartella (probabile: un tag
  sempre presente può essere solo una descrizione comune, come `photo`). LoHa e LoKr: solo i dati degli header.
  La parte text encoder è contata a parte.
- [x] **M2.6b, `analyze` su una LoRA**: lo stesso comando dei checkpoint, che riconosce da solo il tipo di file. Per
  una LoRA stampa file, moduli, avvisi, pesi (una riga per blocco con una barra: la mappa dei blocchi nel terminale,
  dove la barra più lunga è il blocco più forte), rank effettivo, moduli nulli, impostazioni di addestramento, tag e
  trigger candidate; `--json` e `--csv` salvano tutto (il JSON non contiene il percorso completo del file, così si
  può condividere). `--source-blocks N` vale solo per le LoRA. Un tag presente in ogni immagine può essere solo una
  descrizione comune come `photo` (probabile). Il rank effettivo va letto per gruppo: nella LoRA Turbo i blocchi
  hanno mediana 19, gli adaLN 1-2.
- [x] **M2.10, cosa hanno detto le prove reali** (da riportare nelle spiegazioni dei comandi interessati):
  un checkpoint con la LoRA fusa (`bake`) e lo stesso checkpoint con la LoRA caricata danno immagini vicine ma non
  identiche; nelle prove il fuso ha dato risultati uguali o migliori (probabile: tre LoRA, un solo modello).
  Salvare il fuso in fp32 non cambia le immagini in ComfyUI e Krita, che caricano Anima in bf16: raddoppia solo il
  file (certo: i due file coincidono al bit dopo l'arrotondamento; non vale per i programmi che eseguono il modello
  in fp32). Le parole chiave (trigger) della LoRA servono anche con il modello fuso: aiutano a far risaltare
  quello che la LoRA ha imparato (probabile). `lora-merge` in `concat` equivale a caricare le LoRA insieme alle
  stesse forze (certo sui pesi; in Krita il soggetto resta stabile). `lora-resize` con una regola dinamica
  (`sv_fro` 0,95) può cambiare l'aspetto in modo visibile, per esempio una resa più 3D e plasticosa, anche se
  conserva quasi tutta l'energia: confrontare sempre con l'originale prima di buttarlo (probabile, una LoRA). Il
  rimedio ai conflitti (`compat-fix`) toglie gli artefatti del conflitto (sfocatura, sporcizia, deformazioni) ma
  non il sovraccarico di due LoRA dello stesso soggetto a forza piena: per quello si abbassano le forze (da
  verificare su Anima, una sola coppia). Le LoRA a 28 blocchi si usano sul modello a 40 blocchi dopo `remap`; i
  ControlNet LLLite fatti per 28 blocchi no (tranne inpaint): l'errore `depth_embed slices missing` viene da quei
  file e l'app non li converte (certo per i file provati).
- [x] **M2.9a, rimedio ai conflitti tra due LoRA** (core; il comando `compat-fix` arriva con M2.9b): cosa fa (una
  LoRA, il riferimento, resta com'è; all'altra viene tolta la parte che ha in comune con il riferimento, e il
  risultato è una LoRA nuova: i file di partenza non vengono mai toccati). Un solo rimedio, la proiezione
  (NP-LoRA, arXiv 2511.11051). Opzioni: `side`, il lato da correggere: `output` (default) cambia solo le matrici
  `up` e toglie quello che la LoRA scrive nelle stesse direzioni d'uscita del riferimento; `input` cambia solo le
  `down`, come nell'articolo. `amount` da 0 a 1 (default 1 = toglie tutto; 0,33 è la proiezione morbida
  dell'articolo; 0 non cambia niente). `directions`: `all` o le N direzioni più forti del riferimento (al massimo
  1024). `blocks`: limita la correzione ad alcuni blocchi; gli altri moduli sono copiati. Quando usare quale lato
  (misurato su poche LoRA reali, probabile): LoRA addestrate con lo stesso seed hanno le `down` quasi uguali in
  partenza, quindi il lato d'ingresso cancella due terzi di una LoRA che non c'entra (ne restano il 33-38%),
  mentre il lato d'uscita ne lascia il 92-96%; tutti e due portano il coseno a 0. Cosa dice il rapporto: coseno,
  sovrapposizione e forza della somma prima e dopo, quota dell'aggiornamento rimasta (totale, per blocco, per
  componente), conteggio dei moduli corretti e copiati. Che il coseno vada a 0 con quantità 1 e tutte le direzioni
  è certo; che le immagini migliorino è da verificare su Anima. Avvisi: "resta poco" sotto il 40% (o le due LoRA
  sono quasi la stessa cosa, per esempio due epoche, o hanno la stessa partenza, o i due file hanno lo stesso
  contenuto: abbassare la quantità, meno direzioni, lato d'uscita, oppure scegliere una sola LoRA); blocchi sotto
  il 40%; "stessa partenza" (solo sul lato d'ingresso: l'energia delle `down` sta per oltre metà nelle direzioni
  d'ingresso del riferimento e almeno 5 volte più del caso; sulle LoRA reali 82-83% contro 1,7%; probabile, soglie
  da verificare); sovrapposizione di `compat`: con lato d'uscita, quantità 1 e tutte le direzioni va a circa 0 nei
  moduli corretti (certo), con una correzione parziale di solito scende (probabile), con il lato d'ingresso può
  salire o scendere (probabile): va rimisurata con `compat`; arrotondamento della precisione; moduli copiati
  (convertiti se la precisione è diversa) e perché; moduli con NaN nella LoRA da correggere: sono copiati e il
  file scritto li contiene, l'avviso lo dice e consiglia di non usarlo. Errori, con cosa fare: generazioni
  diverse; blocchi fuori intervallo; niente da correggere; rank oltre 1024 in un modulo che va misurato (ridurre
  con `lora-resize`); risultato danneggiato (NaN, o numeri che non entrano in fp16: scrivere in fp32 o bf16, niente
  viene scritto); memoria esaurita; algebra fallita; stesso file o stesso contenuto; errori di lettura del file
  (fermano il lavoro, niente viene scritto). La ricetta (schema 5) registra le due LoRA con gli hash, lato,
  quantità, direzioni e blocchi; `recipe` la legge.
- [x] **M2.9b, comando `compat-fix`**: `anima-merger compat-fix --keep A --fix B --out FILE`. `--keep` è la LoRA
  che resta com'è (il riferimento), `--fix` quella che viene riscritta come file nuovo; i file di partenza non
  vengono mai toccati. Opzioni del rimedio (spiegate nella voce M2.9a): `--side output|input`, `--amount` da 0 a
  1, `--directions all|N`, `--blocks` (elenco con virgole e intervalli inclusi, per esempio `0-13,20`; gli altri
  blocchi sono copiati). Opzioni dell'uscita: `--precision keep|fp32|bf16|fp16`, `--metadata`, `--no-hash`,
  `--keep-source-blocks` e `--fix-source-blocks` (la generazione di ciascuna LoRA, se la si conosce). `--check`
  calcola tutto e stampa lo stesso rapporto senza creare la LoRA (`--out` resta obbligatorio); non calcola gli
  hash, quindi per due file diversi con lo stesso contenuto dice "passato" mentre la corsa vera li rifiuta.
  `--json FILE` salva rapporto e ricetta in un file nuovo (solo nomi di file, nessun percorso). Il testo: cosa è
  stato capito, spazio su disco (calcolato dalle intestazioni, esatto), tabella prima → dopo con coseno,
  sovrapposizione sopra il caso (quella che `compat` giudica) e quota rimasta, in totale, per blocco e per
  componente; moduli corretti e copiati con il motivo; avvisi con etichetta; riga pronta per rimisurare la coppia
  con `compat` e invito a provare un'immagine (che migliori è da verificare su Anima). Con `--blocks` una nota
  dice che i totali non vanno a 0, perché i blocchi copiati tengono quello che hanno in comune (certo). Codici
  d'uscita: 0 scritto (anche con avvisi) o controllo passato; 1 errore, niente creato (anche "niente da
  correggere"; se fallisce solo il JSON la LoRA resta e il messaggio lo dice); 2 errore d'uso; 130 Ctrl+C: non
  resta niente, tranne quando la LoRA era già completa (il messaggio dice dov'è e se il JSON è stato scritto).
  `recipe` mostra il testo completo della ricetta schema 5. Suggerimento dentro `compat`: per ogni coppia che si
  scontra (semaforo non verde su coseno o sovrapposizione, nel totale o in un blocco significativo) propone il
  rimedio con la riga pronta `anima-merger compat-fix --keep X --fix Y --out NEW.safetensors`; corregge sempre la
  seconda LoRA della coppia (per tenere l'altra si scambiano `--keep` e `--fix`); porta con sé `--source-blocks`
  ma non forze e pesi per blocco, che si applicano ancora quando si usa il risultato; con tre o più LoRA ogni riga
  corregge una coppia e le LoRA corrette possono ancora scontrarsi tra loro. Non è proposto se le due LoRA sono
  di generazioni diverse, in `--epochs`, o se il coseno totale supera 0,5 in valore assoluto (LoRA quasi uguali,
  per esempio due epoche: non ne resterebbe quasi niente; soglia da verificare: due epoche misurano 0,97, due
  LoRA diverse 0,08). Etichetta: da verificare su Anima (i numeri scendono per costruzione, le immagini vanno
  provate). Se un nome di file ha caratteri insoliti la riga pronta non viene mostrata e una nota dice di
  scrivere i nomi a mano; un nome che comincia con `-` è scritto `./nome`.
- [x] **M2.8b, comando `compat --epochs`**: una cartella con le epoche di un addestramento, oppure da 2 a 30 file;
  è alternativo a `--lora` (insieme sono rifiutati: `--lora` confronta LoRA diverse, `--epochs` le epoche di una
  sola). `--strength`, `--weights` e `--source-blocks` si danno una volta e valgono per tutte le epoche; `--base`
  aggiunge la colonna "vs base" (numero senza giudizio, circa 14 s). Il testo: intestazione (addestramento, come
  sono state ordinate le epoche, unità della crescita), legenda numero di epoca → file, tabella delle epoche (`-`
  dove un numero non è definito; i coseni hanno 4 decimali e `>0.9999` vuol dire "appena sotto 1", non "uguale"),
  una riga per blocco (barra della norma nell'ultima epoca, quota dell'energia prima → ultima, rapporto di
  crescita, `*` sui blocchi nominati da un segnale), componenti, segnali, candidate, consiglio, avvisi, moduli non
  misurati, promemoria. La candidata "finale a forza ridotta" ha una riga pronta `--strength 0.52` (da mettere
  dopo il `--lora` di quel file in `lora-merge` o `bake`, o come forza in Krita e ComfyUI: probabile); se sono
  stati dati dei `--weights` la riga dice che quella forza vale solo insieme a quei pesi. I nomi dei file sono
  tra virgolette: un nome può contenere testo che somiglia a un'opzione, e così si vede che è un nome. `--json`
  (senza percorsi, con le soglie usate) e `--csv` (una riga per epoca e ambito) sono file nuovi, mai
  sovrascritti. Codici: 0 per qualunque risultato, segnali compresi; 1 se i file non si possono usare (anche
  `--strength 0` o pesi che azzerano tutto: non resta nulla da confrontare); 2 per la riga di comando (un solo
  file, più di 30, cartella insieme a file, due cartelle, percorso che non esiste, `--all-pairs`, opzione data
  due volte). Due file di addestramenti diversi non sono un errore: il confronto viene fatto con due avvisi
  (nome e sessione diversi, probabile), perché un addestramento ripreso ha la stessa forma; se i nomi sono
  diversi l'intestazione non parla di "epoche di una LoRA" ma di file che forse non lo sono. Per tutti i comandi:
  un percorso che è una cartella, un dispositivo o una pipe ora dice "non è un file regolare" invece di parlare
  di `.ckpt`.
- [x] **M2.8a, confronto tra le epoche di una LoRA** (core; il comando arriva con M2.8b): cosa dice (come cambia
  una LoRA da un'epoca all'altra e quali epoche vale la pena provare, dai soli pesi e in pochi secondi, senza
  generare immagini). Servono da 2 a 30 file dello stesso addestramento, da una cartella o da un elenco, tutti con
  la stessa forza e gli stessi pesi per blocco (una forza diversa sembrerebbe crescita). L'ordine viene da
  `ss_epoch` (e dagli step, per i salvataggi ogni N step dentro la stessa epoca), poi da `ss_steps`, poi dal
  suffisso `-0000NN` del nome (il file senza suffisso è l'ultimo); se nessuno di questi c'è in tutti i file vale
  l'ordine dato, con un avviso. Per ogni epoca: norma, crescita (per 1000 step; per epoca se gli step mancano o
  non crescono, mai le due unità insieme), movimento rispetto all'epoca prima, coseno con la precedente e con la
  finale, forza della finale che equivale a quell'epoca (solo se la direzione è già quella finale, coseno almeno
  0,95: probabile); per blocco norma e quota dell'energia; con un checkpoint base quanto l'epoca cambia i pesi
  che tocca, come numero senza giudizio (manca una soglia fondata). Le misure sono certe. Segnali di "cottura",
  da verificare su Anima: la LoRA cresce oltre il 15% senza cambiare direzione (coseno con la precedente almeno
  0,99), contato solo da quando la direzione è già quella finale, perché nelle prime epoche crescere in fretta è
  normale; la quota di un blocco sale di 1,5 volte dalla prima all'ultima epoca, o un blocco quasi fermo
  all'inizio prende una quota vera (consiglio: abbassare il peso di quei blocchi). Epoche candidate, al massimo 3,
  da verificare con le anteprime: la prima dopo la quale la LoRA cambia poco (direzione già finale e movimento
  dell'epoca dopo sotto il 10%), l'ultima prima del primo segnale (solo se ha già la direzione finale e non è la
  prima), la finale a forza ridotta (solo se quella forza è sotto 0,95: vicino a 1 sarebbe la finale così
  com'è). I pesi non dicono la qualità delle immagini: le candidate sono epoche da
  provare, non un verdetto. Non c'è un semaforo tra le epoche: due epoche della stessa LoRA spingono nella stessa
  direzione, quindi non vanno usate insieme (nel `compat` normale ora c'è l'avviso "sembrano epoche dello stesso
  addestramento", probabile). Avvisi: nomi di addestramento diversi tra i file, step che non crescono con l'epoca
  (addestramenti diversi o ripreso: crescita data per epoca), moduli non misurabili in un file (NaN, infiniti:
  quei moduli sono esclusi da tutte le epoche; se sono la maggior parte, l'addestramento è probabilmente
  divergito a quell'epoca: rifare senza quel file). Errori, ciascuno con cosa fare: stesso file dato due volte,
  due file con stessa epoca e stessi step, file di generazioni o con moduli diversi, cartella con più
  addestramenti o con più di 200 file (passare i file a mano), nessun modulo del DiT misurabile, solo moduli del
  text encoder.
- [x] **M2.7a, compatibilità tra LoRA**: cosa dice (prima di caricare insieme da 2 a 8 LoRA, in generazione o in un
  merge, dove e come rischiano di scontrarsi, dai soli pesi e in pochi secondi). Il coseno dice se due LoRA spingono
  nella stessa direzione (vicino a 1: l'effetto si somma, i tratti si bruciano) o opposta (vicino a −1: si
  annullano); la sovrapposizione dice se usano le stesse direzioni del modello (vicino a 1: una tende a dominare),
  confrontata con quanto darebbe il caso; la forza totale dice quanto la somma è più forte della LoRA più forte da
  sola. Le misure sono certe; le soglie del semaforo (coseno 0,2 e 0,5, sovrapposizione 0,3 e 0,6, forza 1,5 e 2,5)
  sono da verificare su Anima e verranno tarate con le anteprime in M3. Un coseno basso non vuol dire concetti
  diversi: due LoRA dello stesso soggetto (acl e ngl) hanno 0,08. Con 3 o più LoRA le soglie della somma crescono
  con il numero di LoRA, perché anche LoRA indipendenti sommate diventano più forti. Con `--base` si vede quanto la
  somma cambia i pesi del checkpoint toccati dalle LoRA (senza semaforo per ora). Avvisi: stessa trigger probabile in
  due LoRA (si fondono con un solo prompt, probabile), adaLN in più di una LoRA (ipotesi: aspetto globale, da
  verificare). Suggerimenti: abbassare la LoRA che richiede il cambio più piccolo, limitare una LoRA ai blocchi dove
  non si sovrappone (solo se le resta almeno il 40% della sua energia), usare trigger distinte; sono probabili, da
  provare con un'immagine. LoRA fatte per modelli di dimensioni diverse non si possono confrontare (errore).
- [x] **M2.7b, comando `compat`**: da 2 a 8 `--lora`, con forza e pesi come in `lora-merge`. Il testo mostra il
  semaforo con i motivi, una riga per LoRA, la tabella delle coppie e la mappa per blocco della coppia peggiore (una
  barra di `+` se spingono nella stessa direzione, di `-` se opposta; `.` dove una LoRA pesa poco e il blocco non è
  giudicato). I suggerimenti hanno una riga pronta da incollare (`--strength 0.51`, `--weights "..."`), da usare dopo
  il `--lora` di quella LoRA o, per la forza, in Krita e ComfyUI. Abbassare la forza cura la forza totale, non la
  direzione: due epoche della stessa LoRA restano rosse per il coseno anche a forza ridotta, e lì conviene usarne
  una sola. `--base` richiede circa 20 s su un disco veloce con il file in cache, di più su un disco lento
  (probabile). `--json` e `--csv` non contengono percorsi completi. Qualunque colore del semaforo è un risultato
  (codice 0).
- [x] **M1.9, analisi e confronto**: `analyze` (metadati, generazione, parametri, chiavi, integrità: i problemi trovati
  non sono errori del comando, codice 0; `--header-only` salta i pesi e non controlla nulla) e `compare` (distanza per
  blocco e componente; i numeri sono certi, ma una distanza piccola non prova che le immagini si somiglino: da
  verificare; blocchi e resto tenuti separati perché un tensore enorme di `llm_adapter` domina un totale unico).
  Distanze calcolate in float32. Metadati di altri programmi mostrati come dichiarati, non verificati. Una LoRA va a
  `inspect` e `blockmap`: l'analisi delle LoRA arriva con M2. Avviso Turbo sulle LoRA: nome e pochi metadati, probabile.
- [x] **M1.8b, comandi**: `merge`, `convert`, `remap`, `recipe`, con `--help` che spiega ogni opzione. `merge --check`
  controlla senza scrivere, compresa la cartella di destinazione (la scrittura vera resta l'unica prova).
  `weighted_sum`, `add_difference` e `slerp` vogliono pesi espliciti; i metodi automatici partono da 1. Prima di
  lavorare il comando stampa i pesi come li ha capiti: controllarli. L'affidabilità stampata riguarda il calcolo,
  non l'aspetto delle immagini. Codice di uscita 141: il file può essere già scritto, guardare prima di
  rilanciare. Le opzioni vanno scritte per intero. Preset: `flat` usa solo `--high`; `--low` sopra `--high` rifiutato.
- [x] **M1.8a, merge e ricette**: cosa fa un merge per blocco; il modello più grande è A; i blocchi nuovi tengono
  i valori di A, o con `from_source` prendono dal blocco d'origine (da verificare su Anima); `pos_embedder` e
  Semantic Connector si copiano da A, anche con una precisione scelta, con avviso. La ricetta nei metadati: metodo,
  pesi, nomi dei file (mai i percorsi) e hash; i metadati di A non vengono copiati: è un modello nuovo. Un nome con
  caratteri insoliti viene registrato in forma escape, con avviso. Gli hash aggiungono circa 20 s per due modelli da
  4 GB; dimostrano quali file sono stati usati in quel momento. Se una sorgente cambia durante il lavoro,
  non viene pubblicato nulla (controllo di identità e data, non un nuovo hash). Avviso Turbo su un file derivato:
  guarda solo le sorgenti dirette. Nel cosine l'intervallo comprende anche i tensori a peso 0: azzerare un blocco
  non cambia gli altri. Caricamento in ComfyUI: certo per i file provati, effetto sulle immagini da verificare.
- [x] **M1.7, rimappatura**: una LoRA si porta a una generazione più grande: cambiano solo i numeri dei
  blocchi, i pesi restano identici. Certo: i blocchi vecchi di 2.9B e 3.8B sono uguali al modello base, tranne
  una parte di `llm_adapter`; da verificare su Anima: l'effetto sulle immagini, e su v1.1 si adatta peggio. La
  generazione di partenza non si legge dal file: si assume la minima che contiene i blocchi, con avviso, e si
  può indicarne una più alta. Il timbro nei metadati (`anima_merger.remapped_*`) è solo un valore predefinito,
  può essere sbagliato o falsificato: se decide lui l'app lo dice, e la generazione indicata vince. Avviso
  'sembra più piccola': una LoRA che tocca solo i blocchi bassi viene letta come di una generazione minore.
  Non si rimappa all'indietro. Un checkpoint da solo non si porta a più blocchi: i blocchi nuovi sarebbero
  copie, e mancano i `pos_embedder`; usare un merge con il modello più grande come A. Prefisso `net.` e
  `model.diffusion_model.`: stesso modello, cambiano i nomi. Gli altri metadati non vengono aggiornati.
- [x] **M1.6, metodi di merge**: weighted sum (miscela: certo come calcolo), add difference (trasferisce ciò
  che B ha aggiunto a C; d'uso comune su altri modelli, da verificare su Anima), SLERP (interpolazione
  sferica: su modelli vicini è quasi uguale al weighted sum), Model Stock (automatico, 3 modelli o più
  derivati da A; serve che siano davvero imparentati), cosine A e B (automatici: i tensori più simili
  restano al modello di riferimento, i più diversi prendono dall'altro; una lettura in più dei modelli).
  Con i metodi automatici il peso dice quanto del risultato automatico applicare: 0 è sempre A. Errori:
  valori non finiti (sorgente danneggiata o peso troppo grande), SLERP tra tensori di grandezza troppo
  diversa: usare il weighted sum. Tutti: effetto sulle immagini da verificare su Anima.
- [x] **M1.5, pesi per blocco**: i livelli (globale, gruppi, blocchi ed extra, componenti, singoli tensori);
  blocco e componente si moltiplicano (0,6 x 0,5 = 0,3), un peso su un tensore vince su tutto; `pos_embedder`
  e Semantic Connector si copiano da A e non hanno un peso; limite di +-10, anche sul prodotto; in un merge
  fuori da 0-1 c'è solo un avviso. La stringa: lista nell'ordine dei cursori o per nome; numeri col punto,
  liste che sembrano decimali con la virgola rifiutate, compreso `0,1,0,1,...`: scrivere `0.0,1.0`. I
  pesi per 28 blocchi non valgono su 40 o 52 (conversione con M1.7). Preset dai nomi neutri: dicono dove
  agiscono, non cosa cambiano; regolano `llm_adapter` a parte dalla cross-attention (da verificare su Anima).
  Pesi casuali: stesso seed, stessi pesi; seed negativo rifiutato. Etichetta: certo sul calcolo.
- [x] **M1.5, controlli di sicurezza**: errori e avvisi prima di ogni operazione. Errori: forme diverse, LoRA
  per una generazione più grande, modello A più piccolo di B, uscita a cui manca un tensore. Avvisi: generazioni
  diverse (la corrispondenza è nota, l'effetto è da verificare), LoRA che verrà rimappata, fattore adaLN su una
  LoRA che non ne ha, text encoder che non entra nel DiT, stesso file due volte, alpha nei metadati in
  disaccordo, Semantic Connector presente in uno solo dei modelli, Turbo (probabile: si riconosce da nome o
  metadati, un Turbo rinominato sfugge; una miscela può citarlo anche senza esserlo). I controlli non sono
  esaustivi: provare sempre un'immagine di prova.
- [x] **M1.4, precisione**: fp32 pesa il doppio di bf16 e fp16 senza migliorare un modello già in bf16;
  bf16 e fp16 su `anima_baseV10` cambiano pochissimo (in fp16 diventano zero 7945 valori su 2,09
  miliardi, meno dello 0,0004%; corretto in M4.10d4d1, prima diceva 0,0001%). fp8 riduce il file alla metà di bf16 ma azzera circa il 10% dei valori con un errore
  del 2,7%: permesso solo per i checkpoint, con avviso; sulle LoRA è rifiutato (14% azzerati, errore
  6,5%): usare fp16 o bf16. Misure certe sui pesi, effetto sulle immagini da verificare su Anima. Errori:
  valore troppo grande per il formato scelto; file fp8 scaled di ComfyUI rifiutato (senza applicare
  le scale i pesi sarebbero sbagliati; il rilevamento è un controllo di buona fede, non una garanzia);
  NaN o infiniti: file danneggiato; il text encoder e i modelli non Anima non si convertono.
- [x] **M1.4, kohya e PEFT**: cosa cambia: solo i nomi, tranne verso PEFT, dove la scala viene incorporata
  nei pesi, così l'effetto resta lo stesso con ogni programma (differenza misurata fino allo 0,02% per
  gli arrotondamenti). Tornando indietro l'effetto è uguale, i byte no. Una LoRA con text encoder non
  si converte in PEFT. Dopo la conversione spariscono gli hash nei metadati che non sarebbero più
  veri. Etichetta: certo sui pesi; il caricamento in ComfyUI è da verificare (M1.8).
- [x] **M1.3, salvataggio dei modelli**: il file viene scritto un tensore alla volta, quindi non serve
  memoria pari al modello. Un file esistente non viene mai sostituito: scegliere un altro nome; i
  modelli di partenza non possono essere la destinazione. Se lo spazio libero non basta, il lavoro
  viene rifiutato subito con spazio richiesto e disponibile; un disco che si riempie comunque a metà
  dà un errore e non lascia il file. Se qualcuno sostituisce il file temporaneo durante il lavoro,
  il risultato non viene pubblicato: controllare chi può scrivere nella cartella. I metadati vengono
  copiati così come sono. Etichetta: certo.
- [x] **M1.1, scrittura sicura**: durante il lavoro accanto alla destinazione compare
  `<nome>.<casuale>.partial`, visibile di proposito e grande quanto il file finale: alla fine
  diventa il risultato, e dopo un'interruzione o un blocco del sistema può restare e occupare spazio.
  Si può cancellare solo se nessun lavoro sulla stessa destinazione è in corso; il programma non lo
  fa da solo (l'avviso arriva con il merge, M1.8). Limiti ed errori: nome oltre il limite del file
  system (di solito 255 byte) e nomi entro 25 byte da quel limite vengono rifiutati: accorciarli;
  disco pieno o errore di scrittura; file scritto ma cartella non sincronizzata: il file c'è, ma
  dopo un blocco del sistema potrebbe non essere integro, quindi va controllato. Etichetta: certo.

- [x] **M3.1, dove stanno i dati e le impostazioni**: l'app tiene tutto ciò che installa e produce in
  una sola cartella dati: `~/.local/share/anima-merger-studio` su Linux (o sotto `XDG_DATA_HOME`),
  `AppData/Local/anima-merger-studio` su Windows, `Library/Application Support/anima-merger-studio` su
  macOS. Dentro: `venv/` e `sd-scripts/` (il runtime per le anteprime, diversi GB; cancellarli costringe a
  reinstallare), `models/` (solo i modelli scaricati dall'app; quelli collegati restano dove li tiene
  l'utente e non vengono mai toccati), `markers/` (a che punto è l'installazione; cancellarli fa rifare i
  passi), `generated/` (le immagini di anteprima: sono dell'utente, l'app non le cancella), `work/` (file
  temporanei: si possono cancellare quando nessun lavoro è in corso), `logs/` (si possono cancellare). Per
  spostare la cartella su un disco più grande: chiudere l'app, spostare la cartella, poi indicare il nuovo
  percorso completo in `data_dir` nel file delle impostazioni oppure nella variabile
  `ANIMA_MERGER_DATA_DIR`, che vince sul file (utile per provare senza toccare la propria installazione).
  Le impostazioni stanno in `~/.config/anima-merger-studio/settings.json` (o sotto `XDG_CONFIG_HOME`;
  `AppData/Roaming` su Windows): è testo leggibile e si può correggere a mano. Limiti ed errori: i percorsi
  devono essere completi, non relativi; la radice di un disco non può essere la cartella dati; un modello
  collegato deve essere un file `.safetensors`; se il file delle impostazioni è rovinato l'app lo dice (con
  riga e colonna se è un errore di scrittura del JSON) e non lo sostituisce mai da sola: va corretto, oppure
  rinominato per ripartire dalle impostazioni predefinite; se è stato scritto da una versione più nuova
  dell'app va aggiornata l'app; se è un link (per esempio gestito da un programma per i dotfile) l'app lo
  legge ma non ci scrive: sostituirlo con un file vero. Su macOS le impostazioni stanno nella cartella dati
  predefinita: cancellarla per reinstallare cancella anche le impostazioni. Etichetta: certo.

- [x] **M3.2, cosa installa l'app e quando lo rifà**: per le anteprime l'app prepara da sola, nella cartella
  dati, un ambiente Python separato (`venv/`), il codice di generazione sd-scripts a una versione fissata,
  torch con le librerie che servono (diversi GB, il passo più lungo) e una copia di sé stessa; alla fine
  controlla che torch veda la scheda video. Servono già sul sistema Python 3.12 o più recente con il
  supporto ai venv (su Debian e Ubuntu: `sudo apt install python3-venv`) e git (`sudo apt install git`): se
  mancano l'app lo dice prima di iniziare, con il comando da dare. Se l'installazione si interrompe
  (chiusura, rete caduta, disco pieno) basta rilanciarla: riparte dal passo rimasto a metà e non rifà quelli
  finiti. L'app rifà da sola solo ciò che serve: dopo un aggiornamento dell'app reinstalla la propria copia;
  se cambia la versione fissata di sd-scripts lo riscarica e reinstalla le librerie, tenendo l'ambiente
  Python; se l'ambiente Python viene cancellato lo ricrea e reinstalla tutto. Cancellare un file in
  `markers/` fa rifare quel passo e i successivi, senza altri danni. Senza una scheda video NVIDIA
  utilizzabile il controllo finale fallisce con un messaggio che dice perché (driver mancante o troppo
  vecchio, oppure torch senza CUDA): merge, analisi e tutte le altre operazioni funzionano comunque, solo le
  anteprime no, e l'installazione risulta completa. Etichetta: certo per i passi e la ripresa (provati sul
  planner); da verificare su Anima per i tempi e lo spazio reali, che si misurano in M3.3.

- [x] **M3.3a, il comando `setup`**: `anima-merger setup` installa ciò che manca del runtime delle
  anteprime e mostra ogni riga dei programmi che esegue; le stesse righe finiscono in un file di log nella
  cartella dati (`logs/setup-<data>.log`), da allegare se si chiede aiuto. `setup --check` non installa
  niente: dice dove sono il file delle impostazioni e la cartella dati, quali passi mancano, quali strumenti
  mancano sul sistema e se il controllo della scheda video è passato. `--data-dir CARTELLA` sceglie la
  cartella dati e la salva nelle impostazioni, ma solo dopo che la cartella ha passato i controlli; non si
  usa insieme alla variabile `ANIMA_MERGER_DATA_DIR`, perché vincerebbe la variabile. `--reinstall-app`
  reinstalla la copia dell'app nel suo ambiente Python: serve a chi modifica il codice. Ctrl+C ferma il
  passo in corso con tutto ciò che ha avviato; rilanciando il comando si riparte da quel passo. Due `setup`
  insieme sulla stessa cartella non partono: il secondo dice di aspettare. Sicurezza: una cartella dati
  creata dall'app è accessibile solo all'utente; una cartella di un altro utente è rifiutata, perché
  quell'utente potrebbe cambiare i programmi che l'app esegue; se altri utenti possono scriverci l'app
  avvisa e continua (succede sempre sui dischi NTFS ed exFAT: su un computer usato da una persona sola si
  può ignorare); `venv`, `sd-scripts`, `markers` e `logs` dentro la cartella dati non possono essere
  collegamenti, mentre `models` e `generated` sì, per tenere i file grandi su un altro disco.
  L'installazione non usa il file `pip.conf` dell'utente né le variabili `PIP_*`, `PYTHON*` e `GIT_*` del
  terminale, così il risultato è lo stesso da qualsiasi terminale: chi usa un indice di pacchetti proprio
  lo troverà ignorato; i proxy impostati con le variabili d'ambiente restano validi. Errori: strumento
  mancante (dice cosa installare), passo fallito (dice il passo, il codice d'uscita e il file di log),
  controllo della scheda video non passato (l'installazione è comunque completa e le altre operazioni
  funzionano; solo le anteprime no). Etichetta: certo per il comportamento del comando; da verificare su
  Anima per l'installazione completa, che si prova in M3.3b.

- [x] **M3.3b, avvio dell'app, controllo del computer e sicurezza della cartella dati**: `python3
  launcher.py` avvia l'app da qualsiasi cartella: al primo avvio installa ciò che manca (come `setup`), poi
  la fa partire; agli avvii successivi parte subito. Serve Python 3.12 o più recente: con uno più vecchio
  il launcher lo dice e spiega cosa installare. Prima di installare l'app guarda il computer: se sul disco
  della cartella dati ci sono meno di 12 GB liberi si ferma e dice quanti ne servono e quanti ce ne sono
  (l'installazione ne occupa circa 6, il resto serve durante lo scaricamento); se non trova una scheda
  NVIDIA avvisa che sta per scaricare diversi GB utili solo alle anteprime, e prosegue; se la scheda ha meno
  di 6 GB di memoria avvisa che le anteprime potrebbero non entrarci. `setup --check` mostra scheda, memoria
  e spazio libero. Tempi misurati: circa 7 minuti con una buona connessione, quasi tutti per torch. A ogni
  avvio l'app ricontrolla la cartella dati prima di eseguire ciò che contiene: se nel frattempo è diventata
  di un altro utente, o scrivibile da altri, o se `venv`, `sd-scripts`, `markers` o `logs` sono diventati
  collegamenti, non parte e dice cosa correggere (di solito `chmod go-w` sulla cartella). Su dischi NTFS ed
  exFAT, dove ogni cartella risulta scrivibile da tutti, resta un avviso a ogni avvio; su una condivisione
  di rete la cartella aperta è rifiutata, perché lì altri possono scrivere davvero. Su Windows e macOS
  l'installazione automatica non è provata e l'app lo dice. Etichetta: certo su Linux con NVIDIA (provato
  con un'installazione reale); da verificare su Anima per gli altri sistemi.
- [x] **M3.4a, i modelli per le anteprime**: oltre al checkpoint su cui si lavora, un'anteprima ha bisogno
  di due file sempre uguali, il text encoder Qwen3 0.6B (1,2 GB) e il VAE (254 MB). Chi usa già ComfyUI,
  Krita AI Diffusion o Anima LoRA Studio li ha: `anima-merger models` mostra lo stato dei due modelli e i
  file trovati nelle cartelle solite, con il comando pronto da copiare per collegarli. `models link NOME
  FILE` controlla il file e lo ricorda nelle impostazioni: il file resta dov'è, non viene copiato né
  modificato. Viene accettato solo il file identico a quello pubblicato: prima si confronta la dimensione,
  poi l'impronta SHA-256 di tutto il contenuto (2 secondi per il text encoder su un SSD). Un file diverso è
  rifiutato qualunque nome abbia, senza opzione per forzare, perché anteprime fatte con text encoder o VAE
  diversi non sono confrontabili; il messaggio dice se è sbagliata la dimensione o il contenuto (altra
  versione o file danneggiato). Sono accettati solo file `.safetensors`. Dopo, il collegamento vale finché
  il file conserva dimensione e data di modifica; se cambiano il modello risulta "da ricontrollare" e
  `models verify` rilegge i file collegati (se il contenuto è ancora quello giusto aggiorna solo la data; se
  non lo è, lo dice, tiene il collegamento e spiega come collegare un'altra copia o toglierlo). Se il file è
  sparito lo stato lo dice. `models unlink NOME` toglie il collegamento, non il file. Limite: un file
  sostituito con un altro della stessa dimensione e con la stessa data di modifica non viene notato fino al
  `verify` successivo. I modelli a 40 e 52 blocchi che vogliono un altro text encoder (Qwen3.5 4B) non sono
  ancora previsti: si decide in M3.5. Lo scaricamento dei due file per chi non li ha è in M3.4b.
  Etichetta: certo.
- [x] **M3.4b, scaricare i modelli per le anteprime**: l'app non scarica mai niente da sola, né durante
  l'installazione né per un'anteprima. Chi non ha il text encoder o il VAE può chiederli con
  `anima-merger models download NOME` (`text_encoder`, 1,2 GB, o `vae`, 254 MB): il file arriva da
  huggingface.co (repository `circlestone-labs/Anima`, connessione https verificata) nella cartella
  `models/` della cartella dati e viene collegato. È l'ultima scelta: collegare una copia che si ha già non
  occupa altro spazio. Il file prende il suo nome solo se dimensione e impronta SHA-256 sono quelle attese;
  uno diverso viene cancellato e il messaggio lo dice. Un file già presente con quel nome non viene mai
  sostituito: il messaggio dice di collegarlo o di spostarlo. Se lo scaricamento si interrompe (rete,
  Ctrl+C) quello che è arrivato resta in `<nome>.partial` e lo stesso comando riprende da lì. Serve lo
  spazio libero del file più un margine di 64 MB, controllato prima di cominciare. Se il modello è già
  collegato e pronto il comando non fa niente e lo dice. Gli errori distinguono: rete (con la causa, e
  si può riprovare), identità del sito non verificabile (controllare data e ora del computer e i
  certificati; un proxy o un antivirus possono sostituirli), disco pieno o non scrivibile, sito che manda
  altrove o un file diverso. Se il file è arrivato ma le impostazioni non si possono salvare, il messaggio
  dà il comando `models link` da usare. Limiti: su Windows manca il blocco che impedisce due scaricamenti
  insieme dello stesso modello (il risultato sarebbe un file rifiutato, non un file sbagliato), e Windows
  non è provato. Etichetta: certo per la verifica del file; lo scaricamento reale da Hugging Face non è
  ancora stato provato (provato solo con un server locale; indirizzo, dimensione e impronta confermati
  dalle intestazioni del sito).
- [x] **M3.5a, come viene generata un'immagine** (le parti senza GPU; il comando arriva con M3.5b):
  - Valori predefiniti: 1024x1024, 30 step, CFG 6,5, sampler ER-SDE, seed 42, flow shift 3. I lati devono
    essere multipli di 32, tra 256 e 4096. Lo stesso seed con gli stessi valori e gli stessi file dà la
    stessa immagine. Etichetta: certo.
  - Sampler: ER-SDE (predefinito) aggiunge un po' di rumore a ogni passo e di solito dà più dettaglio;
    Euler è il più semplice e il più ripetibile tra programmi diversi, con immagini un po' più morbide.
    Etichetta: probabile (la differenza è misurata su dati di prova, non valutata a occhio su Anima qui).
  - CFG: quanto l'immagine segue il prompt rispetto al negativo. Valori alti danno più aderenza e più
    contrasto, fino a bruciare i colori; a 1 il negativo non conta e la generazione dura metà. Etichetta:
    probabile.
  - Il prompt e il negativo possono avere al massimo 4000 caratteri ciascuno. Etichetta: certo.
  - Profili di memoria: l'app sceglie da sola come caricare i modelli secondo la memoria libera della GPU
    e la RAM, dal più veloce (`standard`) ai più leggeri (`block_swap`: blocchi del modello tenuti in RAM
    e VAE a riquadri; `low_vram`: anche il text encoder sulla CPU). Se la memoria della GPU finisce
    durante la generazione si riprova con il profilo più leggero, senza rimpicciolire l'immagine. I
    profili leggeri usano più RAM: se la RAM non basta non vengono provati, perché restare senza RAM
    blocca il computer invece di dare un errore, e il messaggio dice se liberare GPU o RAM. Le stime
    sono misurate a 28 blocchi (certo); per 40 blocchi sono in proporzione, con una sola misura a
    sostegno (probabile); per 52 blocchi non sono mai state misurate (da verificare su Anima).
  - Più LoRA per immagine, ognuna con la sua forza (anche negativa, da -10 a 10, al massimo 16). Una LoRA
    in formato PEFT viene rinominata in memoria e l'app lo dice; la parte per il text encoder di una
    LoRA non viene applicata e l'app avvisa; le chiavi che non corrispondono a niente sono contate
    nell'avviso. Etichetta: certo.
  - Metadati dell'immagine: nel PNG finiscono i valori usati, nel formato che leggono Civitai e i
    visualizzatori di immagini, più un JSON dell'app per rifare l'immagine. Sono salvati solo i nomi dei
    file, mai le cartelle: un'immagine condivisa non mostra dove tieni i tuoi file. Etichetta: certo.
  - Un'immagine già presente con lo stesso nome non viene mai sostituita. Etichetta: certo.
- [x] **M3.5b, il comando `generate`**: `anima-merger generate --model CKPT --prompt TESTO` fa
  un'immagine con un checkpoint e, se si vuole, con delle LoRA, e la salva come PNG.
  - Cosa serve prima: il runtime installato (`anima-merger setup`) e i due modelli fissi pronti
    (`anima-merger models`). Se manca qualcosa il comando si ferma subito e dice quale comando lanciare.
    I file dell'utente sono solo letti. Etichetta: certo.
  - Il runtime tiene una sua copia dell'app. Se si cambia il codice dell'app senza cambiarne la
    versione la copia non si aggiorna: dopo una modifica serve `anima-merger setup --reinstall-app`.
    Etichetta: certo.
  - Opzioni: `--negative`, `--width` e `--height`, `--steps`, `--cfg`, `--seed`, `--sampler`,
    `--flow-shift`, con i valori e i limiti di M3.5a. `--flow-shift` (predefinito 3, come si usa
    Anima) va cambiato solo per sperimentare. Etichetta: da verificare su Anima. Un testo che comincia
    con un trattino si scrive con l'uguale: `--prompt=-testo`. Etichetta: certo.
  - Stesso seed, stessi valori e stessi file danno la stessa immagine sulla stessa macchina con lo
    stesso profilo di memoria: il profilo dipende dalla memoria libera al momento, e un altro profilo
    o un'altra macchina possono cambiare i dettagli. Etichetta: probabile (nelle prove le immagini
    sono risultate identiche pixel per pixel a quelle fatte da M3.0 con lo stesso profilo).
  - LoRA: `--lora FILE` ripetuto per ognuna (al massimo 16), con `--strength S` subito dopo (predefinito
    1, da -10 a 10; negativo la sottrae). Sono accettati solo nomi che finiscono in `.safetensors`
    minuscolo: un file `.SAFETENSORS` va rinominato, perché sd-scripts aprirebbe gli altri nomi con il
    caricatore pickle. Etichetta: certo.
  - La LoRA deve essere della stessa generazione del checkpoint (28, 40 o 52 blocchi, letti dai file).
    Una fatta per meno blocchi è rifiutata prima di partire, e il messaggio dà la riga
    `anima-merger remap` pronta per farne una copia adatta; una fatta per più blocchi non si può
    riportare indietro, serve un checkpoint della sua generazione. Etichetta: certo. Se il file non dice
    per quale generazione è stato fatto si usa la più piccola che contiene i suoi blocchi e il comando
    lo dice: è una supposizione. Etichetta: probabile.
  - Memoria: subito prima di partire il comando legge la memoria libera della GPU e la RAM e sceglie il
    profilo (M3.5a). La scheda è quella di `gpu_index` nelle impostazioni, altrimenti la prima. La GPU
    deve essere libera: chiudere Krita, ComfyUI e gli altri programmi che la occupano. Se non si trova
    una GPU usabile (manca `nvidia-smi` o non elenca la scheda indicata) il comando avvisa: l'immagine
    verrebbe fatta sulla CPU, in ore. Che la GPU manchi è certo; i tempi sulla CPU sono probabili.
    Rimedio: controllare il driver e `gpu_index`.
  - Tempi: con una RTX 3060 da 12 GB, 1024x1024 e 30 step, da 85 a 152 secondi per immagine, compresa
    l'impronta dei file (più lunga per i checkpoint più grandi). Etichetta: probabile (dipende dalla
    scheda, dal profilo e dal disco). L'avanzamento mostra il numero dello step.
  - Interruzione: Ctrl+C, un terminale chiuso o un `kill` fermano lo script e i processi che ha avviato,
    tolgono l'immagine a metà ed escono con 130; la GPU torna libera. Un'immagine già completa resta e
    il messaggio lo dice. Se l'immagine è finita ma nel frattempo è comparso un file con il suo nome,
    l'immagine non viene cancellata né scritta sopra quel file: resta come `NOME.png.partial`, e il
    messaggio dice dove; per tenerla basta rinominarla con un nome `.png` a scelta. Etichetta: certo.
  - Dove finisce: con `--out FILE` (un `.png` nuovo in una cartella che esiste) lì. Senza, nella
    cartella delle immagini delle impostazioni, altrimenti in `generated` nella cartella dati, con il
    nome `MODELLO_sSEED_AAAAMMGG-HHMMSS.png`; se il nome c'è già si aggiunge -2, -3 e così via.
    Etichetta: certo.
  - Metadati: oltre ai valori di M3.5a il PNG contiene l'impronta SHA-256 del checkpoint e di ogni LoRA,
    calcolata subito prima della generazione (rilegge i file una volta). `--no-hash` la salta: più veloce, e l'immagine non ha impronte. Se un file cambia tra il
    calcolo e il caricamento, l'impronta è quella di prima. Etichetta: certo.
  - `--check` mostra cosa verrebbe usato e si ferma: il checkpoint con i suoi blocchi, ogni LoRA e se va
    bene, text encoder e VAE, il profilo di memoria che verrebbe scelto con la memoria libera ora e la
    sua stima. Non scrive, non calcola impronte e non avvia niente; il codice d'uscita dice se
    l'immagine si potrebbe fare. La stima non è una promessa: un altro programma può prendere memoria
    prima della corsa. Etichetta: certo per il controllo; le stime hanno le etichette di M3.5a.
  - Codici d'uscita: 0 immagine scritta (con `--check`: si può fare); 1 un file, un modello o la
    destinazione non vanno, runtime mancante, memoria insufficiente o generazione fallita; 2 riga di
    comando sbagliata o valore fuori dai limiti; 130 annullato; 141 il programma che legge l'uscita
    (per esempio `head`) l'ha chiusa prima. Etichetta: certo.
- [x] **M3.6, merge temporaneo e genera subito**: `anima-merger generate --merge A B [C] --prompt ...`
  al posto di `--model` unisce i checkpoint in memoria, un tensore alla volta mentre il modello si
  carica, e fa l'immagine con il risultato.
  - Quando usarlo: per provare un merge, un metodo o i pesi di un blocco senza scrivere prima un file
    da 4 GB o più. Il modello unito non viene salvato. Se l'immagine piace, il comando stampa (prima e
    dopo l'immagine) la riga `anima-merger merge ... --precision bf16 --out MERGED.safetensors` pronta,
    che fa lo stesso modello come file: basta cambiare `MERGED` con il nome voluto. Etichetta: certo.
  - Opzioni: le stesse di `merge`, con lo stesso significato: `--method`, `--weights` o `--preset` o
    `--random-seed`, `--low`, `--high` e `--new-blocks`. Senza `--merge` sono un errore d'uso. Non ci
    sono `--precision`, `--prefix` e l'`--out` del merge: il modello si carica comunque in bf16, e
    `--out` resta l'immagine. I pesi si scrivono come in `merge` (`--weights global=0.5`, non
    `--weights 0.5`). In `generate` le LoRA hanno solo `--strength`, quindi un `--weights` scritto
    dopo un `--lora` è rifiutato con un messaggio che lo spiega. Etichetta: certo.
  - Controlli: prima di partire si fanno gli stessi controlli di `merge`. Un errore ferma tutto
    (uscita 1), un avviso viene stampato con la sua etichetta. Il modello A, il primo, deve essere
    quello con più blocchi; le LoRA sono controllate contro i blocchi di A. I file sono solo letti. Se
    un checkpoint cambia dopo l'avvio, anche mentre si calcolano le impronte, la corsa si ferma e dice
    quale file. Etichetta: certo.
  - Nomi di file: un checkpoint con un nome come `x-00001-of-00002.safetensors` è rifiutato, sia con
    `--merge` sia con `--model`, perché sd-scripts lo prenderebbe per una parte di un modello diviso e
    caricherebbe anche gli altri file. Rimedio: rinominare il file. Etichetta: certo.
  - Uguale al file salvato: nella prova reale l'immagine del merge temporaneo è uguale pixel per pixel
    a quella fatta dal file salvato con `merge`. Etichetta: probabile (una prova, due checkpoint da 28
    blocchi). Se per un cambiamento di sd-scripts il merge non venisse applicato, la corsa si ferma con
    un errore invece di fare un'immagine del solo A. Etichetta: certo.
  - Costo: con due checkpoint da 28 blocchi la corsa dura circa 20-25 secondi in più rispetto a un
    checkpoint solo, impronte comprese. I metodi a coseno rileggono le sorgenti una volta in più (circa
    40 secondi in più). La RAM stimata cresce di circa 1,1 GB (`--check` lo mostra). Etichetta:
    probabile a 28 blocchi; in proporzione per 40 blocchi (probabile); mai misurato per 52 blocchi (da
    verificare su Anima). Se la memoria della GPU finisce e si riprova con un profilo più leggero, il
    merge si rifà da capo.
  - RAM che non basta: se la RAM libera basta per l'immagine ma non per il merge, il comando si ferma
    prima di partire e stampa la riga `merge` pronta. Rimedio: salvare il modello e poi usare
    `generate --model` sul file nuovo. Etichetta: certo.
  - Metadati: nel PNG il modello è "temporary merge of A + B". Il JSON dell'app contiene i nomi dei
    file delle sorgenti con la loro impronta (salvo `--no-hash`), il metodo e i pesi, cioè quanto serve
    per rifare il merge. Le cartelle non sono mai salvate. Il nome predefinito dell'immagine è
    `merge_A_sSEED_DATA-ORA.png`. Etichetta: certo.
  - Interruzione: Ctrl+C anche durante il merge funziona come in M3.5b (uscita 130, niente lasciato).
    Etichetta: certo.
- [x] **M3.7a, griglie di immagini**: `anima-merger grid` fa la stessa immagine più volte cambiando
  una, due o tre cose (gli assi `--x`, `--y`, `--z`, scritti `NOME=valore1,valore2,...`), per
  confrontare i risultati fianco a fianco. Ogni cella è un PNG con i propri metadati completi, che
  bastano per rifarla con `generate`. Etichetta: certo.
  - Opzioni di base: le stesse di `generate` (`--model` o `--merge`, `--prompt`, `--lora`, `--steps`,
    `--cfg`, `--seed`, `--check` e le altre). `--out` è la cartella della griglia; senza, se ne crea
    una nuova `grid_MODELLO_DATA-ORA` nella cartella delle immagini. Etichetta: certo.
  - Assi: `seed`, `steps`, `cfg`, `sampler`, `flow_shift`; `prompt` come cerca e sostituisci (il
    primo valore deve essere nel prompt, ogni cella lo sostituisce col suo); `strengthN`, la forza
    della N-esima LoRA (il modo solito per capire quanto è troppo); con `--merge` anche `weight`
    (numeri semplici come `weight=0.3,0.5,0.7`, ognuno diventa `--weights global=VALORE`), `method`
    e `preset`; con `--model` anche `model`, una lista di checkpoint. Si dà prima `--x`, poi `--y`,
    poi `--z`. Al massimo 100 celle; un valore non si ripete (nemmeno scritto diverso, come `4` e
    `4.0`); una virgola non può stare dentro un valore. I valori fuori dai limiti di `generate` sono
    rifiutati prima di partire, col nome del valore. Etichetta: certo.
  - Tempo: tutta la griglia gira in un solo processo. Il text encoder legge i prompt una volta, e le
    celle che usano lo stesso modello (stesso checkpoint o merge, stesse LoRA e forze) si fanno una
    dopo l'altra con il modello caricato una volta. Cambiare seed, passi, cfg, sampler, flow shift o
    prompt non ricarica nulla; cambiare una forza, un peso, un metodo o un modello costa un
    caricamento per valore. Prima di partire il comando stampa celle, caricamenti e una stima del
    tempo (circa 10 s a caricamento, 40 s in più per un merge, 2 s a passo a 1024x1024 su RTX 3060).
    Nelle prove una griglia 3x3 di seed e cfg ha preso il 31% di tempo in meno di 9 `generate`
    separati. Etichetta: probabile (un'altra scheda o un profilo più leggero cambiano i tempi).
  - Memoria: il profilo si sceglie una volta per la cella più pesante e vale per tutta la griglia; i
    latenti delle celle aspettano sulla CPU e sono contati nella RAM. Se la memoria della GPU finisce
    si passa al profilo più leggero e si rifanno solo le celle non ancora scritte. Etichetta: certo.
  - Cartella e ripresa: le celle si chiamano `cell_X-Y[-Z].png` (dalla posizione su ogni asse, da
    01). `grid.json` contiene la definizione, i file dei modelli (percorso, dimensione, data) e
    l'elenco delle celle. Dopo un'interruzione, lo stesso comando con `--out` sulla stessa cartella
    salta le celle già fatte e fa le altre; senza `--out` il messaggio di fine dice la cartella da
    passare. Una cartella con un'altra definizione, o con un modello cambiato (altro percorso,
    dimensione o data), è rifiutata con il nome del file e il consiglio di usare un'altra cartella o
    di rimettere il file. Un'immagine non viene mai scritta sopra un file che esiste. Su un disco
    senza hard link (chiavetta exFAT) `grid.json` non si può scrivere: il messaggio dice di scegliere
    un'altra cartella. Etichetta: certo.
  - Interruzione: Ctrl+C lascia le celle già scritte (uscita 130) e toglie i file incompleti di questa
    corsa. Uscita 1 se qualche cella non è stata fatta: il messaggio dice quante e come riprendere.
    Etichetta: certo.
- [x] **M3.7b, foglio riassuntivo e coda di griglie**.
  - Foglio: alla fine di una griglia si crea `sheet.jpg` nella sua cartella, con le celle ridotte a
    512 px, x sulle colonne e y sulle righe, le etichette `nome = valore` e in testa i valori comuni
    (modello, passi, sampler, dimensione). Con `--z` c'è un foglio per ogni valore di z
    (`sheet_z01.jpg`, ...). Una cella mancante o illeggibile è un riquadro grigio con la scritta. I
    valori lunghi sono accorciati con "…". I PNG originali restano come sono. Etichetta: certo.
  - Rifare il foglio: lo stesso comando `grid` su una cartella completa rifà il foglio in un paio di
    secondi senza caricare modelli. Il foglio vecchio si sostituisce solo se l'ha fatto l'app (lo
    riconosce da un segno nel JPEG); un altro file con quel nome non viene mai toccato, e il messaggio
    dice di spostarlo. Etichetta: certo.
  - Coda: `anima-merger grid --queue FILE [FILE ...]` fa più griglie una dopo l'altra. Nel file c'è
    una griglia per riga, scritta come le opzioni di `grid` senza `anima-merger grid` davanti; le
    righe vuote e quelle che iniziano con `#` sono ignorate, e un `#` dopo uno spazio inizia un
    commento (un `#` dentro una parola, come `knight#2`, resta). Ogni riga deve avere `--out`, così
    rilanciare la coda riprende tutto. Con `--queue` si possono dare solo `--check` e `--no-hash`.
    Al massimo 50 griglie e 1 MiB per file. Etichetta: certo.
  - Prima di partire si controllano tutte le righe; un errore ferma tutto e dice file e riga. Poi si
    stampano le stime di ogni griglia e del totale (probabile). Una griglia completa si salta subito;
    una griglia che fallisce non ferma le altre. Alla fine un riepilogo dice per ogni riga fatta,
    incompleta o fallita; uscita 1 se qualcuna non è completa. Ctrl+C ferma la coda (uscita 130),
    stampa il riepilogo, e le celle scritte restano. Etichetta: certo.
  - Una corsa per cartella: mentre una griglia lavora, la sua cartella ha un file `grid.lock`. Una
    seconda corsa sulla stessa cartella è rifiutata subito, invece di rifare le stesse celle; un blocco
    lasciato da un processo che non esiste più viene sostituito da solo. Etichetta: certo.
  - Uscita più compatta: una riga per cella (`Cell 3/9 written: cell_03-01.png`), poi la cartella e
    i fogli scritti.
- [x] **M3.8a, `blocks`: quali blocchi di una LoRA contano davvero**.
  - Cosa fa: con lo stesso seme e lo stesso prompt genera un'immagine di riferimento (la LoRA alla sua
    forza su tutti i blocchi), una per ogni gruppo di blocchi in cui la LoRA è ridotta a un valore, e
    una con la LoRA spenta. Se togliendo un gruppo l'immagine cambia quasi come togliendo tutta la
    LoRA, quel gruppo porta l'effetto; se non cambia, quel gruppo conta poco per questo prompt. Che il
    confronto mostri dove lavora la LoRA è probabile; quali blocchi portino stile e quali contenuto in
    Anima è da verificare su Anima, e dipende da prompt e seme, quindi conviene provarne alcuni.
  - Tempi: ogni cella ricarica il modello (certo); il comando mostra prima il numero di caricamenti e
    una stima del tempo (probabile). È una griglia con una riga: cartella, `grid.json`, ripresa dopo
    Ctrl+C, blocco della cartella, foglio `sheet.jpg` e `--check` funzionano come in `grid` (certo).
  - Sicurezza del risultato: se la riduzione non si può applicare (un blocco scelto senza pesi
    `lora_up`, o la LoRA non letta esattamente una volta), il comando si ferma con un errore e non dà
    mai l'immagine senza modifica al posto di quella modificata (certo).
  - La LoRA: il primo `--lora` è quello analizzato, alla sua `--strength`. Le altre `--lora` restano,
    ognuna alla sua forza, in tutte le celle, anche in quella con la LoRA analizzata spenta (certo).
    La stessa LoRA data due volte (anche con un altro percorso o un collegamento) e la forza 0 sono
    rifiutate prima di iniziare, con cosa fare (certo). Non c'è `--merge`: l'analisi lavora su un
    checkpoint.
  - `--value V`: il moltiplicatore dei blocchi provati, da -10 a 10 (predefinito 0). La forza
    effettiva di quei blocchi è forza x V: 0 li toglie, 0,5 li dimezza, 1 non cambia nulla (rifiutato),
    un valore negativo li sottrae (certo come calcolo). Si applica moltiplicando i pesi `lora_up` di
    quei blocchi: che equivalga a una forza propria per quei blocchi nel modo in cui sd-scripts applica
    la LoRA è probabile; il confronto con gli altri programmi è da verificare su Anima.
  - Quali parti: vengono scalati solo i blocchi principali del transformer (numerati da 0): adapter,
    embedder e layer finale della LoRA restano al valore pieno, quindi una cella con valore 0 non
    equivale a "off", che toglie tutta la LoRA (certo per cosa fa il comando; quanto contino quelle
    parti è da verificare su Anima).
  - `--groups N`: divide in N gruppi di blocchi consecutivi, il più possibile uguali, i blocchi in cui
    la LoRA ha pesi (predefinito 4). Il numero di blocchi viene letto dai file, non da una lista fissa
    (certo). N non può superare i blocchi che la LoRA tocca.
  - `--blocks LISTA`: al posto dei gruppi, i tuoi blocchi, per esempio `0-10,18-27` o `3,5-7`: ogni
    voce è una cella. I blocchi di una voce dove la LoRA non ha pesi sono esclusi da quella cella, e
    l'etichetta mostra i blocchi davvero scalati. Una voce senza alcun blocco della LoRA, oltre l'ultimo
    blocco del modello, o che scala gli stessi blocchi di un'altra voce, è rifiutata prima di iniziare
    (certo). Al massimo 100 celle in tutto, contando riferimento e LoRA spenta.
  - Etichette e metadati: le celle si chiamano `ref`, `blocks 0-6 @0`, ..., `off`; il valore è scritto
    nel modo più corto che si rilegge uguale. Ogni PNG ha la scala per blocco nelle impostazioni
    (`block_scale`) e nella riga `parameters` (certo).
- [x] **M3.8b, punteggi, immagini di differenza e classifica di `blocks`**.
  - Punteggi per cella (certo per il calcolo, probabile come guida): ogni cella è confrontata con
    `ref`, pixel per pixel sui tre canali, da 0 a 255. La differenza media dice quanto cambia
    l'immagine (0 = identica). La percentuale di pixel cambiati conta i pixel dove un canale cambia di
    più di 8 su 255, così il piccolo rumore non conta. Pochi pixel cambiati con differenza media alta =
    cambiamento concentrato in una zona.
  - Quota dell'effetto (probabile): la differenza della cella diviso quella di `off`, entrambe rispetto
    a `ref`. 100% = cambiare quei blocchi cambia l'immagine quanto togliere tutta la LoRA; 10% = ne
    spiega un decimo. Le quote non devono sommare a 100%, perché i blocchi lavorano insieme; con un
    valore diverso da 0 possono superare 100%.
  - Limite del punteggio (probabile): confronta i pixel, quindi pesa anche gli spostamenti. Una posa
    diversa o capelli spostati danno una quota alta anche se lo stile è lo stesso. La classifica dice
    dove l'immagine cambia, non che tipo di cambiamento è: guarda le immagini prima di decidere.
  - Nessuna classifica: se con la LoRA spenta l'immagine è quasi uguale al riferimento (differenza
    media sotto 0,05 su 255), la LoRA ha cambiato quasi nulla con questo prompt e questo seed, non c'è
    un effetto da ripartire e i gruppi non si ordinano. Prova una `--strength` più alta, un altro
    prompt o un altro `--seed` (probabile).
  - Affidabilità (probabile): un seed e un prompt sono un solo campione; prima di fidarti di una
    differenza piccola riprova con altri seed. Una differenza grande non dice se l'immagine è migliore
    o peggiore, solo che è diversa. Quali blocchi portino stile e quali contenuto è da verificare su
    Anima.
  - Immagini di differenza `diff_NN.png` (certo): una per ogni cella tranne `ref`, in grigio: nero =
    nessuna differenza, bianco = differenza di 64 o più (amplificata 4 volte per vedere anche i
    cambiamenti piccoli). Mostrano dove l'immagine cambia.
  - `blocks.csv` (certo): una riga per cella con numero, etichetta, blocchi, valore, differenza media,
    percentuale di pixel cambiati e quota dell'effetto come frazione (1 = tutto l'effetto). Si apre in
    un foglio di calcolo.
  - Terminale (probabile): alla fine i gruppi sono ordinati per quota, con un aiuto alla lettura.
  - Foglio: sotto ogni cella ci sono la sua immagine di differenza, con una cornice di 1 pixel così si
    vede anche una differenza tutta bianca, e i punteggi. Un foglio con il solo asse x (anche di
    `grid`) va a capo ogni 4 colonne, ogni riga con le sue etichette (certo).
  - Rifare l'analisi: lo stesso comando `blocks` su una cartella completa rifà punteggi, differenze,
    csv e foglio dalle celle in pochi secondi, senza caricare modelli (certo).
  - File: si sostituiscono solo i file fatti dall'app. Un tuo file con uno di questi nomi, o un file
    incompleto `.partial` che non risulta nostro, resta dov'è e il comando lo dice: rimuovilo o
    spostalo e rilancia (certo).
  - Errori (ognuno dice cosa fare): una cella manca o non si legge (rilancia lo stesso comando per
    rifarla); celle di dimensioni diverse (usa la stessa larghezza e altezza per tutta l'analisi);
    memoria insufficiente per leggere una cella (chiudi altri programmi o usa celle più piccole);
    Pillow manca (`anima-merger setup`).
- [x] **M3.8c, asse `scale` di `grid`: regolare un gruppo di blocchi di una LoRA**.
  - Cosa fa: nella griglia cambia la forza di alcuni blocchi di una LoRA, un valore per colonna (o
    riga). 0 li toglie, 0,5 li dimezza, 1 li lascia come sono, un valore negativo li sottrae; da -10
    a 10. Serve a regolare un gruppo già trovato con `blocks`, per esempio
    `--x scale=0,0.5,1 --scale-blocks 12-15 --y strength1=0.8,1` (certo).
  - `--scale-blocks LISTA`: quali blocchi, scritti come `12-15` o `8-11,16-19`. Tutta la lista è una
    sola selezione scalata insieme, non una cella per voce (per una cella per gruppo c'è `blocks`).
    Al massimo 256 voci e blocchi da 0 a 255. Vengono scalati solo i blocchi principali del
    transformer: adapter, embedder e layer finale restano a forza piena, quindi a 0 la LoRA non
    sparisce del tutto (certo per cosa fa il comando; quanto pesino quelle parti è da verificare su
    Anima).
  - `--scale-lora N`: quale `--lora` viene scalata, contando da 1 (predefinita la prima) (certo).
  - Etichetta: dice i blocchi davvero scalati (quelli scelti in cui la LoRA ha pesi) e il valore, per
    esempio `blocks 12-15 x0.5`; con più LoRA anche il numero, `LoRA 2 blocks 12-15 x0.5`. La stessa
    cosa è nei metadati di ogni immagine. Riprendere la cartella con altri blocchi, valori o un'altra
    LoRA scalata è rifiutato (altra griglia) (certo).
  - Valore 1: è la LoRA com'è, la colonna di riferimento; carica il modello come una cella senza
    scala. Ogni altro valore costa un caricamento del modello (certo; il tempo stimato è probabile).
  - Con `--merge`: l'asse funziona anche sopra un merge temporaneo e insieme agli assi `weight`,
    `method` e `preset` (certo, provato). Con l'asse `model` è rifiutato, perché i blocchi della LoRA
    dipendono dal modello.
  - Errori prima di partire, ognuno con cosa fare: asse senza `--scale-blocks` o opzioni di scala senza
    l'asse; `--scale-lora` oltre le `--lora` date; blocchi oltre la fine del modello o in cui la LoRA
    non ha pesi (l'immagine sarebbe uguale alla non scalata); la stessa LoRA data due volte; forza 0
    sulla LoRA scalata; numeri scritti con spazi, `_` o cifre non ASCII (certo).
  - Equivalenza (probabile): scalare i blocchi equivale a una forza propria per quei blocchi nel modo
    in cui sd-scripts applica la LoRA; il confronto con altri programmi è da verificare su Anima.
- [x] **M3.9, `explore`: lancia i dadi sui pesi di un merge**.
  - Cosa fa (certo): dai i checkpoint (`--merge A B`), un prompt e quanti tentativi (`--count`, 8 di
    default, da 1 a 100). Il comando fa altrettanti merge temporanei, ognuno con un peso casuale per
    ogni blocco tra `--low` e `--high`, e un'immagine ciascuno, con lo stesso prompt e lo stesso seed
    dell'immagine. Guardi il foglio, scegli quella che ti piace e il comando ti dà la riga che salva
    esattamente quel merge. Non viene salvato nulla finché non esegui quella riga.
  - Riproducibilità (certo): ogni cella ha un `wseed` (nell'etichetta). I wseed derivano da
    `--explore-seed S`; senza, il comando ne sceglie uno a caso e lo stampa all'inizio per poterlo
    ripetere. Lo stesso S dà gli stessi merge; un `--count` più grande con lo stesso S tiene i primi.
    Stessi modelli, prompt e seed danno la stessa immagine sulla stessa macchina; un'altra scheda o
    versione può cambiarla un po' (probabile).
  - Tenere un risultato (certo, provato: l'immagine fatta dal file salvato è identica alla cella):
    alla fine il comando stampa per ogni cella la riga `anima-merger merge ... --random-seed N --low X
    --high X --out <cartella>/explore_wseed_N.safetensors`, con percorsi completi, e la scrive in
    `explore.txt` nella cartella. Cambia il nome dopo `--out` se vuoi. Il merge si salva in bf16, la
    precisione dell'anteprima.
  - `--low` / `--high` (probabile): peso minimo e massimo di un blocco (default 0 e 1, tra -10 e 10).
    Il significato dipende dal metodo (per `weighted_sum` è la quota del secondo modello). Fuori da 0-1
    il merge esce dai modelli e l'immagine si rompe spesso. `--low` non può superare `--high`.
  - Metodi automatici (probabile): con `cosine_a`, `cosine_b` e `model_stock` i pesi casuali scalano il
    risultato automatico di ogni blocco.
  - Costo (probabile): ogni cella rifà il merge e ricarica il modello: circa 40 s di merge e 10 s di
    caricamento su una RTX 3060, più i passi dell'immagine (circa 100 s a cella a 1024x1024, 30 passi).
    Prima di partire il comando stampa caricamenti e stima. 6-12 celle sono un buon primo tentativo.
  - Affidabilità del confronto (probabile): un'immagine per merge dice poco del merge in generale:
    riprova con un altro `--seed` quelli che ti piacciono prima di fidarti.
  - Ripresa (certo): stesso comando, stesso `--explore-seed`, stesso `--count` e stesso `--out`: le
    celle già scritte si saltano. Un'esecuzione finita non si può allungare: per altri tentativi usa un
    nuovo `--out`. Un altro seed, prompt, metodo, limiti o file è un'altra esecuzione e la cartella la
    rifiuta senza sovrascrivere nulla. Con la cartella completa non si carica nessun modello: foglio ed
    `explore.txt` si rifanno. Un tuo file `explore.txt` non viene mai sostituito: i comandi si stampano
    comunque.
  - Errori (certo): `--weights`, `--preset` e `--random-seed` fissano i pesi, e qui li estrae il
    comando: per pesi tuoi usa `generate --merge` o `grid`. Servono almeno due modelli; il metodo può
    chiederne di più (`add_difference` ne vuole 3).
- [x] **M4.2a, `--events` (opzione globale)**: serve soprattutto all'app, che lancia i comandi come
  processo figlio e ne legge gli eventi (righe di testo, avanzamento, codice di uscita) in JSON, uno per riga.
  Chi la usa da terminale (`anima-merger --events convert ...`) vede JSON invece del testo: va prima del
  comando, non cambia cosa fa il comando e serve a programmi, non a chi legge (certo). Nella guida basta
  una riga nella pagina Coda ("comando equivalente") e il testo di `--help`.

## M1. Core e CLI (Fase 1, circa 4-6 giorni)

Stima rivista il 2026-11-03 (era 2-3 giorni): M0 ne aveva stimati 1,5-2 e git mostra commit su 3
giorni di calendario; le ore effettive non sono misurate. Passi, approvati uno alla volta:

- M1.1, `core/atomic_file.py`: parte binaria di `core/safe_write.py` (controllo della destinazione,
  file `.partial`, sync del file e della cartella, pubblicazione, pulizia); `safe_write.py` resta
  per CSV e testo. Il `.partial` è visibile e con nome casuale (`nome.safetensors.abc123.partial`,
  scelta dell'utente): un run interrotto non lascia file invisibili da 4 GB, e se il run successivo
  sulla stessa destinazione trova dei resti li segnala senza cancellarli, perché potrebbero essere
  di un altro processo attivo.
- M1.2, `core/lora_format/identify.py`: una sola funzione per le regole su cos'è una LoRA, oggi sia
  in `core/inspect/classify.py` sia in `core/blockmap/run.py`, a comportamento invariato.
- M1.3: scrittura progressiva dei safetensors (rivalutare qui la libreria `safetensors`).
- M1.4: `core/precision.py` (lettura di modelli quantizzati in precisione piena, salvataggio fp8
  facoltativo) e conversione kohya e PEFT nei due sensi in `core/lora_format/` (la lettura c'è già).
- M1.5: `core/safety.py`, `core/weights.py` (pesi per blocco).
  Turbo, analizzato il 2026-11-04: il file scaricato (`anima-turbo-lora-v0.2`) è una LoRA PEFT, non un checkpoint; misure in
  `DOCS/anima-format.md`. L'avviso Turbo oggi guarda solo i checkpoint: va esteso alle LoRA, da nome e metadati (da fare con M1.9).
- M1.6, `core/methods.py`: weighted sum, add difference, SLERP, Model Stock, cosine; valutare
  sd-mecha prima di scrivere codice.
- M1.7: `core/remap.py` (F8).
- M1.8: `core/merge_ckpt.py` (F1), anche tra generazioni diverse; ricette nei metadati; `cli.py`.
- M1.9, `core/analyze.py` (F5 su checkpoint): metadati, generazione rilevata e struttura; confronto
  tra due modelli con differenza per blocco (norma L2 di delta, similarità coseno); controlli di
  integrità (NaN/Inf, tensori a zero, dtype incoerenti); export JSON/CSV. Test sui modelli reali e
  chiusura.
- Dipendenze: PySide6 e pytest-qt arrivano con la GUI in M4; torch c'è già da M0.8.
- M1.1 fatto il 2026-11-03: `core/atomic_file.py` e `core/safe_write.py` ridotto a CSV e testo, 1403
  test, copertura 100%; review di `ecc:python-reviewer`, problemi corretti. Un errore di
  lettura di una sorgente durante la scrittura non viene più attribuito al disco di destinazione.
- M1.2 fatto il 2026-11-03: `identify_lora` in `core/lora_format/identify.py`, usata da `inspect` e
  `blockmap`. Uscita identica prima e dopo su 314 LoRA reali e su 6 file non LoRA (checkpoint, text
  encoder, VAE, Flux, Z-Image): CSV di `inspect`, `files.csv`, `groups.csv`, `skipped.csv`. Le LoRA a
  40 e 52 blocchi e quelle danneggiate sono provate solo con i test sintetici. Nessuna nuova
  spiegazione per l'utente: i messaggi non cambiano.
- M1.3 fatto il 2026-11-03: `core/io_write.py`, scrittura nostra perché `safetensors.save_file`
  (0.8.0) vuole tutti i tensori in memoria; la libreria resta solo per i test di compatibilità.
  Prova reale, limite 2 GB: `anima_baseV10` (3,9 GiB, 685 tensori) riscritto in 17 s con picco di 93
  MiB, tensori e dimensione identici; `blb` (840 tensori, 90 metadati) uguale. La libreria legge le
  stesse chiavi e dà valori uguali su 120 tensori campione (prova prima delle ultime correzioni). Review
  di `ecc:python-reviewer` ed `ecc:security-reviewer`, problemi corretti. Non ancora provato:
  caricamento in ComfyUI (M1.8). Il codice è stato scritto prima dei test; i test delle correzioni
  prima del codice.
- M1.4 fatto il 2026-11-04: `core/precision.py`, `core/lora_format/convert.py`, lettura di F8_E4M3 e
  F8_E5M2, `read_raw`. Prove reali, limite 4 GB: 5 PEFT -> kohya -> PEFT con tensori identici (sui 4 file
  che lo hanno si perde solo `sshs_legacy_hash`, che dipende dalla lunghezza dell'header); 6 kohya ->
  PEFT con errore d'effetto fino a 2,06e-4 (scala 0,778) e 0 sulle scale esatte; `anima_baseV10` bf16 ->
  fp32 -> bf16 identico; uscite fp32 7,79, fp16 3,89, fp8 1,95 GiB; picco 847 MiB per l'intera prova.
  CSV di `inspect` identico su 314 LoRA reali. Review di `ecc:python-reviewer` (un problema grave:
  fp8 scaled nel formato attuale di ComfyUI non riconosciuto) ed `ecc:security-reviewer`, corretti.
  Non provati su file reali, assenti dal disco: un Anima in fp8 e il formato `.comfy_quant`, letto
  solo nel codice di ComfyUI.
- M1.5 fatto il 2026-11-04: `core/weights*.py`, `core/safety*.py`, senza torch, solo header. Provato sugli
  header reali: base con aesthetic senza avvisi; base con 2.9B e 3.8B come B dà errore, come A avviso; LoRA
  `blb` su 28, 40 e 52 blocchi; uscita senza `llm_adapter` rifiutata. Review di `ecc:python-reviewer` (due
  problemi gravi: pesi di un'altra generazione presi per copiati, A più piccolo solo un avviso), corretti.
  Decisioni approvate dall'utente: limite anche sul prodotto, decimali con la virgola rifiutati, avviso
  adaLN solo se il fattore è impostato. Turbo da rivedere col modello reale.
- M1.6 fatto il 2026-11-04: `core/methods*.py`, formule nostre; sd-mecha non adottato (MIT, ma porta scipy,
  PyYAML, click e altro, non ha un profilo Anima tra i suoi file e ha un proprio percorso di lettura). Misure
  del 2026-11-04 su `anima_baseV10` e `anima_aestheticV11`, 685 tensori comuni, limite 4 GB (certe sui pesi):
  coseno per tensore circa 0,9999 (minimo 0,99985), differenza relativa mediana 0,3-0,6% nei blocchi, 0 in
  `llm_adapter`; 101 tensori identici; SLERP contro weighted sum a 0,5 entro 0,004% (mediana 0,001%);
  col cosine riscalato k mediano 0,22 / 0,27 / 0,07 nei blocchi 0-10 / 11-17 / 18-27; picco circa 1,2 GB.
  Il cosine con formula assoluta darebbe k circa 0,0002, cioè A: da qui la scelta riscalata dell'utente.
  Peso 0 = A e peso 1 = B identici su tutti i tensori. Model Stock provato solo con un terzo modello
  sintetico: mancano 3 modelli imparentati. Review di `ecc:python-reviewer` (un problema grave: tensore
  più diverso lasciato ad A con intervallo degenere), corretti.
- M1.7 fatto il 2026-11-04: `core/remap_*.py`. Prove reali, limite 4 GB: `blb` e 2 LoRA PEFT 28->40->52 uguali a
  28->52 in tensori e metadati; moduli tutti nel profilo a 40; nessun errore sui modelli a 40 e 52. `merge_key_map`
  con base: sui 685 tensori corrispondenti 609 byte identici e 76 diversi tutti in `llm_adapter`, come misurato
  in M0.7 (per 2.9B e 3.8B); su v1.1 354 tensori dei blocchi cambiano. Prefisso andata e ritorno identico. Pesi
  28->40->52 uguali a 28->52. Review di `ecc:python-reviewer` ed `ecc:security-reviewer`: mappatura corretta, un
  problema grave sul timbro (decideva da solo e non si poteva correggere), corretto. Non provato: caricamento
  delle LoRA rimappate in ComfyUI e il test in Krita con il 2.9B (alla chiusura di M1).
- M1.8a fatto il 2026-11-04: `core/merge_*.py`, `recipe.py`, `hashing.py`. Merge reali, limite 4 GB, picco circa 1,1 GB:
  base+aesthetic a peso 0 e 1 identici alle sorgenti, 0,5 in 65 s con hash, stessa ricetta e stessi tensori due
  volte, solo blocchi 18-27 da B esatto, cosine 133 s, 2.9B+base 55 s, 3.8B v1.1+base con Semantic Connector tenuto.
  ComfyUI di Krita (solo caricamento su CPU, senza generare): merge a 28 e a 40 blocchi riconosciuti come Anima; a
  40 blocchi stesso avviso sui `pos_embedder` del 2.9B originale; LoRA kohya, PEFT e rimappate con 280 moduli, nessuna
  chiave persa. Una LoRA a 28 non rimappata viene caricata su 40 senza avvisi, sui blocchi sbagliati. ComfyUI
  occupa circa 11,8 GB su CPU per un modello: serve `dtype` bf16. Review di `ecc:python-reviewer` ed
  `ecc:security-reviewer` (due problemi gravi: hash bloccato da una FIFO, nomi insoliti con errore grezzo), corretti.
- M1.8b fatto il 2026-11-04: comandi `merge`, `convert`, `remap`, `recipe`. Prove reali da terminale, limite 4 GB: merge
  per blocco con `--check` e ricetta riletta, 2.9B+base con preset `final_blocks`, base come A con 2.9B rifiutato, cartella
  non scrivibile e file mancante con messaggio chiaro, conversione PEFT e prefisso, rimappatura LoRA, checkpoint
  in `remap` rifiutato, Ctrl+C durante un merge: codice 130 e nessun file rimasto. Review di `ecc:python-reviewer`,
  nessun problema grave; corretti Ctrl+C durante l'import di torch, destinazione controllata nel core, testi.
- M1.9 fatto il 2026-11-04: `core/analyze*.py`, `turbo_sign.py`, comandi `analyze` e `compare`. Prove reali: `analyze` di westernMix
  28 s, metadati NeoMerger mostrati, nessun percorso nel JSON; `compare` base e aesthetic 0,56% nei blocchi; base e 2.9B 560
  tensori identici, come M0.7; base e westernMix 0,63%, 43 s. Review di `ecc:python-reviewer` (un problema grave:
  'non sono pesi addestrati' detto come certo), corretti. Test di integrazione su modelli reali: 46 passati, 2 falliti
  perché assumevano nessuna LoRA reale con moduli in `llm_adapter`: il Turbo ne ha; aggiornati, poi l'intera suite: 48 passati.
- Criteri di uscita di M1, verificati il 2026-11-04: merge per blocco e conversioni da CLI, sì; peso 0 = A e peso 1 = B su
  sintetici e reali, sì; 28→40→52 uguale a 28→52 e all'indietro rifiutata, sì; PEFT → kohya → PEFT identico nei tensori (si perde
  `sshs_legacy_hash`, che dipende dall'header), sì; il confronto trova i blocchi modificati e l'integrità segnala NaN e
  zeri, sì; combinazioni incompatibili note rifiutate col messaggio, sì; copertura 100%. Non provati: immagini generate.
- Criterio di uscita: merge per blocco e conversioni da CLI; test numerici (peso 0 = A, peso 1 =
  B) su modelli sintetici; rimappatura 28→40→52 uguale a 28→52 e rimappatura all'indietro
  rifiutata; PEFT → kohya → PEFT identico; il confronto trova i blocchi modificati in un modello
  sintetico e l'integrità segnala NaN e tensori a zero inseriti apposta; ogni combinazione
  incompatibile nota viene rifiutata con il suo messaggio; copertura >= 80%.
- Test in Krita con il 2.9B, prima parte, fatto dall'utente il 2026-11-06: il 2.9B da solo genera senza problemi; con
  `blb` non rimappata (fatta per 28 blocchi) la LoRA viene caricata senza errori né avvisi e cambia l'immagine rispetto
  al modello solo, ma il soggetto quasi non si vede ("come un'epoca 1 su 10"). Conferma in generazione quello visto in
  M1.8a: Krita non avvisa, e la LoRA finisce sui blocchi 0-27 del 2.9B, che non corrispondono a quelli del 2B (certo
  per il caricamento silenzioso; probabile che l'effetto debole venga dai blocchi sbagliati). Creata la versione
  rimappata `loras/_anima/TEST/blb_remap40.safetensors` (`remap --blocks 40`, sorgente 28, 91,9 MB, `inspect`:
  kohya-40). Poiché il 2.9B contiene i blocchi del 2B identici (M0.7, M1.7), ci si aspetta che la rimappata dia un
  effetto vicino a quello sul 2B (probabile). Seconda parte, fatta dall'utente il 2026-11-06: con le LoRA rimappate il
  2.9B genera "molto bene", il soggetto c'è, a differenza della non rimappata. La rimappatura 28->40 è quindi confermata
  in generazione (certo per l'osservazione dell'utente su `blb`; probabile per le altre LoRA a 28 blocchi). Non provati:
  ControlNet LLLite sul 2.9B.
- Stato: chiusa il 2026-11-06. Tutti i passi fatti (M1.1-M1.9), test in Krita con il 2.9B superato; `feat/m1-foundations`
  unito in `main`. Rimandato: ControlNet LLLite sul 2.9B.

## M2. LoRA e compatibilità (Fase 2, circa 5-7 giorni)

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

Specifica approvata dall'utente il 2026-11-06, con tutti i consigli proposti. Stima rivista: 5-7 giorni
(M1 ha richiesto più della stima). Branch `feat/m2-lora`. Passi, approvati uno alla volta, ciascuno con
`ecc:tdd-guide`, review, prova reale con limite di memoria e commit su richiesta:

- M2.1, `core/lora_delta.py`: la modifica di ogni modulo (`up·down · alpha/rank · forza · peso del
  blocco`) in fp32, base comune di bake, merge, estrazione e compatibilità; moduli di attenzione e MLP,
  adaLN e `llm_adapter`.
- M2.2, F2 bake, `core/lora_apply.py`, comando `bake`: checkpoint e N LoRA, forza anche negativa e
  pesi per blocco per ciascuna; lettura un tensore alla volta; ricetta nei metadati; misura della
  parte della modifica persa arrotondando in bf16 (questione aperta 6).
- M2.3, F3 merge, `core/lora_merge.py`, comando `lora-merge`: concatenazione dei rank (default, senza
  perdite), pesi negativi, fusione con SVD fino a un rank scelto con l'energia conservata per modulo,
  scelta dei metadati.
- M2.4, F3 resize, `core/lora_resize.py`, comando `lora-resize`: rank fisso o dinamico (`sv_ratio`,
  `sv_cumulative`, `sv_fro`, `sv_knee`), il rank richiesto fa da massimo.
- M2.5, F4 estrazione, `core/lora_extract.py`, comando `extract`: base e modello addestrato -> LoRA,
  SVD per modulo; rank fisso o dinamico; CPU o CUDA.
- M2.6, F5 analisi delle LoRA in `analyze`: rank e alpha per modulo, norma effettiva per modulo e
  per blocco, tag e trigger word, parte text encoder, avviso Turbo sulle LoRA (rimasto da M1.5).
- M2.7, F6 compatibilità, `core/compat.py`, comando `compat`: coseno per modulo, sovrapposizione
  dei sottospazi, forza totale (rispetto al checkpoint con `--base`), peso su `k`/`v` della
  cross-attention, adaLN; semaforo e suggerimenti con etichetta; calcolo sulle matrici r×r.
- M2.8, confronto tra epoche dentro `compat`: crescita per epoca e per blocco, rischio di
  "cottura", epoca consigliata.
- M2.9, F6 rimedi, `core/compat_fix.py`: un solo rimedio, la proiezione (NP-LoRA) con quantità,
  direzioni e lato (`output` di default, `input` come nell'articolo; il Gram-Schmidt sulle `down` è il
  lato d'ingresso con tutte le direzioni e quantità 1, solo quando `up` ha rank pieno); nuova LoRA e
  conflitto rimisurato. M2.9a il core, M2.9b il comando `compat-fix`.
- M2.10, prove reali e chiusura: epoche di `blb`, LoRA di personaggio contro stili `@`, bake ed
  estrazione su `anima_baseV10`; in Krita il checkpoint con la LoRA applicata deve dare la stessa
  immagine di checkpoint più LoRA.

Decisioni (2026-11-06): LoRA di una generazione più piccola nel bake rimappata in memoria con avviso,
più grande rifiutata; parte text encoder scartata con avviso o salvata in una LoRA a parte (bake nel
Qwen3 dopo la 0.1); moduli `llm_adapter` applicati come in ComfyUI (probabile, da confermare in Krita);
LoRA prodotte in kohya, PEFT come opzione; estrazione di default sui 10 moduli di attenzione e MLP per
blocco, rank 32 fisso, CPU (adaLN, `llm_adapter`, rank dinamico e CUDA su richiesta, VRAM controllata
prima); soglie di F6 da test sintetici e letteratura, etichetta "da verificare su Anima", tarate in M3
con F7; epoche da una cartella (nomi `-000005`) o da un elenco; formule del rank riprese da
`sd-scripts/networks/resize_lora.py` (Apache-2.0) e citate in `THIRD_PARTY_NOTICES.md`; arrotondamento
bf16 misurato per tensore con avviso sopra una soglia (per esempio 10%, da verificare) e consiglio
fp32; spiegazioni aggiunte da ogni passo alla lista "Spiegazioni per l'utente".

- M2.1 fatto il 2026-11-06: `core/lora_delta*.py`, 3136 test, copertura 100%. Prova reale, limite 4 GB: la
  norma della modifica di ogni modulo coincide con `blockmap` (scarto massimo 4e-10) su `blb` e sulla LoRA Turbo;
  `blb` sul base e sull'aesthetic (i due prefissi) 280 moduli; Turbo 508, di cui 60 in `llm_adapter`, tutti
  "non verificati"; `fantastyle` 280 moduli del DiT e 196 del text encoder esclusi e segnalati; `blb_remap40` sul
  2.9B accettata. Review di `ecc:python-reviewer`, nessun problema grave; il più importante (MEDIUM, confermato
  sui file reali): `blb` non rimappata sul 2.9B era accettata in silenzio sui blocchi sbagliati, ora è rifiutata
  con l'invito a rimapparla. Corretti anche: test del prefisso `model.diffusion_model.`, un solo controllo delle
  forme, lettore sul file sbagliato rifiutato, scala presa dal modulo. Rimandati a M2.2: rimappatura in memoria
  (riusando il codice di `remap`), somma in un solo accumulatore, moduli con peso 0 saltati, avviso sui moduli non
  verificati (`llm_adapter`). Una LoRA senza moduli nei blocchi principali viene presa per una LoRA a 28 blocchi
  (come in `remap`). Nessuna nuova spiegazione per l'utente: il rifiuto per generazione diversa riusa il testo
  della M0.5 ("non entra in questa generazione"), da aggiornare in `guide/` con il consiglio di rimappare.
- M2.2 diviso in due parti (approvato il 2026-11-06): M2.2a bake nel core, M2.2b comando `bake` e parte text
  encoder salvata a parte.
- M2.2a fatto il 2026-11-06: `core/lora_apply*.py`, `core/recipe_bake.py` (ricetta schema 2; quelle dei merge
  restano schema 1, identiche), `core/output_destination.py` (controlli della destinazione comuni a merge e bake),
  rimappatura in memoria con `LoraSource.remapped` e lo stesso codice di `remap`; 3285 test, copertura 100%. Prove
  reali, limite 4 GB, circa 50 s e picco circa 700 MiB per bake: `blb` sul base 280 tensori cambiati; `blb` a 28
  blocchi sul 2.9B rimappata in memoria identica byte per byte al bake di `blb_remap40` (928 tensori); Turbo con
  avviso Turbo e 60 moduli `llm_adapter` non verificati; `fantastyle` con 196 moduli text encoder esclusi;
  `recipe` e `inspect` leggono le uscite. Questione aperta 6, misurata sui pesi (certo per i numeri): in bf16 si
  perde in media il 12,3% della modifica di `blb` (peggiore 59%, blocco 27 `cross_attn.v_proj`), 22,5% di
  `fantastyle`, 64% della Turbo; in fp32 circa 0. Dal codice di ComfyUI: Anima gira in bf16 di default e una
  LoRA caricata viene sommata e arrotondata in bf16 allo stesso modo, quindi la stessa perdita c'è anche in Krita
  con la LoRA caricata normalmente e un checkpoint fp32 viene eseguito in bf16 (salvo `--fp32-unet`); il bake bf16
  dovrebbe comportarsi come la LoRA caricata (probabile; in M2.10 le immagini sono vicine ma non identiche, e il
  fuso bf16 e quello fp32 sono identici). L'avviso lo dice come
  informazione, non come invito a usare fp32. I blocchi inseriti del modello più grande non ricevono niente, come
  nel file di `remap`. Review di `ecc:python-reviewer`: nessun problema grave; corretti l'avviso sulla generazione
  stimata (ora comincia dalla stima e dice come correggerla; il bake prosegue, come `remap`), la misura saltata in
  fp32, test sui moduli con peso 0 mai letti e sull'uso scorretto del segno di rimappatura, e piccoli punti.
  Rimandato: l'impronta dei file presa dopo la lettura degli header, in merge e bake insieme (L3).
- M2.2b fatto il 2026-11-06: comando `bake` (`cli_bake*.py`), parte text encoder salvata a parte
  (`core/lora_te_plan.py`, `core/lora_te_split.py`), `core/source_limits.py`; 3418 test, copertura 100%, 48 test di
  integrazione passati. Prove reali da terminale, limite 4 GB: opzione prima di `--lora` rifiutata con codice 2;
  `--check` di `blb` sul 2.9B (rimappatura in memoria, spazio su disco) senza creare file; `blb` sul base identico byte
  per byte al bake del core; `blb` a 0,8 con blocchi 18-27 a 0 più `fantastyle` a 0,5 con `--te-dir`: 100 moduli a
  peso 0 saltati, file text encoder da 10 MB riconosciuto da `inspect` come kohya+te, senza chiavi `anima_merger.*`
  della sorgente; `--weights` sbagliato sulla seconda LoRA nominato come "LoRA 2 (...)"; Ctrl+C con `--te-dir`:
  codice 130, nessun file rimasto. Review di `ecc:python-reviewer` ed `ecc:security-reviewer`, nessun problema grave;
  corretti: file text encoder tenuti se il checkpoint era già pubblicato, cancellazione solo dei file con l'identità
  registrata, file pubblicato con sincronizzazione fallita, chiavi `anima_merger.*` tolte dai metadati copiati, errori
  che nominano la LoRA, test che controllano il file prodotto, spazio su disco con i file text encoder e controllato
  subito, nomi (NFC e maiuscole, lunghezza con `.partial`, separatori Unicode). Restano: `--check` si ferma al primo
  errore del piano text encoder invece di elencarlo con gli altri; la stima dello spazio conta solo i tensori.
- Studio del 2026-11-07, prima di M2.3 (script e CSV in `~/.cache/anima-merger-dev/study_acl_ngl/`, fuori dal repo):
  due LoRA dell'utente sullo stesso soggetto, stesse impostazioni e circa 6200 passi, `acl` con 69 immagini e `ngl`
  con 349. Coseno delle modifiche 0,083 (soggetti diversi, `acl` contro `blb`: 0,024; stesso training, epoca 6 contro
  finale 0,98, epoca 2 contro finale 0,83; le prime epoche dei due training sono già a 0,07); parte comune nei blocchi
  13-20 (0,10-0,18), quasi nulla nei blocchi 0-10; `ngl` più debole del 18%, soprattutto nei blocchi 22-27. Somma a
  rank 32 con SVD: 97,5% dell'energia. Certo sui pesi. In Krita l'utente ha usato le due LoRA a 0,4 ciascuna con
  buoni risultati, con l'impressione (da verificare) che `ngl` dia reattività e varietà e `acl` precisione sul soggetto.
  Serve a tarare le soglie di M2.7: un coseno basso non vuol dire soggetti diversi.
- M2.3 diviso in due parti (approvato il 2026-11-07): M2.3a merge nel core, M2.3b comando `lora-merge`.
- M2.3a fatto il 2026-11-07: `core/lora_merge*.py`, `core/recipe_lora_merge.py` (ricetta schema 3, letta da `recipe`;
  schema 1 e 2 invariati), `core/lora_findings.py` (avvisi comuni a bake e merge, testi del bake invariati),
  `core/lora_format/names.py` (nomi kohya e PEFT, ora usati anche da `convert`), `cli_recipe_lora_merge.py`; 3629
  test, copertura 100%, 51 test di integrazione passati. `concat` affianca i fattori (segno e scala su `up`, alpha
  uguale al rank); `svd` con due QR e la SVD della matrice piccola R×R in float64, senza costruire la matrice piena, in
  due passate (l'energia va nella ricetta, che sta nell'header). Prove reali, limite 4 GB: `acl` 0,4 + `ngl` 0,4 in
  `concat`, rank 64, 183,6 MB, ogni modulo uguale a 0,4·acl + 0,4·ngl entro 1,6e-3 (arrotondamento bf16); la stessa
  in `svd` rank 32, 91,9 MB in 3,2 s, energia 97,52% come nello studio; `blb` 0,8 + `fantastyle` 0,5, rank 8-40, 280
  moduli del DiT e 196 del text encoder con avviso; `inspect` e `recipe` leggono le uscite. Nel test di integrazione il
  bake della LoRA fusa coincide con il bake delle due LoRA separate (fp32, entro 1e-4). Review di
  `ecc:python-reviewer` ed `ecc:security-reviewer`, nessun problema grave; corretti: dimensione dei metadati misurata
  sul JSON scritto e controllata prima di hash e SVD, limite dei tag applicato mentre si sommano, metadati costruiti una
  volta, voci copiate da `first` e `all` con caratteri di controllo o troppo lunghe saltate con avviso, `first` senza
  `ss_network_args`, avviso per le chiavi di training tolte, energia di una somma che quasi si annulla, testo
  dell'avviso di energia, test più forti (svd con rimappatura e con text encoder, un modulo alla volta). Non cambiato:
  la scala resta tutta su `up` (in fp16 forze molto piccole possono finire nei subnormali, con avviso; `down` resta
  quella della sorgente). Le uscite della prova sono in `~/.cache/anima-merger-dev/m23/`; `acl04_ngl04_concat` serve
  alla prova in Krita di M2.10 (stessa immagine delle due LoRA caricate a 0,4).
- M2.3b fatto il 2026-11-11: comando `lora-merge` (`cli_lora_merge*.py`; `cli_bake_parser.py` rinominato in
  `cli_lora_groups.py`, con i gruppi `--lora` e i testi propri di `bake` e `lora-merge`), `free_space` in
  `cli_run.py` comune a bake e lora-merge, `io_write.planned_file_bytes` (la stima dello spazio di `lora-merge` conta
  header e ricetta; `bake` conta ancora solo i tensori), testo comune `FLOAT32_ADVICE` per i valori oltre il float32
  (bake e merge). 3732 test, copertura 100%, 52 test di integrazione passati. Review di `ecc:python-reviewer` ed
  `ecc:security-reviewer`, nessun problema grave; corretti: conteggio dei moduli lasciati fuori (contava i moduli
  per LoRA come moduli del file), nota sulla generazione solo quando c'entra, stima dello spazio sull'intero file,
  testo dell'errore float32, svista nell'help, `prepare_merge` riusato, test dell'ordine riepilogo-errore. Prova reale
  da CLI, limite 4 GB: `acl` 0,4 + `ngl` 0,4 in concat (183,6 MB, 2,7 s) e in svd rank 32 (energia 97,5%, moduli più
  deboli 95,2% nei blocchi 22-26) danno tensori identici (differenza 0) alle uscite di M2.3a; `blb` 0,8 + `fantastyle`
  0,5 con `blocks.0-13=0` in PEFT: senza `--no-te` rifiutato con il consiglio, con `--no-te` scritto (103,3 MB, rank
  32-40, 140 moduli su 560 lasciati fuori) con l'avviso sulla parte text encoder tolta; `recipe` e `inspect` leggono le
  uscite. Uscite in `~/.cache/anima-merger-dev/m23b/`.
- M2.4 diviso in due parti (approvato il 2026-11-11): M2.4a resize nel core, M2.4b comando `lora-resize` (con CSV per
  modulo) e regole del rank anche in `lora-merge --mode svd`.
- M2.4a fatto il 2026-11-12: `core/lora_rank_rules.py` (regole `fixed`, `sv_ratio`, `sv_cumulative`, `sv_fro` dalle
  formule di sd-scripts, Apache-2.0, citate in `THIRD_PARTY_NOTICES.md`; `sv_knee` come Kneedle sull'energia
  cumulativa, con il parametro che moltiplica il gomito), `core/lora_resize*.py` (resize come merge di una sola LoRA
  in svd con la regola), svd di `lora_merge` con regola e due passate (la prima sceglie i rank, la seconda scrive con
  quei rank), ricetta schema 3 con `operation` e regola (le ricette già scritte restano identiche), `recipe` mostra
  "Operation: LoRA resize". 3937 test, copertura 100%, 54 test di integrazione passati. Review di
  `ecc:python-reviewer` ed `ecc:security-reviewer`: l'unico punto grave era `sv_knee` copiato da ComfyUI-KJNodes,
  la cui formula cerca il gomito di curve che salgono e sui valori singolari (che scendono) dava rank 2 o tutto a
  seconda degli arrotondamenti; sostituito con Kneedle sull'energia cumulativa (gomito 16 su "piatto e poi crollo",
  11 su un decadimento esponenziale). Corretti anche: valori enormi nella ricetta (OverflowError invece di "ricetta
  non valida"), seconda passata con i rank pianificati (niente errore di rank cambiato), testo del text encoder nel
  resize, caratteri bidi e invisibili nei metadati copiati con `first`/`all`, ordine dei campi della richiesta,
  avviso dei moduli già piccoli solo quando il rank chiesto supera quello di un modulo. Non cambiato: con rank fisso
  un modulo nullo resta al rank chiesto (in kohya scende a 1), così il rank fisso si pianifica dai soli header.
  Prova reale, limite 4 GB, `acl` rank 32 (91,9 MB): `fixed` 16 46,0 MB, energia 88,1% (moduli più deboli 70-75%,
  MLP dei blocchi 24-27); `sv_fro` 0,95 rank 2-25 (mediana 16) 44,6 MB, energia 90,9%; `sv_knee` 1 rank 1-13
  (mediana 7) 20,1 MB, energia 73,7%; rank pieno 32 uguale alla sorgente entro lo 0,6% relativo (arrotondamento
  bf16; in fp32 entro 1e-4 nel test di integrazione); circa 1,5 s ciascuno. Uscite in `~/.cache/anima-merger-dev/m24/`;
  `acl_fixed16` e `acl_fro095` servono alla prova in Krita di M2.10.
- M2.4b fatto il 2026-11-12: comando `lora-resize` (`cli_lora_resize*.py`), `cli_rank_options.py` con
  `--rank-method`/`--rank-param` comuni a `lora-resize` e `lora-merge` (i nomi `--method`/`--param` previsti sono
  cambiati perché `merge --method` vuol dire altro), CSV per modulo, `core/escape.csv_text_cell` unica per tutti i CSV
  (prima in quattro copie; quella di `blockmap` non trattava tab e a capo iniziali). 4086 test, copertura 100%, 55
  test di integrazione passati. Review di `ecc:python-reviewer` ed `ecc:security-reviewer`, nessun problema grave;
  corretti: testo dell'help di `--metadata merged` (diceva "come first", ma non copia testo libero), `--check` che
  leggeva i fattori anche con errori già trovati, copie della neutralizzazione del CSV, "al massimo circa" per lo
  spazio con una regola in `lora-merge`, un solo messaggio per `--rank` e `--rank-param` mancanti, messaggio dopo un
  errore del CSV, energia del CSV a 6 cifre. Prova reale da CLI, limite 4 GB: le quattro regole su `acl` danno tensori
  identici (differenza 0) alle uscite di M2.4a; `--check --csv` con `sv_fro` 0,95 in 2,2 s, 280 righe; destinazione
  esistente fermata prima di leggere i fattori; `lora-merge` di `acl` 0,4 + `ngl` 0,4 in svd con `sv_fro` 0,95 e
  massimo 64: rank 3-28 (mediana 21), 57,4 MB contro 183,6 MB della concat, energia 90,8%. Uscite in
  `~/.cache/anima-merger-dev/m24b/`.
- M2.5 diviso in due parti (approvato il 2026-11-12): M2.5a estrazione nel core, M2.5b comando `extract`.
- M2.5a fatto il 2026-11-12: `core/lora_extract*.py`, `core/recipe_lora_extract.py` (ricetta schema 4, letta da
  `recipe`), `cli_recipe_lora_extract.py`. SVD esatta per i moduli piccoli, altrimenti una SVD veloce randomizzata
  scritta nel progetto (generatore con seed proprio, margine 10, 4 iterazioni, differenza scalata prima del calcolo),
  parametri registrati nella ricetta; niente taglio al quantile e niente soglia come in sd-scripts. 4300 test,
  copertura 100%, 56 test di integrazione passati. Review di `ecc:python-reviewer` ed `ecc:security-reviewer`,
  nessun problema grave; corretti: col rank fisso una sola SVD per modulo (prima due) e energia non registrata nella
  ricetta, pesi enormi che facevano fallire la SVD veloce senza spiegazione, stesso file due volte ora errore subito,
  parametri della SVD nella ricetta, 4 iterazioni invece di 2 (su differenze piatte 2 tenevano circa l'82%
  dell'ottimo), memoria della norma senza copie in float64, controllo dell'energia tra le due passate, tipo più
  largo con tipi misti, testo dell'avviso sotto il 90%. L'agente ha scritto una volta `rm -f /dev/null` in un comando:
  bloccato dal controllo dei permessi, niente eseguito. Prove reali, limite 8 GB, picco circa 650 MB:
  base contro `m22/A` (blb cotta in bf16) a rank 32 in 138 s: energia 98,6%, errore relativo dei prodotti rispetto a
  `blb` mediana 1,9%, massimo 44% su `blocks.27.cross_attn.v_proj`; sui tre moduli peggiori la SVD esatta dà lo stesso
  errore, quindi è l'arrotondamento bf16 del bake (in quei moduli la LoRA vale lo 0,2-0,5% del peso e il rumore bf16 fino
  al 59% della LoRA), non la SVD. Base contro aesthetic: rank 32 in 136 s, 91,9 MB, energia 17,4%; `sv_fro` 0,95 con
  massimo 128 in 128 s, rank 66-128 (quasi tutti al massimo), 365,5 MB, energia 32,4%: la differenza è ad alto rank,
  piccola (0,6-0,9% del peso) e più forte nei blocchi 15-19 e 0, più debole nei blocchi 3-6. Uscite in
  `~/.cache/anima-merger-dev/m25/`; `aes_rank32` e `blb_rank32` servono alla prova in Krita di M2.10.
- M2.5b fatto il 2026-11-12: comando `extract` (`cli_extract*.py`), `cli_op_report.py` con avvisi, spazio su disco e
  scrittura del CSV comuni a `lora-merge`, `lora-resize` ed `extract`, `csv_number` (6 cifre significative, ora anche
  nel CSV di `lora-resize`, che prima arrotondava a 6 decimali), metodi del rank limitabili per comando. 4431 test,
  copertura 100%, 57 test di integrazione passati. Review di `ecc:python-reviewer` ed `ecc:security-reviewer`,
  nessun problema grave; corretti: copie del codice comune, numeri del CSV, testi (tempo con hash compresi,
  `sv_fro` con massimo 128, messaggio dopo un errore del CSV, `--include attn_mlp`), il massimo 32 di default detto
  nel riepilogo. Trovato un difetto dei test di `bake --te-dir` (M2.2b): simulavano un file sostituito cancellandolo
  e ricreandolo, e su ext4 l'inode viene riusato subito, quindi passavano solo su `/tmp` (tmpfs); corretti, e nel
  prodotto l'identità dei file text encoder scritti ora comprende anche dimensione e data di modifica, così un file
  sostituito non viene preso per nostro e cancellato. I test si fanno girare anche con la cartella temporanea su ext4.
  Prove reali da CLI, limite 8 GB: `--check` base contro aesthetic in 2 s; base contro `m22/A` a rank 32 in 144 s,
  tensori identici (differenza 0) all'uscita di M2.5a; base contro aesthetic con `sv_fro` 0,95 senza `--rank` in 225
  s: tutti i moduli fermi al massimo 32, energia 17,4%, e il riepilogo lo aveva detto; il CSV (280 righe) dà come
  componenti più cambiati `k_proj` (0,91% in media) e `mlp.layer1` (0,88%), meno `output_proj` (0,67%); lo stesso
  file come base e tuned è fermato prima di leggere; `sv_knee` è rifiutato con il consiglio. Uscite in
  `~/.cache/anima-merger-dev/m25b/`.
- M2.6 diviso in due parti (approvato il 2026-11-12): M2.6a analisi nel core, M2.6b `analyze` sulle LoRA.
- M2.6a fatto il 2026-11-12: `core/lora_analysis*.py`, `core/lora_training_info.py`, `lora_training_dataset.py`,
  `lora_setting.py`, `lora_tags.py`, `lora_tag_frequency.py` (parser dei tag spostato da `lora_merge_metadata.py`).
  4761 test, copertura 100% (anche con la cartella temporanea su ext4), 61 test di integrazione passati. Review di
  `ecc:python-reviewer` ed `ecc:security-reviewer`: tre punti gravi trovati con file costruiti apposta e corretti
  (una data di addestramento ai limiti del calendario che faceva andare in crash l'analisi; fattori finiti ma enormi,
  intorno a 3e38, che facevano fallire la SVD; un `ss_tag_frequency` con nomi lunghissimi e migliaia di tag che
  bloccava la ricerca delle trigger per ore). Corretti anche: candidate trigger con un numero di immagini stimato,
  tag con cifre nei nomi (`abc2`, `1girl`), varianti a 40 e 52 blocchi contate sul profilo a 28 (in `analyze_lora`
  sono ora riconosciute; il limite di `inspect` descritto in M5 resta), testi lunghi mostrati accorciati invece di
  "non leggibili", messaggio dedicato per un checkpoint, nome del file reso innocuo, avviso sul dim con rank per
  modulo, totali per blocco e componente nel core. L'agente aveva lanciato un test di integrazione mentre girava
  un'altra serie: nessun danno (limite di memoria), ma la regola "una cosa pesante alla volta" va ripetuta.
  Prove reali, limite 4 GB, meno di 2 s per file: `acl` e `ngl` 280 moduli a rank 32 con dim e alpha giusti, trigger
  `acl` e `ngl` dal nome di output (le altre candidate sono descrizioni comuni: `photo`, `photorealistic`, `1girl`);
  rank effettivo al 90% mediana 16 (`acl`) e 17 (`ngl`), coerente con il resize `sv_fro` 0,95 di M2.4a; blocchi più
  forti 15-17 in tutte e due, come nello studio del 2026-11-07; MLP circa il 40-44% dell'energia. `fantastyle`: rank
  8, 196 moduli text encoder (norma 1,5 contro 3,6 del DiT), trigger `fantastyle` dal nome della cartella, Prodigy
  con learning rate 1. La LoRA Turbo PEFT: 508 moduli, adaLN 41% dell'energia, rank effettivo al 90% mediana 2 (molto
  più bassa del rank 32 dichiarato; corretto in M2.6b: quella mediana metteva insieme gruppi diversi e i moduli
  nulli, per gruppo i blocchi hanno mediana 19, gli adaLN 1-2, cioè modifiche quasi a rank 1) e i 60 moduli
  `llm_adapter` esattamente nulli: in questo file la parte
  `llm_adapter` non cambia niente (certo sui pesi). Script in `~/.cache/anima-merger-dev/m26/`.
- M2.6b fatto il 2026-11-12: `analyze` sceglie da solo tra checkpoint e LoRA (`cli_analyze_lora*.py`,
  `core/lora_analysis_export.py`); etichette di affidabilità e `finding_text` spostati in `cli_op_format.py` e usati da
  tutti i comandi. 4860 test, copertura 100% (anche su ext4), 64 test di integrazione passati. Review di
  `ecc:python-reviewer` ed `ecc:security-reviewer`: nessun problema grave; file con escape, bidi e caratteri di
  controllo nel nome, nei metadati e nei tag non arrivano mai grezzi nel terminale, nel JSON o nel CSV. Corretti:
  etichette scritte in due modi, `--source-blocks` ignorato su un checkpoint di generazione non supportata, percorso
  completo del file nei messaggi del JSON, colonna `group` del CSV, nota sulla generazione ripetuta, barra con quota
  non finita. Prove reali: su `anima_baseV10` l'uscita è identica byte per byte all'ultimo commit (con e senza
  `--header-only`, codice vecchio estratto con `git archive`); `acl` con `--json` e `--csv` (144 KB e 23 KB): mappa
  dei blocchi nel terminale con 15 e 17 i più forti, rank effettivo al 90% mediana 16, trigger `acl` dal nome di
  output, impostazioni e durata dell'addestramento (3 h 42 min); Turbo: avvisi Turbo e moduli non verificati,
  adaLN 40,9% dell'energia, 60 moduli nulli; `fantastyle`: text encoder a parte, trigger dal nome della cartella
  `14_Fantastyle`. Uscite in `~/.cache/anima-merger-dev/m26b/`.
- M2.7 diviso in due parti (approvato il 2026-11-12): M2.7a compatibilità nel core, M2.7b comando `compat`.
- M2.7a fatto il 2026-11-12: `core/compat*.py` (14 file, torch solo in `compat_measures.py` e `compat_run.py`),
  `core_left_basis` in `lora_merge_factors.py`. 5000 test, copertura 100% (anche su ext4), 67 test di integrazione
  passati. Il TDD della prima stesura è stato fatto a metà (per molti gruppi il rosso era ottenuto disattivando
  funzioni già scritte); la revisione ha giudicato i test solidi perché confrontano ogni misura con il calcolo sulla
  matrice piena e con casi esatti, e le correzioni sono state fatte con il test prima. Review di
  `ecc:python-reviewer` ed `ecc:security-reviewer`: matematica corretta; corretti il suggerimento "abbassa B" (abbassava
  sempre la seconda LoRA anche se più forte: con B il doppio di A suggeriva B a 0,25 invece di A a 0,9), suggerimenti
  anche per blocchi e somme di più LoRA, "limita i blocchi" solo se resta il 40% dell'energia, overflow con forze
  assurde (circa 1e115), LoRA di larghezze diverse che mandavano in errore torch, sovrapposizione al netto del caso
  (nei moduli piccoli il caso vale già circa 0,5), soglie della somma scalate con il numero di LoRA, nome del campo
  della base. Prove reali, limite 8 GB, 2-3 s per coppia: acl+ngl coseno 0,083 come lo studio, blocchi in comune 17,
  16, 15, 14 (0,14-0,18), forza 1,34, verde; acl+blb 0,024, verde; acl+`@manara` 0,004, verde; acl+Turbo 0,000 e
  Turbo con adaLN al 41%, verde; `blb` epoca 4 contro la finale 0,974, sovrapposizione 0,95, rosso, con l'avviso
  "stessa trigger `blb`" e i suggerimenti abbassa e trigger distinte; quattro LoRA (acl, ngl, blb, fantastyle) tutte
  le coppie verdi, somma 1,60 verde; acl 0,4 + ngl 0,4 con `--base anima_baseV10` in 18 s: la somma cambia l'1,0% dei
  pesi toccati (blocchi 0, 17, 15, 1 i più cambiati, 1,3-1,7%). Script in `~/.cache/anima-merger-dev/m27/`.
- M2.7b fatto il 2026-11-12: comando `compat` (`cli_compat*.py`, `core/compat_export.py`), `cli_lora_entries.py`
  estratto da `lora-merge` e condiviso. 5132 test, copertura 100% (anche su ext4), 69 test di integrazione passati.
  Review di `ecc:security-reviewer` (nessun problema: nomi, tag e trigger costruiti con escape, bidi, `$(id)`,
  backtick e virgolette non arrivano mai grezzi; i frammenti da incollare contengono solo numeri e numeri di blocco)
  e di `ecc:python-reviewer`; corretti: semafori totali e della coppia conservati nel core e uguali in CSV e JSON,
  scelta della coppia peggiore per gravità relativa alle soglie, messaggio per 0 o 1 LoRA, limite di 8 preso da un
  solo punto, posizioni e forze nel CSV, "(scritto per N blocchi)" per i pesi di una LoRA rimappata, nome del file
  al posto del percorso nel JSON, `base` dichiarata nel JSON anche se non leggibile, motivi con le posizioni delle
  LoRA, frammento su una riga a parte. Prove reali da CLI, limite 8 GB: `blb` epoca 4 + finale rosso in tutti i 28
  blocchi (coseno 0,96-0,98), suggerimento "LoRA 1 da 1 a 0,51" e avviso "stessa trigger `blb`"; applicato il
  suggerimento la forza scende da 1,95 a 1,48 ma la coppia resta rossa per il coseno 0,974 (abbassare la forza non
  cambia la direzione: da tenere presente in M3 per i suggerimenti sulle epoche); acl + ngl + `@manara` tutte verdi,
  somma 1,41 (limiti per 3 LoRA 1,84 e 3,06); acl 0,4 + ngl 0,4 con `--base` in 18 s, 1,01% dei pesi toccati; una
  sola LoRA rifiutata con codice 2. `bake` usava ancora il suo `BakeInputError` e il suo `DEFAULT_STRENGTH` invece di
  `cli_lora_entries`: fatto il 2026-11-13 nel commit `f130e32`. Uscite in `~/.cache/anima-merger-dev/m27b/`.
- M2.8 diviso in due parti (specifica in 16 punti approvata il 2026-11-13): M2.8a confronto tra epoche nel core,
  M2.8b `compat --epochs CARTELLA|FILE...` con testo, JSON e CSV.
- M2.8a fatto il 2026-11-13: `core/compat_epochs*.py` (15 file,
  nessuno importa torch: le letture passano da `compat_run.for_each_task`, il ciclo ora comune con il `compat`
  normale, che resta identico: i suoi 287 test passano senza modifiche), `core/compat_training.py` (avviso
  "stesso addestramento" nel `compat` normale). 5276 test, copertura 100% (su ext4 e integrazione, 69 test con limite
  8 GB, prima delle ultime due modifiche alle candidate, che non toccano file); ruff, mypy e bandit puliti. Review di `ecc:python-reviewer` ed `ecc:security-reviewer`
  (nessun problema di sicurezza grave); corretti con il test prima: segnale di crescita contato solo da quando la
  direzione è quella finale (prima scattava nelle prime epoche e proponeva l'epoca meno allenata), ordine per
  (epoca, step) così i salvataggi ogni N step non sono presi per doppioni, avviso per epoca con moduli non
  misurabili ed errore se non resta nessun modulo del DiT, moduli contati una volta sola, una sola unità di
  crescita per report, blocco che parte da zero o quasi contato come crescita concentrata (senza rapporti
  infiniti), avviso per nomi di addestramento diversi, stesso file due volte rifiutato, avviso se gli step non
  crescono con l'epoca, limite di 200 file nella cartella prima di leggere gli header, nome dell'addestramento
  mostrato con escape. Tolto il segnale "sopra la base": la soglia 0,25 era un segnaposto senza dati; resta il
  numero, la soglia si valuta in M3. Trovato con i test: da 27 a 30 epoche la richiesta era accettata ma il
  riconoscimento falliva per il limite di 26 LoRA del merge; ora i file sono riconosciuti a gruppi
  (`compat_epochs_prepare.py`). Soglie in `compat_epochs_thresholds.py`, tutte da verificare su Anima e da tarare
  in M3: crescita 0,15, stessa direzione 0,99, concentrazione 1,5, direzione stabile 0,95, movimento piccolo 0,10,
  finale a forza ridotta solo sotto 0,95.
  Prove reali, limite 8 GB: `blb` (epoche 4-7, 690 step l'una) in 2,6 s, 280 moduli; coseno con la finale 0,974,
  0,996, 0,9998 (lo 0,974 dell'epoca 4 coincide con M2.7); movimento 22%, 9%, 1,9%; crescita 5,2%, 1,1%, 0% per
  1000 step; nessun segnale; candidata l'epoca 5 (dopo cambia poco); blocchi più
  cresciuti 8, 17, 26 (da 1,06 a 1,10 volte); con `--base anima_baseV10` 16 s, modifica dall'1,30% all'1,35% dei
  pesi toccati. `@manara` (epoche 12-16, 343 step l'una) in 4,2 s: già ferma, coseno con la finale da 0,998,
  movimento dal 5,9% allo 0,3%, crescita sotto lo 0,5%; candidata l'epoca 12. La prima prova proponeva anche
  "la finale a forza 0,99" (`blb`) e "a forza 1,00" (`@manara`), che non dicono nulla, e scriveva il coseno
  0,9957 come "1,00": ora la finale a forza ridotta è proposta solo sotto 0,95 e il coseno ha tre decimali.
  Script e uscite in `~/.cache/anima-merger-dev/m28a/`.
- M2.8b fatto il 2026-11-13: `compat --epochs` (`cli_compat_epochs*.py`, 8 file; `core/compat_epochs_export.py`).
  Le opzioni date una volta sono raccolte da `cli_lora_groups` (`EpochOptions`), usato così solo da `compat`:
  `bake` e `lora-merge` non cambiano. 5461 test, copertura 100% (su ext4 e integrazione, 69 test con limite 8 GB,
  prima del ritocco all'intestazione, che cambia solo una riga di testo); ruff, mypy e bandit puliti. Il primo agente è stato fermato per errore a lavoro quasi finito;
  un secondo ha verificato i 17 punti senza trovare nulla da cambiare. Review di `ecc:python-reviewer` ed
  `ecc:security-reviewer`: nessun problema grave; escape, bidi e a capo nei nomi e nei metadati non arrivano mai
  grezzi al terminale, la riga pronta contiene solo un numero, CSV protetto dalle formule, JSON senza percorsi,
  destinazioni mai sovrascritte, FIFO e header enormi rifiutati. Corretti con il test prima: messaggio "con
  --epochs" dato anche a chi usava solo `--lora` (opzione due volte), percorso inesistente preso per "un solo
  file", `--strength 0` e pesi a zero che davano la colpa ai file, riga `--strength` pronta che non diceva di
  valere solo con i `--weights` dati, coseno 0,99996 stampato 1.0000, conteggi esportati tra le soglie (ora
  `thresholds` e `limits` con nomi espliciti e un test che blocca una costante dimenticata), nomi dei file tra
  virgolette, frase sulla qualità delle immagini ripetuta in ogni candidata, testo dell'errore per file non
  regolari (in `core/io.py`, vale per tutti i comandi). Lasciati: i file dati a mano con un'altra estensione sono
  accettati se il contenuto è safetensors, come negli altri comandi (un pickle non viene mai caricato). Prove
  reali da CLI, limite 8 GB: `blb` da cartella e da elenco danno lo stesso testo; `@manara` da cartella; `blb` con
  `--base anima_baseV10` in 14 s, JSON e CSV riletti (132 righe, nessun percorso); `--weights "blocks.0-13=0.5"`
  accettato; rifiuti con i codici attesi (un file 2, `--lora` 2, `--all-pairs` 2, percorso inesistente 2,
  cartella con file 2, cartella senza epoche 1, forza 0 e pesi a zero 1); `blb` finale insieme a `@manara` finale:
  codice 0 con i due avvisi "nome diverso" e "sessione diversa", coseno 0,005, e l'intestazione "2 files whose
  training names differ, so they may not be epochs of one LoRA" (ritocco aggiunto dopo la prova); nel `compat` normale l'avviso
  "stesso addestramento" ora nomina `compat --epochs`. Uscite in `~/.cache/anima-merger-dev/m28b/`.
- M2.9a fatto il 2026-11-13: rimedio ai conflitti nel core (`core/compat_fix*.py`, 17
  file; `recipe_lora_fix.py`, ricetta schema 5 registrata nel lettore generico; `lora_output_precision.py`
  condiviso con `lora-merge`). La consegna prevedeva solo il lato d'ingresso, come l'articolo; sulle LoRA reali
  (tutte con `ss_seed` 42) le `down` hanno l'82-83% dell'energia nelle stesse direzioni d'ingresso (caso 1,7%), e
  quel lato lascia solo il 33-38% di una LoRA che non c'entra: aggiunto il lato d'uscita, ora default. Due giri di
  review (`ecc:python-reviewer`, `ecc:security-reviewer`), nessun problema grave; matematica verificata contro
  SVD densa in float64 sui due lati. Corretti con il test prima: testo della sovrapposizione (sul lato d'uscita
  pieno va a 0 per costruzione, non "può salire o scendere"), `OverflowError` su interi enormi nelle ricette
  (anche in quella di bake), testo "stessa partenza" che diceva più di quanto misura, errori di torch presi troppo
  in largo (ora solo `LinAlgError` e memoria; il resto resta un bug visibile), limite di rank esteso a tutti i
  moduli misurati, overflow nella copia, errori di lettura che non devono diventare "problema del modulo"
  (`TensorNotFinite`), misure sulle LoRA reali scritte una volta sola come misure. 5826 test unit, copertura 100%
  (anche su ext4); integrazione 69 test con limite 8 GB; ruff, mypy e bandit puliti. Prove reali con scrittura,
  limite 8 GB, file rimisurati con `compat` (circa 4 s l'una): `acl`→`ngl` lato d'uscita coseno 0,083→0,
  sovrapposizione 0,048→0, resta 92,0%; `@manara`→`acl` resta 95,9%; `blb`→`blb` epoca 4 coseno 0,974→0, resta
  3,6% con l'avviso "resta poco"; `acl`→`ngl` lato d'ingresso coseno 0, sovrapposizione 0,047, resta 33,4% con
  gli avvisi "stessa partenza" e "resta poco"; quantità 0,33 coseno 0,057, sovrapposizione 0,023, resta 95,6%;
  `recipe` rilegge la ricetta dal file scritto. Script e uscite in `~/.cache/anima-merger-dev/m29a/` (`run.py`,
  `run3.txt`). Soglie da verificare: `LOW_REMAINING` 0,40, `SAME_INIT_MIN_SHARE` 0,5, `SAME_INIT_CHANCE_RATIO` 5.
- M2.9b fatto il 2026-11-14: comando `compat-fix` (`cli_compat_fix*.py`, `cli_ready_command.py`), testo completo
  della ricetta schema 5 in `recipe` (`cli_recipe_lora_fix.py`), suggerimento `fix_conflict` dentro `compat`
  (`core/compat_advice.py`, soglia `FIX_MAX_COSINE` 0,5 in `compat_verdict.py`), documento `--json`
  (`core/compat_fix_export.py`), nota `FIX_BLOCKS_LIMITED`. Deciso con l'utente: una sola passata nella corsa
  vera (niente controllo completo prima della scrittura); lo spazio su disco viene da
  `estimate_compat_fix_bytes`, che dalle sole intestazioni dà la dimensione esatta. `--blocks` è un elenco con
  virgole e intervalli inclusi (nel CLI non esisteva una sintassi per scegliere i blocchi). Una review
  (`ecc:python-reviewer`, `ecc:security-reviewer`), nessun problema grave; 18 rilievi corretti con il test prima:
  la riga pronta perdeva `--source-blocks`; il suggerimento poteva indicare una LoRA diversa da `limit_blocks`
  (ora sempre la seconda della coppia); mancava che forze e pesi non entrano nel rimedio; era proposto anche per
  LoRA quasi uguali; diceva "misurato" per una previsione; stima dello spazio più bassa del vero con tipi misti;
  nomi di file con caratteri insoliti o con `-` iniziale nella riga pronta; Ctrl+C dopo la scrittura diceva
  "annullato" con la LoRA già sul disco; `-0.000` in tabella; numeri enormi e cifre non ASCII nelle opzioni;
  tetto di 1000 problemi nei JSON di `compat` e `compat-fix` (campo `problems_total`). 6048 test unit, copertura
  100% (anche su ext4); integrazione 69 test con limite 8 GB; ruff, mypy e bandit puliti. Prove reali da CLI,
  limite 8 GB: `acl`→`ngl` scritto in 7 s (91,9 MB, stima esatta), coseno 0,083→0, sovrapposizione 0,04→0, resta
  92,0%, JSON di 34 KB, `recipe` rilegge la ricetta completa, `compat` sul file scritto dà verde con coseno 0;
  `blb`→`blb` epoca 4 con `--check`: resta 3,6% con gli avvisi "resta poco", niente creato; `@manara`→`acl` con
  `--side input --blocks 14-18 --amount 0.33 --precision fp16`: 50 moduli corretti, 230 copiati, nota sui blocchi
  e avviso "stessa partenza" (76% contro 2%); rifiuti con i codici attesi (stesso file 1, uscita uguale a una
  sorgente 1, blocco 30 su 28 blocchi 1, quantità 2 codice 2). Il suggerimento `fix_conflict` non è comparso su
  nessuna coppia reale provata: `acl`+`ngl`, `@manara`+`acl` e `acl`+`blb` sono verdi, `blb`+`blb` epoca 4 ha
  coseno 0,97 (sopra la soglia); è verificato solo dai test unit. Uscite in `~/.cache/anima-merger-dev/m29b/`.
- M2.10 fatto il 2026-11-14: prove reali e chiusura della Fase 2, nessuna funzione nuova. Prove da terminale,
  limite 8 GB (uscite in `~/.cache/anima-merger-dev/m210/`): `compat --epochs` su `blb` con `--base` in 17,7 s,
  coseni con l'epoca finale 0,974 / 0,996 / 0,9998 / 1, nessun segnale, candidata l'epoca 5; `compat --all-pairs`
  su 8 LoRA (`acl`, `blb`, `ngl`, `@manara`, Beksinski, Bisley_v4, GigerV2, Disney) in 15 s, 28 coppie tutte
  verdi (massimo `acl`+`ngl` 0,083), un avviso adaLN (Bisley 21,6%, Giger 18,4%, Disney 13,8%); bake di `blb` in
  `anima_baseV10` (42 s, 4,2 GB), poi `extract` a rank 32 (127 s, energia 98,6%), poi `compat` tra l'estratta e
  `blb`: coseno 1,000, sovrapposizione 1,00; `bake --check` su Anima-2.9B: la LoRA rimappata è riconosciuta a 40
  blocchi dal timbro, l'originale a 28 è accettata e rimappata in memoria con avviso. Prove in Krita (dell'utente,
  stesso prompt e seed, su `anima_baseV10`):
  - checkpoint con `blb` fuso contro checkpoint più `blb` caricata: immagini vicine ma non identiche, differenza
    accettabile, il fuso dà il risultato migliore; lo stesso con `@manara` e `LobosStyleAnima`. Il fuso in bf16 e
    quello in fp32 danno la stessa immagine: verificato anche sui file, il file fp32 arrotondato a bf16 coincide
    al bit con quello bf16 (0 valori diversi su 2,09 miliardi, due coppie), e il log di ComfyUI mostra Anima
    caricato in bf16. Una prima prova aveva dato il fuso deformato: era un errore nelle condizioni della prova,
    non del file (rifatta, uguale). Provato anche un fuso con tre stili (`lobos` a 1, `@manara` e `@borisv` a
    0,6): bf16 e fp32 identici, anche con altre LoRA caricate sopra e `lobos` a -0,5;
  - `acl` 0,4 più `ngl` 0,4 contro `acl04_ngl04_concat` a 1: personaggio stabile anche cambiando seed; sui file
    la modifica del concat coincide con la somma pesata entro lo 0,14% (arrotondamento bf16), letta come fa
    ComfyUI (`up @ down * alpha / rank`) con uno script che non usa il codice dell'app;
  - `acl` contro `acl_fixed16` e `acl_fro095` (`lora-resize`): `fixed16` simile; `fro095` visibilmente diversa,
    aspetto più 3D e plasticoso;
  - `blb` contro la LoRA estratta a rank 32: quasi identica;
  - `acl` più `ngl` contro `acl` più `ngl` corretta da `compat-fix`: a 1 e 1 la coppia originale dà un'immagine
    fotografica con sfocatura, sporcizia e un po' di deformazione; con la `ngl` corretta l'immagine è più pulita,
    proporzionata e nitida, ma resta sovraccarica; a 0,5 e 0,5 tutte e due le coppie si avvicinano ad `acl` da
    sola, e la corretta resta la più pulita. Una sola coppia (coseno di partenza 0,083): l'etichetta del rimedio
    resta "da verificare su Anima";
  - ControlNet LLLite sul 2.9B: inpaint funziona; lineart e gli altri danno `depth_embed slices missing for
    module idx(es) [28 ... 39]`: quei file hanno dati solo per 28 blocchi. È un limite dei file ControlNet, non
    dell'app.
  Corretta la riga dello spazio su disco di `bake` ("the result need about" diventa "needs"; resta "need" con i
  file del text encoder): `space_line` in `cli_bake_format.py` riceve i nomi e concorda il verbo, tre test nuovi
  (`tests/unit/test_cli_bake_space_line.py`), review di `ecc:python-reviewer` senza rilievi sopra LOW. 6051 test
  unit, copertura 100%; ruff, mypy e bandit puliti. Integrazione con limite 8 GB: 67 passati e 2 falliti con i
  link di prova ancora nelle cartelle dei modelli (`test_lora_format_real` e `test_synthetic_matches_real`
  leggono ogni LoRA che trovano, e i nostri file `7_acl_fro095` e `6_acl04_ngl04_concat` non sono LoRA
  addestrate); tolti i link, i due file di test rifatti: 17 passati. Da ricordare: non lasciare uscite dell'app
  nelle cartelle dei modelli durante i test di integrazione. I file di prova e i link in Krita (`M210_*`) sono
  stati tolti.
- Stato: M2 fatto (M2.1-M2.10).

## M3. Runtime e anteprime (Fase 3, circa 3-4 giorni)

- `launcher.py`, `bootstrap/plan.py` (planner puro), `bootstrap/runner.py`, finestra di setup.
- F7 dal codice di Anima LoRA Studio, copiato e adattato con i suoi test: `generate.py`,
  `profile_choice.py`, `samplers.py`, profili VRAM, comando di inferenza, sd-scripts a un commit
  fissato, modelli collegati con verifica SHA-256.
- Estensioni: più LoRA per immagine, DiT a scelta, conversione automatica delle LoRA PEFT,
  generazioni a 40 e 52 blocchi (questione aperta 8, chiusa in M3.0: il numero di blocchi si legge dal file).
- Merge temporaneo + genera subito: scegliere tra file temporaneo e merge applicato al momento,
  misurando tempi e memoria.
- Griglie XYZ su qualsiasi parametro, con coda; Effective Block Analyzer (un blocco alla volta,
  immagine delle differenze); esplorazione casuale con seed; parametri e ricetta nei metadati PNG.
- Criterio di uscita: installazione pulita e ripresa corretta dopo un'interruzione; griglia XYZ
  reale con 2 LoRA e un merge temporaneo; Effective Block Analyzer reale su una LoRA (test
  manuali con limite di memoria).
- Prova da fare con F7 (richiesta dell'utente, 2026-11-03): cosa influenzano i blocchi 0-10 rispetto
  ai 18-27, partendo da `personaggio_a_anima_test1`. Stesso seed, trigger `lsg` nel prompt e
  gruppi di blocchi spenti (solo 0-10, solo 11-17, solo 18-27), con `personaggio_b_Anima_Test1`
  come LoRA di confronto. Serve anche alla valutazione del paper (sezione "Dopo la 0.1").
  - Dati di partenza (certi, misurati sui pesi, contro 34 LoRA con rank 32, alpha 16, LR 1e-4,
    batch 1): norma 6,61 contro mediana 8,88, la più bassa; quote dei blocchi 0-10 / 11-17 / 18-27
    35,6 / 35,0 / 29,4% contro 24,7 / 34,8 / 40,3%.
  - Differenze di addestramento: 236 immagini, 3 ripetizioni, 7 epoche, 4956 step, contro i soliti
    40-70, 10, 10; `caption_dropout_rate` 0,05 contro 0,1 nelle configurazioni di Citron trovate.
  - Illustrazioni nel dataset: 14 immagini su 236 non hanno i tag `lsg`, `photo`, `realistic`,
    `photorealistic`. Secondo l'utente sono illustrazioni con stili e soggetti diversi, messe di
    proposito per ridurre l'effetto fotografico. Il dataset è ora su un disco esterno dell'utente.
  - Errore nel dataset (probabile): `0001.txt` e `0009.txt` non hanno un'immagine, mentre `001.png`
    e `009.png` non sono in `original_dataset` e dividono la didascalia con `001.jpg` e `009.jpg`,
    immagini diverse. Sembrano altre 2 illustrazioni addestrate con i tag di una foto, `lsg`
    compreso: da confermare guardandole. Il conteggio torna con i metadati: 222 `lsg` su 236.
  - Ipotesi (probabile): step e ripetizioni spiegano norma e quota 18-27 (previste 6,40 e 30,0%).
    La stima viene da LoRA con 9-15 ripetizioni e la quota 0-10 resta sopra il previsto (35,6
    contro 31,1%). Ripetizioni, illustrazioni, dropout e soggetto non si possono separare con
    questo solo LoRA.
  - Confronto con `blb_biancalabomb_V2_anima_test1` (2026-11-03; misure certe, sui pesi): stesso
    TOML di `lsg`, soggetto diverso, 230 immagini, 4830 step, tag fotografici in tutte le 230
    didascalie. Norma 6,31; quote 36,4 / 32,8 / 30,7%, cioè lo stesso spostamento. Quindi le
    illustrazioni non servono a produrlo (probabile); un loro effetto minore non è escluso.
  - Indizio (da verificare su Anima): i soli 3 LoRA con più di 69 immagini (`blb`, `lsg` e lo stile
    `@bosrisv_anima_test3`: 221 immagini, 2 ripetizioni, 19 epoche, 8398 step, norma 8,94) hanno
    tutti 35,6-38,2% nei blocchi 0-10 e 29,4-31,1% nei 18-27; gli altri 33 (25-69 immagini, almeno
    90 passaggi per immagine) 19,9-27,4% e 38,9-49,1%. La quota 0-10 segue poco gli step (rango
    0,16), la norma sì (0,72). Immagini e passaggi per immagine vanno insieme e non ci sono LoRA tra
    69 e 221 immagini. Dropout 0,05 non escluso: quello di `@bosrisv` non è noto.
  - Aggiornamento del 2026-11-04 (misure in `DOCS/anima-format.md`): `AnimaUltraM40k`, 61 immagini e 36 passaggi, ha 41,7% nei
    blocchi 0-10; `sbh`, 196 immagini e 28 passaggi, 33,7%. Sembrano contare i passaggi per immagine più del numero di
    immagini (probabile sui pesi; UltraM40k ha autore, rank e adaLN diversi). La prova con 65 immagini resta quella decisiva.
  - Solo in `blb`: il blocco 8 pesa 4,96% contro mediana 2,46%, massimo degli altri 3,88% e 3,48% di
    `lsg`, già dall'epoca 4. Causa non nota; il suo dataset non è stato aperto.
  - Prova proposta, non lanciata (circa 3 ore di GPU): 65 immagini di `blb`, 3 ripetizioni, 25
    epoche, circa 4875 step, stesso TOML per il resto. Se la quota 0-10 torna al 25% circa, il
    profilo dipende da immagini o passaggi per immagine e non dal soggetto; se resta al 36% circa,
    l'indizio cade. Non separa ancora immagini e passaggi per immagine. Non serve invece la variante
    a 10 ripetizioni con gli stessi step: con 230 immagini diventa 10 x 2, quasi la stessa.
  - Anteprime di `blb` (osservazione su una sola immagine per epoca, seed 42, prompt senza il trigger
    `blb` e con `photo` e `realistic` nel negativo): le epoche 2 e 5 hanno la stessa composizione,
    figura intera con raggiera di scintille; le altre tagliano alle cosce. Distanza tra la 2 e la 5:
    19, contro 22-36 delle altre coppie (immagini a 64x64), esclusa la coppia 6-7 (8). Nei pesi della 5
    non c'è nulla di anomalo. Ipotesi (probabile): la composizione salta tra due soluzioni con piccole
    modifiche dei pesi. I pesi delle epoche 1-3 non ci sono più.
  - Prova da fare insieme a F7, non lanciata: epoche 4, 5, 6 e finale di `blb`, stesso prompt, 4-6 seed
    diversi. Se la figura intera compare a caso in tutte le epoche è un effetto del seed; se compare
    soprattutto nella 5, l'epoca conta davvero.
  - Ipotesi (da verificare su Anima): i blocchi iniziali contano più per la struttura e quelli
    finali per i dettagli. Viene dall'analogia con altri DiT, non da prove su Anima.
  - Limite: è una persona reale, quindi vale per la prova interna e non per la parte pubblicabile.
    Lo stesso limite va applicato a `blb`, dataset fotografico di un altro soggetto.
  - Risultati e script: `~/.cache/anima-merger-dev/lsg-analysis/` e
    `~/.cache/anima-merger-dev/blb-analysis/`, fuori dal repository.

Componenti di M3 (suddivisione approvata il 2026-11-14, ramo `feat/m3-runtime`):

- M3.0 ricognizione (nessun codice nell'app); M3.1 cartelle dati e impostazioni; M3.2 planner puro
  dell'installazione con i marker; M3.3 runner, controllo hardware, `launcher.py` e comando `setup`; M3.4
  modelli per le anteprime collegati con verifica di dimensione e SHA-256 (M3.4b lo scaricamento); M3.5
  generazione (script nel venv, sampler, profili VRAM, comando `generate`, più LoRA, DiT a scelta, LoRA PEFT,
  metadati PNG); M3.6 merge temporaneo e genera subito; M3.7 griglie XYZ con coda; M3.8 Effective Block
  Analyzer; M3.9 esplorazione casuale; M3.10 prove reali e chiusura.

Decisioni (2026-11-14): la finestra di setup passa a M4 con il resto della GUI, in M3 c'è il comando `setup`
da terminale con l'avanzamento; l'app ha un venv proprio (non condivide quello di Lora Studio); per i modelli
delle anteprime si usano quelli che ci sono già e all'utente si offre sempre di collegare i propri file invece
di riscaricarli, lo scaricamento è l'ultima scelta; M3.3 e M3.4 hanno anche la review di sicurezza
(sottoprocessi, percorsi, scaricamenti).

- M3.0 fatto il 2026-11-14: ricognizione con il runtime già installato di Lora Studio in sola lettura
  (sd-scripts al commit `690ea7f`, del 2026-09-24), script di prova fuori dal repository, limite di 13 GB di
  RAM, Krita chiuso, RTX 3060 da 12 GB. Stesso prompt neutro, 1024x1024, 30 step, ER-SDE, CFG 6,5, seed 42.
  Uscite in `~/.cache/anima-merger-dev/m30/` (fogli `sheet_1-5.jpg` e `sheet_6.jpg`).
  - `anima_baseV10` senza LoRA: 98 s, profilo `standard`, picco 5,0 GB di RAM e 5,7 GB di GPU.
  - Due LoRA di stile (`LobosStyleAnima` a 0,5, `@manara` a 0,6): 74 s, stessa memoria. sd-scripts fonde le
    LoRA nei pesi al caricamento, più di una, ognuna con la sua forza: per le LoRA non serve un file temporaneo.
  - Anima-2.9B così com'è: nessuna immagine, errore `Unexpected keys in checkpoint: blocks.28...` dopo 31 s.
    La configurazione di Anima in sd-scripts ha `num_blocks: 28` fisso; i blocchi in più non vengono scartati
    in silenzio.
  - Anima-2.9B con il numero di blocchi letto dal file (una riga cambiata nello script di prova): immagine
    corretta, 109 s, 6,6 GB di GPU. Questione aperta 8 chiusa: non serve un altro commit di sd-scripts. I 52
    blocchi non sono provati (nessun modello utilizzabile). Le stime dei profili di memoria, tarate sui 28
    blocchi, vanno scalate per i 40 (M3.5).
  - LoRA PEFT (`anima-turbo-lora-v0.2`): i nomi sono convertiti in memoria e la LoRA è applicata, 85 s.
  - Merge temporaneo di due checkpoint (`anima_baseV10` e `westernMixAnimaV30_v30`, somma pesata 0,5): su file
    temporaneo 50 s di merge (65 con le impronte), 4,2 GB scritti, poi 96 s di generazione; in memoria durante
    il caricamento, un tensore alla volta, 16 s dentro i 99 s totali, picco di RAM 6,1 GB. Le due immagini sono
    identiche al pixel.
  - Deciso: merge temporaneo in memoria (M3.6), con la matematica del nostro `core` usata dallo script di
    generazione (il pacchetto `anima_merger` va nel venv del runtime), file temporaneo solo come ripiego se la
    RAM non basta. Da misurare in M3.7: un processo che resta aperto per tutta la griglia, perché a 75-100 s per
    immagine una griglia 3x3 dura 12-15 minuti e una parte è il ricaricamento del modello.
- M3.1 fatto il 2026-11-14: pacchetto `src/anima_merger/runtime/` senza Qt. `data_dir.py` (cartella dati e
  file delle impostazioni per Linux, Windows e macOS; scelta della cartella: variabile
  `ANIMA_MERGER_DATA_DIR`, poi impostazioni, poi predefinita; controllo che la cartella si possa usare),
  `paths.py` (struttura: `venv/`, `sd-scripts/`, `models/`, `markers/`, `generated/`, `work/`, `logs/`;
  creazione delle cartelle dell'app, non di `venv/` e `sd-scripts/` che spettano all'installatore),
  `settings.py` (`settings.json` con versione 1, pydantic strict: cartella dati, modelli collegati con
  chiave, percorso `.safetensors`, dimensione, SHA-256 e data di modifica, indice della GPU, cartella delle
  immagini; letto come dato non fidato, scritto su file parziale e rinominato).
  - `data_dir.py` e `paths.py` usano solo la libreria standard (un test lo verifica in un processo a parte),
    perché `launcher.py` gira prima che il venv esista. Rimandato a M3.2: la lettura della cartella salvata
    senza pydantic, da scrivere quando si vede cosa serve al launcher.
  - Un file delle impostazioni rovinato, non valido o di una versione più nuova non viene mai sostituito:
    `save_settings` lo rilegge prima di scrivere e si ferma con lo stesso errore.
  - Review `ecc:python-reviewer` e `ecc:security-reviewer`: niente di CRITICAL o HIGH. Corretti: percorsi
    salvati normalizzati come quello della variabile; errore tipizzato se `settings.json` è un link; riga e
    colonna dell'errore JSON; link che non porta a niente e radice del disco rifiutati come cartella dati;
    un file speciale (pipe) al posto delle impostazioni non blocca l'app. Lasciati (LOW): spazi iniziali
    nella variabile non tolti, due chiavi con lo stesso percorso, percorsi Windows provati solo come funzioni
    pure su Linux.
  - Deciso per M3.3 (rilievo MEDIUM della review di sicurezza: in una cartella condivisa un altro utente
    potrebbe preparare un `venv/bin/python`): l'app crea la cartella dati con permessi del solo utente,
    rifiuta una cartella di un altro utente e dà solo un avviso se è scrivibile da altri, perché sui dischi
    NTFS ed exFAT montati in Linux tutto risulta scrivibile da tutti e un rifiuto bloccherebbe un uso
    legittimo.
  - Nessun comando nuovo: le posizioni le mostrerà `setup --check` (M3.3).
- M3.2 fatto il 2026-11-14: `src/anima_merger/bootstrap/plan.py`, planner puro portato da `install_plan.py` di
  Lora Studio, solo libreria standard (verificato in un processo a parte). `plan_install(paths, request)`
  restituisce i passi che mancano e i problemi che impediscono di eseguirli; non scrive niente.
  - Passi: `venv`, `pip`, `sd_scripts_init`, `sd_scripts_fetch`, `sd_scripts_checkout` (commit `690ea7f`),
    `requirements` (requisiti di sd-scripts più `torchvision` e `pydantic>=2.14`), `app` (il nostro pacchetto
    nel venv), `verify` (torch vede la GPU). Tolto il passo di `accelerate`, che serve solo all'addestramento.
  - Marker in `markers/*.stamp` con ciò per cui il passo è stato fatto: `ready` per il venv, il commit per
    sd-scripts, commit ed elenco dei pacchetti per i requisiti, la versione dell'app per `app`. Un commit nuovo
    tiene il venv e rifà sd-scripts, requisiti e app; un venv nuovo rifà requisiti e app; una versione nuova
    dell'app rifà solo `app`. Un marker mancante o illeggibile fa rifare il suo passo e quelli che seguono.
  - Il nostro pacchetto entra nel venv con `--force-reinstall --no-deps`: pip non può mai sostituire il torch
    scelto da sd-scripts. Quello che ci serve oltre a torch e numpy sta nel passo dei requisiti; un test
    confronta l'elenco con `pyproject.toml`.
  - La verifica della GPU non fa parte dell'installazione (`install_steps`, `install_pending`,
    `gpu_check_pending`): su una macchina senza GPU utilizzabile fallisce ogni volta, e merge e analisi
    funzionano lo stesso. Rilievo HIGH della review, corretto.
  - Strumenti mancanti (Python 3.12 o più con venv, git) e cartella dell'app senza `pyproject.toml` o non
    indicata con il percorso completo: sono problemi del piano, con cosa fare, non eccezioni. I comandi di
    pip hanno `--disable-pip-version-check --no-input`, per un runner senza terminale.
  - Review `ecc:python-reviewer`: niente di CRITICAL; corretti i due HIGH (verifica della GPU, passo `app`) e
    i MEDIUM (messaggio della verifica che non dà la colpa solo al driver, test dei marker con i passi
    attesi, test della sola libreria standard su tutti i moduli caricati, casi mancanti). I test sono stati
    scritti prima del codice ma non eseguiti per vederli fallire.
  - Aperto: in sviluppo la versione dell'app non cambia, quindi una modifica al codice non viene reinstallata
    nel venv da sola; da decidere in M3.3 (opzione di `setup` che rifà il passo `app`). Per Windows resta da
    decidere da dove prendere un torch con CUDA: l'indice predefinito di pip dà quello per sola CPU.
- M3.3 è diviso in due consegne: M3.3a (eseguire i passi, strumenti, permessi, comando `setup`) e M3.3b
  (controllo dell'hardware, `launcher.py`, installazione reale con tempi e spazio misurati). Per la 0.1 le
  anteprime sono provate solo su Linux con NVIDIA e si usano i requisiti di sd-scripts così come sono.
- M3.3a fatto il 2026-11-14, senza Qt e con la sola libreria standard nei moduli di `bootstrap/` e in
  `runtime/data_dir_access.py`:
  - `bootstrap/runner.py`: `run_plan` esegue i passi come liste di argomenti, mai una shell, senza input e
    con l'ambiente ripulito (via `PYTHON*`, `PIP_*`, `CONDA_*`, `VIRTUAL_ENV`, `GIT_*`; pip senza
    `pip.conf`, git senza richieste al terminale). Ogni passo ha la sua sessione, e fermarlo ferma tutto il
    gruppo: prima una richiesta, dopo l'attesa la forza. Il marker è scritto solo a passo riuscito. La corsa
    finisce in un solo modo: torna, oppure `StepFailed`, `PlanNotReady` o `Cancelled`; in ogni uscita, anche
    con Ctrl+C o un errore di chi riceve l'avanzamento, il passo in corso viene fermato. L'uscita dei comandi
    arriva riga per riga, ripulita dai caratteri di controllo e limitata in lunghezza.
  - `bootstrap/tools.py`: cerca un Python 3.12, 3.13 o 3.14 che sappia creare un venv con pip, e git;
    percorsi sempre assoluti.
  - `bootstrap/lock.py`: un solo `setup` alla volta per cartella dati (`setup.lock`, rilasciato dal sistema
    quando il processo finisce, comunque finisca).
  - `runtime/data_dir_access.py`: cartella dati creata con accesso del solo utente; rifiutata se è di un
    altro utente; avviso se è scrivibile da tutti o da un gruppo che non è quello dell'utente (il gruppo
    proprio non conta: su Debian e Ubuntu ogni cartella nuova lo ha); `venv`, `sd-scripts`, `markers` e
    `logs` non possono essere link né appartenere ad altri, `models` e `generated` possono essere link.
  - Comando `anima-merger setup [--check] [--reinstall-app] [--data-dir DIR]` (`cli_setup.py`,
    `cli_setup_format.py`): mostra dove sono impostazioni e dati, installa ciò che manca, salva il log in
    `logs/setup-<data>.log` (file nuovo, leggibile solo dall'utente, mai attraverso un link). `--data-dir`
    è salvata nelle impostazioni solo dopo che la cartella ha passato tutti i controlli, e non si può usare
    insieme alla variabile `ANIMA_MERGER_DATA_DIR`. Codici d'uscita: 0 anche se fallisce solo la verifica
    della GPU (con avviso), 1 per strumenti mancanti, cartella non utilizzabile o passo fallito, 130 per
    Ctrl+C.
  - Planner aggiornato: `InstallRequest.reinstall_app`; i comandi Python girano in modalità isolata (`-I`),
    così un file con il nome di un modulo nella cartella in cui girano non può prenderne il posto; git con
    `init --template=` e `-c core.hooksPath=/dev/null -c core.fsmonitor=false`, perché gli hook di un
    repository sono programmi che git eseguirebbe.
  - Review `ecc:python-reviewer` e `ecc:security-reviewer`: niente di CRITICAL. Corretti i due HIGH (il
    runner restava bloccato se un processo avviato dal passo teneva aperta l'uscita dopo la fine del passo:
    ora si aspetta un secondo e si ferma il gruppo; `--data-dir` veniva salvata prima dei controlli) e i
    MEDIUM (errori veri scambiati per "GPU non disponibile", pulizia incompleta in uscita anomala, due
    `setup` insieme, log aperto seguendo i link, memoria senza limite con una riga senza fine, variabili
    `GIT_*`, hook di git, Python avviato da una cartella cercata per i moduli, percorsi relativi dal PATH).
    Lasciati (LOW): `LD_*` e i certificati nell'ambiente non tolti, cartelle del PATH scrivibili da altri
    non controllate, `--prefer-binary` non usato, scrittura del log senza tolleranza a un disco pieno.
  - Provato davvero solo `setup --check` (elenca gli 8 passi, non scrive niente) e, nel test di
    integrazione, la creazione di un venv senza rete. Da provare in M3.3b con l'installazione reale: che i
    requisiti di sd-scripts si installino in modalità isolata e senza `pip.conf`.
  - Deciso per M3.3b (2026-11-14): una cartella dati scrivibile da altri è rifiutata sui file system Linux
    nativi, dove è quasi sempre un errore di permessi; resta l'avviso per NTFS, exFAT e simili.
- M3.3b fatto il 2026-11-14:
  - `bootstrap/hardware.py`: schede NVIDIA e memoria da `nvidia-smi` (percorso assoluto, tempo massimo,
    qualunque uscita non fa fallire il programma), spazio libero sul disco della cartella dati. Sotto 12 GB
    liberi l'installazione del passo dei requisiti si ferma prima di iniziare; nessuna scheda o meno di 6 GB
    di memoria video sono solo avvisi. Su Windows e macOS un avviso dice che l'installazione automatica è
    provata solo su Linux.
  - `bootstrap/session.py`: `prepare` (tutti i controlli prima del primo passo) e `install` (blocco, log,
    esecuzione), usati allo stesso modo da `setup` e dal launcher.
  - `launcher.py` nella cartella dell'app e `bootstrap/launch.py`: con il Python di sistema e la sola
    libreria standard controlla la versione di Python (3.12 o più), trova la cartella dati (`saved_data_dir`
    legge solo il campo `data_dir` di `settings.json`, con gli stessi controlli sul percorso), installa ciò
    che manca e avvia `venv/bin/python -I -m anima_merger` con gli argomenti ricevuti. La sola verifica
    della GPU mancante non fa partire un'installazione.
  - `runtime/data_dir_access.py`: `check_data_dir_access` controlla senza creare niente ed è eseguito a ogni
    avvio del launcher e a ogni `setup`, prima di fidarsi dei marker e di eseguire il venv: una cartella a
    posto al momento dell'installazione può essere cambiata dopo. Una cartella dati (o `venv`, `venv/bin`,
    `sd-scripts`, `markers`, `logs`) scrivibile da altri è rifiutata sui file system che conservano i
    permessi e solo segnalata su NTFS, exFAT, vfat e simili (tipo letto da `/proc/mounts`; se non si riesce a
    leggerlo resta l'avviso). Le condivisioni di rete non sono tra le eccezioni. Il permesso di scrittura del
    gruppo è ignorato solo se il gruppo dell'utente non ha altri membri.
  - `setup --check` mostra anche scheda video, memoria e spazio libero.
  - Review `ecc:python-reviewer` e `ecc:security-reviewer`: niente di CRITICAL. Corretto l'HIGH (il launcher
    eseguiva il venv senza ricontrollare la cartella dati quando non c'era niente da installare) e i MEDIUM
    (gruppo primario condiviso, nomi di disco accentati in `/proc/mounts`, righe di `nvidia-smi` con virgole
    o memoria non numerica, voci vuote o relative del PATH, limite di lunghezza del percorso diverso tra
    launcher e app). Lasciati (LOW): il launcher stesso gira senza modalità isolata (stesso utente); le
    cartelle sopra la cartella dati non sono controllate; il launcher legge solo `data_dir`, quindi un file
    delle impostazioni non valido in altri campi viene rifiutato solo dall'app, dopo l'installazione.
  - Prova reale (cartella dati di prova `~/.cache/anima-merger-dev/m33/data`, impostazioni di prova, limite
    di 10 GB di RAM, RTX 3060): `setup` ha fatto i primi cinque passi in meno di un minuto; interrotto con
    Ctrl+C durante lo scaricamento di torch è uscito con codice 130, ha fermato pip e ha lasciato i marker
    dei soli passi finiti (venv e sd-scripts); rilanciato, è ripartito dai requisiti (3 passi invece di 8) e
    ha finito in 357 secondi, con parte dei pacchetti già nella cache di pip. Risultato: Python 3.13.18 nel
    venv (il 3.12 non c'è sul sistema), torch 2.15.0 con CUDA 13.2, torchvision 0.29.2, pydantic 2.14.3,
    la nostra app 0.1.0.dev0; la verifica vede la RTX 3060. Spazio: 6,1 GB (6,0 il venv, 26 MB sd-scripts).
    Cartella dati 0700 e log 0600. `setup --check` dopo: niente da installare, verifica passata.
    `launcher.py --version` con il Python 3.14 di sistema avvia l'app dal venv. Confermato quindi che i
    requisiti di sd-scripts si installano con Python in modalità isolata e senza `pip.conf`.
  - La cartella di prova resta sul disco (6,1 GB): serve per le prove di generazione di M3.5.
- M3.4 è diviso in due consegne: M3.4a (catalogo, verifica, collegamento, comando `models`) e M3.4b (lo
  scaricamento, ultima scelta).
- M3.4a fatto il 2026-11-15:
  - `runtime/model_catalog.py`: text encoder e VAE con nome, dimensione e SHA-256 (gli stessi valori del
    catalogo di Lora Studio, dai metadati LFS di Hugging Face). Il checkpoint non è nel catalogo.
  - `runtime/model_check.py`: `verify_model_file` (solo `.safetensors`, dimensione prima dell'impronta,
    impronta con `core/hashing.py`, dimensione e data ricontrollate dopo), `file_facts`, e la funzione pura
    `model_state` (pronto, da ricontrollare, file sparito, mancante).
  - `runtime/model_search.py`: cerca per nome e dimensione in `models/` della cartella dati e nelle cartelle
    dei modelli di Lora Studio, Krita AI Diffusion e ComfyUI, con le sottocartelle dirette (al massimo 256
    per cartella); propone soltanto.
  - `runtime/settings.py`: `with_linked_model`, `without_linked_model`.
  - Comando `models [link NOME FILE | unlink NOME | verify]` (`cli_models.py`, `cli_models_format.py`, `cli_models_help.py`); torch
    non viene caricato.
  - Diverso dalla proposta (punto 5): non c'è uno stato a parte "presente in `models/`". Un file in
    `models/` è proposto dalla ricerca come gli altri e vale solo con un collegamento verificato; anche lo
    scaricamento di M3.4b registrerà il file così. Un solo meccanismo, e nessun file accettato per la sola
    dimensione.
  - Review Python e di sicurezza: niente di CRITICAL o HIGH. Corretti: le impostazioni sono rilette dopo la
    verifica, che dura secondi, così una modifica fatta nel frattempo non va persa; un collegamento con un
    nome che questa versione non conosce è mostrato e si può togliere; `verify` che rifiuta un file dice
    come uscirne; il testo di "da ricontrollare" copre anche il catalogo cambiato; per un file trovato con
    caratteri insoliti nel percorso non viene proposto un comando che non funzionerebbe; una cartella con
    milioni di voci non viene letta tutta.
  - Lasciato: dimensione e data di modifica si possono falsificare da chi può scrivere il file (la review
    propone di salvare anche ctime e inode, cambiando il formato delle impostazioni: deciso il 2026-11-15
    di lasciare com'è, perché chi può scrivere quel file può già alterarlo e `models verify` lo scopre); la
    verifica legge i dati del file dal percorso e non dallo stesso file aperto per l'impronta.
  - Prova reale con impostazioni di prova (`~/.cache/anima-merger-dev/m33/config`): i due file di Krita sono
    trovati dalla ricerca; collegati in 2,4 s (text encoder) e 0,7 s (VAE), impronte uguali al catalogo; il
    text encoder dato come VAE è rifiutato subito per la dimensione; `models verify` conferma entrambi.
- M3.4b fatto il 2026-11-15:
  - `runtime/model_download.py`: `download_model` (solo `urllib`), `source_url` (indirizzi fissi su
    `huggingface.co/circlestone-labs/Anima`), `is_hugging_face_url` (https, `huggingface.co` e `hf.co` con i
    sottodomini, porta predefinita, niente nome utente, nome host solo ASCII semplice). L'apertura delle
    connessioni non ha gestori per file locali, FTP o `data:`; ogni reindirizzamento deve restare su Hugging
    Face in https (quello reale va su `us.aws.cdn.hf.co`). Scrive in `<nome>.partial` (aperto senza seguire
    collegamenti, con blocco `flock`), riprende con `Range`, non legge mai più byte di quelli del modello,
    controlla lo spazio libero prima, tempo massimo di 30 s per connessione e per lettura.
  - Il nome definitivo è dato con un hard link (che fallisce se il nome esiste, mentre una rinomina
    sostituirebbe) e solo dopo l'impronta; verifica e nome avvengono con il file ancora aperto e bloccato,
    controllando che il percorso indichi ancora lo stesso file (inode). Dove gli hard link non esistono si
    ripiega sulla rinomina.
  - `runtime/model_check.py`: `model_link` reso pubblico. Comando `models download NOME` e riga "or
    download it" nello stato dei modelli non pronti.
  - Test con un server HTTP locale (HTTP/1.1, anche corpo a pezzi), mai la rete; scritti e visti fallire
    prima del codice.
  - Review Python: un rilievo HIGH, corretto (il blocco sul file parziale era rilasciato prima di verifica
    e rinomina, e la rinomina poteva sostituire un file comparso nel frattempo). Corretti anche: errori di
    scrittura su disco non più chiamati errori di rete; la causa dell'errore di rete è mostrata, e il
    certificato non verificabile ha il suo consiglio; tolto il controllo "byte in più" che poteva far
    fallire uno scaricamento completo; una FIFO al posto del file parziale non blocca più; un file system
    senza blocchi non impedisce lo scaricamento; se le impostazioni non si salvano dopo lo scaricamento si
    dice come collegare il file.
  - Review di sicurezza: niente di CRITICAL o HIGH. Corretti: annullamento pronto anche con un server
    lento (`read1`); nome host con `%`, spazi o caratteri non ASCII rifiutato; `Accept-Encoding: identity`
    e risposta codificata rifiutata.
  - Lasciato: su Windows non c'è il blocco tra due scaricamenti; nessun limite di tempo totale (un server
    lentissimo ma vivo non viene interrotto: si annulla a mano); un file parziale rovinato da fuori si
    scopre solo alla fine, con l'impronta, e si riparte da zero.
  - Prova locale senza rete (file casuale da 300 MB servito da `http.server`): annullato dopo 83 MB, poi
    scaricato intero in 1,0 s, contenuto identico, nessun `.partial` rimasto. Lo scaricamento reale da
    Hugging Face non è stato fatto (deciso dall'utente il 2026-11-15: per ora no); con una sola richiesta
    delle intestazioni del VAE sono confermati indirizzo, dimensione e impronta.
- M3.5 è diviso in due consegne (approvato il 2026-11-15): M3.5a le parti senza GPU, M3.5b il comando
  `generate` e le prove reali.
- M3.5a fatto il 2026-11-15, portando il codice di Anima LoRA Studio:
  - Pacchetto `preview/`: `vram_profile.py` (profili e stime, con i pesi del DiT in proporzione al numero
    di blocchi: 5300 MiB stimati a 28 blocchi e 6366 a 40, contro 5,7 e 6,6 GB misurati in M3.0),
    `profile_choice.py` (quali profili provare con la memoria libera), `samplers.py` (Euler ed ER-SDE,
    l'unico modulo con torch), `lora_keys.py` (nomi PEFT in nomi kohya, avvisi), `request.py`
    (`GenerationRequest` e `LoraUse`, pydantic strict e immutabili), `image_metadata.py` (testi del PNG),
    `command.py` (`generation_launch`: lista di argomenti, Python del venv con `-I -u -B -m`),
    `script_run.py` (opzioni dello script, giro dei profili, rapporto sulle LoRA, nome dell'immagine).
  - `runtime_scripts/generate.py`: solo le chiamate a torch, sd-scripts e Pillow. Novità rispetto a Lora
    Studio: il numero di blocchi arriva dall'app (`--blocks`) e durante il caricamento sd-scripts
    costruisce il modello con quel numero invece dei 28 fissi; l'immagine è scritta in `<nome>.partial`
    e prende il nome con un hard link, senza mai sostituire un file; la cartella di sd-scripts è
    un'opzione; lo script importa il pacchetto dell'app installato nel venv.
  - Lo script è fuori dalla misura della coverage (`omit` in `pyproject.toml`), perché nel venv di
    sviluppo mancano sd-scripts e Pillow; quello che fa senza di loro è in `preview/`, al 100%, e alcuni
    test lo eseguono con finti moduli. `CLAUDE.md` è stato aggiornato in M3.5b.
  - Controllato sul commit fissato di sd-scripts: le funzioni chiamate esistono e il tokenizer è caricato
    solo da file locali (`local_files_only=True`), quindi la generazione non usa la rete.
  - Review Python: niente di CRITICAL o HIGH; il porting è fedele. Corretti: un'immagine già presente
    è segnalata prima di caricare i modelli, non dopo tutta la generazione; un errore di sd-scripts
    diventa una riga `ERROR:` invece di una traccia; il prompt è limitato a 4000 caratteri (passa tre
    volte sulla riga di comando) e rifiuta caratteri che non si possono passare a un processo; i profili
    ricevuti dallo script sono controllati anche nei tipi; le LoRA di una richiesta riletta da JSON
    (lista) sono accettate.
  - Lasciato: i limiti di step, CFG e seed non sono ricontrollati dallo script (li controlla la
    richiesta, e solo l'app lo avvia); su Windows la riga di comando ha un limite totale più basso, non
    provato; `_save` e `_load_dit` non hanno test senza GPU e Pillow.
  - Non provato in M3.5a: la generazione vera. Il caricamento a 40 blocchi è rifatto da capo (lo script
    di prova di M3.0 non c'è più) e va confermato con le prove di M3.5b.
- M3.5b fatto il 2026-11-15: comando `generate`.
  - Moduli nuovi: `cli_generate*.py` (comando, opzioni, aiuto, piano, LoRA, modelli, destinazione,
    impronte, testi, rapporto, errori) e in `preview/` `run_process.py` (avvio e arresto dello script),
    `gpu_memory.py` (memoria libera da `nvidia-smi`), `memory_plan.py` (profilo scelto), `output_name.py`
    (nome predefinito dell'immagine).
  - Protocollo tra script e app: alle righe `INFO:`, `PROFILE:`, `STEP:`, `WARN:`, `ERROR:` e `IMAGE:` si
    aggiungono `PARTIAL: created` (lo script ha creato il `.partial`, in modo esclusivo e senza seguire
    link simbolici) e `KEPT:` (immagine finita ma nome già preso: il `.partial` resta e l'app non lo
    tocca). L'app toglie solo un `.partial` creato da questa corsa.
  - Arresto: Ctrl+C, SIGTERM e SIGHUP fermano l'intero gruppo di processi (SIGTERM, 5 s di attesa, poi
    SIGKILL), anche con un secondo Ctrl+C durante l'arresto. Le righe dello script sono lette con un
    limite di lunghezza (`LineSplitter`, lo stesso dell'installatore).
  - `CLAUDE.md`: la coverage esclude anche `runtime_scripts/` (aggiornato con l'accordo dell'utente).
  - Review Python e di sicurezza: un rilievo alto, corretto: l'app cancellava l'immagine tenuta come
    `.partial` quando a fine generazione il nome risultava preso. Corretti anche: `.partial` esclusivo e
    senza link simbolici, con la riga `PARTIAL:`; arresto di tutto il gruppo di processi anche con
    SIGTERM e terminale chiuso, robusto a un secondo Ctrl+C; `CUDA_DEVICE_ORDER=PCI_BUS_ID` quando si
    sceglie una scheda; testi dell'aiuto su interruzione e ripetibilità (ora probabile); avviso se non
    c'è una GPU usabile; nomi con byte non validi resi sicuri nei metadati del PNG; solo `.safetensors`
    minuscolo; lettura delle righe con un limite; frase sulle impronte nell'aiuto; pipe chiusa
    nell'arresto. I punti sui `.partial`, su `CUDA_DEVICE_ORDER` e sul suffisso toccano anche codice di
    M3.5a (`generate.py`, `command.py`, `request.py`).
  - Lasciato: il Python del venv viene dalla cartella dati delle impostazioni (stessa fiducia della
    configurazione, cartella già controllata nei permessi).
  - Controlli: 6871 test unit, coverage 100%; ruff, format, mypy (696 file) e bandit puliti.
  - Prove reali il 2026-11-15, con il runtime di prova (`~/.cache/anima-merger-dev/m33/`, torch 2.15.0
    cu132, sd-scripts `690ea7f`) reinstallato con `setup --reinstall-app`, limite di 13 GB di RAM, Krita
    chiuso, RTX 3060 da 12 GB, stessi valori di M3.0. Uscite in `~/.cache/anima-merger-dev/m35b/img/`.
    - `anima_baseV10` senza LoRA: 135 s con le impronte, profilo `standard`, picco 5,0 GB di RAM;
      immagine identica pixel per pixel a quella di M3.0.
    - `LobosStyleAnima` a 0,5 e `@manara` a 0,6: 85 s, identica a M3.0.
    - `Anima-2.9B` (40 blocchi): 152 s, identica a M3.0. Il caricamento a 40 blocchi rifatto in M3.5a è
      confermato.
    - `Karen2-000006` originale (28 blocchi) sul 2.9B: rifiutata subito, uscita 1, con la riga `remap`.
      La copia `Karen2-000006_remap40` funziona: 131 s, effetto della LoRA ben visibile.
    - LoRA PEFT turbo: 106 s, identica a M3.0, con l'avviso "rinominata in memoria".
    - Ctrl+C (SIGINT) e SIGTERM a metà generazione: uscita 130, "Generation cancelled; nothing was
      written.", nessun processo rimasto, GPU libera, nessun file d'immagine né `.partial`.
    - `--check` sul modello reale: riepilogo e profilo corretti.
  - Nota: ogni LoRA che non dichiara la sua generazione è segnalata come supposizione (probabile); è la
    logica già esistente, non un difetto.
- M3.6 fatto il 2026-11-15: merge temporaneo dentro `generate` (`--merge`), in memoria come deciso in
  M3.0.
  - Lo script di generazione sostituisce, mentre carica il DiT, il lettore di file di sd-scripts
    (`library.lora_utils.MemoryEfficientSafeOpen`). Per il file di A restituisce `MergedTensorFile`
    (`preview/merge_source.py`), che serve i tensori di `merged_tensors` del nostro `core`, uno alla
    volta, in bf16; le LoRA e la rinomina `net.` di sd-scripts si applicano sopra, come su un file.
  - La richiesta arriva allo script in un file JSON in `work/` (`preview/merge_job.py`), creato in modo
    esclusivo con permessi 0600, con le foto dei file (dimensione, data, inode) prese prima delle
    impronte. Lo script lo rilegge come dato non fidato e lo confronta con `--dit` e `--blocks`. L'app
    lo toglie in ogni caso; i file di job più vecchi di un giorno lasciati da un'app uccisa vengono
    tolti all'avvio successivo.
  - Moduli nuovi: `cli_generate_merge.py`, `cli_generate_merge_text.py`, `cli_merge_options.py`
    (opzioni condivise con `merge`), `core/weights_options.py`, `preview/merge_build.py`,
    `merge_job.py`, `merge_source.py`. Nuova riga del protocollo `MERGE: n/totale`. `MERGE_RAM_MIB`
    1130 in `preview/vram_profile.py`.
  - Review Python: un rilievo alto, corretto: se sd-scripts non fosse passato dal lettore sostituito
    avrebbe caricato A da solo, con i metadati che dicevano "merge". Ora lo script conta quante volte
    ha servito il modello unito e si ferma se non è esattamente una.
  - Review di sicurezza: niente di CRITICAL o HIGH.
  - Corretti anche:
    - i nomi da modello diviso (`-NNNNN-of-NNNNN`): sd-scripts non li espande più, e l'app li rifiuta,
      anche con `--model`;
    - `--precision bf16` e la forma `--weights=valore` nella riga `merge` pronta;
    - le foto dei file prese prima delle impronte e confrontate dallo script;
    - prefisso giusto degli errori e `MemoryError` con un consiglio;
    - `--weights` dopo `--lora` rifiutato;
    - file del job più robusto: testo preparato prima dell'apertura, pulizia dei vecchi file, errore
      troncato, lettura che non si blocca su una FIFO;
    - limite di `--random-seed` (2^63-1) uguale in `merge` e `generate`.
  - Lasciati: il merge rifatto a ogni ripresa con un profilo più leggero; una copia in più di ogni
    tensore; `MERGE_RAM_MIB` in proporzione ai blocchi (stima con la sua etichetta).
  - Controlli: 7081 test unit, coverage 100%; ruff, format, mypy (714 file) e bandit puliti.
  - Prove reali il 2026-11-15, stesso runtime di prova di M3.5b reinstallato con `setup --reinstall-app`,
    limite di 13 GB di RAM, Krita chiuso, RTX 3060 da 12 GB, valori di M3.0, impronte calcolate. Uscite
    in `~/.cache/anima-merger-dev/m36/img/` (foglio `sheet.jpg`).
    - `anima_baseV10` + `westernMixAnimaV30_v30`, somma pesata 0,5: 159 s. Immagine identica pixel per
      pixel a quelle di M3.0, sia a quella fatta in memoria sia a quella fatta da file temporaneo.
    - Lo stesso merge con `LobosStyleAnima` a 0,5: 158 s.
    - Pesi per blocco (`global=0.5, blocks.0-13=0.9`): 146 s.
    - `cosine_a`: 198 s (prima lettura in più).
    - `add_difference` con 3 sorgenti (`anima_aestheticV11` come C): 182 s.
    - Picco di RAM del processo più grande: 5,0-5,1 GB in tutte le corse, contro 5,0 GB senza merge in
      M3.5b. La stima di 1,1 GB in più resta prudente; il 6,1 GB di M3.0 era misurato in un altro modo.
    - `--check`: riepilogo del merge, RAM con la quota del merge, nessun file.
    - `anima_baseV10` (28 blocchi) come A e `Anima-2.9B` (40) come B: rifiutato prima di partire, uscita
      1, con il consiglio di mettere per primo il modello più grande.
    - Ctrl+C durante la prima lettura di `cosine_a` (dopo 7,5 GB letti) e più avanti nel caricamento:
      "Generation cancelled; nothing was written.", nessun processo rimasto, GPU libera, file del job
      tolto, nessuna immagine né `.partial`.
  - Corretto dopo le prove reali: quando i controlli del merge trovano un errore, il riepilogo non mostra
    più la riga `merge` pronta per salvarlo, che fallirebbe allo stesso modo.
- M3.7a fatto il 2026-11-15: comando `grid` (M3.7 diviso in due il 2026-11-15: M3.7a la griglia, M3.7b il
  foglio riassuntivo e la coda).
  - Un solo processo per la griglia: `runtime_scripts/generate_grid.py`, costruito sulle funzioni di
    `generate.py` rese pubbliche. I testi si codificano una volta. Le celle sono raggruppate per modello
    (checkpoint o merge, LoRA e forze), con il DiT caricato una volta per gruppo, i latenti sulla CPU e
    il VAE una volta. Con un OOM si passa al profilo dopo e si rifanno solo le celle non scritte. Nuova
    riga del protocollo `CELL: n/totale`.
  - La richiesta arriva allo script in un file job privato `grid-*.json` in `work/` (come M3.6). La
    cartella della griglia ha `grid.json`, pubblicato con un hard link, così non sostituisce mai nulla.
  - Moduli nuovi: `cli_grid*.py` (6), `preview/grid_*.py` (7), `runtime_scripts/generate_grid.py`.
  - Review Python: un rilievo alto, corretto: un valore come `seed=--5` o un numero di oltre 4300
    cifre finiva in un traceback. Ora i numeri sono un `-` facoltativo e al massimo 20 cifre, e
    l'errore è d'uso (uscita 2).
  - Review di sicurezza: niente di CRITICAL o HIGH.
  - Corretti anche:
    - il messaggio di ripresa senza `--out`, che ora dice la cartella da passare;
    - l'identità della ripresa: `grid.json` salva percorso, dimensione e data di ogni modello, e un
      file cambiato è rifiutato col suo nome;
    - i valori doppi confrontati come numeri (`4` e `4.0`);
    - `grid.json` letto senza seguire link, senza bloccarsi su una FIFO e con un limite di 1 MiB;
    - un messaggio chiaro sui dischi senza hard link;
    - il limite del file job controllato prima delle impronte;
    - il file job creato prima di `grid.json`.
  - Lasciati: `--y` senza `--x` resta un errore; due righe stampate per cella (una modalità più
    silenziosa si valuta in M3.7b).
  - Controlli: 7319 test unit, coverage 100%; ruff, format, mypy (743 file) e bandit puliti.
  - Prove reali il 2026-11-15, runtime di prova reinstallato, limite di 13 GB di RAM, Krita chiuso, RTX
    3060, 1024x1024, 30 passi, impronte calcolate. Uscite in `~/.cache/anima-merger-dev/m37/img/`.
    - `--check` della griglia 3x3: 1,4 s, stima di 9 min 35 s, niente scritto.
    - Griglia 3x3 seed x cfg su `anima_baseV10`, 1 caricamento: 561 s, cioè 62 s a cella, contro 91 s
      di un `generate` singolo (819 s per 9): il 31% in meno. Stima giusta al 2%.
    - La cella 02-02 è identica pixel per pixel al `generate` con gli stessi valori (seed 2, cfg 4).
    - Due LoRA (`LobosStyleAnima` e `@manara`) a forze 0,4 e 0,8, cioè 4 celle e 4 caricamenti: 269 s.
      La stima di allora (380 s) era alta: un ricaricamento con le LoRA costa circa 8 s.
    - Peso del merge temporaneo `anima_baseV10` + `westernMixAnimaV30_v30` a 0,3, 0,5 e 0,7, cioè 3
      merge: 322 s, circa 47 s in più a caricamento. I metadati delle celle hanno `global=0.3`, `0.5` e
      `0.7` con le impronte delle sorgenti.
    - Ctrl+C dopo 2 celle scritte su 4: uscita pulita, le 2 celle restano, nessun `.partial` né file job
      rimasto. Lo stesso comando ha ripreso e fatto solo le 2 celle mancanti, in 151 s.
    - Picco di RAM: 5,07 GB in tutte le corse.
  - Corretti dopo le prove reali:
    - l'aiuto dell'asse `weight`, che vuole numeri semplici (`weight=0.3,0.5,0.7`) e non
      `global=VALORE`;
    - i costi della stima, ora di 10 s a caricamento e 40 s in più per un merge (erano 35 e 16).
- M3.7b fatto il 2026-11-15: foglio riassuntivo, coda di griglie, blocco della cartella.
  - Il disegno del foglio (posizioni, etichette, testi accorciati, un foglio per valore di z) è un modulo
    puro dell'app, provato senza Pillow; lo script nel runtime fa solo il disegno con Pillow
    (`runtime_scripts/sheet_draw.py`), e `make_sheet.py` rifà i fogli senza torch. I nostri JPEG hanno un
    segno (segmento COM) e solo quelli si sostituiscono. Pillow (13.0.0) è ora fissato tra i pacchetti
    del runtime e controllato dalla verifica di `setup`.
  - Moduli nuovi: `cli_grid_sheet.py`, `cli_grid_queue.py`, `preview/grid_sheet*.py` (4),
    `preview/grid_queue.py`, `preview/grid_lock.py`, `runtime_scripts/sheet_draw.py`, `make_sheet.py`.
    Nuova riga del protocollo `SHEET:`.
  - Review di sicurezza e Python: niente di CRITICAL o HIGH. La review Python ha provato le chiamate a
    Pillow con un Pillow vero (font, misura del testo, JPEG con il commento).
  - Corretti:
    - i PNG delle celle aperti solo come PNG e con un limite di pixel (4096 per lato), così un file
      costruito apposta non esaurisce la RAM;
    - il `#` dentro una parola nei file di coda, che `shlex` prendeva per un commento;
    - il riepilogo della coda stampato anche con Ctrl+C;
    - `--check` dentro una riga di coda rifiutato (prima era ignorato e la griglia partiva);
    - un `sheet.jpg` non nostro non conta più come foglio presente nella coda;
    - Pillow fissato nel runtime;
    - un `.partial` del foglio troncato riconosciuto come nostro;
    - le etichette con immagini molto allungate;
    - il Namespace della coda non più modificato;
    - il messaggio per una `\` a fine riga.
  - Dopo le prove reali: `grid.lock` per una sola corsa per cartella (vedi sotto).
  - Controlli: 7540 test unit, coverage 100%; ruff, format, mypy e bandit puliti.
  - Test e `/tmp`: durante il lavoro `/tmp` (in RAM, 7,8 GB) si è riempito con 6,8 GB di cartelle
    temporanee di pytest (circa 1,4 GB a suite, tenute per 3 giri). Ora `pyproject.toml` ha
    `tmp_path_retention_policy = "failed"`: restano solo quelle dei test falliti.
  - Prove reali il 2026-11-15, runtime reinstallato (il passo dei pacchetti ha aggiunto Pillow, già
    presente), limite di 13 GB di RAM, Krita chiuso. Uscite in `~/.cache/anima-merger-dev/m37b/img/`.
    - Foglio rifatto sulla griglia 3x3 di M3.7a: 1,9 s, nessun modello caricato; 1641x1636 px, 690 KB,
      etichette e intestazione giuste.
    - Griglia 2x2x2 (seed x cfg x sampler, 20 passi): 356 s, 8 celle e due fogli `sheet_z01.jpg` e
      `sheet_z02.jpg`; picco di RAM 5,07 GB.
    - Coda di due griglie: `--check` con le stime per riga e il totale; poi le due griglie con i loro
      fogli. Il prompt `knight#2` è rimasto intero e il commento `# note` a fine riga è stato tolto.
      Rilanciata a griglie complete: 1 s, entrambe saltate.
    - Ctrl+C durante il campionamento della seconda griglia di una coda: fermata in pochi secondi, con
      riepilogo "1 done, 1 incomplete", nessun processo, file job o `.partial` rimasto, GPU libera. La
      ripresa ha finito la griglia e il suo foglio.
    - Per un errore dello script di prova (lo stesso `pgrep` di M3.6) due riprese sono partite insieme
      sulla stessa cartella. L'app non ha sovrascritto nulla: la seconda ha tenuto la sua `cell_01`
      come `.partial` ed è uscita con 1 spiegando cosa fare. Da qui il blocco `grid.lock`, aggiunto
      dopo: una seconda corsa sulla stessa cartella è rifiutata subito, un blocco di un processo che non
      esiste più viene sostituito.
- M3.8a fatto il 2026-11-16: comando `blocks` (Effective Block Analyzer, parte delle celle; M3.8 diviso
  in due: M3.8a le celle, M3.8b differenze, punteggi, `blocks.csv`, classifica e foglio su più righe).
  - `blocks` è una griglia con un solo asse (`cell`: `ref`, un gruppo per cella, `off`) e usa tutto di
    `grid`: cartella, `grid.json`, ripresa, blocco, foglio, impronte, stima (`cli_grid.run_planned` è
    ora comune ai due comandi). La scala per blocco fa parte della richiesta (`LoraUse.block_scale`) ed
    entra nella chiave di caricamento: ogni cella con una scala diversa carica il modello da sola.
  - Nel runtime un aggancio su `ami.load_file` (dopo la rinomina PEFT) moltiplica i `lora_up` dei
    blocchi scelti; la parte pura sta in `preview/lora_block_scale.py`, e i blocchi toccati dalla LoRA
    li ricava la stessa funzione sia nel piano sia nello script. Un blocco scelto senza `lora_up`, o la
    LoRA non letta esattamente una volta, è un errore, mai un'immagine di riferimento.
  - Moduli nuovi: `cli_blocks*.py` (5), `preview/block_ranges.py`, `preview/blocks_cells.py`,
    `preview/lora_block_scale.py`.
  - Review di sicurezza e Python: niente di CRITICAL o HIGH. Corretti 10 punti: una sola definizione dei
    blocchi toccati tra piano e script; l'opzione delle scale letta senza un valore di ripiego che
    spegnerebbe lo scaling; la stessa LoRA data due volte (anche come collegamento) rifiutata con il nome
    del file; la forza 0 della LoRA analizzata rifiutata; valore esatto e blocchi davvero scalati nella
    definizione della cartella e nell'etichetta; limite di celle controllato prima di leggere una
    `--blocks` lunghissima; l'help dice che adapter, embedder e layer finale non sono scalati; virgole
    del nome della LoRA nella riga `parameters`; test aggiunti; piccole pulizie.
  - Trovato nella prova a secco e corretto: `--check` (di `grid` e `blocks`) andava in errore interno
    quando la cartella di `--out` non si poteva creare; ora riporta il problema ed esce con 1.
  - Controlli: 7668 test unit, coverage 100%; ruff, format, mypy e bandit puliti.
  - Prove reali il 2026-11-16, runtime reinstallato, limite di 13 GB di RAM, Krita chiuso, LoRA
    `personaggio_a_anima_test1` a forza 1 su `anima_baseV10`, 1024x1024, 30 passi. Uscite in
    `~/.cache/anima-merger-dev/m38a/img/`.
    - `--blocks 0-10,18-27` (prompt ritratto, seed 42): 4 celle in circa 5 minuti (stima 4 min 40 s).
      Ogni cella scalata diversa dal riferimento in tutti i pixel; i PNG riportano la scala nelle
      impostazioni e in `parameters`.
    - `--groups 4` (stesso prompt e seed), Ctrl+C a 156 s: uscita 130, 1 cella su 6 scritta, nessun
      `.partial` né blocco rimasto. La ripresa con lo stesso comando ha fatto solo le 5 mancanti in
      360 s (stima 5 min 50 s). `ref` e `off` identiche pixel per pixel a quelle della prima prova.
    - `--groups 4` con un altro prompt (figura intera in un parco) e seed 1234: 6 celle in circa 7
      minuti.
    - Cosa si vede (probabile per questa LoRA; da verificare su Anima in generale): i blocchi 0-6 e
      21-27 a 0 cambiano poco (nel parco 0-6 cambia la posa); i blocchi 7-13 a 0 fanno perdere lo stile
      realistico (immagine anime o cartoon) in entrambi i prompt; i blocchi 14-20 a 0 tengono lo stile
      realistico ma cambiano la persona. Nella prima prova l'effetto dei blocchi 0-10 veniva quindi
      soprattutto da 7-10.
    - Il foglio è una sola riga: con 6 celle è largo 3144 px. Andare a capo è in M3.8b.
- M3.8b fatto il 2026-11-16: punteggi, immagini di differenza, `blocks.csv`, classifica, foglio a capo.
  - Il calcolo è un modulo puro dell'app (`preview/blocks_scores.py`, senza Pillow); lo script nel
    runtime legge le celle come PNG con i limiti del foglio e scrive differenze e csv
    (`runtime_scripts/blocks_draw.py`), poi disegna il foglio. Righe nuove del protocollo `DIFF:`,
    `CSV:`, `SCORE:`. Lo stesso codice gira alla fine delle celle e nella ricostruzione senza modelli.
  - Moduli nuovi: `preview/blocks_scores.py`, `preview/blocks_files.py`,
    `runtime_scripts/blocks_draw.py`; test di integrazione con il Pillow vero
    (`tests/integration/test_blocks_draw_pillow.py`, saltato dove Pillow non c'è).
  - Review di sicurezza e Python (la seconda ha provato il codice con il Pillow 13 del runtime):
    niente di CRITICAL o HIGH. Corretti 12 punti: pubblicazione con hard link quando il nome è libero,
    così un file dell'utente comparso nel frattempo non viene mai sovrascritto; un `.partial` vecchio
    cancellato solo se è nostro, altrimenti segnalato; il segno dei nostri PNG cercato solo nel chunk
    tEXt `Software`; soglia minima per `off` sotto la quale non c'è classifica; cornice attorno alle
    differenze; numeri e percorsi delle righe del protocollo controllati; elenchi degli eventi
    limitati; errori tipizzati (file sparito, memoria); almeno 3 celle per l'analisi; andata a capo
    di `grid` scritta nel suo help.
  - Controlli: 7820 test unit, coverage 100%; ruff, format, mypy e bandit puliti.
  - Prove reali il 2026-11-16, runtime reinstallato, limite di 13 GB di RAM, Krita chiuso.
    - Ricostruzione sulle due cartelle `--groups 4` di M3.8a: circa 3 s ciascuna, nessun modello
      caricato; differenze, csv, classifica e foglio su due righe. Quote: ritratto 7-13 82%, 14-20 65%,
      0-6 27%, 21-27 15%; parco 7-13 89%, 0-6 73%, 14-20 49%, 21-27 19%.
    - Il parco mostra il limite del punteggio a pixel: i blocchi 0-6 a 0 cambiano solo la posa e
      prendono il 73%; nel ritratto la stessa cella è quasi uguale a vista e prende il 27%, per piccoli
      spostamenti di capelli e contorni.
    - `--groups 7` (ritratto, seed 42), uscite in `~/.cache/anima-merger-dev/m38b/img/lsg_groups7/`:
      9 celle in 9 min 45 s (stima 10 min 30 s), punteggi, 8 differenze, csv e foglio in circa 2 s dopo
      l'ultima cella; foglio su tre righe (4, 4, 1). Quote: 12-15 79% (stile anime), 8-11 59% (altra
      persona, semi-realistico), 16-19 51% (realistico, altra persona con capelli rossi), 0-3 25%, 4-7
      18%, 20-23 15%, 24-27 12% (quasi uguali al riferimento). Per questa LoRA lo stile realistico
      sembra stare soprattutto in 12-15 e la persona in 8-11 e 16-19 (probabile; da verificare su
      Anima in generale).
- M3.8c fatto il 2026-11-16: asse `scale` di `grid` con `--scale-blocks` e `--scale-lora` (idea rimasta
  fuori da M3.8, approvata dall'utente il 2026-11-16).
  - Riusa lo scaling di M3.8a (`BlockScale`, aggancio nel runtime, blocchi toccati). Il valore 1 non ha
    scala; ogni altro valore è un caricamento. Le etichette (`blocks 12-15 x0.5`) sostituiscono i
    valori dell'asse in `grid.json` e sul foglio; `scale_lora` entra nella definizione solo con l'asse,
    così le cartelle vecchie restano valide. Moduli nuovi: `preview/scale_axis.py`,
    `cli_grid_scale.py`.
  - Review di sicurezza e Python: un punto alto, corretto: la ripresa non controllava quale LoRA fosse
    scalata, e con `--scale-lora 2` al posto di 1 avrebbe riusato le immagini sbagliate. Corretti
    anche: limite di voci e di blocchi di `--scale-blocks` prima di espandere gli intervalli; opzioni
    passate in modo esplicito invece che nel Namespace; messaggio per le opzioni di scala senza l'asse;
    numeri degli assi solo ASCII, senza spazi e senza `_`; test dei doppioni `1,1.0` e `0,-0`.
  - Controlli: 7895 test unit, coverage 100%; ruff, format, mypy e bandit puliti.
  - Prove reali il 2026-11-16, runtime reinstallato, limite di 13 GB di RAM, Krita chiuso, LoRA
    `personaggio_a_anima_test1`, ritratto, seed 42. Uscite in `~/.cache/anima-merger-dev/m38c/img/`.
    - `--x scale=0,0.5,1 --scale-blocks 12-15 --y strength1=0.8,1` su `anima_baseV10`: 6 celle e 6
      caricamenti in 393 s (stima 7 min). La cella x0 a forza 1 è identica pixel per pixel alla cella
      "blocks 12-15 @0" di M3.8b, e la x1 a forza 1 al riferimento di M3.8b: l'asse applica lo stesso
      scaling di `blocks`. A forza 1 x0,5 dà un risultato a metà (semi-realistico); a forza 0,8 lo stile
      realistico si perde già con x1 (probabile per questa LoRA).
    - Merge `flat` di `anima_baseV10` e `westernMixAnimaV30_v30` con `--x scale=0,1`: 2 celle in 225 s
      (stima 3 min 40 s), diverse tra loro: lo scaling funziona sopra un merge temporaneo.
- Dopo M3 (decisione dell'utente del 2026-11-16): analisi per blocco di un merge, come `blocks` ma su
  un merge di due checkpoint: per ogni gruppo di blocchi il peso torna a 0 (tutto A) o va a 1 (tutto
  B), per vedere dove B cambia l'immagine. Ogni cella è un merge in memoria (circa 40 s in più).
- M3.9 fatto il 2026-11-16: comando `explore` (esplorazione casuale dei pesi di un merge).
  - Ogni cella è la stessa richiesta con `merge.random_seed` diverso, cioè gli stessi pesi casuali di
    `merge --random-seed N --low --high` (`core/weights_presets.random_weights`). I wseed vengono da
    `random.Random(explore_seed)`, mai dal generatore globale. È una griglia con un asse come `blocks`
    (cartella `explore_...`, ripresa, blocco, foglio, stima, `--check`); il seed di esplorazione entra
    nella definizione della cartella solo per `explore`. Moduli nuovi: `cli_explore*.py` (5),
    `preview/explore_seeds.py`, `explore_cells.py`, `explore_files.py`.
  - Review di sicurezza e Python: niente di CRITICAL o HIGH. Corretti: un test che passa ogni riga di
    `explore.txt` al vero parser di `merge` e confronta pesi, metodo, precisione, `new_blocks`, seed e
    ordine dei modelli con la cella (anche `from_source`, `cosine_a` e `model_stock` a 3 modelli);
    percorsi completi e `--out` nella cartella dell'esplorazione; ripresa con lo stesso `--count` detta
    nell'help; `--method` e `--new-blocks` quotati; controlli su una copia degli argomenti; limite del
    numero di wseed.
  - Controlli: 7981 test unit, coverage 100%; ruff, format, mypy e bandit puliti.
  - Prove reali il 2026-11-16, runtime reinstallato, limite di 13 GB di RAM, Krita chiuso. Uscite in
    `~/.cache/anima-merger-dev/m39/img/`.
    - `explore --merge anima_baseV10 westernMixAnimaV30_v30 --count 6 --explore-seed 2026` (ritratto
      senza LoRA, seed 42): 6 celle in 603 s (stima 11 min), foglio su due righe, `explore.txt` con i
      percorsi completi. Con questo prompt i 6 merge danno lo stesso soggetto con differenze di resa
      (capelli, occhi, colori); solo uno cambia anche gli abiti.
    - La riga della cella 6 (`wseed 678636`) copiata da `explore.txt` ha salvato il merge in 66 s (4,2
      GB, 685 tensori, ricetta nel file); `generate --model` su quel file con lo stesso prompt e seed ha
      dato un'immagine identica pixel per pixel alla cella. Il file di prova è stato poi cancellato.
- M3.10 fatto il 2026-11-16: prove reali dei criteri di uscita, nessun codice nuovo. Limite di 13 GB di RAM,
  RTX 3060, Krita chiuso. Uscite e script in `~/.cache/anima-merger-dev/m310/`.
  - Installazione pulita da `python3 launcher.py --version`, con cartella dati e impostazioni nuove (copiati
    solo i modelli collegati). Ctrl+C durante il passo di torch, a metà di "Installing collected packages":
    uscita 130 con "Cancelled. Start the app again to resume the installation.", marker dei soli venv e
    sd-scripts. Rilanciato: 3 passi su 8 in 31 s, verifica con la RTX 3060, `pip check` senza requisiti
    rotti, 6,1 GB. Torch veniva dalla cache di pip, quindi i tempi non valgono per una prima installazione.
  - Nota per le prove: un comando lanciato con `&` da uno script bash parte con SIGINT ignorato e Python
    non trasforma più Ctrl+C in un'interruzione; il primo tentativo ha così finito l'installazione senza
    fermarsi. Le prove di interruzione si lanciano con `env --default-signal=INT`. Non è un difetto
    dell'app: un processo avviato con SIGINT ignorato lo è per scelta di chi lo avvia; `blocks` e `grid`
    ricevevano il segnale perché installano un gestore proprio.
  - Griglia con 2 LoRA e merge temporaneo sul runtime appena installato: `grid --merge anima_baseV10
    westernMixAnimaV30_v30` con `LobosStyleAnima` e `@manara`, `--x strength1=0.4,0.8 --y strength2=0.4,0.8
    --z weight=0.3,0.7`: 8 celle e due fogli in 801 s, picco di RAM 5,06 GB. Un `generate --merge` con
    `--weights global=0.7`, forze 0,8 e 0,4 è identico pixel per pixel alla cella `02-01-02` e diverso da
    tutte le altre; i metadati PNG hanno LoRA, forze e impronte delle sorgenti del merge.
  - Effective Block Analyzer reale: già fatto in M3.8a/b; qui la prova aperta dal 2026-11-03 sui blocchi
    0-10, 11-17 e 18-27 (sotto).
- Prova dei blocchi 0-10 / 11-17 / 18-27 (2026-11-16, quella proposta sotto M3 il 2026-11-03): `blocks
  --blocks 0-10,11-17,18-27` su `personaggio_a_anima_test1` e `personaggio_b_Anima_Test1`, forza 1,
  `anima_baseV10`, prompt "TRIGGER, 1girl, upper body, looking at viewer, smile, simple background", seed 42,
  circa 340 s per LoRA. Quota dell'effetto (gruppo a 0 rispetto alla LoRA tolta):

  | Gruppo a 0 | `lsg` | `gcl` | Cosa si vede |
  |---|---|---|---|
  | 11-17 | 87% | 57% | in entrambe sparisce quasi tutto il realismo: stile anime, vicino all'immagine senza LoRA |
  | 0-10 | 53% | 42% | illustrazione dipinta; in `gcl` volto e capelli riconoscibili, in `lsg` cambiano i capelli |
  | 18-27 | 50% | 27% | resta fotografica; in `lsg` il volto cambia molto, `gcl` diventa più sfocata e liscia |

  - Lettura (probabile, un solo seed): in entrambe lo stile fotografico sta soprattutto nei blocchi 11-17; i
    blocchi 18-27 contano per dettagli e nitidezza, in accordo con l'ipotesi "iniziali per la struttura,
    finali per i dettagli", e in `lsg` anche per il volto.
  - La quota dei pesi non predice l'effetto sull'immagine: `lsg` ha la quota di peso più bassa nei 18-27
    (29,4% contro circa 40%) ma un effetto lì più alto di `gcl`.
  - Da fare prima di usarlo come risultato: altri seed e altri prompt (`--seed`), stessa cartella per LoRA.
- Lasciati di M3 da riprendere (raccolti dalle voci sopra; i LOW di sicurezza restano nelle loro voci):
  - M4, GUI: la finestra di setup (decisione del 2026-11-14); il foglio va a capo solo nelle griglie con il
    solo asse x; due righe stampate per cella; `--y` senza `--x` resta un errore.
  - Prestazioni: il merge temporaneo è rifatto a ogni ripresa e tiene una copia in più di ogni tensore;
    `MERGE_RAM_MIB` è una stima in proporzione ai blocchi.
  - `explore`: un'esplorazione finita non si allarga, la ripresa vuole lo stesso `--count`.
  - Windows: limite più basso della riga di comando dello script, nessun blocco tra due scaricamenti.
  - Dopo M3: analisi per blocco di un merge (voce sopra); prova sulle epoche di `blb` (non lanciata).
- Stato: M3 chiusa il 2026-11-16 (M3.0-M3.10). Ramo `feat/m3-runtime`, unione in `main` da decidere.

## M4. GUI e guida (Fase 4, circa 4-5 giorni)

- Pagine F1-F8, Libreria LoRA, Storico, widget dei pesi per blocco (28, 40 o 52), coda dei job,
  heatmap, griglie di immagini.
- Libreria LoRA: nome reale, trigger word, tag, anteprime, ricerca e filtri, tipo, generazione e
  formato; ricerca su Civitai per hash solo se l'utente la attiva (questione aperta 9).
- Libreria LoRA, scheda "impostazioni di addestramento" (idea dell'utente del 2026-10-31): i
  metadati `ss_*` scritti da kohya sd-scripts (ottimizzatore, learning rate e scheduler, dim e
  alpha, epoca e passi, batch, seed, immagini e ripetizioni, risoluzione, noise offset,
  campionamento dei timestep, modello base con hash, ore di inizio e fine). Etichetta "probabile":
  sono i valori dichiarati dallo strumento, non misurati (`ss_output_name` si è già visto
  sbagliato), e altri strumenti o siti ne scrivono pochi o li tolgono. Quando mancano, dai pesi:
  rank, alpha, formato, dtype e parti addestrate (certo); strumento usato (probabile); forza
  dell'addestramento dalla norma, utile solo come confronto (probabile); rank effettivo dallo
  spettro SVD (da verificare su Anima). Learning rate, passi, ottimizzatore e dataset non si
  ricavano dai pesi. `ss_tag_frequency` (tag delle didascalie con il conteggio) serve anche al
  test con i tag del dataset descritto in "Dopo la 0.1".
- Storico: ricerca, richiamo delle impostazioni anche da un'immagine generata, import di ricette
  di altri strumenti dove il formato lo permette.
- Modalità Semplice e Avanzata; scheda di spiegazione su ogni parametro (cosa fa, effetto tipico,
  quando alzarlo o abbassarlo, etichetta certo / probabile / da verificare); avvisi automatici
  dalle analisi e dai controlli di sicurezza. I testi stanno in `guide/` come dati, tradotti in
  italiano e inglese.
- Criterio di uscita: tutte le operazioni utilizzabili dalla GUI con spiegazioni; nessun parametro
  senza scheda; test E2E con pytest-qt.

Componenti di M4 (suddivisione approvata il 2026-11-16, ramo `feat/m4-gui`): M4.0 ricognizione; M4.1
`guide/` come dati (senza Qt, serve anche alla TUI); M4.2 ossatura (dipendenze, `MainWindow`, barra laterale,
stile, Impostazioni, esecutore dei job senza Qt e worker Qt, pagina Coda); M4.3 widget comuni (scelta del
modello, pesi per blocco, scheda di spiegazione, Semplice/Avanzata); in M4.3 anche la mappa del calore per blocco
(idea dell'utente del 2026-11-16): modulo dei dati senza Qt (valori per blocco e per parte, livelli, legenda,
etichetta: la misura sui pesi è certa, la lettura "qui c'è lo stile" al massimo probabile; modo singolo e modo
confronto con colori in due direzioni), widget Qt disegnato a mano con il valore al passaggio del mouse e
colori leggibili da chi non distingue rosso e verde, versione da terminale (`--heatmap` su `analyze`,
`compare` e `compat`: colori o caratteri `▁▂▃▄▅▆▇█`), riusata poi dalla TUI; M4.4 pagine F1, F2, F8 con le ricette;
M4.5 F3, F4; M4.6 F5, F6 con heatmap e rimedi; M4.7 F7 Anteprima e finestra di setup; M4.8 Libreria LoRA
(pacchetto `library/`, poi la pagina; lì si decide Civitai, questione aperta 9); M4.9 Storico (`history/`);
M4.10 avvisi automatici, E2E di ogni pagina, prove reali e chiusura. Decisioni: la TUI resta dopo la 0.1, ma
M4 prepara le parti comuni (guida come dati, esecutore dei job senza Qt); M4.1 e M4.2 per primi.

- M4.0 fatto il 2026-11-16: ricognizione, nessun codice nell'app.
  - Versioni: PySide6 6.12.0 e pytest-qt 4.5.0, le stesse che girano in Lora Studio con Python 3.14.4 (lì
    anche Textual 8.2.8, per la TUI futura). Fissate in `pyproject.toml`: PySide6 tra le dipendenze
    dell'app, pytest-qt in `dev`; installate nel `.venv`, una finestra offscreen si apre, i 7981 test si
    raccolgono e un sottoinsieme passa con il plugin di pytest-qt caricato.
  - Da fare in M4.2: il runtime installa l'app con `--no-deps` e il launcher avvia l'app dal venv del
    runtime, quindi PySide6 va aggiunto ai requisiti del runtime (passo dei pacchetti, marker nuovo).
  - Da Lora Studio si copiano, adattati con i loro test: i widget `path_picker`, `log_view`, `image_grid`,
    `progress_panel`, `queue_list`, il visore di immagini; lo schema di `system/background_task.py` (QThread,
    avanzamento, annullamento, un solo esito); `settings/field_specs.py` (campi come dati, errori di pydantic
    in messaggi). Non si copia lo schema delle sue `workflow/` sessioni, che importano Qt (anche la sua TUI).
  - Trovato: la CLI ha 108 file e circa 14.300 righe, e dentro ci sono controlli, piani, pulizia dei
    `.partial`, ripresa e messaggi legati ad `argparse` e a `print` (per esempio
    `cli_grid.run_planned(args: Namespace, ...)`); il core (circa 29.000 righe) e `preview/` (5.600) da soli
    non bastano alla GUI.
  - Decisione (2026-11-16, opzione C tra tre): i job lunghi (merge, bake, estrazione, resize, conversione,
    rimappatura, anteprime) la GUI li esegue lanciando la CLI come processo, con un'opzione nuova `--events`
    che stampa righe JSON (avanzamento, avvisi, file scritti, esito); le letture veloci (intestazioni,
    analisi, libreria, storico) chiamano il core in un thread. Motivi: un solo percorso di codice già provato
    sui modelli reali; un processo per job libera la memoria e un crash non chiude la finestra; annullare è il
    SIGINT già gestito (codice 130); ogni pagina può mostrare il comando equivalente; la TUI riusa lo stesso
    esecutore. Scartate: A, estrarre uno strato di servizi dalla CLI (giorni di rifattorizzazione con rischio
    di regressioni); B, tutto come processo (anche le letture veloci, inutilmente lente).
  - Testi per `guide/`: 81 voci "Spiegazioni per l'utente" qui sopra e 14 file `cli_*_help.py` (circa 2.000
    righe) con i testi per opzione e le etichette di affidabilità.
- M4.1 fatto il 2026-11-16: pacchetto `guide/` senza Qt (`card.py` schema pydantic, `loader.py`,
  `errors.py`), testi TOML in `guide/texts/{it,en}/<comando>.toml` letti con `importlib.resources` e dichiarati
  come dati del pacchetto. Voci pilota (tutte le opzioni lunghe) di `merge`, `bake`, `convert`, `remap`; gli
  altri comandi sono in `PENDING_COMMANDS` di `tests/unit/test_guide_coverage.py`, da svuotare in M4.10. Le voci
  "Spiegazioni per l'utente" non sono ancora spuntate (sono servite solo come fonte).
  Correzioni dopo la revisione (2026-11-16): l'etichetta di una voce è la sua affermazione più debole
  (`weakest`, applicata a tutte le voci); mappa unica tra etichette della guida e `Reliability` del core
  (`guide/labels.py`) con il testo per lingua; campo `values` (nome, etichetta, testo) per metodi, preset,
  precisioni e blocchi nuovi; `when` solo per le opzioni; voci per gli argomenti posizionali
  (`<comando>.<dest>`) e per il limite "il modello più grande per primo"; errori di schema con la chiave della
  voce; file illeggibile o cartella dei testi vuota con messaggi propri; API `option_card`, `cards_of(kind)`,
  `label`; test di deriva con codice (METHODS, PRESETS, FP8_MAX, limiti) e tra italiano e inglese (cifre e
  opzioni); `build_parsers()` pubblico in `cli.py`; test del glob dei dati del pacchetto.
  - Fatto anche: `PySide6==6.12.0` in `EXTRA_PACKAGES` del runtime (il commit di M4.0 aveva rotto
    `test_the_app_dependencies_are_installed_with_the_requirements`: era stato lanciato solo un sottoinsieme
    dei test); al prossimo `setup` il passo dei pacchetti si rifà. Prima della prima installazione reale:
    verificare PySide6 6.12.0 su PyPI e `pip check` nel venv del runtime.
  - Controlli: 8114 test unit, coverage 100%; ruff, format, mypy (820 file) e bandit puliti.
- M4.2a fatto il 2026-11-16: base senza Qt dei job in background.
  - `--events` globale (prima del comando): `cli_events.py` (`EventSink`, `run_with_events`) scrive su stdout un
    oggetto JSON per riga (`v`:1, `type`): `line` (`stream` out/err, `text`), `progress` (`phase`, `done`,
    `total`, `unit` items/bytes; al massimo circa 10 al secondo, sempre l'ultimo, anche senza terminale e senza
    `\r`) ed `exit` (`code`, sempre l'ultima riga, anche per uso errato, `--help`/`--version`, 130, errore e
    pipe chiusa). Il sink è impostato una volta in `main`; le stampe passano da `write_text` (cli.py) e da
    `print_lines`/`print_error`, i progressi da `progress_for`/`byte_progress`/`clear_progress`, il testo di
    argparse da `SafeArgumentParser._print_message`. Senza `--events` l'output è identico a prima.
    `cli_blockmap.py` non stampa più direttamente (tolto il permesso T20 in `pyproject.toml`).
  - `core/child_output.py`: parte comune estratta da `bootstrap/runner.py` (`LineSplitter`, `clean_line`,
    `OutputPump` con più pipe, `stop_process`, `signal_process`); il comportamento del setup non cambia.
  - `jobs/`: `events.py` (eventi tipizzati e `parse_stdout_line`, mai un'eccezione), `spec.py` (`JobSpec`,
    `job_command`, `equivalent_command`), `runner.py` (`run_job`, `run_command`, `JobResult`: SIGINT al gruppo,
    poi SIGTERM e SIGKILL dopo `grace_s`; un solo esito finished/failed/cancelled), `queue.py` (`JobQueue`,
    istantanee immutabili), `drive.py` (`run_next`). Test: `tests/unit/test_cli_events.py`, `test_jobs_*.py`.
  - Correzioni dopo la revisione (stato sempre "da rivedere"): stdout del figlio letto senza pulizia con
    limite alto per riga (`LINE_TOO_LONG` oltre), pulizia solo dopo la decodifica JSON (`events.py`) e su
    stderr; `EventSink` taglia testo (2000) e fase (200) prima di codificare e ha un timer che scrive il
    progresso trattenuto dopo circa 0,1 s; `JobQueue` con lock; `JobSpec` accetta solo comandi noti
    (`KNOWN_COMMANDS`, tenuto allineato da un test) e `job_args` costruisce gli argomenti (percorsi assoluti,
    `--opzione=valore`, posizionali dopo `--`); `equivalent_command` sicuro da mostrare e `copyable_command`
    (None se non è testo semplice o non è POSIX); figlio con `-I -X utf8`; SIGINT come codice -2 conta come
    annullato; `stop_process` legge l'output mentre aspetta e non fa il SIGKILL finale al gruppo di un figlio
    già atteso (salvo uscita trattenuta); `drain_s` parametro; eventi dopo il primo `exit` ignorati (gli
    eventi sono solo per mostrare: l'esito viene dal codice di uscita). Non fatto: limite di frequenza nella
    GUI (S5, a M4.2b). `os.waitid` dove manca ripiega su `poll()`.
  - Il worker Qt e la pagina Coda restano a M4.2b.
  - Controlli: 8311 test unit, coverage 100%; ruff, format, mypy (837 file) e bandit puliti.
  - Prova reale (limite di 13 GB di RAM): `convert --precision fp16` di `anima_baseV10` (4,2 GB) con `run_job` e
    `job_args`. Annullato dopo 8 s: 50 eventi di avanzamento in byte, poi "Conversion cancelled; nothing was
    written.", `exit` 130, esito `cancelled`, nessun file né `.partial` rimasto. Completo: 31 s, 202 eventi di
    avanzamento, avviso sui valori troppo piccoli per fp16 e "Written", esito `finished`, codice 0. Script in
    `~/.cache/anima-merger-dev/m42a/`, file di prova cancellato.
- M4.2b fatto il 2026-11-16 (ossatura della GUI).
  - Avvio: `anima-merger gui`; `anima-merger` senza argomenti apre la finestra se c'è uno schermo
    (`display.py`: Linux con DISPLAY o WAYLAND_DISPLAY non vuoti, Windows e macOS sempre), altrimenti stampa
    l'aiuto come prima (exit 2). `main.py` (QApplication, Fusion, nomi `AnimaMergerStudio` /
    `anima-merger-studio`, icona disegnata dal testo "AM") è importato solo quando il comando gira: un test di
    importazione verifica che la CLI non carichi PySide6 e che solo `ui/` e `main.py` importino Qt. Il launcher
    non cambia: senza argomenti avvia `python -m anima_merger` dal venv, che apre la finestra (test aggiunto).
  - `ui/`: `main_window.py` (barra laterale con le 12 pagine di PLAN.md sez. 5, `QSettings` per dimensione,
    posizione e ultima pagina; un valore non valido torna alla prima pagina; alla chiusura con lavori in corso
    chiede conferma, poi annulla e aspetta il processo), `pages.py`, `placeholder_page.py` (pagine non ancora
    costruite), `queue_page.py`, `settings_page.py`, `job_worker.py`, `app_icon.py`, `widgets/log_view.py` e
    `widgets/path_picker.py` (adattati da Lora Studio, che non ha intestazione di licenza).
  - `job_worker.py`: un `QThread` per lavoro (`drive.run_next`), un solo esito per lavoro dopo che il thread si è
    fermato (schema di `BackgroundTask`); `shutdown()` annulla tutto e aspetta. Coalescenza (S5 della revisione
    di M4.2a): il thread mette gli eventi in `jobs/coalesce.py` (`EventCoalescer`, senza Qt, limitato a 2000 righe
    per lavoro tra due letture, le più vecchie scartate con una riga che dice quante) e un timer da 100 ms nel
    thread della finestra emette al massimo 10 aggiornamenti al secondo; il log di un lavoro tiene 5000 righe.
    Parole e numeri della pagina Coda sono in `jobs/display.py` (byte in potenze di 1000, barra in millesimi).
  - Pagina Coda: tabella (etichetta, stato, barra con "1,2 GB / 4,2 GB" o "12 / 50"), log del lavoro scelto,
    Annulla, Rimuovi finiti, Copia comando (disattivato con spiegazione se `copyable_command` dà None). Nessuna
    UI di debug: i lavori si aggiungono solo dai test, con un figlio finto passato da `run_command`.
  - Pagina Impostazioni: cartella dati, cartella immagini, scheda grafica (0-63 o Automatica), lingua delle
    spiegazioni, modelli collegati in sola lettura con stato; usa `load_settings`/`save_settings` e
    `check_data_dir`. Logica senza Qt in `runtime/settings_edit.py` (`edit_settings`, `linked_model_rows`,
    `describe_data_dir`): errori in parole semplici (nome del campo, cosa fare), il file non si tocca se un valore
    non è valido, un file illeggibile disattiva il modulo e non viene mai sostituito.
  - Nuova impostazione `explanation_language` (`it`/`en`/assente): campo con default `None` in `Settings`, quindi
    un file scritto prima resta valido così com'è e la versione dello schema resta 1; `None` segue la lingua del
    sistema (`runtime/language.py`, `it_*` diventa `it`, il resto `en`). Un'app più vecchia che legge un file con
    il campo lo rifiuta (`extra="forbid"`): accettabile prima della 0.1.
  - `pyproject.toml`: marker `e2e`; `ui/` e `main.py` fuori dalla misura della copertura (come da CLAUDE.md).
  - Test: unit `test_display.py`, `test_runtime_language.py`, `test_runtime_settings_edit.py`,
    `test_jobs_display.py`, `test_jobs_coalesce.py`, `test_cli_gui.py` (più import e launcher); e2e in
    `tests/e2e/` (91 test, circa 5 s, senza finestre né processi rimasti): finestra con 12 pagine e segnaposto,
    cambio pagina e memoria, lavoro finto fino alla fine, annullamento dal pulsante con verifica che il figlio
    sia sparito, fiume di output che non blocca il ciclo degli eventi (lo scarto massimo tra due tick da 10 ms è
    stato circa 60 ms, 28 aggiornamenti in 2,8 s per 300.000 eventi), Impostazioni con cartella di
    configurazione temporanea, chiusura con lavoro in corso. Tutto punta a `tmp_path` (HOME, XDG, `ANIMA_MERGER_DATA_DIR`).
  - Prova reale: `python -m anima_merger` e `gui` con QT_QPA_PLATFORM=offscreen restano aperti (uscita 124 del
    timeout), senza DISPLAY stampa l'aiuto (2).
  - Correzioni dopo la revisione (2026-11-16): chiusura che non chiude se il lavoro non si ferma (stato "Stopping
    jobs..." con cursore di attesa, poi avviso); arresto dei lavori anche su `aboutToQuit` e su Ctrl+C
    (`ui/interrupt.py`); Salva rilegge il file e applica le modifiche al file fresco (`save_edits`, un
    `models link` fatto nel frattempo non si perde, un file illeggibile non viene toccato); cartella dati
    cambiata: stessi controlli di `setup --data-dir` (`check_data_dir` e `check_data_dir_access`), salvata solo
    dopo, avvisi mostrati, rifiutata la cartella delle impostazioni (un collegamento è accettato come in
    `setup`, decisione dell'utente del 2026-11-16), nessun controllo se non è
    cambiata; ogni QLabel è testo semplice (`ui/widgets/labels.py`); file delle impostazioni con modo 0o600 e
    avviso se la sua cartella è scrivibile da altri; QSettings in `window.ini`; barra con solo "%p%" e parole
    nella colonna Dettagli; `EventBatch.progress` tolto; `submit()` dopo `shutdown()` solleva `WorkerClosed`;
    registro delle pagine in `ui/pages.py` (chiave, titolo, descrizione, fabbrica): una pagina nuova non tocca
    `main_window.py`.
  - Compatibilità: un'app più vecchia rifiuta un file delle impostazioni che contiene `explanation_language`
    (`extra="forbid"`); accettabile prima della 0.1.
  - Aperti: la conferma alla chiusura è una scelta mia (il compito chiedeva solo l'arresto pulito); nessun test
    con una finestra reale su uno schermo; i testi sono in inglese fino a M5.
  - Prove reali il 2026-11-16 (da remoto, quindi senza schermo: finestra vera con `QT_QPA_PLATFORM=offscreen`,
    limite di 13 GB di RAM). PySide6 6.12.0 verificato su PyPI (ultima versione, pubblicata dal "Qt for Python
    Team", repository su code.qt.io). `setup` sul runtime di prova `m33`: rifatto il passo dei pacchetti in 16 s
    (cache di pip), PySide6 6.12.0 con Essentials, Addons, Pdf, WebEngine e shiboken6; torch 2.15.0,
    torchvision 0.29.2, numpy 2.5.4, pillow 13.0.0 e pydantic 2.14.3 invariati; `pip check` pulito.
    - Con il Python del runtime: `create_window` con le impostazioni di prova, un `convert --precision fp16` di
      `anima_baseV10` messo in coda: riga "Running", 13%, "convert: 558.9 MB / 4.2 GB"; annullato, esito
      `cancelled` con 130 e nessun file; poi completo, `finished` con 0 in 39 s; finestra chiusa senza job né
      processi rimasti. Pagina Impostazioni: cartella dati dalla variabile, lingua "Automatic (now: Italiano)",
      i due modelli collegati "Ready". Screenshot in `~/.cache/anima-merger-dev/m42b/`.
    - Da migliorare: un job aggiunto non viene selezionato, quindi log vuoto e Cancel disattivato finché non
      si clicca la riga (proposta: selezionarlo da solo).
    - Da provare su uno schermo vero: apertura da `python3 launcher.py`, la finestra a schermo, Ctrl+C dal
      terminale.
- M4.3a fatto il 2026-11-16: pacchetto `heatmap/` senza Qt né torch (modello dei dati con
  livelli, legenda e modi singolo e confronto; costruttori dai risultati già calcolati di `analyze` per
  checkpoint e LoRA, `compare` e `compat`; resa da terminale con colori truecolor o a 256, caratteri
  `▁▂▃▄▅▆▇█` come ripiego, `NO_COLOR` e non-tty rispettati, a capo alla larghezza) e opzione `--heatmap` su
  `analyze`, `compare` e `compat` (`cli_heatmap.py`, `cli_heatmap_option.py`); con `--events` solo caratteri,
  mai codici ANSI. Test: `test_heatmap_*.py`, `test_cli_heatmap.py`.
  Correzioni dopo la prima revisione: scala fissa per le misure con intervallo noto (sovrapposizione 0..1) e
  aperta per le altre (le quote di energia sommano 100 su tutti i blocchi: con 0..100 ogni blocco sarebbe al
  livello più basso); tabelle a mano per i 256 colori (tutti diversi, la sequenziale sempre più chiara);
  carattere sopra il colore; riga della scala che va a capo; nomi accorciati; raggruppamento unico per la
  LoRA; un blocco dato due volte è un errore (InvalidHeatmapData); livelli e legenda calcolati una volta; la
  legenda del modello è fatta di dati, le frasi inglesi le scrive la resa; una mappa che non si può
  disegnare (qualunque HeatmapError) lascia una riga e non ferma il comando né i file --json/--csv;
  `COLUMNS` non numerica o negativa ripiega sulla larghezza del terminale; l'aiuto di `--heatmap` dice quando
  si vedono i caratteri; test che i file --json/--csv sono identici con e senza `--heatmap`. Schede di `guide/`: nessuna, i tre comandi
  sono ancora in PENDING_COMMANDS; la voce è in "Spiegazioni per l'utente".
  - Prove reali (2026-11-16, limite di 13 GB di RAM): `analyze --heatmap` di `lsg` e `gcl` e `compat --heatmap`
    delle due. `lsg`: blocchi 13-17 i più caldi, bordi (0-1, 24-27) i più freddi, MLP più alto negli stessi blocchi
    centrali, in accordo con `blocks` di M3.10. Confronto: `lsg` ha più energia nei blocchi 0-8, `gcl` nei 15-27,
    come le quote misurate sui pesi. La prima prova ha mostrato la sovrapposizione (massimo 0,055) disegnata come
    blocco pieno: da qui la scala fissa 0-1, con cui ora tutti i blocchi sono al livello più basso (lettura
    corretta: sovrapposizione bassa ovunque; le piccole differenze tra blocchi restano nei numeri del report). A
    80 colonne la mappa e la riga della scala vanno a capo correttamente. Uscite in `~/.cache/anima-merger-dev/m43a/`.
- M4.3b fatto il 2026-11-16: widget comuni delle pagine di operazione (M4.4-M4.9).
  - Logica senza Qt nel pacchetto nuovo `viewmodel/` (copertura 100%): `weights_edit.py` (stato immutabile
    `WeightsEdit`: caselle e testo compatto in sincronia, con `parse_weights` e `format_weights` del core, nessun
    secondo parser; testo non valido = messaggio del parser e ultimo stato valido; preset di
    `weights_presets.py` con valore basso e alto; cambio del numero di blocchi che tiene il testo se ancora valido,
    altrimenti pesi neutri e avviso), `weights_file.py` (testo dei pesi da e verso un piccolo file `.txt`, scrittura
    con `write_text_file`), `modes.py` (`UiMode`, registro immutabile `FieldModes`: chiave del campo -> avanzato;
    un campo non registrato resta visibile), `model_summary.py` (controllo del percorso, solo `.safetensors`, e la
    frase sotto il campo da `FileReport`). Inoltre `guide/present.py` (una scheda come sezioni di testo, nella
    lingua scelta, con le etichette di `reliability_text`; una chiave o lingua mancante diventa un messaggio),
    `heatmap/view.py` (geometria della griglia, colori dei livelli, testo del suggerimento e della legenda),
    `jobs/selection.py` (quale lavoro selezionare nella Coda) e `runtime/language.py:language_of_settings_file`.
  - Widget in `ui/widgets/`: `help_card.py` (pulsante "?" e finestra con la scheda; la lingua si legge a ogni
    clic), `model_picker.py` (percorso + Browse, intestazione letta con `inspect_file`, mai i tensori, in un thread daemon per ogni lettura, risultato raccolto da un timer da 25 ms
    nel thread della finestra;
    segnali `block_count_changed`, `cleared`, `summary_changed`; vale l'ultima scelta se due letture si
    sovrappongono), `block_weights.py` (una casella numerica per blocco e gruppo, 28/40/52, preset, testo,
    Copia/Incolla e file), `heatmap_view.py` (QPainter: griglia blocchi x parti, numeri, legenda, suggerimento per
    cella, `··` per nessun dato), `mode_switch.py` (`ModeController`: nasconde i campi avanzati in Semplice, i
    valori restano). `MainWindow` ha la casella "Advanced mode" in basso a destra, salvata in `window.ini`
    (`window/mode`); `PageContext` porta `modes` e `language()`. Pagina Coda: un lavoro nuovo si seleziona da solo,
    ma non si toglie la selezione a chi ha scelto un lavoro in attesa o in corso.
  - Decisioni: caselle numeriche (passo 0,05, tre decimali, da -10 a 10 come la CLI) invece di cursori, perché un
    cursore su 20 unità non è preciso e con 56 gruppi occupa troppo; per una LoRA il numero di blocchi emesso è il
    minimo (`min_blocks`) e la frase dice "at least": il file non dice per quale generazione è stata addestrata;
    il testo non valido resta mentre si digita e torna all'ultimo valido quando si lascia il campo (il messaggio
    resta); la mappa non scrive caratteri sopra i colori (la tavolozza è già leggibile senza distinguere rosso e
    verde, i numeri sono nel suggerimento); `HelpButton` non può essere figlio di sé stesso come finestra (crash di
    Qt trovato in prova), il dialogo ha come genitore la finestra principale.
  - Test: unit `test_viewmodel_*.py`, `test_guide_present.py`, `test_heatmap_view.py`, `test_jobs_selection.py`,
    `test_runtime_language.py`; e2e `test_help_card.py`, `test_model_picker.py`, `test_block_weights.py`,
    `test_heatmap_view.py`, `test_modes.py` e tre prove nuove in `test_queue_page.py` (nessuna pagina di prova nel
    registro dell'app: ogni widget è in una finestra di prova del test).
  - Trovato in prova: segnali emessi da un thread di Qt verso un campo che può sparire (e `QRunnable` con
    cancellazione automatica) davano un crash casuale della suite e2e (circa 1 volta su 8); ora il thread del
    pool scrive solo in un oggetto Python e non tocca nulla di Qt, e il campo lo legge con un timer. 16 esecuzioni
    di fila dell'e2e senza crash. Una finestra di aiuto figlia di un pulsante che è la propria finestra manda in
    crash Qt (vedi sopra).
  - Correzioni della revisione (stato sempre da rivedere):
    - Salva pesi: il nome finale (con `.txt`) si calcola prima di scrivere; se esiste già ed è diverso da quello
      confermato dal dialogo si chiede (conferma iniettabile, di serie una `QMessageBox`), altrimenti non si
      sovrascrive mai (`overwrite=False`); senza conferma non si scrive nulla e il messaggio lo dice.
      Lettura: `os.open` con `O_NONBLOCK` e `fstat` (solo file regolari, una pipe è rifiutata senza attesa),
      al massimo `_MAX_BYTES + 1` byte, un file più lungo è rifiutato con una frase chiara.
    - Selettore del modello: ogni eccezione imprevista nella lettura diventa un testo leggibile (nome del
      tipo + cosa fare), mai "(None)". Niente più `QRunnable`, `QThreadPool` né `_TASKS`: un `threading.Thread`
      daemon per lettura, al massimo una lettura valida per campo (un percorso nuovo scarta il risultato della
      vecchia), il thread non tocca oggetti Qt, l'uscita dall'app non aspetta una lettura bloccata;
      `wait_for_reads` resta per i test. Prova di stress: 50 selettori creati e distrutti con letture in corso.
    - Semplice/Avanzato: il `ModeController` non forza più nulla a visibile: un widget è visibile solo se la pagina
      lo vuole e la modalità lo permette; ciò che la pagina ha nascosto resta nascosto in Avanzato, un widget
      avanzato mostrato in Semplice viene nascosto di nuovo, nessuna finestra nuova per widget senza genitore,
      le voci cadono su `destroyed`. Limite di Qt: un `hide()` su un widget già nascosto dalla modalità non si
      vede, quindi la pagina usa `set_wanted()` in quel caso.
    - Testo dei pesi non valido: il messaggio compare quando si lascia il campo (non a ogni tasto), il testo
      valido continua ad aggiornare le caselle subito; quando il testo è sostituito, il messaggio dice che è stato
      sostituito dagli ultimi pesi validi.
    - Mappa di calore: i quadratini della legenda si restringono per stare nella larghezza (nessuno se non c'è un
      pixel a testa), su un widget basso la legenda sparisce invece di sovrapporsi alla griglia, geometria in
      cache per (dimensione, carattere, mappa); il suggerimento passa per `html.escape` e va a Qt come testo ricco,
      quindi `<b>x</b>` si legge com'è.
    - `job_to_select` dà `None` se il lavoro selezionato non è più nell'elenco e non c'è un lavoro nuovo;
      `language_of_settings_file` tollera anche `OSError`; `HelpButton` controlla con `shiboken6.isValid` il
      dialogo salvato; la prova di chiusura durante la lettura verifica lo stato (campo distrutto, thread
      finito).
    - Crash casuale trovato nella verifica finale: oggetti Qt in rifiuti ciclici di test precedenti (e2e
      `test_main_window.py` prima di `test_model_picker.py`) venivano liberati dal garbage collector in un thread
      di lettura, e Shiboken rinvia la cancellazione al thread principale (`runDeletionInMainThread`) quando Qt può
      averli già distrutti. Nei test e2e un fixture automatico fa `gc.collect()` nel thread principale dopo ogni
      prova. Nell'app resta possibile in teoria (vedi Aperti).
  - Aperti: l'app non ha una difesa equivalente contro rifiuti ciclici con oggetti Qt raccolti da un thread di
    lettura (nelle finestre di lunga durata sono rari; probabile causa anche del crash 1 su 8 della prima
    versione); la mappa non è ancora in nessuna pagina (arriva con M4.6); nessuna prova su uno
    schermo vero.
  - Difesa nell'app contro il crash dei cicli liberati nei thread (aggiunta dopo le correzioni): `ui/gc_guard.py`,
    avviata da `start_gui`. Mentre la finestra è aperta la raccolta automatica del GC è spenta e la fa un timer
    del thread principale: la generazione giovane a ogni secondo, le altre secondo le loro soglie. Così un ciclo
    con oggetti Qt non viene mai liberato in un thread di lettura. Una prima versione raccoglieva solo quando il
    contatore superava la soglia nel momento del controllo: il test ha mostrato che un ciclo poteva restare in
    memoria (il contatore riscende quando gli oggetti vengono liberati), da qui la raccolta giovane a ogni
    scatto. Test in `tests/e2e/test_gc_guard.py`; dopo `run_gui` il GC automatico è di nuovo attivo.
  - Prova reale offscreen (2026-11-17): scelta del modello su `anima_baseV10` ("Checkpoint, Anima 2B, 28 blocks,
    BF16"), pesi adattati a 28 blocchi più `x_embedder`, `t_embedder`, `llm_adapter` e `final_layer`, mappa del
    calore di `lsg` con i blocchi 14-17 più caldi. Rifiniture fatte dopo lo screenshot, con test: celle su pixel
    interi con un bordo di un pixel (blocchi uguali vicini non si fondono più, sparita una riga bianca da
    arrotondamento), numeri dei blocchi centrati, nome della riga non più tagliato per le metriche frazionarie
    del font, caselle dei pesi con il punto decimale come la stringa e la CLI (anche con il sistema in italiano).
    Screenshot in `~/.cache/anima-merger-dev/m43b-real/`.
- M4.4a fatto il 2026-11-17: pagina Merge (F1) della GUI.
  - Logica senza Qt in `viewmodel/` (copertura 100%): `merge_form.py` (modulo immutabile `MergeForm`, argomenti
    esatti di `merge` e `merge --check` con `jobs.spec.job_args`; `WeightsChoice` condivisa con la validazione),
    `merge_validation.py` (messaggi prima di partire; l'uscita è controllata con `core.output_destination`, lo
    stesso controllo di `--check`), `merge_choices.py` (parole dei metodi, ruoli, preset; i tre metodi di Semplice),
    `merge_recipe.py` (ricetta -> modulo, solo intestazione, e il testo di `recipe`), `merge_result.py` (percorso
    scritto dalla riga `Written:`, frasi di fine lavoro). Test che gli argomenti sono accettati dal parser vero di
    `merge` (`cli.build_parsers()` + `check_merge_args`) per ogni metodo, modo di dare i pesi, precisione e opzione.
  - Interfaccia: `ui/merge_page.py` (sottile: pulsanti, lavori, risultati), `ui/merge_fields.py` (i campi, righe con
    "?", registrate nel controllo dei modi, `set_wanted` per i campi che dipendono da altri), `ui/background_call.py`
    (chiamata in un thread daemon, risultato letto da un timer, come il selettore del modello), `ui/recipe_dialog.py`;
    `PathPicker` ha la modalità `save` (nessuna domanda "sostituire?": i modelli non si sovrascrivono).
  - Decisioni: in Semplice la forza del preset (valore alto) è visibile, altrimenti un blend al 50% non si potrebbe
    fare; `cosine_a` è il "cosine" di Semplice (`cosine_b` solo in Avanzata); il campo C segue il metodo (2 o 3
    modelli) e un C nascosto non entra nel comando; un metodo scelto in Avanzata resta nell'elenco di Semplice; il
    valore basso è omesso per un preset che lo ignora (`flat`); il seme di una ricetta non diventa "pesi casuali"
    perché i limiti non sono nella ricetta, quindi i pesi tornano come testo; Check e Start restano spenti mentre un
    lavoro della pagina è in corso.
  - Test: unit `test_viewmodel_merge_*.py`; e2e `test_merge_page.py` (modi, validazione, check e start con un
    figlio finto che registra gli argomenti, ricetta da file sintetici fatti con il vero `merge`, aiuto).
  - Aperti: la pagina tiene al massimo tre modelli (Model Stock con più di tre modelli si fa dalla riga di comando);
    nessuna prova su uno schermo vero né con modelli reali.
  - Correzioni dopo la revisione (stato sempre "da rivedere"):
    - Selettore del modello: appena il testo del campo cambia, il numero di blocchi diventa sconosciuto (`None`,
      segnale `cleared`) e Start resta spento fino alla fine della nuova lettura; un avviso (`set_warning`) sotto il
      campo sparisce con il percorso. Un solo aiuto per il lavoro in secondo piano (`ui/background_call.py`: thread
      daemon, oggetto semplice, timer nel thread della finestra, `BaseException` come risultato, `forget`,
      `wait_for_calls`), usato dal selettore e dalla pagina; `wait_for_calls` è chiamata alla chiusura della finestra
      (attesa limitata, 2 s) e allo smontaggio della fixture e2e.
    - Parti riusabili per le prossime pagine (Bake, Convert): `ui/job_tracker.py` (avvio dei lavori, righe, fine,
      stato occupato, `set_run_state` con i tooltip), `ui/debounced_check.py` (controllo del modulo dopo 250 ms,
      fuori dal thread della GUI, la risposta vale solo se il modulo non è cambiato), `ui/widgets/problem_list.py`,
      `command_view.py` (comando copiabile) e `styles.py` (stile degli errori).
    - Modalità Semplice: una nota (`viewmodel/merge_hidden.py`) elenca le opzioni Avanzate nascoste che non sono al
      valore predefinito (pesi non da preset, valore basso con un preset, precisione, prefisso, nuovi blocchi, nessun
      hash); i valori non vengono azzerati. Il valore alto resta visibile in Semplice (decisione dell'utente).
    - Limiti: valore basso e alto spenti con il motivo in una riga quando non c'è un preset
      (`viewmodel/merge_bounds.py`), valore basso spento per un preset che lo ignora; i controlli non leggono il
      valore basso ignorato.
    - File scritto: è l'`--out` assoluto inviato con il lavoro (`merge_target`), confermato con `.is_file()` alla
      fine; la riga `Written:` serve solo se non c'è un percorso inviato.
    - Frasi in parole semplici dei metodi e di "nessun preset" in `guide/` (schede `merge.limit.method-*` e
      `merge.limit.no-preset`, italiano e inglese), lette con `guide/present.card_words` nella lingua delle
      impostazioni; `merge_choices` tiene solo etichette e intervalli di modelli.
    - Ricetta: le sorgenti si cercano prima nelle cartelle dei modelli già scelti, poi accanto alla ricetta; i
      collegamenti simbolici sono saltati e un `OSError` nella ricerca non ferma il caricamento; l'hash di ogni
      sorgente trovata si calcola in secondo piano e un file con lo stesso nome ma un altro hash dà un avviso accanto
      al campo e nel messaggio ("same name, different file"); un numero di blocchi diverso da quello della ricetta è
      detto nel messaggio invece di convertire in silenzio il testo dei pesi; il seme della ricetta è detto "non usato
      se non scegli pesi casuali"; il modulo è spento mentre la ricetta si legge; "Show recipe" è spento mentre la sua
      lettura è in corso.
    - Un seme vuoto con pesi casuali non è un errore per i metodi che non vogliono pesi.
    - Test: il parser vero legge indietro preset, valore basso e alto (anche `1e-05`), seme e pesi; i test e2e
      scrivono a mano le tuple di argomenti attese; nuovi `test_merge_page_review.py` e `test_page_parts.py`.
  - Controlli finali: 9190 test unit, coverage 100%; 279 test e2e per 3 volte di fila (circa 70 s a giro, per
    le attese della validazione ritardata); ruff, format, mypy (944 file) e bandit puliti.
  - Prova reale offscreen (2026-11-17, limite di 13 GB di RAM, Python del `.venv`, runtime di prova `m33` per i
    job): pagina Merge con `anima_baseV10` (A) e `westernMixAnimaV30_v30` (B), Blend, preset `flat`, valore
    superiore 0.5, in modalità Semplice. I due modelli letti ("28 blocks, BF16" e "F16"), descrizione del metodo
    in italiano dalla guida con l'etichetta "certo". Senza file di uscita Check e Start restano spenti e la pagina
    dice cosa manca. Check: "The check passed. Nothing was written." Start: merge finito in 59 s, "File written".
    La ricetta del file scritto: `weighted_sum`, A e B con i loro SHA-256, tutti i blocchi a 0.5. File di prova
    cancellato; screenshot in `~/.cache/anima-merger-dev/m44a/`.
  - Nota: `set_form` (caricamento di una ricetta) non tocca il file di uscita, di proposito: l'uscita è sempre un
    file nuovo scelto dall'utente.
- M4.4b fatto il 2026-11-17: pagina Bake LoRA (F2) della GUI. La pagina Converti (F8) diventa M4.4c (piano
  approvato: un commit per pagina; Converti senza Check e senza ricetta, perché `convert` e `remap` non hanno
  `--check` e non scrivono una ricetta).
  - Logica senza Qt in `viewmodel/` (copertura 100%): `bake_form.py` (modulo immutabile `BakeForm` con le righe
    `BakeLoraRow`; ogni LoRA diventa `--lora=` seguito solo dalle sue opzioni non predefinite, nell'ordine
    dell'elenco; forza, pesi e generazione restano testo finché il comando non si costruisce; al massimo 25 LoRA;
    la forza accetta solo numeri scritti con il punto, `1_0` è rifiutato), `bake_validation.py` (checkpoint, LoRA
    vuote o non utilizzabili, forza, pesi letti con la disposizione del checkpoint, generazione: una LoRA per più
    blocchi del checkpoint è rifiutata e una generazione scelta a mano più piccola dei blocchi del file pure, come
    fa il core; cartella del text encoder; uscita; la stessa LoRA due volte è solo una nota), `bake_recipe.py`,
    `bake_hidden.py`, `bake_result.py` (un file del text encoder è nominato solo se esiste davvero). Comune alle due
    pagine: `form_checks.py` (`FormProblem`, controlli di file, uscita e precisione). Test che gli argomenti sono
    accettati e riletti dal parser vero di `bake` (1 e 25 LoRA, forze negative e `1e-05`, ogni precisione e opzione).
  - Interfaccia: `ui/bake_page.py`, `ui/bake_fields.py`, `ui/widgets/lora_list.py` (una riga per LoRA con file,
    forza, pulsante "Weights..." che apre l'editor dei pesi per blocco con la disposizione del checkpoint,
    generazione "Made for", e Up / Down / Remove; "Add LoRA" fino a 25). Semplice: checkpoint, LoRA con la sola
    forza, uscita; Avanzata: pesi e generazione di ogni LoRA, precisione, prefisso, niente hash, cartella del text
    encoder. Estratte dalla pagina Merge e usate da entrambe: `ui/form_gate.py` (validazione ritardata, problemi,
    motivo dei pulsanti spenti) e `ui/recipe_session.py` (caricamento della ricetta, confronto degli hash in
    secondo piano, note; i calcoli di una ricetta precedente sono dimenticati e liberati), `ui/page_texts.py`.
    Il comportamento di Merge non cambia (i suoi test passano senza modifiche).
  - Guida: nuova scheda `bake.limit.lora-list` (italiano e inglese, certo); le altre schede `bake.*` esistevano.
  - Revisione (python-reviewer e code-reviewer): un HIGH (generazione scelta a mano più piccola dei blocchi del
    file accettata dalla pagina e rifiutata dal core) e i MEDIUM e LOW (codice duplicato con Merge, scheda
    italiana con i nomi dei pulsanti, forza con `_`, test delle risposte tardive degli hash, percorsi dei file del
    text encoder, finestra dei pesi distrutta alla chiusura) corretti su decisione dell'utente.
  - Controlli finali: 9340 test unit, coverage 100%; 315 test e2e per 3 volte di fila (circa 97 s a giro); ruff,
    format, mypy (963 file) e bandit puliti.
  - Prova reale offscreen (2026-11-17, limite di 13 GB di RAM, runtime di prova `m33`), modalità Avanzata:
    `anima_baseV10` con `80FantaStyleAnimaV2LYCO` (forza 0.8, ha la parte del text encoder) e
    `abd_abbydowse_anima_test1` (forza 0.6, pesi `global=1, blocks.0-9=0.5`), precisione bf16, cartella del text
    encoder. Check in 2 s ("The check passed. Nothing was written."), bake in 51 s, file scritto e
    `80FantaStyleAnimaV2LYCO-te.safetensors` nella cartella scelta. `recipe` del file: hash SHA-256 dei tre
    sorgenti, forze, pesi e bf16 giusti. "Load recipe" con i file già scelti: checkpoint e LoRA ritrovati, forze e
    pesi tornati, hash uguali (nessun avviso); con il modulo vuoto le sorgenti non si trovano (sono cercate nelle
    cartelle dei file già scelti e accanto alla ricetta, come in Merge) e la pagina dice di sceglierle a mano. File
    di prova cancellati; screenshot in `~/.cache/anima-merger-dev/m44b/`.
  - Aperti: nessuna prova su uno schermo vero; una LoRA con solo la parte del text encoder non ha blocchi e resta
    "cannot be used yet" nella pagina.
- M4.4c fatto il 2026-11-17: pagina Converti (F8) della GUI; con questa M4.4 è completa.
  - Una pagina, un file, quattro operazioni: precisione (`convert --precision`), formato della LoRA (`convert
    --format`), prefisso delle chiavi (`convert --prefix`), rimappatura a 40 o 52 blocchi (`remap --blocks`, in
    Avanzata anche "Made for", cioè `--source-blocks`). Niente Check e niente ricetta (decisione dell'utente:
    `convert` e `remap` non hanno `--check` e non scrivono una ricetta); Start, comando equivalente, file scritto e
    quello che il comando ha stampato (avvisi compresi, ed errori del core quando il lavoro fallisce).
  - Logica senza Qt in `viewmodel/` (copertura 100%): `convert_form.py` (modulo immutabile, i valori di ogni
    operazione restano quando si cambia operazione e solo quelli dell'operazione scelta vanno nel comando),
    `convert_choices.py` (operazioni e valori permessi per il file, con il motivo), `convert_validation.py`,
    `convert_hidden.py`, `convert_result.py`. `model_summary.py` ha `FileFacts` (tipo di file, blocchi, prefisso,
    tipi dei tensori, formato della LoRA, parte del text encoder, timbro della rimappatura); il timbro è letto da
    `core/inspect/classify.py` (`LoraDetail.remap_stamp_to`). Test che gli argomenti sono accettati dai parser veri
    di `convert` e `remap` per ogni operazione e valore.
  - Interfaccia: `ui/convert_page.py`, `ui/convert_fields.py`, `ui/widgets/choice_combo.py` (voci spente con il
    motivo nel suggerimento); `ModelPicker` ha `facts()` e il segnale `facts_changed`, `HelpButton.set_key` (il "?"
    del file e dell'uscita segue l'operazione). Merge e Bake non cambiano.
  - Regole della pagina, uguali a quelle del core: fp8 solo per i checkpoint; PEFT non per una LoRA con la parte del
    text encoder; il formato o il prefisso che il file ha già sono esclusi; la rimappatura solo per una LoRA e solo
    verso una generazione più grande della sorgente, che con "Automatic" è il timbro di una rimappatura precedente
    (se c'è) oppure la generazione più piccola che contiene i blocchi del file; "Made for" scelto a mano più piccolo
    dei blocchi del file è rifiutato. In più la pagina esclude la precisione in cui il file è già tutto (il core
    farebbe solo una copia); un file con tensori di tipi diversi (per esempio F32 e un F64) la permette.
  - Decisione (revisione, approvata dall'utente): la pagina non cambia mai un valore da sola. Un valore che il file
    scelto non può prendere resta selezionato, spento, e la lista dei problemi dice perché e cosa scegliere; un
    valore di un'operazione non scelta non blocca Start.
  - Guida: nuova scheda `convert.limit.operation` (italiano e inglese, da verificare su Anima perché descrive anche
    fp8 e la resa di una LoRA rimappata). Le schede `convert.*` e `remap.*` esistenti parlano la lingua della riga di comando ("dai una sola tra
    `--precision`, `--format`, `--prefix`"): la revisione per la GUI di tutte le schede è rimandata a M4.10
    (decisione dell'utente).
  - Revisione (python-reviewer e code-reviewer): nessun CRITICAL o HIGH; corretti i MEDIUM e LOW (valori cambiati
    in silenzio, timbro della rimappatura ignorato, tipi F64 e F8_E5M2, errore del core nel risultato, parole
    uniche per la generazione, pulsanti "?" in un dizionario tipizzato). Accettato come caso raro: kohya -> PEFT di
    una LoRA con fattori in F64 o F8 e scala diversa da 1 è rifiutato solo dal comando (il messaggio del core dice
    di convertire prima la precisione). Dopo la prova reale: intestazione della lista "Before you can start:" (la
    pagina non ha Check) e un doppio punto nel messaggio del prefisso.
  - Controlli finali: 9405 test unit, coverage 100%; 343 test e2e per 3 volte di fila; ruff, format, mypy (976 file)
    e bandit puliti.
  - Prova reale offscreen (2026-11-17, limite di 13 GB di RAM, runtime di prova `m33`): rifiutati prima di partire,
    con il motivo, bf16 su `anima_baseV10` (già bf16), il prefisso `net.` sullo stesso file e fp8 su una LoRA.
    `anima_baseV10` in fp16 in 31 s (avviso: 7945 valori su 2,09 miliardi arrotondati a zero), prefisso
    `model.diffusion_model.` in 19 s, `abd_abbydowse_anima_test1` in PEFT in 2 s (avviso: scala moltiplicata nelle
    matrici up di 280 moduli), la stessa LoRA rimappata a 40 in 2 s; la LoRA rimappata, con "Automatic": il
    selettore dice "already remapped to 40 blocks by this app", 40 è rifiutato e 52 funziona (sorgente presa dal
    timbro 28 -> 40). File di prova cancellati; screenshot in `~/.cache/anima-merger-dev/m44c/`.
  - Aperti: nessuna prova su uno schermo vero (fatta il 2026-11-18, vedi sotto).
- Prova su uno schermo vero il 2026-11-18, fatta dall'utente con `python3 launcher.py` sul runtime di prova `m33`
  aggiornato con `setup --reinstall-app`, limite di 13 GB di RAM: apertura della finestra e aspetto delle pagine ok;
  merge di due checkpoint riuscito, con il file generato usato in Krita senza problemi; Check di Bake LoRA passato;
  valore impossibile in Convert segnalato; avanzamento, log e annullamento di un job ok; chiusura con un job attivo
  e Ctrl+C dal terminale ok. Controllato dopo le prove: nessun processo dell'app rimasto, nessun file `.partial`
  nelle ultime 24 ore, cartella `work` vuota.
  - Aperti: interfaccia in inglese e schede di spiegazione in italiano nella stessa finestra (risolto da M4.4d). Il
    runtime non si aggiorna da solo se il codice cambia a parità di versione: durante lo sviluppo serve
    `setup --reinstall-app` lanciato da `.venv/bin/anima-merger`.
- M4.4d, prima parte, fatta il 2026-11-18: finestra bilingue, anticipata da M5 per decisione dell'utente.
  - Decisioni dell'utente: catalogo proprio senza Qt invece di `QTranslator` (`viewmodel/` non può dipendere da Qt);
    log, errori e avvisi di core e CLI restano in inglese per ora; il cambio di lingua vale dal riavvio dell'app, con
    un avviso in Impostazioni. Per M4.5: Resize LoRA come pagina propria, `--csv` di resize ed extract nei campi
    Advanced, schede guida scritte con ogni pagina.
  - Pacchetto `i18n/` (`t`, `tn`, `N_`), testi italiani in `i18n/texts/it/` (183 voci), `ui/language_setup.py`. Tradotti
    finestra principale, barra laterale, Coda (fasi note comprese) e Impostazioni con i loro errori. Una sola opzione
    "Lingua" per interfaccia e spiegazioni; la chiave `explanation_language` del file delle impostazioni non cambia.
  - Il launcher gira con il Python di sistema senza pydantic: `catalogue.py` si carica solo per una lingua diversa
    dall'inglese. Provato con il Python 3.14 di sistema.
  - Controlli: 9477 test unit, coverage 100%; 362 e2e per 3 volte; ruff, format, mypy e bandit puliti.
  - Aperti: 28 file ancora da convertire (seconda parte: pagine Merge, Bake LoRA, Converti).
- M4.4d, seconda parte, fatta il 2026-11-18: pagine Merge, Bake LoRA e Converti in italiano e in inglese; con questa
  M4.4d è completa.
  - Convertiti `ui/`, `viewmodel/` e i testi di `jobs/` che arrivano alla finestra; 328 voci nuove in
    `i18n/texts/it/{merge,bake,convert,forms}.toml`, 7 con il plurale. Le frasi composte da pezzi sono diventate frasi
    intere (`file_problems`, `parse_bound`, `parse_generation`). `viewmodel/listing.py` scrive gli elenchi ("28, 40 o 52").
  - I comandi inviati alla CLI sono identici nelle due lingue: `test_viewmodel_args_language.py` e gli e2e confrontano
    gli argomenti di Controlla e Avvia. Il test di guardia copre ora tutti i file di `ui/`, `viewmodel/` e `jobs/`, senza
    elenco di eccezioni, compresi i messaggi di `FormProblem` e degli errori dei moduli.
  - Decisione: nella frase sul prefisso già in uso non c'è un punto dopo il nome, perché ogni prefisso finisce con un
    punto (`net.`): aggiungerlo scriverebbe "net..".
  - Controlli: 9517 test unit, coverage 100%; 374 e2e per 3 volte; ruff, format, mypy e bandit puliti.
  - Prova reale il 2026-11-18 (da remoto, quindi `QT_QPA_PLATFORM=offscreen`, limite di 13 GB di RAM): finestra in
    italiano con `anima_baseV10`, `anima_aestheticV11` e `80FantaStyleAnimaV2LYCO`; le intestazioni vengono lette, i
    problemi e i rifiuti sono in italiano. Nessun lavoro avviato. Catture in `~/.cache/anima-merger-dev/m44d/out/`.
  - Aperti: nessuna prova della finestra italiana su uno schermo vero. Restano in inglese i log, l'esito di Controlla
    e gli errori che arrivano da core e CLI (pesi, ricette, file), oltre ai valori tecnici come `keep`, `fp16` e
    `weighted_sum`. La mappa a calore ha testi in inglese nel pacchetto `heatmap/`: da tradurre in M4.6, quando entra in
    una pagina.
- M4.5a fatto il 2026-11-18: pagina Merge LoRA (`lora-merge`) della GUI, in italiano e in inglese.
  - Modalità semplice: LoRA con la forza, modo `concat` o `svd`, rank (solo `svd`), file di uscita. Avanzata: pesi per
    blocco e generazione di ogni LoRA, metodo e numero del rank, niente text encoder, metadati, formato, precisione,
    niente impronte. Controlla, Avvia, Carica la ricetta e Mostra la ricetta come in Bake LoRA.
  - Basta una sola LoRA, come nel comando (serve per cambiarne la forza o azzerare dei blocchi). I pesi per blocco di
    ogni riga si scrivono per la generazione finale, la più grande tra le LoRA, come fa il core.
  - Schede guida `lora-merge.*` in italiano e in inglese. Controlla non misura quanto perde `svd`: lo dice solo il
    risultato a lavoro finito, e le schede lo spiegano.
  - Una LoRA con solo la parte text encoder ora si può usare anche in Bake LoRA, come nei due comandi.
  - Controlli: 9622 test unit, coverage 100%; 416 e2e per 3 volte; ruff, format, mypy e bandit puliti.
  - Prove reali il 2026-11-18 (da remoto, quindi `QT_QPA_PLATFORM=offscreen`, finestra in italiano, limite di 13 GB di
    RAM) con `80FantaStyleAnimaV2LYCO` (forza 0.8) e `abd_abbydowse_anima_test1` (forza 0.6, `global=1, blocks.0-9=0.5`):
    `concat` in 3 s, 125 MB, rank da 8 a 40; `svd` a rank 32 in 4 s, 102 MB, energia conservata 97,31%; ricetta
    ricaricata con forze e pesi giusti; una LoRA da 28 blocchi con `blb_remap40`: il merge finisce a 40 blocchi e Controlla
    passa; tutte le forze a 0: Avvia resta spento con il motivo. Uscite e catture in `~/.cache/anima-merger-dev/m45a/out/`.
  - Aperti: nessuna immagine generata con le LoRA unite; nessuna prova su uno schermo vero. Misurare la perdita di `svd`
    già in Controlla è un'idea per un passo separato.
- Codice comune delle pagine, fatto il 2026-11-18: `ui/operation_page.py` raccoglie ciò che Bake LoRA e Merge LoRA
  avevano in doppio (pulsanti, risultati, controllo del modulo, lavori, ricetta); le due pagine scendono da circa 300 a
  circa 130 righe. Comportamento invariato: nessun test modificato, 9622 test unit con coverage 100%, 416 e2e per 3
  volte, ruff, format, mypy e bandit puliti.
- M4.5b fatto il 2026-11-18: pagina Resize LoRA (`lora-resize`) della GUI, in italiano e in inglese, dopo Merge LoRA.
  - Modalità semplice: la LoRA, il rank, il file di uscita. Avanzata: metodo e numero del rank, "Fatta per", niente text
    encoder, metadati, formato, precisione, niente impronta, tabella CSV. Controlla, Avvia, Carica la ricetta e Mostra la
    ricetta come nelle altre pagine.
  - Il rank serve solo con `fixed`; con gli altri metodi è il massimo, e vuoto vale il rank più alto del file. Un rank
    sopra quello del file non è un errore: il modulo tiene il proprio.
  - Controlla legge i fattori, quindi è più lento che nelle altre pagine e dice quanta energia resta; non scrive niente.
    La tabella CSV la scrive solo Avvia (decisione dell'utente dopo la revisione: prima la scriveva anche Controlla, e il
    nome risultava poi occupato).
  - Corretto il crash di `lora-resize` con una LoRA con solo text encoder, una regola, `--no-te` e senza `--rank`: ora è un
    errore chiaro. Le frasi con cui Merge e Bake LoRA rifiutano una ricetta nominano anche il ridimensionamento.
  - Schede guida `lora-resize.*` in italiano e in inglese.
  - Controlli: 9778 test unit, coverage 100%; 464 e2e per 3 volte; ruff, format, mypy e bandit puliti.
  - Prove reali il 2026-11-18 (da remoto, quindi `QT_QPA_PLATFORM=offscreen`, finestra in italiano, limite di 13 GB di
    RAM) con `abd_abbydowse_anima_test1` (rank 32, 92 MB): rank fisso 16 in 4 s, 46 MB, 88,5% dell'energia, tabella CSV
    scritta da Avvia e non dai due Controlla precedenti; `sv_fro` 0.95 senza rank in 4 s, 44 MB, rank da 1 a 25, 90,9%
    dell'energia; ricetta ricaricata con rank e metodo giusti; ricetta di un merge rifiutata con il motivo; con
    `80FantaStyleAnimaV2LYCO` PEFT rifiutato finché il text encoder non è escluso. Uscite in
    `~/.cache/anima-merger-dev/m45b/out/`.
  - Aperti: nessuna immagine generata con le LoRA ridimensionate; nessuna prova su uno schermo vero. Dopo un Avvia riuscito
    il modulo non ricontrolla da solo che il file di uscita ora esiste (come nelle altre pagine): un secondo Avvia viene
    rifiutato dal comando. "the file already exists" arriva dal core e resta in inglese.
- M4.5c fatto il 2026-11-19: pagina Estrai LoRA (`extract`) della GUI, in italiano e in inglese, dopo Resize LoRA;
  con questa M4.5 è completa.
  - Modalità semplice: checkpoint base, checkpoint addestrato, rank (vuoto vale 32), file di uscita. Avanzata: metodo e
    numero del rank, gruppi adaLN e llm_adapter, formato, precisione, niente impronte, tabella CSV. Controlla, Avvia,
    Carica la ricetta e Mostra la ricetta come nelle altre pagine.
  - I due campi accettano solo checkpoint. Il modulo rifiuta lo stesso file due volte e due generazioni diverse. Una
    riga fissa sotto i checkpoint dice che scambiarli dà la LoRA opposta e che nessun controllo se ne accorge.
  - `sv_cumulative` e `sv_knee` restano nell'elenco ma spenti, con il motivo: estrarre a rank alto e poi usare Resize
    LoRA. Controlla legge solo le intestazioni (circa 2 s); l'energia tenuta la dice l'esito di Avvia, letto dalla riga
    del comando, con la virgola decimale in italiano. La tabella CSV la manda solo Avvia (il comando la rifiuta con
    `--check`).
  - Una ricetta con base e addestrato dello stesso nome lascia vuoto l'addestrato e lo dice.
  - Schede guida `extract.*` in italiano e in inglese, con due schede di limite: l'ordine dei checkpoint e "un
    fine-tune non è sempre una LoRA".
  - Corretto in tutte le pagine: `~` all'inizio di un percorso ora è la cartella home (prima diventava una cartella
    `~` dentro la cartella corrente e il file di uscita veniva rifiutato). Il campo mostra il percorso completo.
  - Corretto il test `test_the_script_without_arguments_prints_help_and_exits_2`: con `QT_QPA_PLATFORM` impostato il
    comando senza argomenti apre la finestra; il test ora gira senza le variabili dello schermo.
  - Prova reale il 2026-11-19 (`QT_QPA_PLATFORM=offscreen`, finestra in italiano, limite di 8 GB di RAM):
    `anima_baseV10` contro `m22/A.safetensors` (blb applicata alla base in bf16) a rank 32: Controlla in 2 s, Avvia in
    151 s, LoRA di 92 MB, energia tenuta 98,6%, tabella scritta solo da Avvia; nessun `.partial` rimasto. Stesso file
    due volte e `sv_fro` senza numero segnalati; ricetta ricaricata; ricetta di un ridimensionamento rifiutata; base
    contro aesthetic, solo Controlla, in 2 s. Uscite in `~/.cache/anima-merger-dev/m45c/out/`.
  - Prova su schermo vero dell'utente il 2026-11-19: finestra a posto; un file di uscita scritto con `~` veniva
    rifiutato (corretto, poi riprovato dall'utente: funziona).
  - Aperti: nessuna immagine generata con la LoRA estratta. Il testo di Controlla e i log arrivano dal comando e
    restano in inglese.
- M4.6a fatto il 2026-11-19: pagina Analisi (`analysis`) della GUI, in italiano e in inglese.
  - Due modalità: un file (checkpoint o LoRA, riconosciuto dall'intestazione) e il confronto di due checkpoint.
    Avanzata: "Solo l'intestazione" e "Fatta per" (solo LoRA). Il rapporto è il testo della CLI, in inglese (strada
    (a), decisione dell'utente); sotto, la mappa a calore tradotta con il suo "?". "Salva JSON..." e "Salva CSV..."
    scrivono il risultato già calcolato, con gli stessi file della CLI, mai sopra un file esistente.
  - Come deciso in M4.0 la lettura chiama il core in un thread (non come processo), con barra di avanzamento e Annulla
    (`ProgressBox`: avanzamento e richiesta di stop condivisi con il thread). Cambiare un file ferma la lettura e
    toglie il risultato; cambiare pagina no, così un confronto lungo continua (scostamento dal piano, detto
    all'utente).
  - Tradotti i testi della mappa a calore per checkpoint, LoRA e confronto (titoli, unità, letture, note, legenda,
    suggerimenti); la CLI resta in inglese. Quelli di `compat` si traducono con la sua pagina (M4.6b).
  - Schede guida `analyze.*` e `compare.*` in italiano e in inglese.
  - Prova reale il 2026-11-19 (`QT_QPA_PLATFORM=offscreen`, finestra in italiano, limite di 8 GB di RAM): westernMix
    in 23 s con la mappa delle norme e il JSON salvato; la LoRA `abd_abbydowse_anima_test1` in 1 s con la mappa
    dell'energia (4 righe) e il CSV; un secondo salvataggio con lo stesso nome rifiutato; "Solo l'intestazione" senza
    mappa e con il motivo; "Fatta per" su un checkpoint rifiutato prima di avviare; il file Flux fp8 scaled rifiutato
    con il motivo; base contro aesthetic in 31 s (0,56% nei blocchi) e un secondo confronto annullato. Uscite in
    `~/.cache/anima-merger-dev/m46a/out/`.
  - Trovato durante la prova: uno script che aspetta con `QTest.qWait` tiene il GIL e il thread di lavoro va 20 volte
    più piano (477 s invece di 23); con `processEvents` e una pausa, come `tests/e2e/helpers.wait_until`, i tempi sono
    quelli della CLI. Riguarda gli script di prova, non l'app.
  - Prova su schermo vero dell'utente il 2026-11-19: funziona. Due difetti corretti: il nome scelto nella finestra
    di salvataggio senza estensione ora prende quella del filtro (`viewmodel/path_text.with_filter_ending`, anche
    per i campi del file di uscita delle altre pagine: `.safetensors`, `.csv`); le etichette certo / probabile / da
    verificare su Anima nel rapporto inglese sembravano parole a caso: restano in italiano (decisione dell'utente,
    strada (a)) e il titolo del risultato lo dice.
  - Revisione del codice, correzioni approvate: un errore del sistema o imprevisto dice cosa ha interrotto (analisi,
    confronto, salvataggio) con i consigli della CLI tradotti (`viewmodel/analysis_failure.py`), non più "la lettura
    della ricetta"; Analizza resta spento finché il file è in lettura (prima la fine della lettura annullava l'analisi
    appena avviata); "mappa a calore" ovunque in italiano; i nomi che cominciano con un punto restano come sono.
    Differenza voluta dalla CLI: se l'intestazione dice LoRA, l'analisi trova un checkpoint e "Fatta per" è impostato,
    la CLI ignora `--source-blocks` e analizza il checkpoint, la pagina si ferma e chiede di rimettere "Automatica"
    (non ignora un'opzione in silenzio). Lasciati: le note della mappa restano nella lingua del momento dell'analisi;
    un "Salvato" che arriva dopo aver cambiato un campo.
  - Aperto: i messaggi del core (per esempio "the file already exists") restano in inglese.
- M4.6b fatto il 2026-11-19: pagina Compatibilità (`compatibility`), modalità "LoRA usate insieme", in italiano e in
  inglese. Piano approvato dall'utente: M4.6 in tre passi (b LoRA insieme, c epoche di una LoRA, d pagina a sé
  "Correggi conflitto" per `compat-fix`); i suggerimenti con un valore aprono il Merge LoRA (strada (a)).
  - Da 2 a 8 LoRA con la lista del Merge LoRA (forza; pesi per blocco e "Fatta per" in Avanzata) e il checkpoint base
    facoltativo. Il controllo è una lettura: gira in un thread come l'Analisi, con avanzamento e Annulla; cambiare un
    campo lo ferma e toglie il risultato.
  - Risultato: luce complessiva tradotta (verde, gialla, rossa: concordano con "luce"), suggerimenti con l'etichetta,
    rapporto della CLI in inglese, le due mappe della coppia scelta (prima la peggiore), Salva JSON / CSV.
  - "Usa nel Merge LoRA" per una forza più bassa o dei pesi per blocco: apre il Merge LoRA con le LoRA misurate e il
    valore applicato, lasciando le altre scelte di quella pagina (`MainWindow.use_in_lora_merge`). Un suggerimento
    senza valore (forza da abbassare senza un numero, parole chiave distinte, correzione del conflitto) non ha pulsante.
  - Codice comune nuovo: `viewmodel/lora_target_checks.py` (controlli di generazione e pesi, usati anche dal Merge
    LoRA) e `ui/widgets/save_bar.py` (salvataggio, usato anche dall'Analisi). Tradotti i testi di `build_compat`.
  - Schede guida `compat.*` in italiano e in inglese, con la scheda dei due usi proposti dall'utente (due LoRA dello
    stesso soggetto o stile; una LoRA unita contro le sue sorgenti).
  - Prova reale il 2026-11-19 (`QT_QPA_PLATFORM=offscreen`, finestra in italiano, limite di 8 GB di RAM): acl contro ngl
    (stesso soggetto) verde, coseno +0.083, in 2 s, JSON salvato; acl finale contro la sua epoca 6 rossa (coseno
    +0.984, forza 1.94), "Usa nel Merge LoRA" apre il Merge LoRA con l'epoca 6 a forza 0.51; la LoRA unita di M4.5a
    contro abd rossa (coseno +0.844) e contro FantaStyle rossa (coseno +0.497, con la riga di `compat-fix`); acl + ngl
    con anima_baseV10 in 16 s; tre LoRA (acl, ngl, abd) verdi con tre coppie nella lista e il CSV; un secondo
    controllo annullato. Uscite in `~/.cache/anima-merger-dev/m46b/out/`.
  - Prova su schermo vero dell'utente il 2026-11-19: funziona.
  - Revisione del codice, correzioni approvate: "Usa nel Merge LoRA" non fa niente, e lo dice, mentre il Merge LoRA
    legge una ricetta (la ricetta rimetterebbe le sue LoRA); chiede conferma prima di togliere dalla lista del Merge LoRA
    dei file che il controllo non ha, e il suggerimento sul pulsante dice che la lista viene sostituita; un salvataggio
    che finisce dopo un nuovo risultato non scrive "Salvato" sotto di esso (`widgets/save_bar`, vale anche per
    l'Analisi); un test per i pesi per blocco di un suggerimento su una riga con il suo `global`; due frasi italiane
    delle schede più scorrevoli.
  - Chiuso con M4.6d: la riga pronta di `compat-fix` nel rapporto è diventata il pulsante "Correggi conflitto".
- M4.6c fatto il 2026-11-19: modalità "Epoche di una LoRA" della pagina Compatibilità, in italiano e in inglese. Decisioni
  dell'utente: mappa a calore delle epoche sì; l'epoca finale a forza più bassa mostra solo il valore (strada (a), nessun
  pulsante); lista dei file con solo Aggiungi e Rimuovi (l'ordine lo dicono i file); "Fatta per" unico per tutte le epoche.
  - Due pulsanti in alto: "LoRA usate insieme" ed "Epoche di una LoRA"; si vedono solo i campi della modalità scelta e
    cambiare modalità toglie il risultato.
  - Le epoche sono una cartella (fino a 200 file) o alcuni file (da 2 a 30); forza, pesi per blocco e generazione si danno
    una volta per tutte. Le intestazioni si leggono in background a ogni cambio (`look_at_epochs`, come il comando) e una
    riga dice quante epoche, di quale addestramento e su quanti blocchi; una cartella sbagliata, una forza 0 o dei pesi
    che non vanno sono detti prima di partire.
  - Il confronto è una lettura in un thread, con avanzamento e Annulla. Risultato: titolo tradotto (quante epoche, il
    criterio d'ordine, segni e candidate), le candidate con l'etichetta e la forza da usare, i segni, la mappa a calore
    (nuova: una riga per epoca con la quota di energia per blocco), il rapporto della CLI in inglese, Salva JSON / CSV.
  - `cli_compat_epochs.epochs_request` e `measure_epochs` resi pubblici e usati sia dalla CLI sia dalla pagina.
  - Schede guida nuove: modalità, dove sono le epoche, opzioni delle epoche, risultato, mappa; aggiornate `compat.epochs`,
    `compat.json`, `compat.csv`.
  - Prova reale il 2026-11-19 (`QT_QPA_PLATFORM=offscreen`, finestra in italiano, limite di 8 GB di RAM): la cartella di
    acl (epoche 6-10) in 4,4 s, nessun segno, candidata l'epoca 7 (coseno 0.996 con la finale), JSON salvato; la cartella
    di ngl con anima_baseV10 in 20 s, candidata l'epoca 5; tre file di abd a forza 0.6 in 2,9 s, candidata l'epoca 8, CSV
    salvato; `~/LoRA/Anima` (nessun file proprio) e una forza 0 rifiutate prima di partire con il motivo; un confronto
    annullato. Trovato e corretto durante la prova: l'annullamento diceva "Il controllo" anche per le epoche.
  - Prova su schermo vero il 2026-11-20: funziona.
  - Revisione del codice, correzioni approvate: un errore imprevisto nella lettura delle epoche è detto con parole chiare
    (prima la pagina restava su "in lettura"); i campi della modalità nascosta non annullano più il lavoro di quella
    mostrata; dei pesi per blocco che mettono a zero ogni blocco cambiato dalle epoche sono rifiutati nel modulo (prima
    arrivava il messaggio della CLI con `--weights`); una cartella con un problema si rilegge quando si torna sulla pagina
    o sulla modalità; un confronto fallito dice "Il confronto non si è potuto fare"; "per lei" diventa "per questa
    epoca"; un cambio durante un lavoro dice che è stato annullato (prima il titolo restava vuoto, anche per le LoRA).
- M4.6d fatto il 2026-11-20: pagina Correggi conflitto
  (`compat-fix`), in italiano e in inglese. Piano approvato dall'utente con tre decisioni: il JSON si scrive solo con
  Avvia, mai con Controlla; un pulsante "Controlla di nuovo la coppia" nel risultato; la modalità Semplice mostra solo
  riferimento, LoRA da correggere, quantità e file di uscita.
  - Pagina di lavoro come Resize LoRA: Controlla (`--check`, legge i fattori, non scrive niente), Avvia (lavoro in coda
    con `--events`), Carica ricetta (schema 5; una ricetta di un'altra operazione viene rifiutata dicendo di aprire la
    pagina che ha creato il file). Avanzata: lato, direzioni, blocchi da correggere, generazione di ciascuna LoRA,
    precisione, metadati, impronta, rapporto JSON.
  - Controlli del modulo prima di partire: lo stesso file due volte (anche tramite un link), due generazioni diverse
    (decise come il core), una generazione sotto i blocchi del file, quantità, direzioni e blocchi letti con le regole
    del parser del comando, blocchi che la generazione non ha, il JSON (nuovo, non il file di uscita) e l'uscita.
  - Passaggi tra le pagine: il suggerimento `fix_conflict` della Compatibilità ha il pulsante "Correggi conflitto", che
    apre la pagina con riferimento (`other`) e LoRA da correggere (`lora`) e la loro generazione; forze e pesi non
    vengono portati e una riga, con la sua scheda, dice che la correzione lavora a forza 1; chiede prima di sostituire
    altri file e non fa niente mentre la pagina legge una ricetta. "Controlla di nuovo la coppia" apre la Compatibilità,
    modalità LoRA insieme, con il riferimento e la nuova LoRA (chiede prima di togliere altri file dalla lista).
  - Codice comune nuovo: due hook di `OperationPage` (`_result_extras`, `_written_changed`) per un pulsante sotto il
    risultato. Trovato con gli e2e: il campo Quantità partiva vuoto invece che con 1 (corretto).
  - Schede guida `compat-fix.*` in italiano e in inglese per ogni opzione, più due schede di limite (perché le forze non
    vengono portate; cosa fa "Controlla di nuovo la coppia"); `compat-fix` spostato tra i comandi con le schede scritte.
  - Prova reale il 2026-11-20 (`QT_QPA_PLATFORM=offscreen`, finestra in italiano, limite di 8 GB di RAM, uscite in
    `~/.cache/anima-merger-dev/m46d/out/`): il merge concat della M4.5a contro FantaStyle rosso (coseno +0.51 nei
    blocchi 11-12 e 14) con il pulsante "Correggi conflitto", che apre la pagina con concat come riferimento e FantaStyle
    da correggere e la riga sulla forza 1; Controlla in 4 s senza scrivere il JSON, Avvia in 4 s con LoRA e JSON, poi
    "Controlla di nuovo la coppia" chiede prima di togliere FantaStyle dalla lista e la coppia rimisurata è verde. Di
    FantaStyle resta lo 0,0%, con l'avviso sotto il 40%: è atteso, perché il concat contiene FantaStyle. abd come
    riferimento e concat da correggere, riempiti a mano: Controlla in 6 s, Avvia in 6 s, resta il 23,7% (il concat
    contiene abd, avviso), coppia rimisurata verde. Lo stesso file due volte e un'uscita che esiste già rifiutati
    prima di partire; la ricetta del file corretto ricaricata (concat non trovato accanto: detto). Trovato durante la
    prova: in offscreen la domanda di "Controlla di nuovo la coppia" blocca lo script (finestra modale), come voluto.
  - Prova su schermo vero dell'utente il 2026-11-20: funziona.
  - Revisione del codice, correzioni approvate: un problema del solo campo JSON ferma Avvia ma non Controlla, che non
    scrive il rapporto (hook `_check_blocker` di `OperationPage`, `FormGate.problems`), e il messaggio lo dice; il
    modulo di "Controlla di nuovo la coppia" si tiene solo quando la coda ha preso il lavoro (prima un Avvia rifiutato
    a coda chiusa accoppiava il nuovo riferimento con il file vecchio); una generazione che la lista non ha diventa
    Automatica nel passaggio dalla Compatibilità; le schede dicono che una copia con lo stesso contenuto la rifiuta
    Avvia con le impronte, non il modulo, e non con "Non calcolare l'impronta"; test nuovi per la generazione della
    nuova LoRA rimisurata e per 1024, 40% e 0.33 delle schede letti dal codice.
- Piano di M4.7 approvato il 2026-11-20 (pagina Anteprima F7 e finestra Runtime e modelli), in cinque consegne con un
  commit ciascuna: a) finestra Runtime e modelli; b) Anteprima, modalità Immagine (`generate`); c) modalità Griglia
  (`grid`); d) modalità Blocchi (`blocks`) ed Esplora (`explore`); e) passaggi da Merge (merge temporaneo), dal
  risultato di Correggi conflitto e da Compatibilità. Decisioni dell'utente: 1) la GUI non esegue `setup` (l'app si
  reinstallerebbe nell'ambiente da cui gira): mostra lo stato e dice di riavviare con il launcher o di eseguire
  `anima-merger setup`; 2) text encoder e VAE si scelgono dal disco come in Anima LoRA Studio, con il controllo della
  dimensione e dello SHA-256, e Scarica compare solo per un modello non collegato, con una domanda prima (nessuna prova
  reale di scaricamento da Hugging Face senza il suo via); i checkpoint base non entrano nel catalogo in M4.7; 3) una
  sola pagina Anteprima con quattro modalità; 4) ogni griglia è un lavoro della coda dell'app (i file `--queue` restano
  nel terminale); 5) ricaricare le impostazioni da un PNG generato resta allo Storico (M4.9).
- M4.7a fatto il 2026-11-20: finestra Runtime e modelli, in italiano e in inglese (da rivedere).
  - Si apre dal pulsante "Runtime e modelli..." delle Impostazioni (`PageContext.open_runtime`,
    `MainWindow.open_runtime_dialog`); non è modale e viene creata una volta sola, così un lavoro partito da lì tiene il
    suo posto se la finestra si chiude e si riapre. La lettura (cartella dati e sua origine, schede grafiche, spazio
    libero, passi mancanti e verifica della GPU, modelli e file trovati) gira fuori dal thread della finestra
    (`viewmodel/runtime_state.py`, `read_runtime`). Con passi mancanti la finestra dice di riavviare con
    `python3 launcher.py` o di eseguire `anima-merger setup` (pulsante "Copia il comando").
  - Text encoder e VAE (`viewmodel/runtime_models.py`, `ui/runtime_model_box.py`): Scegli file e "Usa questo" sui file
    trovati da `model_search` (Krita, ComfyUI, Lora Studio, `models/` dell'app) rifiutano subito un file del tipo o della
    dimensione sbagliati (`runtime.model_check.check_model_candidate`, estratto da `verify_model_file`), poi eseguono
    `models link` nella coda: SHA-256 con avanzamento e Annulla nella finestra, file collegato dov'è. Verifica esegue
    `models verify`; Scollega cambia solo le impostazioni; Scarica (solo senza collegamento) chiede con nome,
    dimensione, indirizzo e cartella, poi esegue `models download`. Dopo ogni lavoro la finestra rilegge tutto e la
    tabella delle Impostazioni si aggiorna (`SettingsPage.refresh_models`); i consigli della tabella indicano ora la
    finestra invece dei comandi.
  - `bootstrap.plan.running_app_source` sostituisce le due copie di `_app_source` di `cli_setup` e `cli_generate_plan`.
  - Schede della guida `setup` (check, data-dir, reinstall-app, limite "perché la finestra non installa") e `models`
    (action con i quattro valori, limiti sul controllo dell'impronta e sullo scaricamento); `setup` e `models` passano
    tra i comandi con le schede scritte; i numeri 12 GB e le dimensioni del catalogo sono controllati dal codice.
    Testi italiani in `i18n/texts/it/runtime.toml`.
  - Test: unit `test_viewmodel_runtime_models.py`, `test_viewmodel_runtime_state.py`, due test del controllo rapido in
    `test_runtime_model_check.py`; e2e `test_runtime_dialog.py` (17): collegamento e verifica veri, con la CLI vera in un
    processo figlio e un catalogo di due file piccoli; lo scaricamento è un figlio finto che non va in rete.
  - Prova reale il 2026-11-20 (limite di 8 GB di RAM, impostazioni di prova in `~/.cache/anima-merger-dev/m47a/config`,
    runtime di prova `m33`): runtime completo e verifica della GPU passata; i due file di Krita trovati e proposti; il
    VAE scelto come text encoder rifiutato subito per la dimensione, senza lavoro; text encoder collegato in 2,5 s e
    VAE in 0,8 s con l'avanzamento in byte; tabella delle Impostazioni "Pronto" per tutti e due; Verifica in 2,3 s;
    Scollega del VAE con il file rimasto al suo posto e di nuovo proposto. I file di Krita sono stati solo letti.
  - Prova a schermo dell'utente il 2026-11-21: tutto a posto.
  - Correzioni dopo la revisione (stato sempre "da rivedere"): `model_search.real_path` (prima `_real` di
    `runtime_models`) segue i collegamenti senza eccezioni, e `find_candidates` la usa: un `resolve()` che falliva durante
    la ricerca (disco di rete staccato, cartella sparita) rendeva illeggibile tutta la finestra e anche i comandi
    `models` e `generate`; la finestra si rilegge quando le Impostazioni vengono salvate, così la domanda di Scarica
    nomina la cartella dati nuova; la domanda di Scarica è testo semplice (la cartella è un nome scelto dall'utente).
    Sei test e2e nuovi (17 in tutto): Annulla di un collegamento in attesa dietro un altro lavoro, un lavoro che tiene il
    suo posto con la finestra chiusa e riaperta, la chiusura dell'app che ferma un lavoro della finestra, nessun lavoro
    nuovo ad app in chiusura, la rilettura dopo il salvataggio, la domanda in testo semplice.
  - Rimandati (decisione dell'utente il 2026-11-21): 1) la spunta globale "Modalità avanzata" in fondo alla finestra
    principale compare anche nelle Impostazioni, dove non cambia nulla: da nascondere o disattivare nelle pagine senza
    opzioni avanzate; 2) un errore di una sola parte della lettura (ricerca dei modelli, schede grafiche) svuota tutta
    la finestra: ogni sezione dovrebbe dire il proprio errore e lasciare Scegli file attivo; 3) `choice_problem` legge
    la dimensione del file scelto nel thread della finestra (una sola `stat`, da commentare o spostare); 4) chiudendo
    l'app durante un lavoro della finestra parte una lettura che non serve più; 5) un lavoro della finestra in coda
    dietro un lavoro di un'altra pagina non dice che sta aspettando; lo stesso per Controlla della pagina Anteprima,
    che in più non ha Annulla nella pagina (solo nella pagina Coda): da sistemare insieme (review M4.7b, punto 8).
- Piano di M4.7b approvato il 2026-11-21: pagina Anteprima, modalità Immagine (`generate`). Decisioni dell'utente:
  1) sorgente solo `--model`; il merge temporaneo arriva in M4.7e dalla pagina Merge come riepilogo non modificabile
  (niente secondo modulo del merge); 2) tre formati pronti attorno a 1 MP, multipli di 32: quadrato 1024x1024
  (predefinito), orizzontale 1216x832, verticale 832x1216 (larghezza e altezza libere solo in Avanzata), "probabile"
  perché i bucket di addestramento di Anima non sono pubblicati; 3) il modulo si ricorda tra un avvio e l'altro
  (QSettings: prompt, negativo, modelli del prompt, seed, righe LoRA con forza e trigger); 4) modello del prompt e del
  negativo facoltativi nella forma `testo {PROMPT} testo` (senza `{PROMPT}` il prompt va in fondo), e un campo Trigger
  per riga LoRA, proposto dai probabili trigger dei metadati (`core/lora_tags`) e modificabile; prompt finale =
  modello con `{PROMPT}` sostituito da "trigger, prompt" (parti vuote saltate), mostrato in sola lettura con una
  stima dei token e un avviso vicino ai 512 token che lo script legge; al massimo 8 LoRA nella pagina (16 nella CLI);
  5) le LoRA si applicano come in ComfyUI e Krita (solo la parte del modello, scala alpha/rank): nessuna scelta
  "stile A1111 / ComfyUI"; la riga avvisa quando una LoRA ha una parte text encoder che non viene applicata.
  - Semplice: checkpoint, prompt, negativo, LoRA (forza, trigger), seed con "Seed casuale", formato. Avanzata: passi,
    CFG, sampler, flow shift, larghezza e altezza libere, file di uscita, "Non calcolare l'impronta", modelli del prompt.
  - Controlla = `generate --check` (profilo di memoria, cosa manca, pulsante "Runtime e modelli..." quando manca il
    runtime o un modello); Avvia = lavoro della coda con avanzamento e Annulla; risultato con l'immagine, Apri
    l'immagine, Apri la cartella e "Rigenera con un altro seed".
  - Il PNG registra solo il prompt finale; i trigger per file LoRA salvati per sempre sono della Libreria (M4.8).
  - Dopo M4.7: forza separata per la parte text encoder delle LoRA (come `strength_clip` di ComfyUI), applicata davvero
    (oggi riguarda 1 LoRA su 293 della raccolta, `80FantaStyleAnimaV2LYCO`); verificare come la applica Krita.
- M4.7b fatto il 2026-11-21: pagina Anteprima, modalità Immagine, in italiano e in inglese.
  - Pagina `preview` (`ui/preview_page.py`, `ui/preview_fields.py`) al posto del segnaposto. In alto dice se mancano il
    runtime o i modelli (`viewmodel/preview_ready.py`, letto fuori dal thread della finestra quando la pagina si mostra
    e dopo ogni lavoro della finestra Runtime e modelli) con il pulsante "Runtime e modelli...". Controlla esegue
    `generate --check`; Avvia mette l'immagine in coda con l'avanzamento e Annulla nella pagina
    (`widgets/job_progress.py`, condiviso con la finestra Runtime e modelli); a fine lavoro l'immagine
    (`widgets/image_view.py`) con Apri l'immagine, Apri la cartella e "Ancora con un altro seed".
  - Logica senza Qt: `preview_form` (argomenti di `generate`, valori predefiniti letti da `GenerationRequest`),
    `preview_prompt` (modello `testo {PROMPT} testo`, trigger prima del prompt, stima dei token), `preview_formats`,
    `preview_validation`, `preview_triggers` (trigger probabili dei metadati), `preview_memory` (il modulo in QSettings
    come JSON controllato con pydantic, senza il file dell'immagine), `preview_hidden`, `preview_result`. La lista
    LoRA ha in più "solo forza", il campo Trigger e la nota sul file (parte text encoder non applicata).
  - `MAX_TEXT_TOKENS` (512) passa in `preview/request.py` e lo usano sia lo script sia la pagina;
    `cli_generate_output.check_image_destination` (prima `_given_output`) controlla anche il file della pagina;
    `JobTracker.submit` restituisce l'id del lavoro; `PageContext.store` porta il QSettings della finestra.
  - 30 schede della guida `generate` (23 opzioni e 7 limiti della pagina); `generate` passa tra i comandi con le schede
    scritte; numeri delle schede controllati dal codice (8 e 16 LoRA, 512 token, 3 caratteri per token, seed massimo,
    i tre formati, `{PROMPT}`). Testi italiani in `i18n/texts/it/preview.toml`.
  - Test: unit `test_viewmodel_preview_{formats,prompt,form,validation,result,ready,triggers,memory,hidden}.py` (copertura
    100%); e2e `test_preview_page.py` (16) con un figlio finto di `generate` che scrive un PNG vero di 1x1.
  - Prova reale il 2026-11-21 (limite di 13 GB di RAM, impostazioni di prova `m47a`, runtime di prova `m33`, uscita in
    `~/.cache/anima-merger-dev/m47b`): la pagina vera guidata senza schermo con il lavoro vero; nessun avviso in alto
    (runtime e modelli pronti); trigger `acl` proposto dai metadati della LoRA reale `acl_angelicacolombi` (epoca 9,
    forza 0.8); prompt inviato con il modello `masterpiece, {PROMPT}, best quality`; Controlla in 1,4 s (profilo
    standard, 5300 MiB di GPU stimati); Avvia in 105 s con l'avanzamento nella pagina (impronta, poi i 30 passi);
    immagine 1024x1024 coerente con il prompt, mostrata nella pagina. Log in `real_run.log`.
  - Test a schermo dell'utente superato il 2026-11-26; suite e2e intera: 590 passati, 1 saltato (Pillow).
  - Review (ecc:python-reviewer) il 2026-11-26, nessun problema critico o grave; corretti su decisione dell'utente:
    1) "Ancora con un altro seed" segue le stesse regole di Avvia ed è spento quando nel modulo c'è un File
    dell'immagine (dopo la prima immagine il file esiste), con il motivo nel suggerimento e nella scheda
    `generate.out`; 2) una riga LoRA ricordata o caricata tiene le sue parole trigger come sono, anche vuote: si
    propongono solo per un file scelto dopo; 3) cambiando il file di una riga, le parole proposte dall'app per il file
    di prima lasciano il posto a quelle del nuovo file, quelle scritte a mano restano; 4) un errore nella lettura
    delle parole trigger si dice sotto la riga ("scrivile tu"); 5) un `OSError` nella lettura di runtime e modelli
    diventa un messaggio chiaro; 6) Avvia passa sempre `--out`: il nome lo sceglie la pagina con lo stesso codice di
    `generate` (`viewmodel/preview_output.py`, `resolve_output`, cartella creata se manca), così l'immagine si trova
    senza rileggere la riga `Image written:` (resa sicura da mostrare, quindi diversa dal percorso vero se questo ha
    caratteri di controllo o invisibili); 7) l'immagine di prima si nasconde quando parte la successiva. Test nuovi:
    unit `test_viewmodel_preview_output.py`, e2e (23 in `test_preview_page.py`) per Ancora, parole trigger, errori di
    lettura e una memoria del modulo rovinata.
  - Prova reale dopo le correzioni il 2026-11-26 (stesse impostazioni e stesso limite, uscita nella cartella
    `generated` del runtime di prova, log in `~/.cache/anima-merger-dev/m47b-after/real_run.log`): modulo ricordato
    con il trigger `acl`; Avvia senza File dell'immagine passa il `--out` scelto dalla pagina
    (`anima_baseV10_s1234_<data-ora>.png`) e mostra l'immagine (94 s), identica pixel per pixel a quella del
    2026-11-21 con lo stesso seed; Ancora fa una seconda immagine con un seed nuovo e un nome nuovo (81 s);
    l'immagine di prima si nasconde a ogni avvio.
  - Rimandato (review M4.7b, punto 9): `ImageView` riscala l'immagine in modo morbido a ogni ridimensionamento e
    ignora il `devicePixelRatio` (immagine morbida su schermi HiDPI, scatti con PNG molto grandi): scalare con un
    timer o in modo veloce durante il trascinamento, e leggere con `QImageReader.setScaledSize`.
- Piano di M4.7c approvato il 2026-11-26: pagina Anteprima, modalità Griglia (`grid`), con la stessa parte base del
  modulo dell'Immagine e fino a tre assi X, Y, Z. Decisioni dell'utente: 1) una fila di quattro pulsanti di modalità in
  cima (Immagine, Griglia, Blocchi, Esplora; gli ultimi due spenti fino a M4.7d con il motivo), la parte base resta
  cambiando modalità; 2) assi in Semplice: seed, passi, CFG, sampler, prompt (cerca e sostituisci), forza della LoRA N;
  in Avanzata anche flow shift, modello (lista di checkpoint scelti con il selettore) e scala di alcuni blocchi (campo
  dei blocchi e scelta della LoRA); gli assi del merge arrivano con M4.7e; 3) pulsante "N seed casuali" e numero di
  celle aggiornato mentre si scrive, con il limite di 100; 4) la cartella della griglia la sceglie la pagina con
  `resolve_grid_folder`, come l'immagine in M4.7b; 5) "Riprendi la griglia" dopo una griglia fermata o annullata, con
  la stessa cartella, finché la pagina è aperta (dopo un riavvio: Storico, M4.9); 6) il risultato è il foglio
  (`sheet.jpg`, uno per valore di Z, da scegliere) con Apri il foglio e Apri la cartella, senza visore delle celle;
  7) assi e valori ricordati in QSettings con una chiave propria, senza la cartella.
- M4.7c fatto il 2026-11-26: pagina Anteprima, modalità Griglia, in italiano e in inglese.
  - Fila di pulsanti di modalità in cima (`ui/widgets/preview_mode_bar.py`): Immagine e Griglia; Blocchi ed Esplora
    spenti con il motivo. Cambiando modalità la parte base del modulo resta; in Griglia la riga "File dell'immagine" si
    nasconde (`PreviewFields.show_image_file`). Modalità, modulo e assi ricordati in QSettings (`preview/mode`,
    `preview/grid-form`, `viewmodel/preview_grid_memory.py`).
  - Assi X, Y, Z (`ui/preview_grid_fields.py`): nome, valori separati da virgole (spazi e virgola finale perdonati),
    pulsante "Seed casuali" con il numero (fino a 20), asse checkpoint con i file scelti dalla finestra dei file
    (`widgets/file_list.py`, un percorso con una virgola resta intero), riga dei blocchi e della LoRA per l'asse scala,
    numero di immagini aggiornato con il limite di 100. Nomi offerti: seed, passi, CFG, sampler, prompt (cerca e
    sostituisci), forza di ogni LoRA; in Avanzata anche flow shift, checkpoint e scala.
  - Logica senza Qt: `preview_grid_form` (controlli di ogni valore con messaggi della pagina, poi
    `preview.grid_axes.check_axes` così com'è), `preview_grid_validation` (la parte base senza il file dell'immagine,
    gli assi, i file dell'asse checkpoint), `preview_grid_result` (fogli trovati per nome con `sheet_names`,
    `can_resume`, frasi), `preview_output.grid_folder` (cartella nuova con `resolve_grid_folder`, cartella delle
    immagini creata se manca). `preview_form.base_options` è la parte comune di `generate` e `grid`.
  - Controlla = `grid --check` senza cartella; Avvia = lavoro della coda con la cartella scelta dalla pagina,
    avanzamento e Annulla; a fine lavoro il foglio (uno per valore di Z, da scegliere nella lista) con Apri il foglio
    e Apri la cartella; "Riprendi la griglia" dopo una griglia annullata, fermata o senza foglio rimette in coda lo
    stesso lavoro con la stessa cartella (`ui/preview_grid_run.py`), finché la pagina è aperta.
  - 34 schede della guida `grid` (29 opzioni e 5 limiti), `grid` passa tra i comandi con le schede scritte; numeri
    controllati dal codice (100 immagini, 20 seed casuali, 512 pixel del foglio, 40 s del merge, 8 e 16 LoRA). Testi
    italiani in `i18n/texts/it/grid.toml`.
  - Test: unit `test_viewmodel_preview_grid_{form,validation,result,memory}.py` e `test_viewmodel_preview_output.py`
    (copertura 100%); e2e `test_preview_grid.py` (14) con un figlio finto di `grid` (celle, fogli, ripresa dopo un
    errore a metà).
  - Prova reale il 2026-11-26 (limite di 13 GB, impostazioni `m47a`, runtime `m33`, log in
    `~/.cache/anima-merger-dev/m47c/real_run.log`): griglia 2x2 seed 1234,42 per forza della LoRA `acl` 0.6,1 a 20
    passi; Controlla in 1,5 s (2 caricamenti, stima 3 min); Avvia, prima cella dopo 96 s, Annulla: la cella scritta
    resta e compare Riprendi; Riprendi con gli stessi argomenti in 141 s fa le 3 celle mancanti e il foglio, mostrato
    nella pagina con le etichette giuste.
  - Review (ecc:python-reviewer) il 2026-11-26, nessun problema critico; corretti su decisione dell'utente: 1) un
    checkpoint dell'asse con una virgola nel percorso è rifiutato con un messaggio (`grid` legge ogni virgola come
    fine di un valore; prima la pagina lo accettava e il lavoro falliva), scheda `grid.x` aggiornata; 2) assi oltre i
    limiti della memoria (valori lunghissimi, più di 100 file) non vengono salvati invece di fermare la pagina con un
    errore; 3) un Controlla dopo una griglia non nasconde più il foglio e Riprendi; 4) cambiando modalità, a pagina
    ferma, si svuotano frase, righe e comando dell'altra modalità; 5) una griglia fermata prima di creare la sua
    cartella non promette Riprendi ("premi di nuovo Avvia"); 6) Riprendi è spento, con il motivo, mentre un lavoro
    della pagina gira o mancano runtime o modelli; 7) un nome d'asse sconosciuto nei dati ricordati viene scartato;
    8) la scheda di X dice che la scala 1 non costa caricamenti. Test nuovi unit ed e2e (19 in `test_preview_grid.py`).
  - Prova reale ripetuta dopo le correzioni il 2026-11-26 (log in `~/.cache/anima-merger-dev/m47c-after/real_run.log`):
    stesso esito; Riprendi attivo con runtime e modelli pronti, 3 celle mancanti e foglio in 140 s.
  - Rimandato (review M4.7c, punto L2): con un asse checkpoint il campo Checkpoint va comunque riempito (lo vuole
    `grid`), ma la pagina non lo dice; aggiungere una riga sotto l'asse.
- Piano di M4.7d approvato il 2026-11-26: modalità Blocchi (`blocks`) ed Esplora (`explore`) della pagina Anteprima,
  come la Griglia (lavoro della coda, cartella scelta dalla pagina con il prefisso del comando, avanzamento e Annulla,
  foglio, Riprendi). Blocchi: in Semplice numero di gruppi (4) e valore (0); in Avanzata una lista di blocchi al posto
  dei gruppi; risultato con il foglio e una tabella da `blocks.csv` ordinata per quota dell'effetto. Decisioni
  dell'utente: 1) due consegne, M4.7d1 Blocchi e M4.7d2 Esplora, un commit ciascuna; 2) menu "LoRA analizzata", che la
  pagina mette per prima nel comando; 3) Esplora con una sua lista di checkpoint da unire (finestra dei file) al posto
  del campo Checkpoint, metodo, pesi minimo e massimo, tentativi (8) e seed di esplorazione mostrato e ricordato;
  4) "Salva questo merge" su una cella scelta apre la pagina Merge compilata (modelli, metodo, `--random-seed`,
  minimo, massimo).
- M4.7d1 fatto il 2026-11-26: pagina Anteprima, modalità Blocchi, in italiano e in inglese.
  - Pulsante Blocchi attivo nella barra delle modalità. Opzioni (`ui/preview_blocks_fields.py`): "LoRA analizzata"
    (la pagina la mette per prima nel comando, le altre restano applicate), gruppi (4), valore (0), in Avanzata la
    lista di blocchi al posto dei gruppi, numero di immagini con il riferimento e la LoRA spenta. Ricordate in
    QSettings (`preview/blocks-form`).
  - Codice comune delle modalità con il foglio: `ui/preview_sheet_run.py` (`SheetMode`, `SheetRun`, prima
    `preview_grid_run.py`), `ui/preview_sheet_result.py` (`SheetResultBox`, prima `preview_grid_result.py`, con la
    tabella della classifica), `ui/preview_sheet_modes.py`; la pagina tiene un registro delle modalità.
  - Logica senza Qt: `preview_blocks_form` (controlli della LoRA analizzata, della forza 0, del valore, 1 compreso,
    dei gruppi fino a 98 e della lista), `preview_blocks_validation`, `preview_blocks_result` (`blocks.csv` letto come
    dato esterno: dimensione, intestazione, numeri finiti e non negativi; gruppi in ordine di quota),
    `preview_output.grid_folder` con il prefisso del comando.
  - 23 schede della guida `blocks` (18 opzioni e 5 limiti), `blocks` passa tra i comandi con le schede scritte.
  - Test: unit `test_viewmodel_preview_blocks_{form,validation,result}.py`; e2e `test_preview_blocks.py` (8) con un
    figlio finto di `blocks`.
  - Prova reale il 2026-11-26 (limite di 13 GB, log in `~/.cache/anima-merger-dev/m47d1/real_run.log`): LoRA `acl` a
    0.8 su `anima_baseV10`, 3 gruppi, 20 passi: Controlla in 1,5 s (5 caricamenti, stima 4 min 10 s), Avvia in 243 s;
    foglio mostrato e tabella con i gruppi 0-9 (107%), 10-18 (105%), 19-27 (47%).
  - Review (ecc:python-reviewer) il 2026-11-26, nessun problema critico; corretti su decisione dell'utente: 1) in
    Semplice la lista di blocchi nascosta non si usa (prima prendeva il posto dei gruppi senza vedersi); 2) un campo
    enorme in `blocks.csv` (errore di `csv`) diventa il messaggio "tabella non valida"; 3) la LoRA analizzata segue
    il file e non il posto nella lista (ricordata anche in QSettings): se il file esce dalla lista nessuna è scelta e
    la pagina blocca Avvia dicendolo; 4) errore mypy in un test; 5) se `blocks.csv` manca la pagina lo dice; 6) il
    menu "LoRA analizzata" si rifà solo quando cambiano i file; 7) test nuovi e scheda "Passi" senza l'affermazione
    "20 bastano spesso".
  - Guasto trovato con la suite completa (2026-11-27): `test_queue_page.py` andava in timeout solo dopo molti test
    e2e (riprodotto con i file dal 12 al 27, non da solo). Il lavoro risultava finito, ma `JobWorker` non lo chiudeva:
    il segnale `finished` del thread era collegato a una lambda e la chiamata andava persa, quindi niente `outcome` e
    pagina "occupata". Corretto in `ui/job_worker.py` (decisione dell'utente): `finished` collegato a un metodo del
    worker, e il timer che gira durante il lavoro chiude un thread finito il cui segnale non è arrivato. Test nuovo
    `tests/e2e/test_job_worker.py` (fallisce senza la correzione); la sequenza che riproduceva il guasto passa.
- M4.7d2 fatto il 2026-11-27: pagina Anteprima, modalità Esplora, in italiano e in inglese.
  - Pulsante Esplora attivo (ora le quattro modalità sono tutte fatte). In Esplora il campo Checkpoint si nasconde: i
    checkpoint da unire si scelgono in una lista propria (al massimo 3, quanti ne tiene la pagina Merge), con metodo
    (quelli della pagina Merge), peso più basso e più alto, tentativi (8), seed di esplorazione ("Nuovo seed"; un campo
    vuoto riceve un seed all'avvio, che resta nel campo) e in Avanzata i blocchi nuovi. Opzioni ricordate in QSettings
    (`preview/explore-form`).
  - A fine esplorazione il foglio e la lista delle immagini con il loro seed dei pesi (`weight_seeds`, gli stessi di
    `explore`); "Salva questo merge" apre la pagina Merge con modelli, metodo, pesi casuali con quel seed, limiti e
    blocchi nuovi della corsa (`merge_form_for`; le altre scelte restano, e se la pagina Merge ha altri modelli l'app
    chiede prima di sostituirli). Nulla si scrive finché non si preme Avvia nella pagina Merge.
  - `job_args` accetta `path_lists` (un'opzione seguita da più file assoluti), per `--merge A B`; `common_options` è
    la base senza checkpoint; `validate_form(..., with_checkpoint=False)`.
  - 28 schede della guida `explore` (24 opzioni e 4 limiti), `explore` passa tra i comandi con le schede scritte; ora
    `PENDING_COMMANDS` ha solo `gui`, `inspect`, `blockmap` e `recipe`.
  - Test: unit `test_viewmodel_preview_explore_{form,more}.py`, `test_jobs_spec.py`; e2e `test_preview_explore.py` (7)
    con un figlio finto di `explore`.
  - Prova reale il 2026-11-27 (limite di 13 GB, log in `~/.cache/anima-merger-dev/m47d2/real_run.log`): `anima_baseV10`
    con `anima_aestheticV11`, weighted_sum, 2 tentativi a 20 passi: Controlla in 1,5 s (2 caricamenti, stima 3 min),
    Avvia in 193 s con il seed di esplorazione messo dalla pagina; foglio mostrato e immagini `wseed 665064` e
    `wseed 476648`, gli stessi seed di `explore.txt`; "Salva questo merge" sulla seconda apre la pagina Merge con i due
    modelli, weighted_sum, pesi casuali con seed 476648, limiti 0 e 1.
  - Review (ecc:python-reviewer) il 2026-11-27, nessun problema critico o grave; corretti su decisione dell'utente:
    1) "Salva questo merge" chiede prima di sostituire quando la pagina Merge aveva altri modelli (confrontati in
    ordine e con i percorsi normalizzati, così uno scambio di ruoli conta) o altri pesi (metodo, modo, seed, limiti,
    blocchi nuovi), e la domanda e la scheda dicono che cambiano modelli, metodo e pesi mentre precisione e file
    restano; 2) i limiti dei pesi passano come scritti (0.00001 resta 0.00001); 3) i blocchi nuovi scelti in Avanzata
    restano ricordati anche se poi si modifica in Semplice (il lavoro usa comunque il predefinito); 4) lo stesso
    checkpoint due volte nella lista è rifiutato subito. Test nuovi unit ed e2e (11 in `test_preview_explore.py`).
- Piano di M4.7e approvato il 2026-11-27: passaggi verso l'Anteprima. 1) Dalla pagina Merge, "Prova nell'Anteprima":
  il merge del modulo (modelli, metodo, pesi manuali, preset o casuali, limiti, blocchi nuovi; non precisione e file)
  diventa un merge temporaneo, mostrato al posto del campo Checkpoint come riepilogo in sola lettura con "Usa un
  checkpoint"; `generate` e `grid` ricevono `--merge A B` e le opzioni del merge; in Griglia (Avanzata) gli assi del
  merge: peso globale, metodo, preset. 2) Dalla Compatibilità, "Prova nell'Anteprima" per la coppia misurata (le due
  LoRA con le loro forze, modalità Immagine). 3) Da Correggi conflitto, dopo una correzione finita, la LoRA di
  riferimento e quella nuova. Per 2 e 3 l'app chiede prima di sostituire altre LoRA. Decisioni dell'utente: 1) due
  consegne, M4.7e1 merge temporaneo e assi del merge, M4.7e2 passaggi delle LoRA; 2) il merge temporaneo non si
  ricorda tra un avvio e l'altro; 3) in Blocchi con un merge temporaneo Avvia si spegne con il motivo (tornare a un
  checkpoint o salvare il merge); 4) Esplora resta con la sua lista.
- M4.7e1 fatto il 2026-11-27: merge temporaneo dalla pagina Merge, in italiano e in inglese (da rivedere).
  - Pulsante "Prova nell'Anteprima" nella pagina Merge (scheda `merge.limit.preview`): controlla il modulo (tutto
    tranne il file d'uscita) e passa all'Anteprima un `TemporaryMerge` (`viewmodel/preview_merge.py`: modelli, metodo,
    pesi letti con `weights_choice` della pagina Merge, blocchi nuovi; non precisione e file). Un modulo con problemi
    lo dice sotto il pulsante e la pagina resta.
  - Nell'Anteprima il riepilogo del merge prende il posto del campo Checkpoint, con "Usa un checkpoint"; Immagine e
    Griglia passano `--merge A B` e le opzioni del merge (`source_parts`), con i file chiamati `merge_A`; Blocchi lo
    rifiuta con il motivo e, se il merge arriva mentre è aperta Blocchi o Esplora, la pagina passa a Immagine. Il
    merge non si ricorda tra un avvio e l'altro. In Griglia (Avanzata) gli assi del merge: peso, metodo, preset, al
    posto dell'asse checkpoint, con i controlli di metodi e preset.
  - Schede aggiornate (`generate.merge`, `grid.merge`, `grid.x`) e nuova `merge.limit.preview`.
  - Test: unit `test_viewmodel_preview_merge.py`, `test_viewmodel_preview_with_merge.py`; e2e `test_preview_merge.py` (5, poi 8).
  - Prova reale il 2026-11-27 (limite di 13 GB, log in `~/.cache/anima-merger-dev/m47e1/real_run.log`): pagina Merge
    con `anima_baseV10` + `anima_aestheticV11`, preset flat a 0.5; "Prova nell'Anteprima" apre l'Anteprima con il
    riepilogo del merge; Avvia passa `--merge` con `--method`, `--preset`, `--high` e il file
    `merge_anima_baseV10_s1234_<data-ora>.png`, immagine pronta e mostrata in 118 s.
  - Correzioni dopo la revisione (stato sempre "da rivedere"):
    - Griglia: un asse metodo vuole metodi che accettano i modelli del merge e, se il merge non dà pesi e non c'è
      un asse peso o preset, metodi che non ne hanno bisogno (come `cli_grid_parser._check_methods`); le regole
      degli assi peso e preset con i pesi della pagina Merge sono dette con le parole della pagina (asse peso solo
      senza pesi, asse preset solo al posto di un preset); il limite dell'asse peso è `MAX_WEIGHT` dei pesi.
      Scheda `grid.x` aggiornata.
    - Il `TemporaryMerge` tiene i blocchi del modello A (`block_count`, dal selettore della pagina Merge): le LoRA
      dell'Anteprima si confrontano con quelli, e una LoRA per più blocchi è rifiutata con il motivo.
    - "Prova nell'Anteprima" non si ferma per la precisione (oltre che per il file d'uscita): l'anteprima non salva.
    - `preview_form.refuse_merge` usata da `base_options` e `blocks_options`; Esplora ignora il merge della pagina
      (`validate_explore` lo toglie), e la memoria della griglia non riporta gli assi peso, metodo e preset.
    - Test: `test_viewmodel_preview_merge_axes.py`, `test_viewmodel_preview_merge_parser.py` (gli argomenti della
      pagina letti dal vero parser di `generate` e `grid`, con i loro controlli) e 3 e2e in più (8).
  - Seconda revisione, corretta il 2026-12-02 (stato sempre "da rivedere"; test scritti prima):
    - L'asse peso prende il posto dei pesi della pagina Merge (che non passano al comando) e la pagina lo dice sotto
      il conto delle immagini; prima era rifiutato, quindi non si poteva usare con Blend, slerp e add_difference.
      Asse peso e asse preset insieme sono rifiutati (la richiesta non ammette due modi di dare i pesi).
    - Con un asse preset il valore inferiore scritto nella pagina Merge, che `flat` non usa, vale per i preset
      dell'asse che lo usano, con una riga che lo dice; se non va bene (sopra quello superiore) è rifiutato prima.
    - Un asse rimasto dall'altra sorgente (checkpoint con un merge; peso, metodo o preset senza) è rifiutato con le
      parole della pagina. Le regole degli assi del merge sono in `viewmodel/preview_grid_merge.py`.
    - Schede `merge.limit.preview` e `grid.x` corrette; il messaggio sotto "Prova nell'Anteprima" sparisce quando il
      modulo cambia; il riepilogo accorcia i pesi scritti a mano.
    - Prova reale headless del 2026-12-03 (RTX 3060, limite 13 GB, merge di base V10 e aesthetic V11, 1024x1024, 20
      passi), dalla pagina Merge alla griglia: asse peso 0 e 0,7 in 190 s, asse preset `flat` e `ramp_up` con valore
      inferiore 0,2 in 204 s. Le note della pagina c'erano e i metadati delle immagini hanno i pesi attesi.
- Piano dettagliato di M4.7e2 approvato il 2026-12-03 con le decisioni: A) i pesi per blocco e la generazione scelta a
  mano non passano all'Anteprima, che lo dice; B) le parole chiave si propongono per le LoRA nuove nella lista, quelle
  di un file già presente restano; C) da Correggi conflitto passano solo il riferimento e la LoRA nuova.
- M4.7e2 fatto il 2026-12-03: passaggi delle LoRA all'Anteprima, in italiano e in inglese (da rivedere).
  - "Prova nell'Anteprima" accanto alla coppia scelta in Compatibilità (forze del controllo) e accanto a "Controlla di
    nuovo la coppia" in Correggi conflitto (forza 1): l'Anteprima si apre in modalità Immagine con le due LoRA, chiede
    prima di togliere altri file, tiene le altre scelte e non avvia niente. Una riga dice cosa non passa, finché i due
    file restano nella lista. Regole in `viewmodel/preview_handoff.py`; `LoraList.set_rows(..., propose=...)` cerca le parole
    chiave di una riga che arriva già con il file. Schede `compat.limit.preview` e `compat-fix.limit.preview`.
  - Review corretta il 2026-12-03 (test scritti prima): parole chiave ancora in ricerca riproposte se il passaggio si
    ripete; la LoRA corretta prende le parole dell'originale; domanda anche per le righe ripetute; la riga nomina la
    pagina e i file. Prova reale ripetuta dopo le correzioni.
  - Prova reale headless del 2026-12-03 (due LoRA di stile, paesaggio, base V10, 20 passi): coppia di Compatibilità in
    110 s, correzione e riferimento in 75 s, con domanda, forze e note attese. Limite già esistente: le parole chiave si
    cercano anche dal nome del file, quindi `LobosStyleAnima` non ne dà e la sua correzione `lobos_fixed` dà `lobos`.
  - Test a schermo dell'utente il 2026-12-03: tutto a posto.
  - Pulizia del 2026-12-03 in `~/.cache/anima-merger-dev/` (approvata dall'utente): eliminati `m33` (runtime e cartella
    dati di prova), `m47e1`, `m47e2`, `dl`, `whl` e i `.safetensors` di `m45a`, `m45b`, `m45c` e `m46d`; le voci sopra
    che li citano descrivono file che non ci sono più. Le immagini di `m33/data/generated` sono in `m33-generated`.
- M4.7f approvato il 2026-12-03 (cartella delle immagini più chiara) con le decisioni: A) cartella predefinita
  `Immagini/Anima Merger Studio`; B) passo a parte dopo M4.7e2.
  - `runtime/images_dir.py`: cartella delle immagini del sistema (`user-dirs.dirs` su Linux, `Pictures` altrove), scelta
    della cartella e posti a rischio (cache, file temporanei). Senza una cartella delle immagini resta `generated`.
    Vale anche per `generate`, `grid`, `blocks` ed `explore` dal terminale; `generated` non si sposta e non si cancella.
  - Impostazioni: cartella in uso, spazio occupato (contato fuori dal thread della finestra, al massimo 50000 voci),
    avviso per cache e file temporanei, cartella vecchia con i file rimasti. Anteprima: riga "Le immagini vanno in" con
    "Apri la cartella" e "Cambia...", in tutte le modalità. Testi in `viewmodel/images_folder.py`, widget in
    `ui/widgets/images_folder.py`; scheda `setup.limit.images-folder` e schede `*.out` corrette.
  - Prova reale del 2026-12-03 dal terminale (`generate` senza `--out`): cartella creata e immagine 1024x1024 scritta in
    `Immagini/Anima Merger Studio` in 1 min 44 s. Review fatta (10 punti; approvati 1-9, il 10 rimandato).
  - Pulsante accanto a Seed in Anteprima: "Seed casuale" (la pagina Merge usa ora la sorgente "Seed of random weights").
  - Correzioni della review: aiuti da terminale, letture del disco fuori dal thread della finestra (dopo 200 ms dall'ultimo
    tasto), "Apri la cartella" spento se la cartella non c'è e messaggio se non si apre, cache e temporanei raggiunti da
    collegamenti e `/run/user`, controllo della cartella da creare prima dell'avvio, avviso sul campo vuoto, spiegazioni
    dei pulsanti, `user-dirs.dirs` letto come una shell. Con `ANIMA_MERGER_DATA_DIR` le immagini restano in `generated`.
  - Rimandato: cartella Immagini spostata su Windows (OneDrive) e macOS, non provabile qui; la scheda lo dice.
  - Dal primo test a schermo (un percorso scritto ma non salvato sembrava attivo): riga "Non ancora salvata" nelle
    Impostazioni e nell'Anteprima, salvataggio immediato della sola cartella con Sfoglia o Invio, rifiuto di una cartella
    che non si può creare o scrivere. Per provare dal launcher: prima `anima-merger setup --reinstall-app`.
  - Secondo test a schermo dell'utente riuscito. Review finale (10 punti): corretti 1-9. Rimandato: Salva, Invio e Sfoglia
    controllano la cartella nel thread della finestra (può bloccarsi su un disco di rete che non risponde).
  - Stato: fatto. Le immagini di `m33-generated` sono state eliminate.
- Rumore come ComfyUI (approvato il 2026-12-03, portato da Anima LoRA Studio `3de3f8a`): rumore iniziale float32, rumore dei
  passi ER-SDE dal generatore sul dispositivo (`comfy_noise_generator`), primo sigma di ComfyUI. `preview/noise_version.py`
  in `grid.json` e nei metadati PNG; una griglia incompleta con un altro rumore non si riprende.
  - Prova reale (RTX 3060, anima_malestyle_base, 1024x1024, 25 passi, CFG 6,5, seed 12345), differenza media su 255 dalle
    immagini di riferimento di ComfyUI: ER-SDE 10,99 (67,45 con il rumore vecchio, immagine di LoRA Studio), Euler 13,25; dopo lo schedule ER-SDE 8,75, Euler 13,33.
  - Dalla review: schedule `simple` di ComfyUI (uguale a prima per 20, 25, 40, 50 passi; diverso fino a 0,0018 per 28 e 30),
    primo sigma esatto per ogni flow shift, `flow_shift` obbligatorio in `er_sde`.
  - Confronto a 30 passi (2026-12-04, server di Krita, stessi parametri): ER-SDE 11,01, Euler 6,90. Stessa composizione;
    con ER-SDE cambiano dettagli visibili (sorriso a bocca aperta invece che chiusa, cravatta assente, colore degli occhi).
- Prompt: una virgola all'inizio del testo non si raddoppia più dopo le parole chiave (`compose_prompt`).
- M4.8 Libreria LoRA approvata il 2026-12-04, quattro passi con un commit ciascuno:
  - M4.8a: pacchetto `library/` senza Qt e comando `anima-merger library scan|list|show|set`. Cartelle della Libreria
    nelle Impostazioni; scansione del solo header, nuova lettura solo dei file con dimensione o data cambiate. Per ogni
    LoRA: nome reale (`ss_output_name`, `modelspec.title`; probabile), trigger proposti, tag del dataset, generazione,
    formato, rank e alpha, parte text encoder, impostazioni di addestramento. Campi nuovi letti (dal LoRA Metadata
    Viewer): `ss_network_args` (algo, conv_dim, conv_alpha, dora_wd), `ss_ip_noise_gamma`, `ss_clip_skip`,
    `ss_bucket_info`, `ss_new_vae_hash`, `modelspec.prediction_type`. Tipo, trigger, tag e note scritti dall'utente non
    vengono mai sovrascritti dalla scansione.
  - M4.8b: pagina Libreria LoRA (tabella, ricerca, filtri per tipo, generazione, formato e cartella; dettaglio con le
    schede Generale, Addestramento e Tag; passaggio ad Anteprima, Analisi e Compatibilità). L'Anteprima usa i trigger
    della Libreria prima di quelli indovinati.
  - M4.8c: anteprime, cioè le immagini accanto al file (`nome.preview.png` e simili) e le immagini generate dall'app che
    hanno usato la LoRA (per hash nei metadati PNG).
  - M4.8d: Civitai per SHA-256 (questione aperta 9), spento finché l'utente non lo attiva; SHA-256 come job della coda,
    risposta salvata nell'indice, solo il link (nessuna immagine scaricata). Alcune funzioni di Civitai possono
    richiedere una chiave API: se serve, l'utente la inserisce nelle Impostazioni e va nel portachiavi di sistema, mai
    in chiaro (da aggiornare allora `CLAUDE.md`, che dice che l'app non ha segreti). L'utente ha una chiave per le prove.
  - Decisioni: 1) indice in JSON (pydantic, scrittura atomica); 2) LoRA identificata dal percorso, dati dell'utente
    riagganciati per SHA-256 dopo uno spostamento; 3) tipo scelto dall'utente, import una tantum da `lora-labels.csv`
    (cartelle `@` = stile, nota "artista"), non dedotto dai pesi; 4) prova reale su Civitai con un solo hash permessa;
    5) ordine a, b, c, d.
  - Decisioni di dettaglio di M4.8a (2026-12-04): epoche raggruppate per addestramento (stessa cartella e stesso
    `ss_output_name`), dati dell'utente sull'addestramento con eccezioni per una singola epoca; collegamenti seguiti ma
    ogni file reale mostrato una volta; dati di file spariti tenuti in sospeso finché l'utente non li fa dimenticare.
    A) epoca scelta dall'utente per ogni addestramento, mostrata al posto dell'ultima e usata nei passaggi ad altre
    pagine; B) in M4.8b "Sposta nel cestino" delle epoche dalla GUI (`QFile.moveToTrash`, mai cancellazione
    definitiva, conferma con elenco e spazio; l'epoca scelta non si sposta); con M4.9 avviso se il file è sorgente di
    un file creato dall'app.
  - M4.8a implementato il 2026-12-04 (da rivedere): pacchetto `library/` (model, facts, walk, runs, scan, moves,
    edit, labels_import, search, index_file), campo `library_dirs` nelle Impostazioni, comando `anima-merger library`
    (`folders`, `scan`, `list`, `show`, `set`, `forget`, `import-labels`), testi d'aiuto con le etichette di
    affidabilità, messaggi d'errore tradotti in `i18n/texts/it/library.toml`. Il core legge anche `ss_network_args`
    (algo, conv_dim, conv_alpha, dora_wd), `ss_bucket_info` (riassunto in una riga), `ss_clip_skip`,
    `ss_ip_noise_gamma`, `ss_new_vae_hash`, `modelspec.title`, `modelspec.prediction_type`.
    - Prova reale (2026-12-04, cartelle `~/LoRA/Anima` e `_anima` di Krita, dati di prova in
      `~/.cache/anima-merger-dev/m48a`): 401 file reali (i collegamenti di `TEST` contati una volta), prima scansione
      63 s con 290 MB di memoria, indice di 3,5 MB; seconda scansione 2 s (nessun file riletto); import di
      `lora-labels.csv` 20 s (81 addestramenti tipizzati, hash dei file mostrati).
    - Dalla prova reale: le copie rimappate dall'app (`@manara_remap40.safetensors`) hanno lo stesso
      `ss_output_name` e la stessa epoca della sorgente e diventavano il file mostrato dell'addestramento. Ora un file
      con chiavi `anima_merger.*` è una voce a sé con il nome del file, segnata "fatta da questa app"
      (`READER_VERSION` 2: la scansione successiva rilegge tutto, 93 s).
    - Spiegazioni: schede della guida `guide/texts/{it,en}/library.toml` (`library.action` con le sette azioni,
      limiti `reliability`, `moved-files`, `app-files`, `names`) e aiuto del comando; la pagina (M4.8b) userà le
      stesse schede.
    - Review (`ecc:python-reviewer`, 2026-12-04), corretti:
      - un nome di file con caratteri di controllo non ferma più la scansione: il file viene saltato e nominato;
      - `ss_bucket_info` e `ss_network_args` annidati oltre il limite di Python non sono leggibili invece di
        sollevare `RecursionError`;
      - `save_index` rilegge il JSON come lo leggerà `load_index` e rifiuta un indice oltre i limiti, invece di
        salvare un file che poi verrebbe rifiutato a ogni avvio;
      - l'ancora tiene anche la data: un'epoca riscritta con la stessa dimensione viene ancorata di nuovo (anche i
        record dei singoli file);
      - la ricerca dei file spostati mostra l'avanzamento, si ferma con Ctrl+C (anche in `rebase_scan`) e la
        scansione risulta interrotta;
      - `import-labels` si ferma con Ctrl+C e salva i tipi già dati;
      - `forget` vuole un posto o `--all`;
      - l'epoca scelta resta anche se il suo file manca;
      - con cartelle principali in ordine alfabetico, un file raggiunto solo tramite collegamenti ha sempre lo
        stesso percorso;
      - parole chiave e tag ripetuti vengono tenuti una sola volta.
    - Non corretti, di proposito:
      - una nota del CSV non valida non può arrivare a `UserData`, perché il lettore delle etichette la limita
        già a 200 caratteri senza caratteri di controllo;
      - un alpha NaN rende già il file non leggibile nel core;
      - nessun lock tra processi: l'indice viene riletto subito prima di salvare.
  - M4.8a commit `7c0822a` (2026-12-04).
  - Piano di M4.8b approvato il 2026-12-04, due commit:
    - M4.8b1, la pagina:
      - barra con ricerca, filtri (tipo, generazione, formato, cartella), Scansiona e conteggi;
      - tabella con una riga per addestramento;
      - dettaglio con le schede Generale, Addestramento e Tag, con le etichette di affidabilità;
      - dati dell'utente (tipo, parole trigger, tag, nota, epoca scelta, "Solo questo file") con Salva;
      - dati in attesa con Dimentica (con conferma);
      - pagina vuota che porta alle Impostazioni;
      - schede della guida.
      Scansione come job della Coda (`library scan --events`); lettura e salvataggio dell'indice in un thread,
      rileggendolo prima di scrivere.
    - M4.8b2:
      - passaggi ad Anteprima (origine "Libreria"), Analisi (passaggio nuovo) e Compatibilità;
      - l'Anteprima usa prima le parole trigger della Libreria;
      - "Sposta nel cestino" delle epoche (`QFile.moveToTrash`, conferma con elenco e spazio, epoca scelta protetta,
        file con dati propri segnalati, nessun cestino = nessuna azione);
      - test del cestino solo su copie.
    - Decisioni:
      1) cartelle nelle Impostazioni, con un pulsante dalla pagina;
      2) nessuna scansione automatica, tranne la prima dopo la prima cartella; la pagina mostra l'ultima scansione e
         "cartelle cambiate";
      3) una riga per addestramento, epoche nel dettaglio;
      4) import di `lora-labels.csv` solo da CLI;
      5) l'avviso "sorgente di un file creato dall'app" arriva con M4.9.
  - M4.8b1 implementato il 2026-12-04, commit `1cb54df`:
    - indice versione 2: `scanned_folders` e `scanned_at_ns`, scritti da una scansione non annullata e tenuti da
      `rebase_scan`; un indice versione 1 viene letto e riscritto come 2;
    - viewmodel senza Qt: `library_state` (lettura, righe di stato, "cartelle cambiate", prima scansione),
      `library_table` (colonne, filtri, righe), `library_detail` (schede Generale, Addestramento, Tag, epoche),
      `library_edit` (modulo dei dati, salvataggio, epoca scelta, dati in attesa), `library_folders` (cartelle e job
      di scansione), `job_reason` (motivo di un job fallito, condiviso con la finestra Runtime);
    - interfaccia: `ui/library_page.py`, `library_detail_view.py`, `library_user_box.py`, `library_waiting.py`,
      `ui/widgets/library_folders.py` (riquadro cartelle nelle Impostazioni); pulsante Cartelle... che apre le
      Impostazioni; la prima cartella avvia la prima scansione;
    - il modulo non perde quello che l'utente ha scritto: chiede prima di cambiare addestramento, epoca (con "Solo
      questo file") o "Solo questo file"; una nuova lettura della Libreria lo tiene; durante una scansione non si
      scrive nulla (messaggio che dice di aspettare); una lettura partita prima di una scrittura viene rifatta;
    - schede della guida `library.limit.folders`, `type`, `triggers`, `tags-note`, `only-this-file`, `chosen`,
      `waiting` (en e it); testi italiani in `i18n/texts/it/library_page.toml`; nella Libreria "Trigger words" =
      "Parole trigger", come nell'Anteprima;
    - test: viewmodel al 100%, 16 test e2e (`tests/e2e/test_library_page.py`);
    - prova reale (2026-12-04, offscreen, dati in `~/.cache/anima-merger-dev/m48b`): `~/LoRA/Anima` e
      `loras/_anima` di Krita, 401 file in 100 addestramenti, prima scansione circa 90 s; schermate in italiano ok;
    - revisione (python-reviewer): corretti i punti alti (modulo perso in più casi, scritture in concorrenza con la
      scansione) e medi (lettura vecchia sopra una scrittura, evidenziazione della riga, messaggi d'errore senza
      consiglio, scansione annullata prima di partire). Restano aperti: nessun avviso per una cartella molto ampia
      (`/` o la home); nessun lock tra processi tra il comando da terminale e la finestra.
  - M4.8b2 implementato il 2026-12-04, commit `3513217`:
    - dal dettaglio della Libreria: Analizza (la pagina Analisi riceve il file, non parte), Prova nell'Anteprima e
      Aggiungi a Compatibilità (la LoRA viene aggiunta all'elenco, non lo sostituisce: in una Libreria si scelgono
      più LoRA una dopo l'altra; un file già presente non si ripete; elenco pieno = messaggio con cosa fare; una
      pagina Analisi o Compatibilità che lavora non viene cambiata). Scelta mia rispetto al piano ("origine
      Libreria" del passaggio): aggiungere invece di sostituire;
    - l'elenco LoRA dell'Anteprima cerca prima le parole trigger scritte nella Libreria (anche "nessuna", scelta
      dell'utente), poi quelle proposte dal file; una nota dice quando vengono dalla Libreria o quando la Libreria
      non si legge;
    - Sposta nel cestino... e Tieni solo questa epoca... (`QFile.moveToTrash`): domanda con l'elenco dei file, la
      dimensione, i file con dati propri e l'avviso quando l'addestramento resta senza epoche; l'epoca scelta non si
      sposta mai; i file vengono ricontrollati sull'indice riletto; nessun cestino = nessuna azione e un messaggio;
      se l'indice non si scrive dopo lo spostamento la pagina lo dice e chiede una scansione;
    - pagina divisa: `library_filters`, `library_scan`, `library_actions`, `library_send`;
    - schede della guida `library.limit.send` e `library.limit.trash`;
    - prova reale (2026-12-04) su una copia di `abd_abbydowse_anima_test1` (5 epoche) in
      `~/.cache/anima-merger-dev/m48b2`, home di prova: Tieni solo questa epoca ha spostato 4 file (367.5 MB) nel
      cestino di prova; parole trigger salvate passate all'Anteprima con la nota; Analizza ok; la cartella vera
      non è stata toccata;
    - revisione (python-reviewer): corretti una lettura vecchia dopo il cestino, una scansione avviata durante una
      scrittura, la ricerca per collegamenti (solo i file con lo stesso nome), l'errore di scrittura dell'indice
      dopo lo spostamento, il ricontrollo sull'indice riletto, la Libreria illeggibile nell'Anteprima. Restano
      aperti: un collegamento dentro una cartella della Libreria che porta fuori fa spostare il file vero (è un
      file che la Libreria mostra); le parole proposte dall'app di una riga diventano "scritte" quando l'elenco
      dell'Anteprima viene ricostruito (come già nei passaggi da Compatibilità).
  - Piano di M4.8c approvato il 2026-12-04 (un commit): immagini di una LoRA da tre fonti, solo lette (accanto al
    file `nome.preview.png`/`nome.png|jpg|jpeg|webp`, certo; campioni di sd-scripts in `sample/`
    `{nome}_e{epoca}_{nn}_{data}_{seed}.png` associati all'epoca, certo; immagini generate da questa app e da Lora
    Studio, per SHA-256 quando noto = certo, altrimenti per nome del file = probabile); testi dei PNG letti durante la
    Scansione e tenuti nell'indice; scheda Immagini nel dettaglio (miniature dell'epoca o di tutte, clic = prompt,
    seed e fonte, doppio clic = visualizzatore); `library show` elenca le immagini. Decisioni: 1) solo nella scheda,
    niente colonna di miniature; 2) ricerca durante la Scansione; 3) abbinamento per nome mostrato come probabile;
    4) "Usa queste impostazioni nell'Anteprima" rimandato allo Storico (M4.9).
  - M4.8c implementato il 2026-12-04, commit `88fe10b`:
    - `library/png_text.py` (testi tEXt/zTXt/iTXt prima dei dati immagine, limiti per file non fidati),
      `library/picture_facts.py` (campione di sd-scripts dal nome, immagine di questa app o di Lora Studio dai
      metadati, immagine accanto), `library/pictures_scan.py` (cartelle dei file, loro `sample`, cartella immagini
      dell'app fino a 4 livelli; riuso per dimensione e data), `library/pictures_match.py` (abbinamento all'epoca);
      indice versione 3 con `pictures`;
    - `library scan` cerca le immagini dopo i file (non se la scansione è stata fermata) e dice quante;
      `library show` le elenca con l'affidabilità (`*` = del file mostrato);
    - scheda Immagini nel dettaglio: miniature caricate una alla volta, Tutte le epoche, clic = dettagli (prompt,
      seed, affidabilità, percorso), doppio clic = visualizzatore del sistema, messaggio se il file non c'è più;
      scheda della guida `library.limit.pictures`;
    - prova reale (2026-12-04, sola lettura, indice in `~/.cache/anima-merger-dev/m48c`): `~/LoRA/Anima` e Krita
      `loras/_anima`, 401 file, 100 addestramenti; 179 immagini (150 campioni, 28 di Anima LoRA Studio, 1 di questa
      app, nessuna accanto ai file Anima); seconda scansione 2,1 s; nessun file scritto nelle cartelle vere
      (controllo con `find -newer`); scheda Immagini vista con 25 immagini di `bn7_dani_skye_backup`.
    - revisione (python-reviewer): corretti un JSON annidato all'infinito che faceva fallire la scansione
      (RecursionError), cartelle, pipe e dispositivi con nome `.png` (mai aperti), il riuso di un'immagine che ha
      cambiato ruolo, le miniature di immagini enormi (oltre 24 Mpx o 64 MB niente miniatura), la scheda rifatta due
      volte a ogni selezione, un tetto di 4 MB di testo per file e solo le chiavi usate, i nomi confrontati nella
      stessa forma, `acl.preview.safetensors`, e il messaggio quando si ferma solo la ricerca delle immagini.
      Restano aperti: i PNG senza LoRA vengono riletti a ogni scansione (pochi byte ciascuno, ma non sono tenuti in
      memoria nell'indice); `pictures_of_run` scorre tutte le immagini a ogni selezione (veloce con le 179 reali);
      gli eventi di avanzamento sono uno per immagine.
  - Piano di M4.8d approvato il 2026-12-04, con una richiesta dell'utente: si sceglie tra civitai.com e
    civitai.red, perché alcuni modelli sono nascosti su .com anche per motivi minori, non solo per materiale 18+.
    Scelta nelle Impostazioni (spento, solo .com, solo .red, entrambi: prima .com poi .red; "entrambi" proposto
    quando si accende), "non trovato" ricordato per sito, link al sito dove è stato trovato. d1 nucleo e terminale,
    d2 finestra, d3 chiave API solo se serve. Ricerca solo dal pulsante, epoca scelta (o tutte con "Cerca tutte"),
    trigger di Civitai copiati solo con un pulsante, terminale che segue l'impostazione della finestra.
  - Prova reale dell'API (2026-12-04, con l'hash di una LoRA pubblica, non dei file dell'utente):
    `api/v1/model-versions/by-hash/<sha256>` risponde uguale su civitai.com e civitai.red, senza chiave e senza
    redirect; un hash che non c'è dà HTTP 404 con `{"error":"Model not found"}`; autore e tag arrivano solo da
    `api/v1/models/<id>` (circa 0,2 MB per un modello con 43 versioni); il modello base delle LoRA di Anima si
    chiama `Anima`. La chiave API non serve: d3 non si fa, `CLAUDE.md` ("nessun segreto") resta vero.
  - M4.8d1 implementato il 2026-12-04, commit `c196d71`:
    - `library/civitai_client.py` (solo GET https verso civitai.com e civitai.red e i loro sottodomini, porta
      standard, redirect solo tra questi siti, nessun gestore per file locali o FTP, risposta al massimo 8 MB e
      JSON, nessuna chiave né cookie; i messaggi mostrano il sito, mai lo SHA-256), `library/civitai_parse.py`
      (risposte non fidate: id interi, risposta su un altro file rifiutata, testi puliti e accorciati, parole
      trigger divise sulle virgole; descrizione HTML, immagini e indirizzo di download mai letti),
      `library/civitai_lookup.py` (siti nell'ordine scelto, risposte tenute riusate salvo `--refresh`, modello
      chiesto una volta, una richiesta al secondo, ricerca fermata alla prima richiesta fallita tenendo le
      risposte, risultato posato sull'indice com'è al momento del salvataggio); indice versione 4 con `civitai`;
      impostazione `civitai_sites` (`off` predefinito);
    - `library civitai FILE | --all [--refresh] [--site com|red|both]` (`--all`: tutte le LoRA leggibili, non
      quelle fatte da questa app; Ctrl+C ferma e tiene le risposte), `library civitai-site [off|com|red|both]`;
      `library show` mostra cosa ha detto Civitai (nome, versione, tipo, autore, modello base con avviso se non è
      Anima, trigger, tag, link) o "non trovato" con i siti e la data;
    - scheda della guida `library.limit.civitai` (it, en); messaggi di errore tradotti;
    - prova reale (2026-12-04) del client e della ricerca veri con l'hash della LoRA pubblica, indice in memoria:
      trovata su civitai.red da sola e su civitai.com con "entrambi" (red non chiesto), autore e tag dalla seconda
      richiesta, avviso "Pony, not Anima", circa 2 s per due richieste.
    - revisione (python-reviewer, nessun problema di sicurezza trovato): corretti due copie dello stesso file
      (stesso SHA-256) che rendevano l'indice impossibile da salvare a fine ricerca (ora chiesto una volta,
      risposte senza doppioni), un sito che rifiuta (HTTP 401/403, modello nascosto) che fermava tutta la ricerca
      invece di passare al sito successivo (ora `CivitaiRefused`: si va avanti, la risposta non viene ricordata),
      autore e tag mancanti per un errore sulla seconda richiesta (ora non ferma la ricerca e vengono richiesti
      alla ricerca successiva, `model_checked`), "certo" anche quando la risposta non dava SHA-256 da confrontare
      (ora "probabile", `verified`), un testo non valido trasformato in errore della risposta, un tempo massimo
      di 120 s per tutta la risposta (oltre ai 30 s per lettura), la risposta chiusa quando un redirect porta
      fuori da Civitai, l'avanzamento anche per i file saltati, `--site` spiegato (non accende Civitai) e il proxy
      del sistema nominato nella guida. Restano: un sottodominio di civitai.com o civitai.red è accettato come il
      sito stesso; oltre 50.000 risposte si tengono le più recenti anche se sono "non trovato".
  - M4.8d2 implementato il 2026-12-04, commit 3b691e6:
    - Impostazioni: casella "Cerca le LoRA della Libreria su Civitai" (spenta) e scelta del sito ("civitai.com, poi
      civitai.red" proposto, solo .com, solo .red), salvate subito come le cartelle (`ui/widgets/civitai_sites.py`,
      `viewmodel/library_civitai.set_civitai_sites`); la pagina Libreria prende la scelta subito;
    - scheda Civitai nel dettaglio (`ui/library_civitai_tab.py`, `viewmodel/library_civitai.civitai_view`): sito,
      modello, versione, tipo, autore, modello base, trigger, tag e data con l'affidabilità (certo, probabile se la
      risposta non dava SHA-256), avviso se il modello base non è Anima, "non trovato" con i siti, "spento" con dove
      accenderlo; pulsanti Cerca, Chiedi di nuovo, Cerca tutta la Libreria (anche senza epoca selezionata), Apri la
      pagina (link costruito dagli id), Usa queste parole trigger (chiede conferma, avvisa se nel modulo c'è
      testo non salvato);
    - la ricerca è un job della Coda (`library civitai`), con avanzamento e Annulla nella pagina (`LibraryScan`
      diventato `LibraryJob`, usato per scansione e Civitai); scansione e ricerca non partono insieme;
    - schermate in italiano viste (scheda Civitai con la risposta della LoRA pubblica, Impostazioni).
    - revisione (python-reviewer, nessun problema critico): corretti "Cerca tutta la Libreria" spento senza epoca
      selezionata, il testo non salvato nel modulo che sopravviveva a "Usa queste parole trigger", la scelta di
      Civitai rimasta nel modulo quando il salvataggio non riesce, la scelta presa dalla pagina solo dopo la
      rilettura, e l'italiano di alcune note e della guida.
    - la riga di Civitai faceva crescere la pagina Impostazioni oltre la dimensione minima della finestra (test
      della finestra a 700x500): la pagina Impostazioni ora sta in un'area scorrevole, come le pagine delle
      operazioni.
- Stato: M4 chiusa il 2026-12-12 (M4.0-M4.10, chiusura in M4.10g qui sotto). Ramo `feat/m4-gui`, unione in `main`
  con una pull request su GitHub (M4.10g5).

- Decisione dell'utente (2026-12-04): lo scaricamento da Civitai si farà più avanti, ma va fatto. Comprende il file,
  la registrazione della descrizione e delle parole trigger di Civitai nella Libreria, la chiave API (nelle
  Impostazioni e nel portachiavi di sistema, mai in chat; su civitai.red serve per scaricare) e la cartella dove
  salvare (mai le cartelle di LoRA dell'utente). Prova del 2026-12-04: la ricerca per hash risponde senza chiave
  su .com e .red anche per LoRA per adulti; il caso "visibile solo su .red" non è ancora provato.

- Piano di M4.9 Storico approvato il 2026-12-04: a) `history/` e `anima-merger history`, registro con una voce per
  ogni operazione finita, fallita o annullata (tipo, sorgenti con hash, file scritti, durata, esito), scritto dal
  comando stesso; b) pagina Storico (elenco, ricerca, filtri, dettaglio; Carica nella pagina, Apri la cartella,
  Riprendi la griglia, Togli dallo Storico senza toccare i file); c) apertura di un `.safetensors` o di un PNG da
  fuori, con ricetta o impostazioni caricate nella pagina o nell'Anteprima, anche dalla scheda Immagini della
  Libreria; d) avviso nella Libreria prima di mettere nel cestino una sorgente di un file creato dall'app (per hash).
  Decisioni: 1) "Aggiungi file..." per i file precedenti, nessuna scansione automatica; 2) anteprime e griglie nello
  Storico, una voce ciascuna con miniatura; 3) per ora solo il testo `parameters` di A1111/Forge, SuperMerger e
  ComfyUI dopo la 0.1; 4) si tengono le ultime 10.000 voci; 5) percorsi completi nel registro, nella cartella dati
  dell'app, mai nei file condivisi.
  - Dettaglio di M4.9a approvato il 2026-12-04 (a e b come proposti: hash delle sorgenti solo dalla ricetta del file
    scritto, senza ricalcolo; comandi di analisi registrati sempre).
  - M4.9a implementato il 2026-12-04 (da rivedere):
    - `core/run_notes.py` raccoglie i file scritti e gli errori di un'esecuzione: `write_atomic`, i file di `blocks`,
      i fogli delle griglie e gli eventi `IMAGE`, `SHEET`, `DIFF`, `CSV` dello script di generazione chiamano
      `note_written`, `cli.print_error` chiama `note_error`;
    - `cli._main` fa passare i comandi registrati (`cli_history_help.RECORDED_COMMANDS`: merge, bake, lora-merge,
      lora-resize, extract, convert, remap, compat, compat-fix, analyze, compare, blockmap, generate, grid, blocks,
      explore; non `--check`, non i comandi che mostrano o preparano) da `cli_history_record.run_recorded`, che
      aggiunge una voce comunque finisca: finito (0), annullato (130), fallito (altri codici, anche un'eccezione
      inattesa, che poi prosegue). Se il registro non si scrive esce solo un avviso, il codice d'uscita non cambia;
    - pacchetto `history/`: `model` (voce pydantic congelata con limiti su lunghezze e numeri), `record` (voce dai
      dati dell'esecuzione: sorgenti = file `.safetensors` esistenti negli argomenti, SHA-256 dalla ricetta dei file
      scritti; testi con byte non UTF-8 mostrati come `\xNN`), `journal` (`history.jsonl`, una riga per voce o per
      rimozione, solo in aggiunta, privato 0600, mai attraverso un collegamento; oltre 11.000 righe si riscrive con
      le ultime 10.000; righe rovinate o di versioni più nuove saltate e contate), `search` (filtri, testo, id o
      inizio univoco di almeno 4 cifre);
    - comando `anima-merger history [list | search TEXT | show ID]`; `recipe` non è registrato perché mostra soltanto
      (nel piano era nell'elenco per errore);
    - `tests/conftest.py` punta `ANIMA_MERGER_DATA_DIR` a una cartella di prova per ogni test;
    - spiegazioni: l'help di `history` dice cosa si registra e cosa no, quanto è sicuro ogni dato (certo: comando,
      esito, tempi, file scritti; SHA-256 certo solo se c'è la ricetta, altrimenti "non noto"), dove sta il file, il
      limite di 10.000 voci e che lo Storico non tocca mai i file. Testi italiani dei messaggi in
      `i18n/texts/it/history.toml`; scheda della guida `history.action` (con i valori list, search, show) in
      `guide/texts/{en,it}/history.toml`. Restano per M4.9b le schede dei limiti della pagina Storico.
  - Revisione di M4.9a del 2026-12-04 (nessun problema critico, 2 gravi, 5 medi, 4 minori), corretti:
    - una sorgente prende lo SHA-256 della ricetta solo se il nome del file la distingue (due sorgenti con lo
      stesso nome in cartelle diverse, o due hash per un nome: "non noto"; un hash sbagliato è peggio di nessuno);
    - nessun errore della registrazione (anche inatteso, o la cartella di lavoro cancellata) cambia il codice
      d'uscita o nasconde l'errore del comando; `note_written` non solleva mai; `sys.exit` dentro un comando è
      registrato con il suo codice; la cartella di lavoro si legge all'inizio dell'esecuzione;
    - `history.jsonl.lock` (`history/journal_lock.py`, flock, non su Windows come il blocco di `setup`) attorno a
      ogni aggiunta e riscrittura: due processi insieme non perdono voci né rimozioni;
    - la riscrittura conserva così come sono le righe di versioni più nuove, scatta anche oltre 64 MB (tiene al
      più 48 MB), conta le righe a blocchi senza caricare il file; se fallisce dopo l'aggiunta l'avviso dice che
      la voce è registrata ma il file non si è accorciato;
    - un registro esistente leggibile da altri torna privato (0600); `history list/show` non crea la cartella
      dati, la registrazione la crea privata (0700);
    - `command_tokens` tiene tutta la riga quando non comincia con opzioni globali e il comando.
    Verificato senza modifiche: i comandi registrati non scrivono file interni con `write_atomic` (indice
    della Libreria, impostazioni e marcatori li scrivono solo `library` e `setup`). Lasciato: in lettura non si
    controlla che esito e codice d'uscita di una riga scritta a mano siano coerenti (il testo è già mostrato in
    modo sicuro).
  - Seconda revisione del 2026-12-04 (solo problemi minori, corretti): un registro di un altro utente che non si
    può rendere privato dà l'errore dello Storico invece di un `PermissionError`; dopo la riscrittura il registro
    ha al più 10.000 righe in tutto, comprese quelle di versioni più nuove, così l'aggiunta successiva non lo
    riscrive di nuovo; la scheda della guida dice che si tengono meno di 10.000 voci solo se sono molto grandi
    (il file resta sotto circa 48 MB).
  - M4.9a committed il 2026-12-04 (d4eaec0).
  - Dettaglio di M4.9b approvato il 2026-12-04: b1 pagina Storico (elenco, ricerca, filtri, dettaglio, miniatura,
    Apri la cartella, Copia il comando, Togli dallo Storico); b2 Carica nella pagina (merge, bake, lora-merge,
    lora-resize, extract, compat-fix, con `load_recipe` del `.safetensors` scritto, senza conferma come
    "Carica ricetta...") e Riprendi la griglia (grid, blocks, explore: la stessa riga rimessa in Coda dopo una
    conferma con le celle mancanti). "Aggiungi file..." passa a M4.9c.
  - M4.9b1 implementato il 2026-12-04, rivisto il 2026-12-06:
    - pagina Storico (`ui/history_page.py`): voci dalla più recente con inizio, esito, comando, durata, primo
      file scritto o errore; ricerca (riga di comando, percorsi, hash, errore) e filtri per esito e comando;
      righe illeggibili o di versioni più nuove contate sotto l'elenco; il registro si legge fuori dal thread
      della finestra quando la pagina si apre, quando finisce un lavoro della Coda e con Aggiorna, senza mai
      creare file o cartelle;
    - dettaglio della voce (`viewmodel/history_detail.py`, guarda il disco fuori dal thread): riga di comando,
      cartella, tempi, esito ed errore, file scritti con dimensione e "(non c'è più)", modelli letti con SHA-256
      o "non noto", miniatura del primo PNG scritto che c'è ancora (letta fuori dal thread, con i limiti di
      `ui/widgets/thumbnail.py`, ora condivisi con la scheda Immagini della Libreria);
    - Apri la cartella (del primo file scritto che c'è ancora, altrimenti quella di lavoro), Copia il comando
      (solo se è sicuro incollarlo in un terminale, altrimenti il pulsante è spento e il suggerimento dice
      perché), Togli dallo Storico (più voci, una sola domanda, i file non vengono toccati);
    - `history/location.py`: la posizione del registro è calcolata nello stesso modo dalla riga di comando e
      dalla finestra;
    - spiegazioni: schede `history.limit.files` (lo Storico non controlla i file; cosa vuol dire lo SHA-256 e
      quando è "non noto") e `history.limit.remove` (si tolgono solo le voci), in italiano e inglese; testi
      italiani della pagina in `i18n/texts/it/history_page.toml`;
    - correzioni della revisione: quando l'elenco si rilegge (Aggiorna, fine di un lavoro, filtri) restano
      selezionate tutte le voci scelte, non solo l'ultima; se togliere le voci si ferma a metà (disco pieno)
      l'elenco si rilegge e poi mostra l'errore, così non mostra voci già tolte; un errore senza testo dice
      almeno il suo tipo; dopo una lettura fallita il filtro dei comandi si svuota.
  - M4.9b2 implementato e rivisto il 2026-12-08:
    - Carica nella pagina (`viewmodel/history_resume.py`, `ui/history_send.py`): per merge, bake, lora-merge,
      lora-resize, extract e compat-fix il primo `.safetensors` scritto che c'è ancora va nella pagina
      dell'operazione con il suo `load_recipe`, senza domanda; se la pagina sta già leggendo una ricetta non
      cambia niente e il messaggio dice di aspettare; se nessun modello scritto c'è più il pulsante è spento
      e il suggerimento dice perché;
    - Riprendi la griglia / l'analisi / l'esplorazione: la cartella è quella di `--out` (relativa alla cartella
      di lavoro registrata) o quella delle immagini scritte; si legge `grid.json` (con limite di dimensione,
      solo nomi di file semplici) e si contano le celle mancanti; dopo una domanda con "N delle M immagini" la
      stessa riga torna in Coda (con `--out` e il seed di esplorazione aggiunti se mancavano) e si mostra la
      Coda; spento con il motivo quando la cartella non è nota, `grid.json` manca o è rovinato, non manca
      nessuna immagine, o è una coda di griglie (`--queue`, da riprendere dal terminale);
    - `JobSpec.cwd`/`JobSnapshot.cwd`: un lavoro può girare nella cartella da cui era partito (righe scritte
      nel terminale con percorsi relativi); se la cartella non c'è più il messaggio lo dice;
    - spiegazioni: scheda `history.limit.again` (italiano e inglese); le schede `grid/blocks/explore.limit.resume`
      ora dicono che dopo un riavvio la ripresa la offre lo Storico.
    - revisione del 2026-12-08 (nessun problema critico, 2 gravi, 4 medi), corretti: `--out` letto come lo
      legge il comando (vale l'ultimo; un valore vuoto o che è un'altra opzione rende la cartella non nota);
      seed di esplorazione di `grid.json` fuori dall'intervallo del comando e più di 100 celle rifiutati prima
      della domanda; dopo Riprendi il pulsante si spegne finché non si mostra un'altra voce (niente doppioni in
      Coda). Non cambiati: una riga che esegue un comando diverso da quello della voce è già rifiutata dalla
      lettura del registro (`HistoryEntry`, ora con un test); le celle si contano come il comando (`lexists`),
      perché un conteggio diverso prometterebbe immagini che il comando non rifà.
  - M4.9b2 committed il 2026-12-08 (3e759d4).
  - Dettaglio di M4.9c approvato il 2026-12-08: c1 lettura senza Qt e `history add`; c2 finestra ("Aggiungi
    file...", segno "aggiunta" e filtro, "Usa nell'Anteprima" nello Storico e nella scheda Immagini della Libreria,
    schede `history.limit.added` e `preview.limit.from-png`). Decisioni: 1) "Aggiungi file..." aggiunge voci segnate
    "aggiunta"; 2) l'Anteprima sostituisce il modulo Immagine, chiedendo solo se si perderebbero LoRA o un prompt
    scritto; 3) checkpoint o LoRA non trovati: si carica il resto, campo vuoto con una nota; 4) un merge temporaneo
    di un nostro PNG si ricostruisce se si trovano tutte le sorgenti, altrimenti lo si dice e il checkpoint resta
    vuoto.
  - M4.9c1 implementato e rivisto il 2026-12-08:
    - voce `origin` ("run" o "aggiunta"); le voci aggiunte si scrivono con `"v": 2`, così un'app precedente le
      conta come "di una versione più nuova" e le tiene quando accorcia il registro; quelle eseguite restano
      `"v": 1` senza il campo;
    - `preview/png_settings.py`, `png_parameters.py`, `png_settings_model.py`: impostazioni di un PNG, quelle di
      questa app (JSON, certo) o il testo `parameters` di A1111/Forge (probabile: prompt e negativo senza i tag,
      passi, CFG, seed, dimensioni multiple di 32, sampler se è uno dei nostri, `<lora:nome:forza>`, Model e i
      loro hash brevi); ogni valore fuori dai limiti della generazione resta fuori con una nota; caratteri di
      controllo tolti;
    - `library/named_files.py`: un modello o una LoRA nominati si cercano per SHA-256 o hash breve (certo) fra i
      file noti della Libreria, poi per nome (probabile) fra quelli e nelle cartelle date; un file con lo stesso
      nome e un hash diverso non si prende;
    - `history/add_file.py` e `anima-merger history add FILE...`: un `.safetensors` con ricetta dell'app diventa
      la voce della sua operazione, un PNG con impostazioni una voce `generate`; sorgenti trovate come sopra (nella
      Libreria e accanto al file), le altre lasciate fuori; ora del file, durata non nota; un file già nello
      Storico (stesso percorso e dimensione) non si aggiunge due volte; un file rifiutato dice perché (codice 1)
      e non ferma gli altri; `history list` e `show` dicono "aggiunta";
    - spiegazioni: valore `add` della scheda `history.action` (italiano e inglese), aiuto del comando; testi
      italiani in `i18n/texts/it/history.toml` e `png_settings.toml`. Le schede della finestra arrivano con c2.
    - revisione (nessun problema critico, 1 grave, 3 medi corretti): una sorgente trovata solo per nome non
      riceve lo SHA-256 che la ricetta nomina (lo riceve solo un file noto con lo stesso hash, anche da hash
      breve); un testo `parameters` senza la riga dei valori (`Steps: ...`) è solo una didascalia e viene
      rifiutato; lo stesso file dato attraverso un collegamento non si aggiunge due volte; l'errore della
      Libreria si mostra senza caratteri di controllo. Non cambiati: valori A1111 con virgole fuori dalle
      virgolette (si leggono solo le chiavi note), `file_name` cercati in tutta la ricetta (sono solo nomi di
      sorgenti).
  - M4.9c1 committed il 2026-12-08 (094a580).
  - M4.9c2 committed il 2026-12-09:
    - pagina Storico: "Aggiungi file..." (sceglie `.safetensors` e PNG, li aggiunge fuori dal thread con
      `viewmodel/history_add.py`, crea la cartella dati privata se manca; dice quanti file sono stati aggiunti,
      quanti c'erano già e perché gli altri sono stati rifiutati; il pulsante sta nella riga in basso, accanto
      a "Togli dallo Storico", perché in alto la finestra non scendeva più a 700 pixel); filtro Origine (ogni
      origine / eseguite / aggiunte); la colonna Durata dice "aggiunta"; il dettaglio di una voce
      aggiunta dice che non si è eseguito nessun comando e Copia il comando è spento;
    - "Usa nell'Anteprima" nel dettaglio dello Storico (voci con un'immagine ancora presente) e nella scheda
      Immagini della Libreria: la pagina Anteprima legge il PNG e cerca i modelli fuori dal thread
      (`viewmodel/preview_picture.py`: Libreria, cartella dell'immagine, cartelle dei modelli della pagina),
      chiede prima se si perderebbero un prompt scritto o LoRA dell'elenco, poi sostituisce il modulo
      Immagine: i valori detti dall'immagine sostituiscono quelli della pagina, gli altri restano; modelli di
      prompt svuotati e LoRA senza parole chiave (il prompt dell'immagine le contiene già); un modello non
      trovato lascia il campo vuoto e la nota lo nomina; un merge temporaneo si rifà solo se tutte le sorgenti
      si trovano; le scale dei blocchi delle LoRA non si portano (nota);
    - spiegazioni: schede `history.limit.added` e `generate.limit.from-png` (probabile), italiano e inglese;
      la seconda vive in `generate.toml` come le altre schede della pagina Anteprima (nel dettaglio approvato
      si chiamava `preview.limit.from-png`); testi italiani in `history_page.toml` e `png_settings.toml`.
    - revisione del 2026-12-09 (nessun problema critico o grave, 3 medi e 3 minori): "Usa nell'Anteprima"
      non tocca la pagina mentre una generazione è in corso (lo dice e resta sulla pagina di partenza; se
      la generazione parte durante la lettura, la nota lo dice e il modulo resta); la domanda ora copre
      anche prompt negativo e modelli di prompt scritti; un errore non previsto nella lettura del PNG dice
      in parole semplici che il file potrebbe essere rovinato; un errore del registro durante "Aggiungi
      file..." dice che i file scelti prima del problema potrebbero essere stati aggiunti. Non cambiato:
      un modello dell'immagine non trovato lascia il campo vuoto, come da decisione 3 approvata.
  - Dettaglio di M4.9d approvato il 2026-12-09 (decisioni: 1) confronto per SHA-256 quando entrambi lo conoscono,
    altrimenti per percorso, senza calcolare hash al momento del cestino; 2) solo un avviso nella domanda, nessun
    blocco; 3) le operazioni i cui file fatti non ci sono più si contano a parte, senza nomi; 4) l'avviso vive solo
    nel cestino della Libreria, con una funzione riusabile).
  - M4.9d committed il 2026-12-09:
    - `history/dependents.py` (senza Qt): `uses_of` trova le operazioni finite che hanno usato un file come
      sorgente, per SHA-256 (certo, anche se il file è stato spostato o rinominato; due hash diversi sono due file
      diversi anche allo stesso percorso) o per percorso quando un hash manca (probabile); per ogni file i file
      fatti che ci sono ancora (i più recenti prima, senza quelli che vanno nello stesso cestino) e il numero di
      operazioni senza più file;
    - `viewmodel/library_trash_sources.py`: lettura dello Storico (`read_uses`) e righe della domanda
      (`uses_lines`: al più 5 file e 5 nomi per file, poi "e altri N"; lo Storico illeggibile è detto e si può
      cestinare lo stesso); `trash_question` accetta queste righe;
    - pagina Libreria: dopo Sposta nel cestino / Tieni solo questa epoca lo Storico si legge fuori dal thread, i
      due pulsanti sono spenti durante la lettura, poi arriva la domanda;
    - spiegazioni: scheda `library.limit.trash-sources` (probabile), italiano e inglese, con il suo pulsante
      accanto a quello del cestino; la scheda `library.limit.trash` la richiama; testi italiani in
      `library_page.toml`.
    - revisione del 2026-12-09 (nessun problema critico o grave, 2 medi e alcuni minori), corretti: mentre lo
      Storico si legge un salvataggio dei dati è rifiutato con un messaggio (prima la domanda del cestino poteva
      sparire senza dire nulla); se la Libreria cambia durante la lettura non si chiede nulla e la pagina lo dice;
      la riga dei messaggi dice "Lettura dello Storico..." mentre i pulsanti sono spenti; ogni file fatto si
      controlla una volta sola. Non cambiato: una riga con corrispondenze certe e probabili è segnata
      "probabile" (la più debole, come dice la scheda); i percorsi si confrontano così come sono registrati.
- M4.10 (avvisi automatici, schede nella lingua della GUI, E2E di ogni pagina, prove reali, chiusura di M4): piano
  approvato il 2026-12-09, parti a-g. Decisioni: 1) il testo delle schede parla dei campi della GUI e il nome
  dell'opzione della riga di comando compare da solo su una riga a parte; 2) schede anche per i comandi senza
  pagina (`inspect`, `blockmap`, `recipe`, `gui`); 3) una scheda di errore per gruppo di eccezioni, con un test che
  ogni classe stia in un gruppo; 4) a fine M4.10 proporre il push di `feat/m4-gui` e l'unione in `main`; 5) (dopo
  M4.10a) temi della guida accanto ai comandi: `anima`, `app`, `checks`, `errors`.
  - M4.10a fatto il 2026-12-09 (nessun codice): inventario delle 91 voci aperte di "Spiegazioni per l'utente"
    (in `~/.cache/anima-merger-dev/m410a/inventory.md`): 42 coperte da schede esistenti (da rileggere e spuntare in
    M4.10d), 8 da riscrivere per la GUI (42 schede che parlano con le `--opzioni`), 35 da scrivere (`inspect`,
    `blockmap`, `recipe`, primo avvio, Coda, Impostazioni, lingua, "?", Semplice/Avanzata, `--events`, concetti di
    Anima), 1 agli avvisi (M4.10b), 5 agli errori (M4.10c). Le pagine Impostazioni e Coda non hanno pulsanti "?".
  - Dettaglio di M4.10b approvato il 2026-12-09: b1 temi e schede dei 27 codici generali; b2 i 27 codici di
    compatibilità, epoche e rimedio; b3 un codice per gli avvisi che oggi sono solo testo (13 tipi di risultato
    con `warnings: tuple[str, ...]`); b4 evento `finding` in `--events`, `JobSnapshot.findings`, lista degli
    avvisi con "?" nelle pagine. Decisioni: tipo della scheda = livello del codice, etichetta = la più debole dei
    suoi usi (nella riga si mostra quella del singolo avviso); avvisi uguali (codice e messaggio) una volta sola.
  - M4.10b1 (2026-12-09): `guide/topics.py` (`TOPICS`, un tema non ha schede di opzioni), `guide/findings.py`
    (`finding_key`, `finding_card`, `from_finding_reliability`), `checks.toml` in italiano e inglese con i 27
    codici generali (7 errori, 20 avvisi). Livello ed etichetta di ogni codice il test li legge dal core
    (`ast` sulle chiamate `warning`/`error`), quindi non serve una tabella in più nel core; i 4 codici passati
    in una variabile sono dichiarati nel test. Le schede dei codici di compatibilità, epoche e rimedio restano
    in `PENDING_CODES` per M4.10b2.
    - Revisione del 2026-12-09 (python-reviewer: nessun problema critico, 2 gravi, alcuni medi e minori), corretti:
      le schede italiane nominavano campi con le parole inglesi ("Made for", "Avanzata"): ora usano le etichette
      della GUI in ogni lingua (campo Fatta per, modalità avanzata, Cartella del text encoder, Precisione di
      uscita); la scheda del text encoder in Bake diceva "una copia del text encoder" invece del file LoRA a sé
      nella cartella scelta; spiegati `ss_network_alpha`, `ss_network_dim` e `llm_adapter`; il connector conta solo
      quello di A. Nel test: si leggono anche `code=` e le chiamate `modulo.warning(...)`, solo il file dichiarato
      passa un codice in una variabile, i `Finding` si creano solo con le funzioni del core, messaggio chiaro per
      un codice con più livelli. Costanti dei temi in un solo posto (`topics.py`). Non cambiato: l'avviso sui pesi
      dice "da 0 a 1" perché oggi lo usa solo il merge di checkpoint (annotato nel file delle schede).
  - M4.10b2 (2026-12-09): schede dei 27 codici di compatibilità (5), epoche (6) e rimedio ai conflitti (16) in
    `checks.toml`, italiano e inglese, con le etichette della GUI (pagina Compatibilità, Epoche di una LoRA,
    Correggi conflitto: Quantità, Lato, Direzioni, Blocchi da correggere, Precisione di uscita). `PENDING_CODES`
    tolto: ogni `Code` ha la sua scheda, del livello e con l'etichetta che il core gli dà.
    - Revisione del 2026-12-09 (python-reviewer: nessun problema critico o grave, 2 medi, alcuni minori), corretti:
      `fix-metadata` nominava una causa impossibile (chiavi diverse tra le due LoRA) e non le frequenze dei tag;
      `fix-precision-loss` diceva "la LoRA si comporta allo stesso modo", non misurato; "ortogonale" reso meglio in
      inglese; `compat-same-training` meno netto; `fix-module-problem` con il consiglio di riaddestrare o usare
      un'altra epoca; Lato e Blocchi da correggere segnati come campi della modalità avanzata.
  - M4.10b3 (2026-12-09): gli avvisi di un lavoro finito che erano solo testo hanno un codice. Nei 13 tipi
    (`BakeResult`, `MergeResult`, `LoraMergeResult`, `MetadataResult`, `LoraExtractResult`, `ExtractCheck`,
    `LoraResizeResult`, `LoraResizeCheck`, `LoraConversionResult`, `PrecisionResult`, `PrefixResult`,
    `LoraRemapResult`, `SourceChoice`) il campo è `findings: tuple[Finding, ...]` e `warnings` è una proprietà
    con i soli messaggi, quindi la CLI stampa lo stesso testo e chi legge `warnings` non cambia. 22 codici nuovi
    (precisione 4, arrotondamento del bake, blocchi nuovi del merge, alpha incorporato, rimappatura 7, energia
    persa di merge/resize ed estrazione, moduli piccoli del resize, moduli identici dell'estrazione, metadati 4)
    con le loro schede in italiano e inglese. `FIX_PRECISION_LOSS` e `FIX_METADATA` restano: il rapporto JSON
    di compat-fix li scrive già, e cambiarli cambierebbe il formato del rapporto. Test: `test_result_findings.py`.
    - Revisione del 2026-12-09 (python-reviewer: nessun problema critico o grave, 2 medi, alcuni minori), corretti:
      la scheda dell'energia persa suggeriva concat anche a chi fa un resize; i test controllano ora i codici
      anche sui risultati veri (tipo tenuto, blocchi nuovi, alpha incorporato, timbro illeggibile, tag troppo
      lunghi, energia dell'estrazione); fp32 tiene "quasi" ogni valore (un file in F64 può perderne qualcuno);
      tolta "una parte minima" non detta dal core; italiano più scorrevole; docstring aggiornate.
  - M4.10b4 (2026-12-09): gli avvisi arrivano alla GUI con la loro scheda. `--events` ha un evento nuovo
    `finding` (`level`, `code`, `reliability`, `message`), inviato da `cli_op_report.announce` dove la CLI stampa
    un avviso (merge, bake, merge e resize di LoRA, estrazione, conversione, rimappatura, correggi conflitto,
    anteprime con merge temporaneo); la riga di testo resta uguale. Il figlio non ripete la stessa coppia (codice,
    messaggio); `jobs/events.FindingEvent` la convalida (codice `[a-z0-9_]`, messaggio pulito) e la coda la tiene in
    `JobSnapshot.findings` (al massimo 200, senza doppioni). `viewmodel/finding_rows.py` fa le righe ("Avviso
    [certo]: ...", chiave della scheda; un codice che questa versione non conosce non ha scheda) e
    `ui/widgets/finding_list.py` (`FindingList`) le mostra con un "?" che apre la scheda. La lista è nelle 8 pagine
    dei lavori (Merge, Bake LoRA, Merge LoRA, Estrai LoRA, Resize, Converti, Correggi conflitto, Anteprima: si
    svuota a ogni nuovo lavoro) e nelle pagine Analisi (solo LoRA: checkpoint e confronto non hanno finding) e
    Compatibilità (LoRA ed epoche). Test: `test_finding_events.py`, `test_viewmodel_finding_rows.py`,
    `tests/e2e/test_finding_list.py` e un caso in più nei test e2e di Bake, Converti, Analisi e Compatibilità.
    - Revisione del 2026-12-09 (python-reviewer: nessun problema critico o grave, 2 medi, alcuni minori). Corretti:
      le righe vecchie della lista si nascondono subito invece di restare visibili finché Qt non le cancella; l'Anteprima
      svuota anche la lista quando cambia modalità o riceve le impostazioni di un'immagine; ogni "?" ha come descrizione accessibile il testo della sua
      riga. Lasciati, con motivo: estrazione e resize annunciano due insiemi diversi (gli avvisi in più del controllo
      e quelli del rapporto), non un doppione; `RELIABILITY_LABELS` resta in `cli_op_format` (senza Qt, già usato
      dalla pagina Compatibilità); l'insieme dei doppioni nel figlio non ha un tetto perché lo scrive solo il figlio.
  - M4.10c1 (2026-12-09): ogni errore dell'app ha un gruppo spiegato da una scheda. Le classi di errore sono circa
    200 (non le 67 stimate in M4.10a). `guide/error_groups.py` dà a ogni sottoclasse di `AnimaMergerError` il
    gruppo della classe più specifica nominata nella tabella (per nome, `modulo.Classe`, così la guida non importa
    il core né le pagine); una sottoclasse nuova prende il gruppo del genitore. 21 gruppi (file illeggibile, file
    cambiato o danneggiato, non Anima, formato della LoRA, file che non vanno insieme, rimappatura, pesi per
    blocco, merge, bake, merge e resize di LoRA, estrazione, compatibilità, mappa dei blocchi, correggi conflitto,
    precisione, ricetta, scrittura, controlli di sicurezza, anteprima, installazione e impostazioni, Libreria e
    Storico): rispetto ai 19 approvati, "file che non vanno insieme" e "mappa dei blocchi" sono a parte. Senza
    scheda (`NO_CARD`): gli errori dei moduli, detti sotto il campo; quelli interni dell'app (guida, i18n, lavori,
    campi); la mappa di calore, il cui motivo è detto al posto della mappa. Schede `errors.error.<gruppo>` in
    italiano e inglese. Test: `test_error_groups.py` (ogni classe ha un gruppo o è senza scheda, ogni nome è una
    classe vera, ogni gruppo ha la sua scheda) e le etichette in `test_guide_drift.py`.
    - Revisione del 2026-12-09 (python-reviewer: nessun problema critico, 1 grave, alcuni medi e minori), corretti:
      la scheda della scrittura diceva che non si pubblica nulla, ma `PublishedSyncError` arriva a file già
      pubblicato (ora lo dice, con il consiglio di controllare il file); "non viene scritto nulla" diventa "nessun
      file di uscita viene pubblicato", perché alcuni errori arrivano a scrittura iniziata; il `.partial` del file
      danneggiato solo se c'era una scrittura; Libreria e Storico: l'errore non cambia né cancella i file dei
      modelli; installazione da Runtime e modelli; Amount e Directions con le etichette della GUI. `group_of(classe)`
      accanto a `error_group(errore)`; il test salta i moduli per segmento del nome e controlla con `ast` le classi
      di `ui/` e `runtime_scripts/` (così `WorkerClosed`, a finestra che si chiude, è tra quelle senza scheda).
  - M4.10c2 (2026-12-09): l'errore arriva alla GUI con la scheda del suo gruppo. `print_error(testo, error=exc)`
    manda in `--events` un evento nuovo `error` (`group`, `message`) quando l'errore ha un gruppo; il testo stampato
    non cambia. Tutte le chiamate dentro un `except ... as` passano l'eccezione (15 punti, controllati da un test
    con `ast`). `jobs/events.ErrorEvent` (gruppo `[a-z0-9-]`, messaggio pulito), `JobSnapshot.errors` (al massimo
    20, senza doppioni). `finding_rows`: `rows_of_job` (avvisi, poi errori), `rows_of_error` per gli errori letti
    dentro l'app ("Errore: ..." con la scheda; nessuna riga per gli errori senza scheda). La lista degli avvisi
    mostra l'errore nelle 8 pagine dei lavori, in Analisi e Compatibilità e quando una ricetta non si carica
    (`RecipeSession.failed`); Libreria e Storico hanno un "?" accanto alla riga dei messaggi, visibile solo con un
    errore (scheda Libreria e Storico). Test: `test_error_events.py`, `test_viewmodel_finding_rows.py`, e2e in
    `test_finding_list.py`, Merge, Libreria e Storico.
    - Revisione del 2026-12-09 (python-reviewer: nessun problema critico o grave, 3 medi, 3 minori), corretti: la riga
      d'errore di una ricetta si toglie quando se ne carica un'altra; il "?" della Libreria segue sia la riga di
      stato (lettura fallita) sia quella dei messaggi, e sparisce dopo una lettura riuscita; gli errori tenuti come
      testo hanno il loro gruppo con `print_error(testo, group=...)`: spazio su disco ("scrittura"), problemi dei
      piani di anteprima e griglie ("anteprima"), file rifiutato dall'analisi ("non Anima"); il test con `ast` vale
      anche per `except X:` senza nome e controlla che ogni gruppo dato per nome esista; test più stretti.
      Lasciato: il messaggio di `ErrorEvent` non ha un `max_length` suo, perché `clean_line` già ne limita la
      lunghezza. Dopo la suite completa: `cli.py` importa `guide.error_groups` dentro `print_error`, perché il
      pacchetto `guide` carica pydantic e leggere la riga di comando non deve caricarlo (11 test sugli import).
  - Dettaglio di M4.10d approvato il 2026-12-10: d1 riga della riga di comando nelle schede e schede riscritte
    con i campi della GUI; d2 schede di `inspect`, `blockmap`, `recipe`, `gui` (`PENDING_COMMANDS` vuoto); d3 temi
    `anima` e `app`, "?" nuovi in Impostazioni, Coda, pesi per blocco e scelta del modello; d4 rilettura delle voci
    coperte, spunta delle 91 voci, CODEMAPS. Decisioni: 1) "Riga di comando: `--opzione`" sotto il titolo, solo
    nelle schede delle opzioni; 2) le schede dei comandi senza pagina possono parlare della riga di comando; 3) "?"
    nuovi solo in quei quattro punti, nessuna finestra indice della guida per ora; 4) ordine d1-d4.
  - M4.10d1 (2026-12-10): `guide/command_line.py` (`command_line_of`, nomi letti dai parser veri) e la riga
    "Riga di comando: --method" (o "argomento PATH") sotto il titolo della scheda, anche nel testo copiato. 44
    schede per lingua che parlavano con le `--opzioni` (bake, blocks, compat, convert, explore, generate, grid,
    history, library, merge, remap) ora nominano i campi della pagina con le loro etichette; un test rifiuta le
    nostre opzioni nel testo delle schede dei comandi con una pagina (resta `--fp32-unet`, opzione di ComfyUI).
    Test: `test_guide_command_line.py`, `test_guide_coverage.py`, e2e in `test_help_card.py`.
    - Revisione del 2026-12-10 (python-reviewer: approvato, nessun problema critico o grave, 3 medi, 6 minori),
      corretti: `cli.command_parsers()` pubblico al posto di frugare nel parser dalla guida; due argomenti con la
      stessa chiave di scheda sono un errore, non una sovrascrittura; tolta un'eccezione del test per una scheda
      che non c'è ancora (arriva con d3); testi italiani più chiari (Riprendi spento, campi di ogni LoRA in Bake).
      Lasciati: un test che le etichette citate nelle schede esistano nella GUI (serve un elenco per scheda: da
      valutare in d4); "seme" nella pagina Merge e "Seed" nell'Anteprima seguono le etichette dei due campi.
  - M4.10d2 (2026-12-10): schede dei comandi senza pagina, in italiano e in inglese: `inspect` (5 argomenti e 6
    limiti: gruppi, colonne, alpha, che cosa non si legge, CSV, codici di uscita), `blockmap` (5 argomenti e 12
    limiti: riepilogo, file delle etichette e sua riga, unità, statistiche, tabelle, info.json, file senza mappa,
    generazione, rank e memoria, che cosa la mappa non dice, errori e codici), `recipe` (il file e che cosa dice una
    ricetta), `gui` (aprire l'app). `PENDING_COMMANDS` è vuoto: ogni argomento di ogni comando ha la sua scheda.
    - Revisione del 2026-12-10 (python-reviewer: nessun problema critico o grave, 5 medi, 6 minori; i fatti
      controllati sul codice), corretti: rank delle LoRA normali «di solito da 4 a 256» (non il massimo della
      nostra raccolta) e, in blockmap, file così tra i saltati con codice 0; apostrofo (') al posto di «quote» in
      inglese; variante con Semantic Connector nei gruppi di inspect; limiti del file delle etichette (percorsi
      assoluti, cartella una volta sola, 10.000 righe, circa 1 MB, nota di 200 caratteri); italiano più chiaro.
      Tolta una frase non verificata («le pagine accettano solo i gruppi utilizzabili»).
  - M4.10d3 (2026-12-10): i temi `anima` (5 schede: metadati, generazioni, blocchi e parti fisse, parti tenute
    sempre, Semantic Connector) e `app` (7 schede: il "?", Semplice/Avanzata, Coda, scheda grafica, file delle
    impostazioni, lingua, `--events`), in italiano e in inglese, con l'etichetta dell'affermazione più debole.
    Nuovi "?": Impostazioni (cartella dati, scheda grafica, lingua, file delle impostazioni accanto a Salva e
    Ricarica), Coda, accanto ad "Advanced mode" (`MainWindow.modes_help`), sotto ogni scelta del modello
    (generazioni) e nei pesi per blocco (blocchi e parti). `ModelPicker`, `BlockWeightsWidget` e `QueuePage`
    hanno un argomento `language` (di base `current_language`, come la finestra). Fatti controllati sul codice:
    `llm_adapter` si unisce con la sua casella e non viene mai tolto, `pos_embedder` si copia dal modello A (non
    «copiati entrambi», come diceva una prima stesura); la finestra delle schede non ha un pulsante Copia.
    Test: `tests/e2e/test_topic_help_buttons.py`.
    - Revisione del 2026-12-10 (python-reviewer: nessun problema critico, 1 grave, 3 medi, 2 minori; fatti
      controllati sul codice), corretti: i pesi per blocco non hanno caselle adaLN, quindi la scheda dei blocchi
      dice che un fattore adaLN su una LoRA senza moduli adaLN non cambia nulla e il controllo lo segnala
      (`LORA_WITHOUT_ADALN`); «ogni checkpoint» (non «ogni file») tiene llm_adapter, e che ComfyUI riconosca Anima
      da quelle chiavi diventa probabile (nessuna fonte nel codice), quindi la scheda è probabile; Copia comando
      non c'è nemmeno su Windows; la lingua delle schede cambia dal prossimo avvio; il test non usa più un membro
      privato.
  - Controllo delle 91 voci (2026-12-10, un agente in sola lettura): 36 coperte, 55 con fatti mancanti, 2 schede
    sbagliate. M4.10d4 diviso in d4a (correzioni ed errori di lettura e scrittura), d4b (installazione, cartella
    dati, setup, modelli), d4c (anteprime), d4d (il resto, codici di uscita, spunta delle 91 voci). Il test che le
    etichette della GUI citate nelle schede esistano non si fa: le schede nominano i campi nel testo, senza un
    segno che un test possa riconoscere.
  - M4.10d4a (2026-12-10): corrette `extract.tuned` (i moduli grandi usano una SVD veloce e casuale che può tenere
    un po' meno della migliore: circa il 90% sul puro rumore)
    e `grid.limit.modes` (Blocchi ed Esplora esistono). Aggiunti alle schede degli errori: cause e rimedi dei file
    illeggibili e i limiti del lettore (16 MiB di intestazione, 200.000 tensori, 8 dimensioni; un checkpoint a 28
    blocchi ha 685 tensori), i rimedi del riconoscimento (prefissi mescolati, file incompleto, x_embedder), delle
    LoRA (formati mescolati, alpha), dei tensori (tipo non di peso, dimensione oltre il limite, memoria), e della
    scrittura (nome oltre 255 byte o entro 25, file temporaneo sostituito).
    - Revisione del 2026-12-10 (code-reviewer: 1 grave, 2 medi, 4 minori; fatti controllati sul codice), corretti:
      Blocchi riduce una LoRA un gruppo di blocchi alla volta, non «una LoRA o un modello»; per un alpha
      danneggiato (il tensore, non i metadati) il rimedio è riscaricare o salvare di nuovo; tolto il 94% (misurato
      su un solo modulo); il limite di un tensore è 256 MiB; «troncato» vale per l'intestazione (un file troncato
      nei dati va nella scheda dei file cambiati); tolte due frasi più forti del codice.
  - M4.10d4b (2026-12-10): nuove schede `setup.limit.data-folder` (posizione per sistema, sottocartelle e quali si
    cancellano, come spostarla, percorsi completi e radice rifiutata, file delle impostazioni collegato, macOS,
    errori JSON con riga e colonna), `setup.limit.install` (che cosa si installa, requisiti, ripresa, marcatori,
    che cosa si rifà, perché il controllo della scheda fallisce), `setup.limit.safety` (proprietario, scrittura da
    altri e NTFS/exFAT, collegamenti, controllo a ogni avvio, condivisione di rete, lock, variabili ignorate, log,
    Ctrl+C), `setup.limit.computer` (Python 3.12, 12 GB liberi, NVIDIA e 6 GB, circa 7 minuti, Windows e macOS
    non provati) e `models.limit.states` (i quattro stati e che cosa fare, con i nomi dei pulsanti; un "?" accanto
    ai modelli collegati nelle Impostazioni). `models.limit.download` dice anche: file sbagliato cancellato, file
    con quel nome mai sostituito, identità del sito, impostazioni non salvate, Windows.
    - Revisione del 2026-12-10 (code-reviewer: nessun grave, 2 medi, 5 minori; fatti controllati sul codice),
      corretti: una cartella scrivibile da altri è rifiutata sui file system con i permessi e solo avvisata su
      NTFS/exFAT o tipo sconosciuto; spostare la cartella dati è probabile, non provato (se le anteprime non
      partono, cancellare venv), quindi la scheda è probabile; riga e colonna del JSON solo nell'app, non nel
      launcher; cancellato solo il file scaricato con SHA-256 sbagliato; un marcatore rifà il passo e ciò che ne
      dipende; strumenti segnalati solo quando servono; nessun lock su Windows.
  - M4.10d4c (2026-12-10), anteprime (voci M3.5a-M3.8c e la parte LLLite di M2.10): nuove schede
    `generate.limit.memory` (profili standard, block_swap, low_vram, nuovo tentativo più leggero, RAM non
    provata, stime 28/40/52), `generate.limit.speed` (scheda mancante, 85-152 s su RTX 3060),
    `generate.limit.metadata` (solo nomi dei file, SHA-256), `generate.limit.exit-codes` (codici, Ctrl+C,
    prompt con il trattino), `grid.limit.memory` (profilo per l'immagine più pesante, rifatte solo le
    mancanti) e `grid.limit.exit-codes` (grid, blocks ed explore, coda). Completate: `generate.model`
    (.safetensors minuscolo, nomi divisi), `generate.merge` (RAM, uguale al file salvato, PNG), `generate.out`
    (-2, -3, NOME.png.partial), `grid.x` (valori ripetuti), `grid.out` (exFAT), `grid.queue` (formato del file),
    `grid.limit.sheet` (sheet.jpg non nostro), `grid.scale-blocks` (limiti e rifiuti), `blocks.limit.*`
    (nessuna immagine invariata, stessa LoRA, quote, spostamenti, soglia 0,05, differenze x4, file non nostri) e
    `anima.limit.generations` (ControlNet LLLite). I codici d'uscita di generate e grid passano qui da d4d.
    - Revisione del 2026-12-10 (code-reviewer: nessun grave, 2 medi, 4 minori; fatti controllati sul codice),
      corretti: i tempi erano diversi nell'aiuto di `generate` (75-110 s, misura vecchia senza impronte) e nella
      scheda; ora entrambi dicono 85-152 s con le impronte, il più lento con Anima-2.9B; "passi" e non "step"
      in italiano; il nome da modello diviso è rifiutato solo per il primo modello di un merge temporaneo;
      SHA-256 nel JSON salvo impronte saltate; i latenti, non le immagini, aspettano nella RAM; lora_up spiegato.
  - M4.10d4d1 (2026-12-10), pagine, pesi, mappa del calore, merge, bake e precisione (voci M4.4a-c, M4.3a-b, M0.4
    prefissi, M0.5 alpha, M2.2, M1.8a-b, M1.5 pesi, M1.4 precisione): nuova scheda `app.limit.recipe` (Carica la
    ricetta: nomi dei file, ricerca per nome, SHA-256 confrontato in secondo piano anche nel Merge, pesi come
    testo, generazione della LoRA solo se non stimata, errori) con il suo "?" accanto al pulsante in Merge, Bake,
    Merge LoRA, Ridimensiona, Estrai e Correggi conflitto. Completate: `app.limit.modes` (nota dei valori
    nascosti), `anima.limit.blocks` (testo non valido, Copia/Incolla/file, pesi neutri al cambio di modello),
    `convert.limit.operation` (niente Controlla e ricetta, "già rimappata", Fatta per), `convert.prefix` (un
    prefisso per file), `convert.precision` (cifre di fp32, bf16, fp16, fp8), `bake.lora` (non si toglie, quando
    conviene, forza negativa: ora da verificare), `bake.strength` (tensore alpha, anche 0), `bake.precision`
    (12% su blb, fp32), `bake.limit.lora-list` (file del text encoder), `merge.check` (spazio su disco, pulsanti
    spenti), `merge.limit.no-preset` (Usa invece un preset), `merge.out` (metadati di A, 20 s di impronte),
    `merge.low` (basso sopra alto), i due metodi coseno (blocco a 0), `merge.weights` (limite sul prodotto,
    0,1,0,1, llm_adapter) e `analyze.heatmap` (colori, ··, caratteri, NO_COLOR, COLUMNS). La voce di M4.4a
    diceva che il Merge non confronta gli hash della ricetta: ora li confronta, come le altre pagine.
    - Revisione del 2026-12-10 (code-reviewer: nessun grave, 2 medi, 4 minori; fatti controllati sul codice),
      corretti: il confronto delle epoche disegna una sua mappa nella pagina Compatibilità (solo il terminale
      non la ha); 7945 valori su 2,09 miliardi sono lo 0,0004%, non meno dello 0,0001% (corretta anche la voce
      M1.4); puntini di sospensione invece di "..."; "più chiaro è più grande" solo nelle mappe di una misura;
      il seme casuale della ricetta c'è solo nel Merge; i 20 s di impronte dipendono dal disco; "incorporata"
      come nel resto della scheda.
  - M4.10d4d2 (2026-12-10), LoRA, analisi, compatibilità, epoche e codici d'uscita (voci M2.2-M2.10): nuove schede
    `<comando>.limit.exit-codes` per merge, bake, lora-merge, lora-resize, extract, compat e compat-fix (codici,
    Ctrl+C, 141, tabella o JSON non scritti; per merge le opzioni per intero) ed `extract.limit.result` (5 blocchi più
    e meno cambiati, circa 2 minuti e meno di 1 GB). Completate: `lora-merge.mode` (concat come caricarle insieme, 5
    moduli con meno energia, due LoRA dello stesso soggetto), `lora-merge.strength` (oltre il float32),
    `lora-resize.rank-method` (sv_fro 0,95 può cambiare l'aspetto), `extract.rank` (rank pieno e bake, ricetta del
    metodo fisso), `extract.csv`, `analyze.file` (rank effettivo per gruppo, moduli nulli, trigger, LoHa/LoKr, text
    encoder), `compat.limit.suggestions` (soglie, forza contro direzione, 40%, il rimedio sulla seconda LoRA e
    quando non è proposto), `compat.heatmap` (+ - . nel terminale), `compat.limit.epochs-result` (>0.9999, soglie
    dei segnali e delle candidate, forza equivalente), `compat.limit.epochs-files` (file non regolare, moduli non
    misurabili, ora probabile), `compat-fix.fix` (rank oltre 1024, fp16), `compat-fix.amount` (sovraccarico dello
    stesso soggetto), `bake.lora` (incorporato contro caricato, trigger) e `bake.precision` (fp32 uguale al bit).
    Con questa parte tutte le 91 voci di "Spiegazioni per l'utente" hanno il loro testo e sono spuntate; CODEMAPS
    aggiornati.
    - Revisione del 2026-12-10 (code-reviewer: nessun grave, 2 medi, 3 minori; fatti controllati sul codice e
      sull'aiuto; a campione 15 voci spuntate, tutte coperte), corretti: nel terminale il . della coppia peggiore
      sta nella colonna del semaforo, non nella barra; `extract.rank` passa a probabile (bf16 misurato su una
      coppia); le opzioni per intero valgono per ogni comando; "andato in divergenza"; fp32 uguale al bit è certo
      per i file confrontati, che i programmi carichino in bf16 è probabile.
  - M4.10e dettaglio approvato il 2026-12-10: e1 giro di tutte le pagine (14 pagine, due lingue, Semplice e
    Avanzata, modi interni), e2 buchi trovati da e1 (anche nello stesso commit), e3 passaggi tra pagine mancanti
    (Libreria Invia a, Storico carica la ricetta, rimandi alle Impostazioni, Compatibilità -> Correggi conflitto ->
    ricontrolla -> Anteprima). Decisioni: opzioni solo da terminale in un elenco nel test con il motivo; testi non
    tradotti confrontati con il catalogo; il giro resta nella suite normale.
  - M4.10e1 (2026-12-10): `tests/e2e/test_every_page.py`. Per ogni pagina, in inglese e italiano, Semplice e
    Avanzata: ogni "?" nomina una scheda della lingua; ogni scheda di opzione dei comandi della pagina ha un "?" con
    la stessa chiave esatta, letta anche negli altri modi interni (Anteprima: Griglia, Blocchi, Esplora; Analisi:
    due checkpoint; Converti: rimappa), tranne `NOT_ON_PAGE` (22 opzioni, ognuna con il motivo: `compat.all-pairs`,
    i sette campi del merge temporaneo dati nella pagina Merge, per generate e per grid, le tre di explore che estrae i
    pesi, `grid.queue`, `setup.check`, `setup.reinstall-app`, `models.action`); in italiano nessun testo di
    etichette, pulsanti, gruppi, suggerimenti, testi grigi dei campi vuoti e voci delle caselle a tendina è ancora
    la frase inglese di una voce tradotta del catalogo (una voce che mostra il proprio valore, come `all` dei
    metadati, è un valore). Stesso controllo sulla finestra Runtime e modelli. A ogni elenco di LoRA si aggiunge una
    riga, perché i suoi "?" esistono solo con una riga. Il giro vede solo i "?" presenti con la pagina vuota: quelli
    che nascono con i dati (risultati, dettagli di Libreria e Storico, elenchi dei problemi) li controlla
    `tests/unit/test_ui_card_keys.py`, che legge con `ast` ogni chiave scritta nel codice di `ui/` e vuole una scheda
    per ognuna (le chiavi composte a runtime con f-string restano fuori). Verificato che il giro fallisce togliendo
    un'eccezione o mettendo un testo inglese.
    Buchi trovati e corretti (e2 nello stesso commit): con il controllo esatto delle chiavi, i "?" dei campi comuni
    dell'Anteprima aprivano sempre la scheda di generate anche in Griglia, Blocchi ed Esplora; ora seguono il modo
    (`ui/widgets/help_follow.py`: la scheda dello stesso campo del comando del modo, se esiste, altrimenti quella di
    generate; `HelpButton.base_key`). Il "?" di Salva JSON/CSV dell'Analisi apriva la scheda di analyze anche nel
    confronto; ora segue il modo (`SaveBar.set_help_keys`). Revisione: nessun HIGH; controllo per chiave esatta
    invece che per nome, `ast` per i "?" con dati, suggerimenti e testi grigi nel controllo delle traduzioni.
    Seconda revisione: nessun HIGH o MEDIUM; aggiunti i test della riga di LoRA aggiunta dopo il cambio di modo e del
    ritorno all'Immagine, e le stringhe che finiscono con un'estensione di file escluse dal controllo delle chiavi.
    Punto aperto: le schede di grid, blocks ed explore per passi, CFG, seed, misure, sampler e flow shift dicono
    "come nel modo Immagine" senza ripetere intervallo e valore vuoto, che restano nella scheda di generate.
  - M4.10e3 (2026-12-10): `tests/e2e/test_journeys.py`. Prima di scrivere ho cercato i passaggi tra pagine già
    provati: Libreria -> Anteprima, Analisi e Compatibilità (`test_library_actions.py`; Invia a non va a Bake né a
    Merge LoRA, come diceva il dettaglio), Storico -> Merge (`test_history_again.py`), i rimandi alle Impostazioni
    (`test_images_folder.py`, `test_library_page.py`), ogni singolo passo tra Compatibilità, Correggi conflitto e
    Anteprima (`test_compat_fix_page.py`, `test_preview_handoff.py`) hanno già il loro test. Mancavano: lo Storico
    che carica il modello nella pagina di bake, lora-merge, lora-resize, extract e compat-fix (un test per pagina),
    e il percorso intero Compatibilità -> Correggi conflitto -> Avvia -> Ricontrolla la coppia -> Compatibilità ->
    Usa nell'anteprima, con i file giusti a ogni passo (il file scritto, il nuovo controllo fatto sulla coppia nuova,
    l'ordine delle righe, il modo Immagine) e la pagina Correggi conflitto com'era alla fine. Nel test dello Storico
    la lettura della ricetta della pagina è sostituita (ogni pagina ha i suoi test di Carica la ricetta): si prova
    solo la strada dallo Storico alla pagina giusta. Anche Esplora -> Merge ha già i suoi test
    (`test_preview_explore.py`). Il fuoco sul campo delle Impostazioni dopo un rimando non è provato (offscreen il
    fuoco non è affidabile). Verificato che i test falliscono con un'attesa sbagliata. Revisione: nessun HIGH; il
    file scritto e il secondo controllo ora sono verificati, il secondo test era quasi banale ed è entrato nel primo.
  - M4.10f dettaglio approvato il 2026-12-10: prove a schermo con modelli reali in quattro gruppi (f1 checkpoint,
    f2 LoRA, f3 Anteprima sulla scheda grafica, f4 Libreria, Storico, Coda, Impostazioni, Runtime e italiano), app
    avviata con `systemd-run --user --scope -p MemoryMax=10G -p MemorySwapMax=2G ./launcher.py` dopo
    `setup --reinstall-app`, uscite in `~/.cache/anima-merger-dev/m410f/`. I 52 blocchi
    restano per M5 (nota corretta il 2026-12-12: i file ci sono, in `~/Modelli/Anima/3.8B`). Un difetto si corregge subito in un commit a parte; le idee vanno nell'elenco sotto
    e si valutano in M4.10g.
  - M4.10f1 prova a schermo dell'utente il 2026-12-10 (RTX 3060, 15 GB di RAM, limite 10 GB): Merge di
    anima_baseV10 e anima_aestheticV11 (67 s), Bake di `@manara` in anima_baseV10 bf16 (48 s), Converti precisione
    di westernMixAnimaV30 da fp16 a bf16 (53 s), Analisi di un file e confronto tra due checkpoint con la mappa del
    calore: tutto a posto. In più un'immagine di anteprima da ciascuno dei due file scritti (87 e 86 s) e una con
    merge temporaneo (127 s). Rimappa su un checkpoint rifiutata con il motivo, come deve (nel dettaglio di f1
    l'avevo proposta per sbaglio: è solo per le LoRA). Il pulsante Avvia di Converti era spento per l'uscita vuota,
    e il motivo era scritto sotto i campi. Un difetto: il Merge aveva tutti i pesi a 1.0, proposti dalla pagina
    (preset flat con il Valore più alto vuoto, che vale 1; lo stesso con l'editor dei pesi per blocco, che partiva
    da global=1): con weighted_sum il file scritto era una copia di B, senza avviso. Il comando invece rifiuta
    weighted_sum, add_difference e slerp senza pesi ("un default silenzioso sarebbe un'ipotesi").
  - M4.10f1 correzione (2026-12-10): 1) avviso dei controlli del merge `merge_gives_a` / `merge_gives_b`
    (`core/merge_unchanged.py`): tutti i pesi 0 danno A invariato con ogni metodo (anche cosine e Model Stock,
    A + w * (risultato - A)), tutti 1 danno B invariato con weighted_sum o slerp; non con add_difference a 1 (un
    merge vero), con i metodi automatici a 1 (il loro risultato pieno) né quando A ha blocchi nuovi tenuti da A;
    schede `checks.warning.merge-gives-a/b` in inglese e italiano.
    2) L'editor dei pesi per blocco del Merge parte vuoto (`WeightsEdit.empty`, `may_be_empty`): finché non si
    scrivono i pesi la pagina dice "needs weights" e Avvia resta spento, come il comando; l'editor delle LoRA resta
    neutro a 1; nell'editor vuoto una nota dice che le caselle mostrano 1 solo come punto di partenza, e Copia e
    Salva rifiutano con una frase invece di copiare o scrivere un testo vuoto. 3) Sotto il preset flat una nota: conta solo il Valore più alto, vuoto vuol dire 1 e dà B invariato,
    scrivi per esempio 0.5.
    Revisione: nessun HIGH; applicati l'avviso A anche per i metodi automatici, niente avviso B con i blocchi
    tenuti da A, la nota dell'editor vuoto, Copia e Salva senza pesi, i test di un componente e di un gruppo con
    un altro peso.
  - M4.10f2 prova a schermo dell'utente il 2026-12-10, dopo la correzione 87eef96 e `setup --reinstall-app`
    (copia installata uguale al codice): esito positivo, nessun difetto. Merge LoRA di `@manara` e
    `frank_feazetta_test2` in concat (1 s) e in SVD a rank 320 (3 s), Ridimensiona di `f2_concat` con sv_fro
    0.95 (3 s), Estrai da `anima_baseV10` e `f1_bake` (166 s), Compatibilità, e un'immagine dell'anteprima con
    `anima_baseV10` e la LoRA estratta (101 s). Le uscite sono di nuovo finite nella cartella di una LoRA
    (`@fank_frazetta2`): conferma l'idea 3 qui sotto; spostate in `~/.cache/anima-merger-dev/m410f/`.
  - M4.10f, decisione 4 (prima di f3): le schede di Griglia, Blocchi ed Esplora per prompt, negativo,
    larghezza, altezza, passi, CFG, seed, sampler e flow shift ripetono intervalli e valori vuoti della scheda
    del modo Immagine (stesso modello `ImageSettings` in `preview/request.py` per i quattro comandi), più
    "uguale in ogni immagine" del modo; prima dicevano solo "come nel modo Immagine".
  - M4.10f3 prova a schermo dell'utente il 2026-12-11, dopo `setup --reinstall-app` su 47bce7c: esito
    positivo, nessun difetto dell'app; tutti i lavori finiti, uscite nella cartella delle immagini. Immagine con
    `anima_baseV10` e `@manara` a forza 1 (104 s); merge temporaneo `anima_baseV10` + `westernMixAnimaV30`
    (weighted_sum, flat, Valore alto 0.5) dal pulsante "Prova nell'Anteprima" del Merge (119 s), con l'avviso
    "B invariato" visto lasciando vuoto il Valore alto; griglia 2x2 sul merge (CFG 5/7 x seed 1/2, 293 s);
    Blocchi con `@manara` (4 gruppi, valore 0, 382 s); Esplora con 3 tentativi su un merge
    `anima_malestyle_base` + `anima_baseV10` (311 s); tre immagini su `Anima-2.9B-preview-v1` (40 blocchi,
    110-117 s ciascuna). Profilo di memoria standard senza ripieghi nella riproduzione da terminale (lo Storico
    non lo registra).
    Le immagini del 2.9B con il prompt "oil paint ... dark fantasy oil painting ..." hanno il soggetto in un
    piccolo quadro al centro e il resto nero. Riprodotto da terminale con lo stesso seed e con euler a CFG 4;
    invariato anche calcolando il RoPE in float32 come ComfyUI (prova temporanea, codice non cambiato); il file
    ha le chiavi del 2B a 40 blocchi più i buffer `pos_embedder.*` con gli stessi valori di quelli calcolati. Con
    un prompt luminoso (campo di fiori, cielo) il 2.9B dà un'immagine piena. L'utente ha visto lo stesso
    risultato in Krita sul 2.9B con quel prompt, anche con seed casuali e senza pre-prompt né tag di stile o
    qualità: è un comportamento del modello 2.9B preview con quel prompt, non dell'app (probabile).
  - M4.10f4 prova a schermo dell'utente il 2026-12-11 (stessa installazione di f3, cambiati solo documenti):
    esito positivo, nessun difetto. Libreria (scansione, dettaglio, Prova nell'Anteprima, Invia a), Storico
    (carica nella pagina, riprendi, immagine nell'Anteprima), Impostazioni, finestra Runtime e modelli e un giro
    in italiano con i "?" a campione: tutto a posto. Coda non riprovata: i lavori brevi finiscono prima di poterne
    annullare uno, ed era già stata provata dall'utente in prove precedenti. Le cartelle dati e immagini cambiate per errore nelle
    Impostazioni sono state rimesse ai valori predefiniti (campi `null` in `settings.json`; nessun file era stato
    scritto nella cartella scelta per errore). In più: rimappatura in Converti di `frank_feazetta_test2` da 28 a
    40 blocchi (0,4 s) e quattro immagini su `Anima-2.9B-preview-v1` con la LoRA rimappata, da sola e con
    `Karen2-000006_remap40` (108-122 s ciascuna): risultato ottimo secondo l'utente; conferma sulle immagini
    l'ipotesi "probabile" che una LoRA di 28 blocchi rimappata funzioni sul 2.9B, già vista in Krita in M1.
  - M4.10g dettaglio approvato il 2026-12-11: g1 la voce di un test nello Storico vero; g2 le idee 1-4 ora (la
    cartella di uscita fissa delle Impostazioni, "Invia a: Rimappa" della Libreria e i 52 blocchi vanno in M5);
    g3 criterio di uscita, milestones, CODEMAPS e `CLAUDE.md`; g4 revisione finale del ramo e controlli; g5 push
    e merge in `main` con una pull request su GitHub.
  - M4.10g1 (2026-12-11): la voce più vecchia dello Storico era un `blockmap` di
    `test_the_progress_line_is_cleared_on_error_and_on_ctrl_c`, scritto il 2026-12-04 alle 19:20 mentre si
    sviluppava M4.9a; lo stesso commit (d4eaec0, 22:28) ha aggiunto `scratch_data_dir` in `tests/conftest.py`, che
    manda la cartella dati di ogni test in una cartella temporanea senza monkeypatch (il `monkeypatch.undo()` di quel
    test non la toglie). I 12 test che tolgono la variabile mettono HOME e XDG in cartelle temporanee o usano
    percorsi espliciti; gli E2E hanno `isolated_environment`. Nessuna correzione al codice: voce tolta dallo
    Storico (copia di prima in `~/.cache/anima-merger-dev/history-before-g1.jsonl`).
  - M4.10g2 idea 1 (2026-12-11): accanto ai pulsanti di ogni pagina che ne ha (Merge, Bake, Merge LoRA,
    Ridimensiona, Estrai, Correggi conflitto, Converti, Anteprima, Compatibilità, Analisi) una riga dice perché sono
    spenti: "Prima sistema N cose, elencate qui sopra" quando sono i problemi del modulo, altrimenti il motivo
    della pagina com'è (un file o una ricetta in lettura, il modulo in controllo), "Un lavoro di questa pagina è
    in corso" con un lavoro della pagina; nascosta quando i pulsanti si possono usare. Testo da
    `viewmodel/run_status.py` (senza Qt), etichetta `ui/widgets/run_status.py` (va a capo: un motivo lungo non
    allarga la finestra), `FormGate.problems_behind` conta i problemi solo quando sono loro il motivo. In
    Compatibilità e Analisi la riga si nasconde mentre un controllo gira (lo dice la barra di avanzamento). In
    Correggi conflitto la riga dice il motivo di Avvia: Controlla può restare acceso quando manca solo il file
    JSON. Scheda `merge.check` aggiornata. Revisione: nessun HIGH rimasto (applicati a capo, riga nascosta durante
    un controllo, test di `problems_behind`, dello stato occupato e di un altro motivo).
  - M4.10g2 idea 2 (2026-12-11): in Converti l'elenco "Non disponibile per questo file" non è più sempre aperto:
    una riga dice "N scelte non sono disponibili per questo file" e il pulsante "Mostra perché" / "Nascondi" apre
    l'elenco di prima con i motivi (chiuso all'inizio; resta aperto per il file seguente; i motivi restano anche
    nei suggerimenti delle voci spente). Quello che blocca Avvia resta nell'elenco sopra i pulsanti e nella riga
    dell'idea 1. Elenco e conteggio da `viewmodel/convert_unavailable.py` (senza Qt: il numero è la lunghezza
    dell'elenco, non è ricontato dal testo); nome accessibile fisso del pulsante. Scheda `convert.file`
    aggiornata. Revisione: nessun HIGH; applicati elenco in viewmodel, nome accessibile, test del cambio di modo,
    del pulsante senza scelte spente e del file tolto.
  - M4.10g2 idea 3 (2026-12-12): con il campo di uscita vuoto, Sfoglia passava una cartella vuota e la finestra
    di sistema apriva l'ultima che ricordava (in f1 un checkpoint è finito tra le LoRA). Ora si apre nella
    cartella del file d'ingresso dello stesso tipo dell'uscita: modello A (Merge), checkpoint (Bake), prima LoRA
    dell'elenco (Merge LoRA), LoRA da ridimensionare, LoRA da correggere (Correggi conflitto), file da convertire
    (Converti e Rimappa). Estrai (ingressi checkpoint, uscita LoRA) e Anteprima (cartella delle immagini) restano
    come prima. Con il campo già pieno si apre lì; senza file, o con la sua cartella sparita, resta l'ultima
    cartella della finestra. `viewmodel/path_text.browse_start` (anche `~` e una cartella come ingresso),
    `PathPicker.set_start_reference`; frase nelle sette schede `*.out`. Revisione: nessun HIGH, nessun rischio di
    scrittura (la cartella è solo proposta, i controlli dell'uscita restano); applicati `~` espanso una volta, la
    cartella come ingresso, i test dei casi limite e della prima riga vuota di Merge LoRA.
  - M4.10g2 idea 4 (2026-12-12): la rimappatura si leggeva solo nella tendina Operazione di Converti; la
    descrizione della pagina esisteva ma compariva solo nelle pagine segnaposto, cioè mai. Ora la voce della
    barra laterale si chiama "Converti e rimappa" (la chiave `convert` resta: impostazioni e Storico invariati),
    ogni voce della barra laterale ha come suggerimento la descrizione della sua pagina, e Converti la mostra
    sotto l'intestazione ("...rimappa una LoRA su una generazione più grande (per esempio da 28 a 40 blocchi, il
    2.9B)": solo verso l'alto, il core rifiuta il contrario). I testi che citavano "la pagina Converti" (tre
    messaggi del viewmodel, schede di guida en/it) seguono il nome nuovo; la scheda `convert.limit.operation`
    dice che la rimappatura si sceglie lì. Rilette le altre 13 descrizioni, mai mostrate finora: corretta quella
    di Compatibilità (la correzione si fa in Correggi conflitto). Revisione: nessun HIGH; applicati "per esempio"
    (il core arriva anche a 52 blocchi), la voce costruita prima di aggiungerla, il test in italiano.
  - Idee da valutare in M4.10g (dalle prove a schermo; tutte fatte in M4.10g2, commit b6f1481, 0245495, 7d17197,
    5dad3a4):
    1. Il motivo per cui Avvia è spento ("Prima di poter avviare") sta sotto i campi, lontano dal pulsante: un
       utente può non collegarli (f1, Converti).
    2. L'elenco "Non disponibile per questo file" di Converti è lungo e sempre visibile anche quando la scelta
       fatta è valida: potrebbe restare nei suggerimenti delle voci spente o ridursi a una riga (f1).
    3. La finestra Sfoglia dell'uscita si apre nell'ultima cartella usata, che nel Bake era quella della LoRA:
       l'uscita è finita tra le LoRA (un checkpoint lì disturba la Libreria e i test di integrazione). Proporre
       la cartella del checkpoint, o una cartella di uscita fissa delle Impostazioni (f1, Bake).
    4. La rimappatura di una LoRA verso il 2.9B non si trova: sta in Converti, alla voce Operazione, e l'utente
       la cercava come pagina a sé. Nominarla meglio nella descrizione della pagina nel menu, o aggiungere
       "Invia a: Rimappa" nella Libreria per le LoRA di 28 blocchi (f4).
  - M4.10g3, chiusura di M4 (2026-12-12). Criterio di uscita verificato punto per punto:
    - tutte le operazioni utilizzabili dalla GUI con spiegazioni: 14 pagine e la finestra Runtime e modelli coprono 19
      dei 22 comandi; `inspect`, `blockmap` e `recipe` restano senza pagina (decisione 2 di M4.10) e hanno le loro
      schede, come `gui`, che apre la finestra; la ricetta si carica dalle pagine ("Carica ricetta"), quello che dice `inspect` compare quando si
      sceglie un file;
    - nessun parametro senza scheda: `PENDING_COMMANDS` vuoto da M4.10d2 (`test_guide_coverage.py`), un test "ogni
      pulsante ? ha la sua scheda" per pagina e il giro di tutte le pagine (`test_every_page.py`); 0 voci aperte su
      91 in "Spiegazioni per l'utente";
    - test E2E con pytest-qt: 852 test in 51 file di `tests/e2e`; suite completa con 12436 test passati e 64 saltati, copertura
      99,76%.
    - g1 (voce di un test nello Storico): scritta il 2026-12-04 prima dell'isolamento `scratch_data_dir` aggiunto lo
      stesso giorno; nessuna correzione al codice, voce tolta.
    - Passano a M5: i 52 blocchi nella GUI; una cartella di uscita fissa nelle Impostazioni (seconda metà
      dell'idea 3); "Invia a: Rimappa" nella Libreria (seconda metà dell'idea 4); la Coda con lavori brevi da provare
      a schermo (in f4 finivano prima di poterne annullare uno). Dopo la 0.1 resta la TUI.
    - Documenti: CODEMAPS con le mappe nuove della GUI (`gui.md`) e degli altri pacchetti (`app.md`); `CLAUDE.md` non
      descrive più GUI, guida e anteprime come pianificate.
  - M4.10g4, revisione finale del ramo (2026-12-12): quattro revisioni in sola lettura, una di sicurezza;
    niente di critico. Non letti per intero:
    `widgets/lora_list.py`, `compat_fields.py`, `analysis_fields.py`, `runtime_scripts/`. Corretti otto difetti, ognuno
    con un test che prima falliva o con una riproduzione:
    - "Mostra la ricetta" si apriva una volta sola: la finestra chiusa veniva eliminata da Qt e la pagina la usava ancora;
    - Anteprima dimenticava tutto il modulo al riavvio se un campo superava i limiti di ciò che si ricorda (un prompt
      oltre 4000 caratteri): ora resta l'ultimo testo che ci stava;
    - una nota scritta da un altro programma durante `library scan` o `library import-labels` andava persa: ogni
      modifica di `library.json` tiene un blocco (`library.json.lock`, `core/file_lock.py`, lo stesso dello Storico) e la
      scansione si riporta sull'indice riletto appena prima di salvare;
    - "Rimuovi i lavori conclusi" premuto nell'istante in cui un lavoro finiva ne perdeva l'esito e la pagina restava occupata;
    - una tabella CSV già esistente spegneva anche Controlla in Ridimensiona ed Estrai, che non la scrive;
    - l'epoca scelta si perdeva rinominando insieme i file di un addestramento (`acl-000001` in `hero-000001`);
    - un seme di migliaia di cifre dava un errore non gestito;
    - nomi di file con tag HTML interpretati nelle domande di conferma e nei suggerimenti delle tabelle.
    Le altre segnalazioni, minori, passano a M5 (elenco lì).
  - M4.10g5 (2026-12-12): pull request #1 unita in `main` (commit di unione b308a6a). M4 chiusa.

## M5. Rifinitura e release 0.1 (Fase 5, circa 1-2 giorni)

- i18n italiano e inglese, preset, file recenti, packaging, `CHANGELOG.md`, licenza
  GPL-3.0-or-later (decisa il 2026-10-30) con `THIRD_PARTY_NOTICES.md` per le parti di terzi.
- Criterio di uscita: release 0.1 provata su modelli reali delle tre generazioni; mappa dei
  blocchi confermata o corretta con l'Effective Block Analyzer.
- Dalla chiusura di M4 (2026-12-12): i 52 blocchi nella GUI; una cartella di uscita fissa nelle Impostazioni;
  "Invia a: Rimappa" nella Libreria per le LoRA di 28 blocchi; la Coda con lavori brevi da provare a schermo.
- Dalla revisione finale di M4 (M4.10g4, 2026-12-12), priorità bassa, da riprodurre prima di correggere:
  - Storico: il dettaglio non si aggiorna dopo Riprendi; righe oltre il limite di lettura scritte ma poi illeggibili;
    argomenti accorciati nel diario offerti per Copia e Riprendi; ordine diverso dalla colonna Inizio.
  - Anteprima: la stessa LoRA in due righe, in modalità Blocchi, analizza sempre la prima; i pesi del merge temporaneo
    non controllati nel modulo; `size_format` sconosciuto nella memoria; titoli di griglia, blocchi ed esplorazione
    che nominano Riprendi quando non è offerto.
  - Finestra e lavori: processi forse ancora vivi se l'app è chiusa con SIGTERM o SIGHUP (non verificato); posizione,
    ultima pagina e modalità non salvate uscendo con Ctrl+C; righe di un lavoro tenute senza limite; timer fermo dopo
    un arresto scaduto; un numero di byte enorme nell'avanzamento (`human_size`).
  - Libreria: "Solo questo file" non mostra le parole dell'addestramento; "Look up" e Search entrambi "Cerca" in
    italiano; `import_labels` quadratico.
  - Converti non dice i motivi di "Fatta per"; la cartella delle epoche in Compatibilità avvia una lettura a ogni tasto.
- Dalla prova a schermo di M5b (utente, 2026-12-13): riorganizzare l'aspetto della pagina Libreria LoRA, al momento un
  po' disordinata (tabella a sinistra stretta, pannello a destra che scorre nei due sensi, "I tuoi dati" fuori vista). Si
  fa subito dopo M5c, come parte a sé, con un bozzetto da approvare prima.
- Richiesta dell'utente del 2026-12-13: le voci delle pagine nella barra a sinistra devono sembrare pulsanti; ora sono
  testo semplice. Da fare con il riordino della Libreria.
- Dalla prova a schermo di M5c (utente, 2026-12-16): nelle Impostazioni il riquadro "File recenti" con "Svuota i
  recenti" sta sotto il bordo della finestra (1100x700) e non si trova senza scorrere fino in fondo; la barra di
  scorrimento si nota poco. Da sistemare con il riordino della Libreria, ripensando la disposizione di tutta la pagina
  Impostazioni nello stesso bozzetto (decisione dell'utente).
- Limiti noti da correggere prima della release (priorità bassa, annotati il 2026-10-31):
  - M0.6: una LoHa/LoKr che tocca solo blocchi oltre il 27 risulta "non Anima" invece di
    "generazione non supportata" (`count_anima_modules` conta zero moduli perché quei blocchi
    non sono nel profilo a 28).
  - M0.6: un nome di file con byte non UTF-8 appare in due forme diverse, `\udcNN` nel terminale
    (`safe_text` in `cli_format.py`) e `\xNN` nel CSV (`csv_rows.py`): usare una sola forma.
- Piano approvato il 2026-12-12 (ramo `feat/m5-release`); dopo ogni parte ci si ferma:
  - M5a, 52 blocchi: prove reali dalla finestra con Anima-3.8B e v1.1 (`~/Modelli/Anima/3.8B`), avviso per le
    anteprime con v1.1, stime di memoria misurate;
  - M5b, cartella di uscita fissa nelle Impostazioni e "Invia a: Rimappa" nella Libreria;
  - M5c, file recenti e preset personali dei pesi;
  - M5d, difetti minori elencati sopra, prima riprodotti: d1 Storico e Libreria, d2 Anteprima, d3 finestra, lavori,
    Converti e Compatibilità, d4 i due limiti di M0.6 e i file non letti per intero in M4.10g4;
  - M5e, mappa dei blocchi con l'Effective Block Analyzer;
  - M5f, avvio dal menu, versioni fissate, README, `CHANGELOG.md`, licenze di terzi e dei dati dei manifest; la cartella
    `build/` locale lascia nell'app installata file non più usati (visto in a4: `history/journal_lock.py`, innocuo);
  - M5g, installazione da zero, Coda con lavori brevi, prove a 28, 40 e 52 blocchi, revisione, versione 0.1.0, PR.
  - Richiesta dell'utente del 2026-12-16 (serve alla distribuzione pubblica): licenza e crediti nell'interfaccia.
    Pianificata come M5r8, prima della prova a schermo r7 (approvata il 2026-12-16, decisioni 1-4):
    1) al primo avvio una finestra "Prima di cominciare" con Accetto ed Esci: avvertenze d'uso, non l'accettazione
    della GPL (la GPL-3.0, sezione 9, non chiede di essere accettata per usare il programma): software libero senza
    alcuna garanzia; i modelli Anima hanno una licenza propria da rispettare (termini verificati, non a memoria, con
    l'etichetta "da verificare"); contenuti scaricati da Civitai e immagini generate sotto la responsabilità di chi
    usa l'app, con il richiamo al limite per adulti. Accettazione salvata con la versione del testo: un testo nuovo
    la chiede di nuovo; Esci chiude senza toccare nulla;
    2) pulsante Informazioni in fondo alla barra a sinistra, sotto Impostazioni: finestra con le schede Informazioni
    (versione, autore, progetto), Licenza (testo completo da `LICENSE`) e Crediti;
    3) `THIRD_PARTY_NOTICES.md` completato con le librerie usate e le loro licenze ricavate dai pacchetti installati
    (Qt e PySide6 LGPL, PyTorch, NumPy, pydantic), il modello Anima, il codice di Anima LoRA Studio, Civitai;
    4) da terminale il comando `anima-merger license` con le stesse informazioni, senza richiesta di accettazione.
- Decisioni del 2026-12-12: 1) anteprime con il Semantic Connector (3.8B v1.1) bloccate con una spiegazione, supporto
  dopo la 0.1; 2) due cartelle di uscita facoltative, una per i checkpoint e una per le LoRA; 3) ultimi 10 file recenti
  per tipo, solo in locale, con un pulsante per svuotarli; 4) mappa dei blocchi con 6 LoRA (3 personaggi, 3 stili),
  2 prompt e 3 seed, circa 3 ore e mezza di GPU, e se i risultati non concordano l'etichetta resta "da verificare";
  5) distribuzione come cartella con uno script per il menu, niente AppImage, 0.1 provata solo su Linux con NVIDIA;
  6) repository privato fino alla 0.1.
- M5a, dettaglio approvato il 2026-12-12: a1 prova da terminale, a2 blocco delle anteprime con v1.1, a3 stime e testi,
  a4 prova a schermo dell'utente. Uscite in `~/.cache/anima-merger-dev/m5a/`.
  - a1 fatta il 2026-12-12 (RTX 3060, limite 10 GB di RAM, 832x1216, 30 passi, CFG 6,5, er_sde, seed 42, stesso
    prompt, profilo standard). Memoria video: picco letto da `nvidia-smi` meno il valore iniziale. RAM: picco del
    processo più grande (`time -v`) e del gruppo intero, che comprende la cache dei file:

    | Prova | Tempo | Video misurata / stimata (MiB) | RAM processo / gruppo / stimata (MiB) |
    |---|---|---|---|
    | 3.8B | 191 s | 7586 / 8089 | 4918 / 6895 / 7621 |
    | 3.8B + `@manara` rimappata a 52 | 167 s | 7602 / 8089 | 4929 / 8215 / 7621 |
    | base + `@manara` | 95 s | 4840 / 5133 | 4947 / 6311 / 4150 |

    Immagini coerenti anche senza l'adattatore Qwen3.5 e LoRA rimappata che agisce (una sola immagine per caso).
    Nessun errore di memoria, swap non usato. Da chiarire in a3: la RAM del processo non cresce con i blocchi e a 28
    blocchi supera la stima. Merge temporaneo a 52 blocchi e altri profili di memoria non misurati.
  - a2 fatta il 2026-12-12: le anteprime (Immagine, Griglia, Blocchi, Esplora; finestra e terminale) rifiutano un
    checkpoint con il Semantic Connector e dicono cosa fare. Un solo controllo, `preview/connector.py`, usato da
    `generate`, dall'asse dei modelli, da `preview/merge_build.py` (solo il modello A di un merge temporaneo) e, con
    `viewmodel/preview_connector.py`, dal modulo della pagina. Le altre operazioni non cambiano. Scheda nuova
    `generate.limit.connector`. Provato con `--check` sui file veri: v1.1 rifiutato, 3.8B + v1.1 come B accettato.
    Revisione: solo note minori; lasciata la seconda lettura dell'intestazione nel controllo del modulo (14 ms).
  - a3 fatta il 2026-12-12: RAM misurata come calo della memoria disponibile (`MemAvailable`), la stessa grandezza
    della stima. Profilo standard, 832x1216, 10 passi, limite 10 GB, una prova per caso:

    | Prova | Tempo | Calo massimo (MiB) | Calo durante il merge (MiB) | Stima prima / dopo (MiB) |
    |---|---|---|---|---|
    | 3.8B | 80 s | 3861 | - | 7621 / 4150 |
    | base | 62 s | 3839 | - | 4150 / 4150 |
    | 3.8B + 2.9B, merge temporaneo | 133 s | 3897 | 2413 | 9720 / 4150 |
    | base + aesthetic, merge temporaneo | 89 s | 3846 | 2356 | 5280 / 4150 |
    | 3.8B + 2.9B + base, `model_stock` | 144 s | 3757 | 2339 | 9720 / 4150 |

    Tutti checkpoint bf16 (fp16 e fp32 non provati). Il picco arriva nei primi 20 secondi, prima del modello (probabilmente il text encoder, dedotto dai tempi). Con il
    profilo standard la stima è quindi fissa; con `block_swap` e `low_vram`, e senza GPU, il modello resta in RAM: la
    stima cresce come prima con i blocchi e con il merge (mai misurata a 52 blocchi né con un merge). Etichetta dei 52
    blocchi "probabile" solo con il profilo standard. Il dubbio di a1 era un confronto tra grandezze diverse (memoria
    del processo contro calo della memoria disponibile). Schede `generate.model` (nota su Qwen3.5 4B, ora "probabile"),
    `generate.merge`, `generate.limit.memory` e aiuto del terminale aggiornati. Dalla revisione: in una griglia il
    merge non viene più indicato come causa quando la RAM manca per i latenti; lo script riceve anche la RAM senza GPU
    (`cpu_ram_mib`), usata se `nvidia-smi` vede la scheda ma torch no.
  - a4 fatta il 2026-12-12, prova a schermo dell'utente con l'app reinstallata, sei prove su sei positive: Analisi di
    3.8B e confronto con v1.1; Merge 3.8B + 2.9B con pesi a 52 blocchi e Prova nell'Anteprima; rimappatura di `@manara`
    a 52 blocchi; Bake della LoRA rimappata in 3.8B; Anteprima di 3.8B con la LoRA; v1.1 rifiutato con la spiegazione.
- M5b, dettaglio approvato il 2026-12-12: b1 due cartelle di uscita facoltative nelle Impostazioni, una per i checkpoint
  e una per le LoRA; b2 pulsante Rimappa nella Libreria. Decisioni: 1) la cartella decide solo da dove parte Sfoglia
  dell'uscita, il nome e la destinazione li sceglie l'utente; 2) il terminale non cambia (`--out`); 3) Rimappa vale per
  le LoRA di 28 e di 40 blocchi, e chiede conferma prima di sostituire un file già scelto in Converti.
  - b1 fatta il 2026-12-12: campi `checkpoint_output_dir` e `lora_output_dir` nelle impostazioni, riquadro "Dove salvare
    i nuovi modelli" (`ui/widgets/output_folders.py`, `viewmodel/output_folders.py`), salvati subito come le cartelle
    della Libreria. Sfoglia dell'uscita legge le impostazioni a ogni clic; senza cartella, o se non c'è, parte come
    prima. Converti segue il tipo del file. Scheda nuova `setup.limit.output-folders`.
  - b2 fatta il 2026-12-13: pulsante Rimappa nella Libreria (`SendTarget.REMAP`, `ui/library_send.py`), per le LoRA
    con una generazione più grande; spento con il motivo per 52 blocchi o blocchi non noti. Converti riceve il file e
    l'operazione Rimappa; un altro file già scelto si sostituisce solo dopo una domanda, e con lui vanno via la sua
    uscita e la generazione scelta a mano. Generazione di arrivo e uscita le sceglie l'utente. Scheda
    `library.limit.send` aggiornata.
  - Prova a schermo dell'utente del 2026-12-13 con l'app reinstallata, sette punti su sette positivi: cartella delle
    nuove LoRA scelta e salvata; Sfoglia dell'uscita di Resize che parte da lì; cartella che non esiste rifiutata con il
    motivo; campo svuotato e Sfoglia di nuovo accanto all'ingresso; Rimappa su `@manara` con Converti già compilata;
    domanda prima di sostituire il file; pulsante spento con il motivo a 52 blocchi.
- M5c, dettaglio approvato il 2026-12-13: c1 pulsante Recenti accanto a Sfoglia nei campi dei modelli (ultimi 10
  checkpoint e ultime 10 LoRA; in Converti tutti e due; un file entra quando l'app lo riconosce come valido; un file
  che non c'è più resta spento con il motivo; "Svuota i recenti" nel menu e nelle Impostazioni); c2 preset personali
  nell'editor dei pesi (pesi esatti e numero di blocchi; spento con il motivo su un altro numero di blocchi; conferma
  prima di sostituire o eliminare; nomi dell'app vietati); c3 prova a schermo dell'utente. Decisioni: 1) due file
  separati nella cartella delle impostazioni, solo in locale; 2) il terminale non cambia; 3) valore basso e alto valgono
  solo per i preset dell'app.
  - c1 scritta il 2026-12-13: `runtime/recent_files.py` (`recent.json` accanto alle impostazioni), `viewmodel/
    recent_menu.py`, `ui/widgets/recent_files.py`. Pulsante Recenti in tutti i campi dei modelli e negli elenchi di
    checkpoint di Griglia ed Esplora. Si ricorda solo un file scelto dall'utente nel campo (Sfoglia, scritto, Recenti),
    non uno messo dall'app (ricetta, Libreria, modulo ricordato), così dopo "Svuota" l'elenco resta vuoto al riavvio.
    La presenza dei file si controlla fuori dal thread della finestra. Scheda nuova `setup.limit.recent-files`.
  - c2 scritta il 2026-12-13: `runtime/weight_presets.py` (`weight_presets.json` accanto alle impostazioni, fino a 100
    preset), `ui/widgets/saved_presets.py`. Nell'editor dei pesi (Merge, finestra dei pesi di una LoRA, epoche della
    Compatibilità) i preset dell'utente stanno nella stessa tendina, sotto quelli dell'app, con "Salva come preset..." ed
    "Elimina preset..."; valore basso e alto spenti quando se ne sceglie uno. Scheda nuova `anima.limit.saved-presets`.
  - c3 fatta il 2026-12-16, prova a schermo dell'utente con l'app reinstallata, otto punti su nove positivi: Recenti
    in Merge LoRA con la LoRA scelta in Resize; gruppi Checkpoint e LoRA in Converti; copia rinominata spenta con "ora
    non c'è"; preset salvato sotto quelli dell'app; Applica che riporta i pesi salvati con basso e alto spenti;
    conferma sullo stesso nome e nome `flat` rifiutato; preset spento con il motivo su un altro numero di blocchi;
    Elimina con conferma e pesi lasciati nelle caselle. Il punto su "Svuota i recenti" nelle Impostazioni non è
    riuscito perché il pulsante è fuori vista (c'è, ma bisogna scorrere); annotato sopra, si sistema con il riordino.
- M5r, riordino di Libreria LoRA, barra a sinistra e Impostazioni: bozzetto e dettaglio approvati il 2026-12-16. r1 pagine
  della barra a sinistra come pulsanti, in gruppi (Modelli, Controlli, Archivio, Impostazioni in fondo); r2 Impostazioni
  in quattro schede (Generale, Modelli delle anteprime, Cartelle e recenti, Libreria e Civitai), "Svuota i recenti" in
  vista; r3 Libreria: tabella a 5 colonne (Formato e Cartella nella scheda Generale), tendina delle epoche, "Tieni solo
  questa epoca..." in evidenza accanto a "Sposta nel cestino...", azioni su una riga con "Analizza tutte le epoche"
  (confronto delle epoche in Compatibilità), schede a partire da I tuoi dati e scheda Epoche, nessuno scorrimento a
  1100x700; r4 copertina scelta dall'utente nella scheda Immagini, salvata nei suoi dati, con proposta automatica
  (accanto al file, Civitai, sample, generate dall'app); r5 lettura di `nome.civitai.info` accanto alla LoRA (forma
  della risposta per SHA-256, dato non fidato, senza rete); r6 immagini scaricate da Civitai durante la ricerca; r7
  prova a schermo dell'utente. Decisioni: 1) nome M5r, le lettere M5d-M5g restano; 2) per le immagini di Civitai,
  cambiando la decisione di M4.8d: al massimo 4 per LoRA, solo immagini, https verso civitai.com e civitai.red (e
  sotto-domini), al massimo 10 MB ciascuna, contenuto controllato (PNG, JPEG, WebP), nella cartella dei dati dell'app,
  mai accanto ai modelli, scaricamento spegnibile nelle Impostazioni; 3) limite del livello delle immagini (PG, PG-13,
  R, X, XXX) scelto nelle Impostazioni: sopra il limite non si scaricano. Per la distribuzione pubblica (ripensamento
  dell'utente del 2026-12-16, al posto di "R all'inizio") il limite parte da PG-13 e i livelli R, X e XXX restano
  bloccati finché l'utente non mette la spunta e conferma un avviso (contenuti per adulti, solo maggiorenni); 4)
  copertine dei checkpoint dopo la 0.1.
  - r1 scritta il 2026-12-16: `ui/widgets/page_buttons.py` (`PageButtons`, area che scorre con un pulsante per pagina in
    un gruppo esclusivo), campo `group` in `PageSpec`, Converti e rimappa spostata dopo Estrai LoRA. Su e Giù passano
    alla pagina prima o dopo nell'ordine delle pagine (non con la ricerca per posizione di Qt), la pagina mostrata
    dall'app scorre in vista, colori presi dalla palette (tema scuro leggibile). La pagina ricordata è salvata per
    chiave, quindi il nuovo ordine non la cambia.
  - r1 committata `6929d85` il 2026-12-16 (suite 12624 passati, 64 saltati, copertura 99,76%).
  - r2 scritta il 2026-12-16: Impostazioni in quattro schede (`SettingsPage.tabs`, `show_tab`), ognuna in un'area che
    scorre; i messaggi del file sotto le schede, visibili da tutte; "Cambia cartella" della Libreria apre la scheda
    Libreria e Civitai, quello delle immagini apre Generale. Scheda `app.limit.settings-file`: Salva e Ricarica valgono
    per la scheda Generale, il resto si salva subito.
  - r2 committata il 2026-12-16 (suite 12635 passati, 64 saltati, copertura 99,76%; un test delle cartelle di uscita
    ora apre la scheda Cartelle e recenti).
  - r3a scritta il 2026-12-16 (r3 divisa in r3a disposizione e r3b "Analizza tutte le epoche"): tabella a 5 colonne,
    larga quanto serve (360 px all'inizio, il dettaglio prende il resto); tendina delle epoche legata alla tabella delle
    epoche, ora nella scheda Epoche; "Tieni solo questa epoca..." in evidenza (bordo ambra, grassetto) accanto a "Sposta
    nel cestino..."; azioni su due righe corte invece di una (con una riga sola la tabella restava a 219 px e tagliava le
    colonne, il difetto che si voleva togliere); pulsanti di Civitai su tre righe corte (questo file, la sua risposta,
    tutta la Libreria: con una riga la finestra non scendeva più a 700 px di larghezza); I tuoi dati prima scheda (torna
    in vista se si tengono le modifiche non salvate); dettaglio in `widgets/fitting_scroll.py`, che scorre solo in su e
    in giù e solo sotto l'altezza minima alla sua larghezza (i testi a capo contano tutte le righe): a 1100x700 non
    scorre, a 800x500 sì, e la finestra scende ancora a 500 px. Tre revisioni: la seconda ha trovato testi a capo
    tagliati in fondo, corretti prima con un test che li riproduceva.
  - r3a committata il 2026-12-16 (suite 12667 passati, 64 saltati, copertura 99%).
  - r3b scritta il 2026-12-16: "Analizza tutte le epoche" accanto ad Analizza; passa a Compatibilità, modalità Epoche
    di una LoRA con Alcuni file, le epoche leggibili dell'addestramento in ordine (`viewmodel/library_epochs_handoff.py`,
    `send_epochs` in `ui/library_send.py`); spento, con il motivo nel suggerimento, sotto 2 epoche leggibili o sopra 30
    (i limiti del confronto); chiede prima di sostituire altri file di epoche; non cambia una pagina che lavora; non
    parte nulla. Scheda della guida dell'invio aggiornata (italiano e inglese).
    Committata il 2026-12-16 (suite 12683 passati, 64 saltati, copertura 99%).
  - r4a scritta il 2026-12-16 (r4 divisa in r4a dati e scelta, r4b interfaccia): `RunRecord.cover`, l'immagine scelta
    per l'addestramento (indice versione 5, le versioni precedenti si leggono); `choose_cover` e `clear_cover` in
    `library/edit.py`, che accettano solo un'immagine trovata da Scansiona; `set_cover` in `viewmodel/library_edit.py`;
    `viewmodel/library_cover.py` sceglie la copertina: quella dell'utente se Scansiona la trova ancora, altrimenti la
    migliore (accanto al file, poi campione, poi generata; dell'epoca mostrata; certa prima di probabile), e dice
    quando l'immagine scelta non c'è più. Da terminale `library set --cover IMMAGINE` e `--no-cover`; `library show`
    dice la copertina. I dati in attesa di un addestramento con la sola copertina lo dicono.
    Dalla revisione: una copertina dentro la cartella di un addestramento spostato o rinominato la segue (prima andava
    persa); una copertina deve mostrare proprio quell'addestramento (prima si poteva scegliere l'immagine di un altro);
    `--cover` trova l'immagine anche attraverso un collegamento, come il file della LoRA; l'elenco dei dati in attesa
    nel terminale dice "solo la copertina".
    Committata il 2026-12-16 (suite 12706 passati, 64 saltati, copertura 99%).
  - r4b scritta il 2026-12-16: copertina di 96 pixel accanto al titolo nel pannello, con la didascalia (da dove viene,
    quante immagini); la miniatura si fa subito dopo, senza bloccare la finestra; un clic apre la scheda Immagini
    sull'immagine. Nella scheda Immagini "Usa come copertina" e "Copertina automatica", salvati subito. La finestra
    scende ancora a 700 pixel. Scheda della guida `library.limit.cover` (italiano e inglese, certo).
    Dalla revisione: nessun nuovo caricamento della miniatura dopo un salvataggio; una scelta sparita si dimentica con
    Copertina automatica; clic al rilascio del mouse; guida precisata. Committata il 2026-12-16 (suite 12715 passati,
    64 saltati; i 2 test del testo semplice, corretti dopo, passano).
- r5 scritta il 2026-12-16: `library/civitai_info.py` legge dopo la Scansione, senza rete, il `nome.civitai.info` lasciato
  accanto alla LoRA da altri programmi (Civitai Helper e simili): calcola una volta lo SHA-256 della LoRA e tiene la
  risposta solo se il file indica quello SHA-256, con gli stessi controlli di una risposta del sito e al massimo 8 MB.
  `CivitaiFacts.source` (`network` o `file`, indice versione 6). Una ricerca dell'app vince; un file info invariato non
  si rilegge; i dati di un file info cancellato escono (non quando una LoRA con un file info non dà il suo SHA-256: allora restano). Dalla revisione: una copia della LoRA con il file info rifiutato non nasconde più quello buono di un'altra copia. L'unione con la Libreria cambiata nel frattempo tiene le
  risposte lette (`_laid_answers`). Il riepilogo della Scansione dice quanti file info ha letto e nomina quelli non
  usati; la scheda Civitai e `library show` dicono la provenienza. Scheda della guida `library.limit.civitai-info`.
- r6 dettaglio approvato il 2026-12-16, in due commit. r6a (senza Qt): elenco `images` della risposta della ricerca
  (indirizzo, livello `nsfwLevel` 1 PG, 2 PG-13, 4 R, 8 X, 16 XXX, dimensioni; solo immagini, non video) in
  `CivitaiFacts.images`, indice versione 7; si scaricano le prime 4 entro il limite (senza livello: no) durante una
  ricerca dell'app (anche Chiedi di nuovo e per tutti), non quelle già scaricate; stesse regole delle richieste (GET
  https, civitai.com/civitai.red e sotto-domini, redirect controllati, nessun cookie), al massimo 10 MB, contenuto
  controllato (PNG, JPEG, WebP), nome deciso dall'app, `.partial` poi rinomina, in
  `library/civitai-images/<sha256>/` nella cartella dei dati; abbassando il limite le immagini sopra si cancellano
  subito; quelle di una risposta che esce si cancellano; Impostazioni: scarica le immagini (acceso), limite (PG-13),
  livelli per adulti sbloccati (no), senza cambiare versione del file; CLI `library civitai --no-images`, `library
  show` con le immagini, limite da terminale con `--adult` per R, X, XXX. r6b: scheda Libreria e Civitai delle
  Impostazioni (casella, tendina con R/X/XXX spenti, casella "Mostra i livelli per adulti" con avviso da confermare,
  togliendola il limite torna al massimo PG-13), didascalia "Da Civitai (sito), livello" nella scheda Immagini,
  copertina automatica: accanto al file, Civitai, sample, generate; schede della guida (scaricamento e limiti, limite
  di livello, avviso per adulti; il livello è quello dichiarato da Civitai). Decisioni: A) le immagini delle risposte
  lette dai file `.civitai.info` si scaricano solo in una ricerca dell'app, mai durante la Scansione; B) da
  image.civitai.com si chiede al massimo 1024 pixel di larghezza (`/width=1024/`, da verificare; altrimenti l'originale
  entro 10 MB); C) le immagini sopra un limite abbassato si cancellano subito dal disco.
  - r6a scritta il 2026-12-16: `library/civitai_images.py` (quali immagini: le prime 4 con livello noto entro il limite
    della risposta che ha trovato il file, civitai.com prima; nome `<sito>-<posizione>.<tipo>`, tipo letto dal
    contenuto; copia larga al massimo 1024 da image.civitai.com riscrivendo `/width=N/` o `/original=true/`) e
    `library/civitai_images_fetch.py` (`fetch_images`: `.partial` poi rinomina, una richiesta fallita ferma tenendo
    quelle salvate, un 404 non è un problema; `prune_images`: cancella solo i nomi scritti dall'app, i collegamenti
    si tolgono senza seguirli). `civitai_client.fetch_bytes` (stesse regole di `fetch_json`, limite dato da chi
    chiama), `CivitaiImage` e `CivitaiFacts.images` (al massimo 20, indice versione 7), impostazioni
    `civitai_images`, `civitai_image_limit`, `civitai_adult` con `with_civitai_images`, `RuntimePaths
    .civitai_images_dir`. Terminale: `cli_library_images.py`, `library civitai --no-images`, `library show` con le
    immagini, `library civitai-images [on|off] [--limit] [--adult|--no-adult]`; pulizia dopo ricerca, Scansione e
    cambio del limite. Schede della guida in r6b.
    Dalla revisione: nel nome del file c'è anche un segno dell'indirizzo (`<sito>-<posizione>-<8 cifre dello SHA-256
    dell'indirizzo>.<tipo>`), così un'immagine salvata non viene mai mostrata al posto di un'altra finita nella stessa
    posizione (un'immagine per adulti non passa come PG); la pulizia dopo la ricerca rilegge l'indice tenendolo
    bloccato; un'immagine rifiutata, troppo grande o troppo lenta (`CivitaiItemError`, anche HTTP 4xx tranne 429) è un
    problema solo suo; una scrittura fallita non lascia il `.partial` (apertura senza seguire collegamenti); la pulizia
    salta ciò che non può togliere e lo conta (`PruneOutcome`); una copia più piccola chiesta non viene ingrandita.
    Lo spazio su disco non ha un tetto complessivo (4 immagini da al massimo 10 MB per LoRA, di solito molto meno con
    la copia da 1024): da dire nella guida in r6b.
  - r6a committata `a673af2` il 2026-12-16 (suite 12792 passati, 64 saltati, copertura 99,66%).
  - r6b scritta il 2026-12-16: `library/civitai_pictures.py` (`run_pictures`: le immagini salvate come immagini
    dell'addestramento, tipo `civitai`, con il livello, dopo quelle accanto ai file e prima dei campioni; certe quando
    Civitai ha dato lo SHA-256, probabili altrimenti; mai nell'indice), copertina automatica nell'ordine accanto al
    file, Civitai, campione, generata; una immagine di Civitai si può scegliere come copertina (`choose_cover(...,
    extra=...)`, anche `library set --cover`); `library show` le elenca con le altre immagini. Impostazioni, scheda
    Libreria e Civitai: `ui/widgets/civitai_images.py` (`CivitaiImagesBox`: casella, tendina del limite con R, X, XXX
    spenti, "Mostra i livelli per adulti" con avviso da confermare; togliendola il limite torna a PG-13),
    `viewmodel/library_civitai_images.py` (`set_civitai_images`: salva subito, un limite più basso cancella subito
    le immagini sopra, con l'indice bloccato). `LibraryState.image_limit` e `images_root`. Schede della guida
    `library.limit.civitai-images` (numeri dal codice) e `library.warning.civitai-adult`; la scheda
    `library.limit.civitai` non dice più che non si scarica nulla. Il controllo dei segnaposto della guida accetta i
    nomi dei livelli "R, X o XXX".
    Dalla revisione: il salvataggio della scelta è subito, la cancellazione delle immagini sopra un limite più basso
    gira fuori dal thread della finestra e senza il blocco dell'indice (lo legge soltanto: il file si sostituisce con
    una rinomina), così la finestra non aspetta una ricerca o una Scansione; la pulizia lascia i `.partial` con meno di
    10 minuti (uno scaricamento in corso); l'indice rifiuta immagini di tipo `civitai`; `set_cover` vuole sempre il
    limite; `library set --cover` riconosce anche attraverso un collegamento un'immagine di Civitai.
  - r6b committata `d0e77d9` il 2026-12-16 (suite 12804 passati, 64 saltati, copertura 99,65%): r6 completa.
- r8 dettaglio approvato il 2026-12-16, in due commit. r8a (senza Qt): testo "Prima di cominciare" (it, en) con
  versione (GPL-3.0 senza garanzia; licenza dei modelli Anima, termini verificati sulla pagina ufficiale e segnati
  "da verificare"; immagini di Civitai dei loro autori; responsabilità di chi usa l'app, limite per adulti);
  accettazione nelle impostazioni con la versione del testo; `THIRD_PARTY_NOTICES.md` completato (sd-scripts,
  Kneedle, ER-SDE di ComfyUI GPL-3.0, Anima LoRA Studio, modelli Anima, Qwen3, VAE Qwen-Image, Civitai, librerie
  con licenze lette dai pacchetti installati, anche quelle dell'ambiente dell'app), test che ogni dipendenza sia
  elencata; copie di `LICENSE` e dei crediti nel pacchetto con test di uguaglianza; `anima-merger license` (con
  `--full` il testo della GPL). r8b: "Prima di cominciare" al primo avvio prima della finestra, Accetto/Esci (Esci
  non scrive nulla; il terminale non la chiede); pulsante Informazioni in fondo alla barra a sinistra con schede
  Informazioni, Licenza, Crediti; schede della guida; E2E. Decisioni: A) autore "Mauro Liistro", senza email; B)
  nessun link al progetto fino alla 0.1; C) il testo "Prima di cominciare" si rivede con l'utente prima del commit.
  - r8a committata `8743cc2` (suite 12840 passati, 64 saltati, copertura 99,65%): `about/notice.py` (testi come dati del pacchetto in `about/texts`: avviso "Prima di
    cominciare" in it e en, copie di `LICENSE` e `THIRD_PARTY_NOTICES.md` tenute uguali da un test; `NOTICE_VERSION`
    1; `notice_accepted` e `accept_notice` con il campo `accepted_notice` delle impostazioni: un testo nuovo chiede di
    nuovo; un file di impostazioni illeggibile vale non accettato), `THIRD_PARTY_NOTICES.md` completato (sd-scripts,
    ER-SDE di ComfyUI GPL-3.0, Anima LoRA Studio, Kneedle, modelli Anima con le due licenze, Qwen3 0.6B e VAE di
    Qwen-Image Apache-2.0, Civitai, librerie dell'app e dell'ambiente con le licenze lette dai metadati dei pacchetti
    installati; un test controlla che ogni dipendenza dichiarata sia elencata), `anima-merger license [--full]` (nella
    lingua delle spiegazioni, non chiede né salva nulla; non è un lavoro della Coda), scheda `license.full`. Termini di
    Anima letti sulla pagina del modello e su LICENSE.md il 2026-12-16 (etichetta "da verificare" nel testo); i
    termini di servizio di Civitai non si sono potuti leggere (la pagina rifiuta lo scaricamento automatico): il
    testo non ne riassume il contenuto.
    Dalla revisione: la vendita dei derivati da privato riguarda solo i pesi; lo sblocco dei livelli per adulti è un
    dovere di chi usa l'app, non un controllo; tolto "Comfy Org" tra gli autori di Anima (non verificato); per r8b la
    finestra dovrà mostrare l'errore se l'accettazione non si salva (impostazioni danneggiate o di una versione più
    nuova).
  - r8b committata il 2026-12-17 (suite 12849 passati, 64 saltati, copertura 99,65%): `ui/notice_dialog.py` (`ensure_notice` in `main.start_gui` prima della finestra:
    Accetto salva la versione e apre l'app, Esci esce con 0 senza scrivere nulla, un salvataggio non riuscito dice
    perché e resta aperto), `ui/about_dialog.py` (schede Informazioni con versione, autore, licenza e avviso; Licenza
    con il testo completo; Crediti), pulsante Informazioni sotto l'elenco delle pagine; schede della guida
    `app.limit.notice` e `app.limit.about` (it, en); E2E in `tests/e2e/test_about.py`; i due test che avviano tutta
    la GUI accettano prima l'avviso.
    Dalla revisione: Ctrl+C nel terminale con l'avviso aperto vale Esci (gestore installato solo per l'avviso,
    `run_notice`); impostazioni di una versione più nuova: il messaggio dice di avviare quella versione e di non
    togliere il file; stile d'errore condiviso (`ERROR_STYLE`); prova E2E dell'avvio completo con l'avviso.
  - r7 prova a schermo del 2026-12-17: tutto a posto tranne due punti, corretti in r7a. (1) Crediti: tolto il nome
    della cartella (`anima_lora_trainer_app`) dalla riga di Anima LoRA Studio. (2) Libreria: le immagini trovate
    dall'ultima Scansione e poi cancellate o spostate restavano nella scheda Immagini con la miniatura vuota e
    potevano diventare la copertina automatica; ora `run_pictures` lascia fuori quelle il cui file non c'è più (una
    copertina scelta che non c'è più è detta persa, come prima). Trovato prima della reinstallazione: una cartella
    `build/` vecchia di setuptools rimetteva nel pacchetto un modulo tolto (`history/journal_lock.py`); il pacchetto
    della 0.1 va costruito senza `build/`. Larghezza delle immagini Civitai: `width=1024` dà 1200 px (Civitai arrotonda
    alla sua misura e ingrandisce gli originali più piccoli).
    Richiesta dell'utente dalla prova: dati e immagini nella cartella dell'app, non in cartelle nascoste del sistema.
    r7a committata il 2026-12-17 (9ec8a14).
- M5r9 Tutto nella cartella dell'app (approvato il 2026-12-17). Obiettivo: chi cancella l'app (anche con uno script
  di disinstallazione) toglie tutto, senza cercare residui. Decisioni: A immagini generate in `data/generated`; B
  cache di pip, HuggingFace, torch, triton, Qt e font in `data/cache`; C una futura chiave di Civitai in
  `data/config` (non nel portachiavi: va cambiato il punto 9 di PLAN.md e CLAUDE.md quando servirà; oggi l'app non
  usa chiavi), con la spiegazione che è in chiaro; D i dati attuali si copiano e il venv si reinstalla, le vecchie
  cartelle si cancellano solo dopo conferma; E una cartella dell'app in cui non si può scrivere ferma l'app con cosa
  fare, senza ripiegare sulle cartelle del sistema; F le immagini di `~/Immagini/Anima Merger Studio` si spostano
  in `data/generated`. Parti: r9a posizioni, r9b cache, r9c trasferimento dei dati vecchi dal launcher, r9d `launcher.py
  --uninstall`, r9e testi, documenti e prova a schermo.
  - r9a (suite 12861 passati, 64 saltati, copertura 99%): `launcher.py` dà all'app la propria cartella
    (ANIMA_MERGER_HOME, `bootstrap/launch.py`); `runtime/data_dir.py`: cartella dati predefinita `data` e
    impostazioni in `data/config` nella cartella dell'app, `system_data_dir`/`system_config_dir` per le cartelle
    del sistema (le altre app in `model_search`, i dati vecchi per r9c), `check_app_home_writable` (decisione E);
    `images_dir.pictures_dir` nessuna cartella delle immagini con la variabile (A); `/data/` in `.gitignore`;
    testi della guida (it, en), aiuto di `generate`, `grid`, `setup`, suggerimento delle Impostazioni.
    Attenzione: fino a r9c il launcher non legge più le impostazioni e il venv in `~/.local/share` e installerebbe
    tutto da capo in `data/`: non avviare l'app con launcher.py prima di r9c. Committata il 2026-12-17 (5de602d).
  - Decisione F cambiata dall'utente il 2026-12-17 ("lascia le immagini"): le immagini già in
    `~/Immagini/Anima Merger Studio` restano dove sono; le nuove vanno in `data/generated`.
  - r9b: `runtime/cache_env.py` (solo libreria standard) porta in `data/cache` le cache di XDG (Qt, font, Mesa),
    pip, HuggingFace, torch (anche inductor ed estensioni), triton (cache e TRITON_HOME), CUDA e degli shader
    NVIDIA; il launcher le dà all'app e quindi a ogni processo che avvia, `session.install` ai passi
    dell'installazione; `clean_environment` tiene PIP_CACHE_DIR; scheda della cartella dati (it, en) con `cache`.
    Valgono quando l'app parte da launcher.py (il modo previsto); un `anima-merger` lanciato a mano da un venv di
    sviluppo usa ancora le cartelle del sistema. Sostituiscono anche valori impostati dall'utente, per scelta.
    Committata il 2026-12-17 (5bf7a00).
  - r9c (piano approvato il 2026-12-17, decisioni G e H): il trasferimento lo fa il launcher, non `setup` (senza
    venv l'app non parte). `bootstrap/old_data.py` (solo libreria standard): trova le cartelle del sistema,
    copia Libreria, Storico, log, `models`, `generated`, `library/` e le impostazioni (per ultime: dicono che la
    copia è completa; una copia interrotta si rifà), non venv, sd-scripts, marker, `work`, cache e lock; nei file
    JSON i percorsi nella vecchia cartella dati diventano quelli nuovi, `data_dir` uguale alla nuova predefinita
    torna vuoto; controllo dello spazio libero; cancellazione mai della cartella in uso; elenco delle cache degli
    strumenti fuori dall'app, mai cancellate. `bootstrap/old_data_prompt.py`: G al primo avvio elenca e chiede
    [y/n] (anche s/sì), "n" si ricorda (`data/config/old-data-skipped`), senza terminale si ferma e nomina
    `--move-old-data` e `--start-fresh`; H dopo la copia chiede se cancellare le cartelle vecchie, predefinito
    no, poi anche con `--remove-old-data`. Testi in inglese: il launcher non può leggere le traduzioni (pydantic).
    Prova sui dati veri copiati in una cartella di prova: 402 file della Libreria, 48 voci dello Storico, nessun
    riferimento alla vecchia cartella rimasto, le copertine scelte puntano alle immagini copiate.
    Dopo la revisione (2 HIGH, corretti): cancellare dati mai copiati chiede di scrivere "delete" e dice cosa si
    perde; su macOS dati e impostazioni stanno in una sola cartella, contata una volta. Corretti anche: segno
    `old-data-copied` scritto per ultimo, file copiati attraverso `.partial`, righe dello Storico divise solo
    su "\n", JSON con NaN copiato com'è, percorsi anche nella forma risolta, margine di 64 MB sullo spazio,
    cancellazione mai della cartella dell'app né con collegamenti copiati che puntano nelle cartelle vecchie,
    elenco di ciò che non si copia prima di cancellare, avviso per chi usa ancora un'altra installazione,
    un'opzione del launcher sola e `--move-old-data` ripetibile. Suite completa: 12912 passati, 64 saltati,
    1 fallito (`OldDataError` senza gruppo di spiegazioni, aggiunto a "setup"); dopo le correzioni 605 test del
    launcher, dell'installazione e delle guide passati.
    Committata il 2026-12-17 (ec35d1f).
  - r9d (piano approvato il 2026-12-17, decisioni I e J): `python3 launcher.py --uninstall`, solo libreria
    standard (`bootstrap/uninstall.py`). Elenca `data` con le dimensioni, i file dell'app e le cartelle vecchie
    del sistema; nomina senza toccarle le cartelle delle impostazioni fuori da `data` (LoRA della Libreria,
    immagini, output, una cartella dati scelta altrove), le cose nella cartella dell'app che non sono dell'app
    e le cache degli strumenti; cancella solo dopo la parola "delete" scritta in un terminale. I: in un
    checkout git va solo `data`; altrimenti vanno `data`, i file dell'app (`APP_ITEMS`) e la cartella quando
    resta vuota. J: una cartella dell'utente che è, o sta dentro, qualcosa da cancellare ferma tutto prima
    della domanda. Si rifiuta la cartella home e una cartella senza `launcher.py` e `src/anima_merger/bootstrap`.
    Dopo la revisione (BLOCK, 3 HIGH corretti): le cartelle dell'utente dentro la cartella dell'app ma fuori da
    `data` restano (si cancellano solo i file noti dell'app, non tutta la cartella); una cartella dell'utente
    dentro una cartella vecchia ferma la cancellazione; i file di sola lettura (oggetti git di sd-scripts) si
    rendono scrivibili e si cancellano, la cartella corrente esce dalla cartella dell'app prima di toglierla,
    una junction di Windows perde solo sé stessa. Corretti anche: un errore a metà dice cosa è già cancellato e
    cosa resta, Ctrl-C alla domanda vale no e durante la cancellazione dice cosa resta, avviso esplicito su
    immagini, Libreria, Storico e modelli in `data`, variabile o impostazione della cartella dati rovinata non
    blocca, test che ogni cartella delle impostazioni sia nominata.
    Suite completa: 12972 passati, 64 saltati, copertura 99,6% (un primo giro aveva 178 fallimenti perché un
    test lasciava il processo in una cartella cancellata: ora la cartella corrente si cambia solo se sta dentro
    la cartella dell'app, e i test la ripristinano).
    Committata il 2026-12-17 (a5f23bc).
  - r9e: schede della guida (it, en) `setup.limit.old-data` (dati di una versione precedente, le tre opzioni) e
    `setup.limit.uninstall` (cosa toglie e cosa lascia), etichetta probabile; la scheda della cartella dati
    rimanda a `--uninstall`. `CLAUDE.md`: variabili d'ambiente (`ANIMA_MERGER_HOME`, cache in `data/cache`),
    opzioni del launcher, chiave futura di Civitai in `data/config`; `PLAN.md` punto 9 aggiornato (decisione C);
    CODEMAPS con `cache_env.py`, `old_data.py`, `old_data_prompt.py`, `uninstall.py`. Committata il
    2026-12-17 (9febbc7). Prova a schermo del 2026-12-17 superata: il primo `./launcher.py` ha copiato i dati
    vecchi e reinstallato il venv in `data/` (download lento ma regolare), Libreria, Storico e impostazioni
    come prima; l'utente ha poi cancellato le cartelle vecchie. M5r9 completo.
  - r9f (scelta B dell'utente, 2026-12-17): copie identiche nella Libreria. Alla prova l'utente ha visto LoRA
    doppie: non era il trasferimento (l'indice vecchio aveva le stesse 402 voci) ma file davvero in due
    cartelle (`soba_anima`, epoche 8-10, in `~/LoRA/Anima` e nella cartella di Krita, SHA-256 uguali) e un
    addestramento salvato con un nome vecchio (`jym...test1` in `@bosrisv_anima_test3`, un errore di
    configurazione dell'utente). `library/copies.py`: dopo la Scansione si calcola lo SHA-256 solo dei file
    che si somigliano in un'altra cartella (dimensione, nome, epoca, passi, moduli, rank, alpha, blocchi: le
    epoche di un addestramento hanno la stessa dimensione, quindi la sola dimensione farebbe leggere quasi
    tutto); un addestramento fatto solo di copie di uno che viene prima (cartella prima nell'elenco della
    Libreria, poi percorso) non si elenca; la tabella segna "copie in altre cartelle", la riga di stato conta
    quelli lasciati fuori, la scheda Generale ha una riga "Copia identica" per ogni copia, doppio clic apre la
    cartella. Nessun file toccato. Scheda `library.limit.copies` (it, en). Sui dati veri: 6 file da leggere,
    1 addestramento lasciato fuori, 100 elencati su 101.
    Dopo la revisione (1 HIGH corretto): un addestramento con dati dell'utente (record, file, epoca scelta,
    copertina) resta sempre elencato. Corretti anche: copie nella stessa cartella non nominate come "altrove",
    cartelle della Libreria annidate (conta la più profonda) e percorsi normalizzati, conteggio dei file solo
    di quelli elencati, `Copies` senza dict mutabile; la guida dice che `library list` mostra anche le copie.
    Prova a schermo superata il 2026-12-18, fatta (9fc17d5).
  - r9g (2026-12-18): reinstallare l'app dall'app avviata con il launcher. Preparando la prova di r9f,
    `./launcher.py setup --reinstall-app` si fermava con "the folder of the app has no pyproject.toml":
    `running_app_source()` cercava la cartella dei sorgenti partendo dal codice in esecuzione, che con il
    launcher sta nella venv di `data/`. Lo stesso valeva per Reinstalla nella finestra Runtime e modelli e per
    il controllo dell'installazione prima delle anteprime. Ora la funzione usa la cartella che il launcher dà
    in ANIMA_MERGER_HOME (già controllata all'avvio) e, senza la variabile, quella del codice (app avviata a
    mano da una venv di sviluppo). Test in `test_bootstrap_app_source.py`; prova reale:
    `./launcher.py setup --reinstall-app` installa e la copia installata è uguale a `src/`.
  - r9h (2026-12-18): file temporanei dell'installazione nella cartella dati. pip scaricava, scompattava e
    costruiva i pacchetti (torch, cudnn: centinaia di MB) in `/tmp`, che qui è tmpfs, cioè RAM.
    `bootstrap/install_temp.py`: `session.install` dà ai passi una cartella `data/tmp` (TMPDIR; TEMP e TMP per
    Windows), solo dell'utente (0700), svuotata all'inizio sotto il lock dell'installazione (residui di
    un'installazione uccisa) e cancellata alla fine comunque vada; se all'inizio non si può svuotare o creare
    l'installazione non parte e il messaggio dice cosa fare; se alla fine non si può cancellare l'installazione
    vale lo stesso e un avviso nomina la cartella. Cancellazione con `uninstall.remove_path` (link tolti senza
    seguirli, file in sola lettura). Schede della guida (it, en): contenuto della cartella dati e spazio libero.
    Dopo la revisione (1 HIGH corretto): una cartella dati scelta dall'utente può contenere un `tmp` suo, che
    sarebbe stato cancellato. Ora la cartella dell'installazione ha un file segno (`.anima-merger-install-tmp`):
    un `tmp` senza segno (o un file) ferma l'installazione e resta intatto; un link perde solo sé stesso. Anche
    l'avviso finale e l'errore che ferma l'installazione vanno nel log; una cartella il cui segno non si può
    scrivere si toglie subito. Prova reale: durante `./launcher.py setup --reinstall-app` nessun `pip-*` in
    `/tmp`, i file in `data/tmp`, che alla fine non c'è più.
  - f1 (2026-12-18): avvio dal menu delle applicazioni. Icona vera (`ui/assets/app-icon.svg`, bozza A scelta
    dall'utente: due cerchi che si fondono) per la finestra e per il menu; la finestra ha `desktopFileName`, così
    la dock mostra la stessa icona. `bootstrap/menu_entry.py`: `python3 launcher.py --add-to-menu` scrive
    `anima-merger-studio.desktop` in `$XDG_DATA_HOME/applications` (`.partial` poi rinomina, 0644; Exec con le
    regole di quotatura della specifica, caratteri di controllo rifiutati; valida per `desktop-file-validate`).
    La voce porta la cartella dell'app che avvia: un file con lo stesso nome non scritto dall'app resta intatto,
    quello di un'altra copia viene sostituito e nominato. `--uninstall` la elenca e la toglie solo se avvia la
    sua copia. Solo Linux: altrove un messaggio. Avvio dal menu senza terminale: un'installazione e un errore
    sono detti anche con una notifica del desktop (`notify-send` se c'è, altrimenti niente; il log tiene tutto).
    Scheda della guida `setup.limit.menu` (it, en), schede cartella dati e disinstallazione aggiornate. Prova
    reale: voce aggiunta e valida, copia installata uguale a `src`.
  - f2 (2026-12-18): ordine prima della release. Versioni del runtime: sd-scripts lasciava senza versione
    torch, torchvision, numpy, bitsandbytes e tensorboard, quindi un'installazione nuova avrebbe preso le ultime,
    mai provate. Ora `bootstrap/runtime-constraints.txt` (da `pip freeze` del runtime provato: 95 pacchetti,
    Linux x86_64, Python 3.13, driver NVIDIA 595; si risolve anche su 3.14, 3.12 non provato) va a pip con `-c` nel passo dei requisiti, e l'hash dei soli vincoli (non dei
    commenti) entra nel marcatore dei requisiti: cambiare un vincolo reinstalla le librerie; se il file manca il
    piano lo dice come problema, invece di fermare il launcher. Prima di installare l'app il runner
    cancella `build/` nella cartella dell'app (`InstallStep.remove_first`; un link perde solo sé stesso), così un
    modulo cancellato non torna nell'app installata. `THIRD_PARTY_NOTICES.md`: le due mappe dei blocchi tra
    generazioni con la loro provenienza e licenza (Anima 2.9B: licenza di Anima; Anima 3.8B: nessuna licenza
    propria, chiede di seguire quelle di Anima e di Anima 2.9B) e il rimando al file dei vincoli. Prova reale:
    `./launcher.py setup` con i vincoli, nessun download, `build/` ricreata pulita, `pip check` pulito, GPU vista;
    `pip-audit` sul runtime: nessuna vulnerabilità nota. Il cambio a 0.1.0 è spostato in g, ultimo commit prima
    del tag.
  - f3 (2026-12-18): screenshot per README e manuale. `tools/screenshots.py` (strumento di sviluppo, non
    installato) apre la `MainWindow` vera in inglese a 1440x900, riempie le pagine con file veri e salva 12 PNG in
    `DOCS/images` (3 MB): merge, analysis, compatibility, fix-conflict, bake, resize, remap, preview (griglia),
    library, history, guide, runtime. Dati dimostrativi in `~/AnimaDemo`: collegamenti dai nomi neutri ai
    checkpoint Anima e a 4 LoRA pubbliche di Civitai (nessuna LoRA privata), impostazioni, Libreria e Storico
    isolati con XDG_CONFIG_HOME e XDG_DATA_HOME; il runtime copiato con hard link (l'app rifiuta un runtime che
    sia un link). Immagini generate dall'app (4 copertine, griglia di Watercolor Inks a forza 0, 0,5 e 1 su 2
    seed) sotto limite di memoria. La cartella dimostrativa sta poi in `demo/` nella cartella del progetto,
    esclusa da git (privata: collegamenti ai modelli dell'utente e output). Percorsi dei modelli dell'utente fuori dagli scatti (Runtime tagliato al
    riquadro, report di Preview fuori vista). Immagini e manuale in `DOCS/` e non in `docs/`: su Windows e macOS
    le due cartelle sarebbero la stessa (decisione dell'utente).
  - f4 (2026-12-19): README riscritto per la release. `README.md` in inglese e `README.it.md` in italiano, con
    la stessa struttura e un link reciproco: cosa fa l'app (sei riquadri con screenshot), le etichette di
    affidabilità (restano in italiano in ogni lingua), requisiti (Linux x86_64, Python 3.12+, circa 7 GB per il
    runtime, driver NVIDIA serie 580 o più recente solo per le anteprime: CUDA 13, provato con il 595),
    installazione da `git clone` e `python3 launcher.py`, `--add-to-menu` e `--uninstall`, primi passi, limiti
    noti, licenza. Nella versione italiana i nomi dell'interfaccia sono quelli del catalogo italiano. Il link a
    `CHANGELOG.md` resta, anche se il file arriva con f6 (decisione dell'utente). Niente video o GIF per la 0.1.
  - f5 (2026-12-19): manuale d'uso in `DOCS/manual/en` e `DOCS/manual/it`, gli stessi 18 file: `index.md`
    (installazione, cartella `data`, come funziona la finestra, etichette di affidabilità, elenco delle pagine),
    un file per pagina della finestra con il nome della chiave di `ui/pages.py`, `runtime.md`, `problems.md`
    (gli errori comuni in parole semplici, dalle schede di errore), `command-line.md` (breve: elenco dei comandi
    e `--help`). Ogni pagina ha una parte scritta a mano (a cosa serve, un esempio tipico passo per passo, lo
    screenshot di f3 se c'è) e sotto la parte generata: le schede OPTION della pagina, tra due marcatori, scritte
    da `tools/manual.py` (costruisce la finestra vera offscreen con impostazioni temporanee, legge i `?` di ogni
    pagina con `ui/manual_keys.py`, rende le schede con `guide/manual.py`, senza Qt). Decisioni dell'utente:
    manuale ibrido con test di allineamento; solo le opzioni (avvisi, limiti ed errori restano nella guida
    dell'app); pagina della riga di comando breve. `tools/manual.py --check` non scrive ed esce con 1 se una
    pagina è vecchia; `tests/e2e/test_manual_drift.py` (4 test) fallisce nello stesso caso, così cambiare una
    scheda senza rigenerare il manuale si vede; 24 test unitari per `guide/manual.py`. Testi italiani con i nomi
    del catalogo italiano e la virgola decimale. Link al manuale nei due README; `DOCS/CONTRIBUTING.md` dice di
    rigenerarlo dopo aver cambiato una scheda. Circa 23.000 parole per lingua, quasi tutte generate.
  - f6 (2026-12-19): `CHANGELOG.md` nella radice, solo in inglese (decisione dell'utente A), formato Keep a
    Changelog: sezione `Unreleased` (data e 0.1.0 si scrivono in g), Added con le funzioni e i rimandi al manuale,
    Known limits (solo Linux, mappa dei blocchi di M5e non misurata, generazione delle vecchie LoRA spesso un'ipotesi,
    niente Semantic Connector nelle anteprime, solo LoRA low-rank semplici) e Known defects: i difetti minori di M5d
    in un elenco breve per pagina (decisione B), quelli non riprodotti segnati *(not reproduced)*. Visti nel codice:
    "Look up" e "Search" sono ancora tutti e due "Cerca" in italiano; i due limiti di M0.6 erano stati osservati
    davvero. Esclusi perché interni e non visibili a chi usa l'app: `import_labels` quadratico, `size_format`
    sconosciuto, numero di byte enorme in `human_size`, timer dopo un arresto scaduto, righe del diario oltre il
    limite di lettura. Niente corretto: tutto resta per dopo la 0.1.
- M5g, chiusura della 0.1 (dettaglio approvato il 2026-12-19: g1 installazione da zero, g2 prove reali, g3 prova a
  schermo dell'utente, g4 disinstallazione, g5 revisione, g6 versione 0.1.0, g7 pubblicazione con un sì esplicito per
  ogni passo; decisioni: A modelli delle anteprime collegati dai file che ci sono, B prova dell'installazione interrotta,
  D uscite cancellate alla fine con conferma; dopo, pulizia del sistema da ogni file temporaneo):
  - g1 (2026-12-19): `git clone` del repository locale (926e264) in `~/AnimaReleaseTest/anima-merger-studio`,
    `python3 launcher.py --start-fresh --version` (Python di sistema 3.14; il venv usa 3.13): 8 passi. Interrotta
    con SIGINT al launcher durante il passo di torch: pip si ferma con il launcher, messaggio "Cancelled. Start the
    app again to resume the installation."; al riavvio restano 3 passi (torch e requisiti, app, GPU), tutto
    completato, GPU vista (RTX 3060), `data` 11 GB, `data/tmp` tolta alla fine. Text encoder e VAE collegati con
    `models link` dai file di Krita (SHA-256 giusti). La finestra "Prima di cominciare" e l'avvio della GUI restano
    per la prova a schermo g3.
  - g2 (2026-12-19), dalla copia nuova con `python3 launcher.py`, sotto `systemd-run` con MemoryMax 10-12 GB, uscite
    in `~/AnimaReleaseTest/output`: merge a 28 blocchi (baseV10 + aestheticV11, `global=0.3, blocks.8-19=0.7`,
    4,2 GB); bake di WatercolorInks a 0,8 nel merge; remap della LoRA a 40 e a 52 blocchi e bake in Anima-2.9B
    (5,8 GB) e Anima-3.8B (7,5 GB). `analyze` su ogni file: generazione e chiavi giuste, integrità senza problemi;
    ricette complete con gli SHA-256. Anteprime 1024x1024, 30 passi, profilo standard: 28 blocchi 104 s,
    40 blocchi 132 s, 52 blocchi 165 s, immagini corrette con lo stile della LoRA; griglia 2x2 a 52 blocchi
    (forza 0 e 1, semi 1 e 2, 20 passi) in 364 s: l'effetto della LoRA rimappata è netto. Nessun `.partial`, nessun
    processo rimasto, GPU libera, nessun file dell'app fuori da `~/AnimaReleaseTest`.
  - g5 (2026-12-19), revisione del diff da `main` (revisore Python e di sicurezza): nessun problema critico o alto.
    Medi: `launch()` gestisce solo gli errori dell'app, un `OSError` (dati vecchi illeggibili, copia) finisce come
    traceback, invisibile se l'app parte dal menu; `OldData.not_copied()` e le misure non gestiscono `OSError`.
    Bassi: il testo della copia dei dati vecchi dice che le immagini generate restano dove sono, ma `generated` è
    copiata; il gestore d'errore della disinstallazione fa `chmod` seguendo i link; regex dei nomi delle immagini di
    Civitai legata a meno di 100 immagini; file recenti e preset senza blocco tra due istanze; due corse teoriche in
    disinstallazione e migrazione. Correzioni approvate dall'utente (2026-12-19), con un test ciascuna: `launch()`
    dice anche un `OSError` come errore chiaro (e sul desktop senza terminale); una cartella vecchia illeggibile
    diventa `OldDataError`; il testo dice che le immagini generate vengono copiate; la disinstallazione non fa più
    `chmod` sui link. Un test lega la regex dei nomi di Civitai a `MAX_CIVITAI_IMAGES`; i file recenti e i preset
    senza blocco sono nel CHANGELOG tra i difetti noti; le due corse teoriche restano (servono un attaccante
    locale nell'istante esatto).
  - Correzioni nel commit e6c6bda (suite completa: 13.110 test passati, copertura 99%); copia di prova aggiornata e
    app reinstallata prima di g3.
  - g3 (2026-12-19), prova a schermo dell'utente sulla copia nuova: 8 punti su 8 (Prima di cominciare con Esci e
    Accetto; italiano, barra a gruppi, Informazioni; modelli collegati; Coda con un merge annullato mentre gira,
    nessun `.partial`, il lavoro in attesa parte da solo; Copia il comando e Rimuovi i lavori conclusi; Libreria e
    schede ?; `--add-to-menu` e avvio dal menu).
  - g4 (2026-12-19), `--uninstall` della copia nuova: tolti `data`, la voce del menu e un residuo in
    `~/.config/anima-merger-studio` (impostazioni vuote create dal generatore del manuale prima della correzione di
    f5d); restano il codice della copia git (con `build/` e `egg-info`, ignorati da git), i modelli, le LoRA e le
    uscite. Voce del menu della copia di sviluppo rimessa con `--add-to-menu`. Pulizia approvata dall'utente:
    cancellati `~/AnimaReleaseTest` (21 GB), i file temporanei della sessione e le cartelle temporanee dei test in `/tmp`.
  - g6 (2026-12-19): versione 0.1.0 in `pyproject.toml` e `__init__.py`, CHANGELOG `[0.1.0] - 2026-12-19` (con
    `Unreleased` vuota sopra), codemaps aggiornate. Ultimo commit prima del tag; poi g7, ogni passo con un sì
    esplicito: push e PR verso `main`, unione, tag `v0.1.0`, repository pubblico, GitHub Release.
  - g7 (2026-12-19): PR #2 unita (93c130c), tag `v0.1.0` pubblicato nel repository privato. Controllo prima di
    renderlo pubblico: l'indirizzo Gmail nei primi 20 commit, il nome utente negli screenshot, un percorso di un
    disco esterno in questo file. Scelta dell'utente: repository pubblico nuovo con la storia riscritta (strada A),
    screenshot rifatti con la cartella del progetto vista come `/home/user/anima-merger-studio` (uno spazio dei nomi
    utente con `unshare`, demo nuova), percorso tolto.
- Stato: iniziata il 2026-12-12; M5a, M5b e M5c complete; M5r in corso, r1-r8 fatte, r7 prova a schermo fatta il 2026-12-17 con correzioni r7a; M5r9 approvato, r9a fatta (5de602d), r9b fatta (5bf7a00), r9c fatta (ec35d1f), r9d fatta (a5f23bc), r9e fatta (9febbc7), prova a schermo superata: M5r9 completo; r9f copie identiche nella Libreria fatta (9fc17d5); r9g reinstallazione dal launcher fatta (ad2b09d); r9h file temporanei dell'installazione nella cartella dati fatta (64aa2b3). Release pubblica: scelte approvate il 2026-12-18 (README e manuale in inglese con versione italiana, M5d e M5e dopo la 0.1 come limiti noti, manuale in Markdown nel repository, autore Mauro Liistro); M5f divisa in f1 avvio dal menu, f2 ordine, f3 screenshot, f4 README, f5 manuale, f6 CHANGELOG; f1 fatta (d0fdf44); f2 fatta (b83cb89); f3 fatta (6bd07a3, 19be61e); f4 fatta (376f57b); f5 fatta (76abf28); f6 fatta (926e264). M5g: g1-g5 fatte (correzioni e6c6bda), g6 versione 0.1.0 fatta.

## Dopo la 0.1

- Copertina anche per i checkpoint (decisione dell'utente del 2026-12-16, M5r): una miniatura nel riepilogo del
  campo del modello quando accanto al file c'è un'immagine (`nome.preview.png`).
- TUI in Textual (richiesta dell'utente del 2026-11-11), per usare l'app da terminale anche su
  una macchina remota senza desktop: le stesse operazioni della GUI, chiamate come fanno CLI e GUI
  (funzioni pure del core, job fuori dal thread dell'interfaccia con avanzamento e annullamento),
  con le stesse spiegazioni e etichette lette da `guide/`. Da valutare prima: dipendenza nuova
  (Textual), test con il suo pilot, cosa resta solo nella GUI (anteprime, griglie di immagini,
  heatmap).
- TIES, DARE, DELLA, train difference.
- Ottimizzazione automatica dei pesi per blocco (bayesiana, con punteggio estetico).
- LoRA attiva solo per una parte degli step (richiede di estendere l'inferenza).
- "Adjust" di dettaglio, contrasto e colore, da ricercare con la mappa dei blocchi.
- Valutare un articolo (paper) sulla mappa dei blocchi di Anima (decisione dell'utente del
  2026-10-31: non prioritaria, da valutare a software finito). Nessuno ha pubblicato una mappa
  per un DiT come Anima. Servono: più LoRA di tipi e trainer diversi, la conferma degli effetti
  con l'Effective Block Analyzer (F7) e la riproducibilità. Per questo, a ogni ripetizione della
  mappa si conservano il CSV dei risultati, il file delle etichette, gli hash dei file e le
  versioni dell'app e di torch.
  Idea dell'utente (2026-10-31), dopo F7: per le LoRA di cui si ha il dataset, generare con gli
  stessi tag del dataset e con prompt mai visti in addestramento, e misurare la somiglianza con le
  immagini del dataset (soggetto per i personaggi, resa per gli stili, per esempio con
  embedding CLIP o DINOv2). Serve a: verificare la mappa con un numero (spegnere un gruppo di
  blocchi e misurare quanto cala la somiglianza), legare la mappa di ogni epoca alla sua qualità,
  distinguere memorizzazione e generalizzazione. Per questo la mappa tiene le epoche separate.
  Limiti: i dataset esistono solo per le LoRA dell'utente; per la parte pubblicabile usare
  personaggi di fantasia o soggetti con consenso, non persone reali riconoscibili (consenso e
  regole etiche di riviste e conferenze).
