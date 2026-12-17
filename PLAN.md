# Anima Merger Studio — Piano

App desktop (PySide6) per unire, applicare, estrarre, convertire e analizzare checkpoint e LoRA del modello di diffusione **Anima**, in tutte le sue generazioni (28, 40 e 52 blocchi), con controllo per blocco e runtime auto-installato. Vuole essere completa ma adatta anche ai meno esperti: spiega in modo pratico l'effetto dei parametri, prevede quali LoRA si mescolano male e propone rimedi, e permette di verificare tutto con anteprime generate.

Il confronto con gli strumenti esistenti (SuperMerger, Model Mixer, LoRA Block Weight, Merge Studio, ComfyUI-Anima-Remap, LoRA Manager, sd-scripts, mergekit e altri) è in [DOCS/ricerca-app-simili-2026-10-30.txt](DOCS/ricerca-app-simili-2026-10-30.txt); tutte le proposte sono state approvate il 2026-10-30.

## 1. Funzionalità

| # | Operazione | Input | Output |
|---|------------|-------|--------|
| F1 | Merge di checkpoint | 2–3 checkpoint + pesi per blocco | checkpoint `.safetensors` |
| F2 | LoRA → checkpoint ("bake") | checkpoint + N LoRA con forza per blocco (anche negativa) | checkpoint |
| F3 | Merge e resize di LoRA | N LoRA + pesi (anche negativi), rank di destinazione o rank dinamico | LoRA |
| F4 | Estrazione LoRA | checkpoint base + checkpoint tunato, rank | LoRA |
| F5 | Analisi | checkpoint o LoRA (uno o due) | report a schermo + export JSON/CSV |
| F6 | Compatibilità LoRA | 2 o più LoRA con le forze previste, oppure le epoche di una LoRA | rapporto con semaforo, heatmap per blocco, suggerimenti e rimedi |
| F7 | Anteprima | checkpoint (anche un merge temporaneo) + LoRA + prompt e seed | immagini, griglie XYZ, analisi dei blocchi efficaci |
| F8 | Rimappatura e conversione | checkpoint o LoRA | lo stesso file per un'altra generazione, formato, prefisso o precisione |

Pagine di supporto: **Libreria LoRA** e **Storico** (sezione 5).

### Metodi di merge (F1, F3)
- **Weighted sum**: `A·(1−α) + B·α`
- **Add difference**: `A + (B − C)·α`
- **SLERP**: interpolazione sferica, tensore per tensore
- **Automatici, adatti ai principianti**: **Model Stock** (rapporto calcolato dalle similarità coseno, da 3 modelli in su) e **cosine** (riduce la perdita di merge prendendo A o B come riferimento, come i calcmode cosineA/cosineB di SuperMerger)
- Per i LoRA: concatenazione dei rank (senza perdite), pesi negativi (sottrazione, per esempio togliere lo stile che una LoRA personaggio si porta dietro), oppure fusione con SVD fino al rank scelto, con l'energia conservata indicata per ogni modulo. Non si fondono `up` e `down` separatamente, perché il risultato non è la somma delle modifiche
- **Resize di una LoRA** (F3): rank fisso o dinamico con i metodi di sd-scripts `sv_ratio`, `sv_cumulative`, `sv_fro`, `sv_knee`; il rank richiesto fa da massimo
- **Metadati delle LoRA unite**: nuovi e minimi, tag uniti, quelli della prima LoRA, oppure tutti
- **Filtro per nome di tensore** (`attn`, `mlp`, ...) per includere o escludere parti, per gli esperti

### Analisi (F5)
- **Metadati**: header safetensors, metadati di training (`ss_*`), dtype, numero di parametri, dimensione, generazione di Anima rilevata
- **Struttura**: architettura rilevata, elenco blocchi, chiavi mancanti o in più rispetto al riferimento
- **LoRA**: rank/alpha per modulo, norma effettiva di ciascun modulo (`‖B·A‖·alpha/rank`), heatmap per blocco che mostra *dove* agisce la LoRA, tag di training (`ss_tag_frequency`) e trigger word
- **Confronto tra due modelli**: differenza per blocco (norma L2 di Δ, similarità coseno) per capire quali blocchi cambiano davvero. Serve anche a scegliere i pesi per blocco del merge
- **Controlli di integrità**: NaN/Inf, tensori a zero, dtype incoerenti

### Compatibilità LoRA (F6)
Misure ricavate dai pesi, senza generare immagini. Si calcolano sulle matrici piccole delle LoRA (`⟨B₁A₁, B₂A₂⟩ = tr((B₁ᵀB₂)(A₂A₁ᵀ))`, matrici r×r), quindi una coppia richiede secondi:

| Causa del conflitto | Effetto tipico nell'immagine | Misura |
|---|---|---|
| Stessi moduli, stessa direzione | effetto sommato due volte: colori saturi, tratti bruciati | similarità coseno delle modifiche, per modulo (positiva) |
| Stessi moduli, direzioni opposte | si annullano: una LoRA sparisce o compaiono artefatti | stessa misura (negativa) |
| Stesse "direzioni" dei pesi | una LoRA domina, soggetto o stile si deformano | sovrapposizione dei sottospazi (angoli principali) |
| Forza totale troppo alta | immagini rovinate anche con LoRA compatibili | norma della modifica rispetto al peso originale, per blocco |
| Lettura del prompt | due personaggi si fondono, le trigger word si confondono | peso delle modifiche su `k`/`v` della cross-attention |
| Aspetto globale | una LoRA impone il suo look sulle altre (ipotesi) | presenza e norma dei moduli adaLN |

Il rapporto dà un semaforo, la heatmap per blocco e suggerimenti pratici ("abbassa B a 0,6", "si scontrano nei blocchi 18–27: limita B ai blocchi 0–17", "usa trigger word distinte"). Vale anche per chi non fa merge e combina le LoRA solo in generazione (ComfyUI, Krita). Il rapporto indica un **rischio probabile**, non una certezza: prompt, seed e sampler contano. La conferma viene da F7.

**Rimedi** (oltre alla diagnosi), ciascuno salvato come nuova LoRA e verificabile con F7:
- **Ortogonalizzazione** delle matrici `down` (Gram-Schmidt), che toglie la parte in comune tra due LoRA
- **Proiezione nel "null space"** (NP-LoRA, 2025): le direzioni principali della LoRA di stile si ricavano con SVD e la LoRA del soggetto viene proiettata nel complemento ortogonale; un solo parametro regola la forza della proiezione (fedeltà al soggetto contro coerenza dello stile)
- Forze e limiti per blocco suggeriti dal rapporto, applicabili con un clic

**Confronto tra epoche** della stessa LoRA: come crescono le norme epoca dopo epoca, in quali blocchi, dove compare il rischio di "cottura", e quale epoca conviene scegliere. Utile perché chi addestra salva molte epoche (l'utente ne salva 5–15 per LoRA).

### Anteprima (F7)
Anticipata rispetto al primo piano, riusando il codice di Anima LoRA Studio (`~/Sviluppo/anima_lora_trainer_app`):
- `runtime_scripts/generate.py` (inferenza con `anima_minimal_inference` di sd-scripts, sampler ER-SDE/Euler, profili di memoria con ripiego automatico in caso di out-of-memory), `profile_choice.py`, `samplers.py`
- `preview/vram_profile.py`, `preview/inference_command.py`, `system/gpu_info.py`, `system/gpu_memory.py`, `system/background_task.py`, `system/memory_safety.py`
- `runtime/install_plan.py` e `runtime/installer.py` (sd-scripts a un commit fissato, marker per step, file dei modelli collegati con verifica SHA-256)

Funzioni:
- **Merge temporaneo + genera subito**: il merge si prova senza salvarlo tra i modelli dell'utente. È il ciclo "prova, guarda, correggi"; senza, ogni prova scriverebbe 4 GB. Il modo esatto (file temporaneo in una cartella di lavoro o merge applicato al momento nel processo di generazione) si decide in M3 misurando tempi e memoria
- **Griglie XYZ** su qualsiasi parametro: forza, preset, blocchi, seed, prompt, metodo di merge; con coda delle griglie da eseguire
- **Effective Block Analyzer**: abbassa un blocco alla volta (o lo porta a 0 o a un valore negativo), genera con lo stesso seed e mostra l'immagine delle differenze. Conferma con le immagini la mappa dei blocchi
- **Esplorazione casuale** ("lancia i dadi"): N merge con pesi per blocco casuali, riproducibili da un seed, entro limiti scelti; si tiene quello che piace
- Più LoRA per immagine (sd-scripts lo supporta: `--lora_weight` e `--lora_multiplier` accettano più valori), DiT a scelta (`--dit`)
- L'inferenza di sd-scripts tiene solo le chiavi `lora_unet_*`: le LoRA PEFT vanno convertite in formato kohya prima di generare, altrimenti sarebbero ignorate senza avviso
- I parametri di generazione e la ricetta del merge vanno nei metadati PNG, così da un'immagine si richiamano le impostazioni

### Rimappatura e conversione (F8)
- **Generazioni di Anima**: LoRA da 28 a 40 o 52 blocchi e merge tra generazioni diverse, con manifest di corrispondenza tra blocchi (sezione 2). Il modello più grande fa da A; i blocchi nuovi tengono i suoi valori oppure ricevono un'approssimazione dai blocchi vicini (opzione). Non si rimappa all'indietro (da 40 a 28): l'app lo rifiuta con un messaggio chiaro
- **Formati LoRA**: PEFT ↔ kohya
- **Prefisso** del checkpoint: `net.` ↔ `model.diffusion_model.`
- **Precisione**: fp32, bf16, fp16; lettura di modelli quantizzati (fp8 e altri) convertendoli prima in precisione piena, salvataggio facoltativo in fp8. Merge, bake ed estrazioni lavorano sempre su pesi in precisione piena

### Controlli di sicurezza (tutte le operazioni)
Messaggi chiari, prima di cominciare, per: architetture o generazioni incompatibili, forme dei tensori diverse, LoRA addestrata per un modello diverso (generazione o formato), modelli Turbo (distillati: si usano con CFG 1 e 8–12 step, e unirli a base o aesthetic cambia il modo giusto di generare), chiavi che non devono andare perse (`llm_adapter`, Semantic Connector). I controlli non sono esaustivi: il consiglio di tenere gli originali finché il risultato non è verificato resta visibile.

## 2. Il modello Anima

> **Verificato sui file reali il 2026-10-30**: dettagli in [DOCS/anima-format.md](DOCS/anima-format.md). Il checkpoint contiene solo il DiT (2,09B parametri, bf16), con 28 blocchi da 16 matrici, più embedder, `final_layer` e un `llm_adapter` di 6 blocchi. Ci sono due prefissi in uso (`net.` e `model.diffusion_model.`). Text encoder Qwen3 0.6B e VAE sono file separati. Le LoRA arrivano in due formati, kohya (sd-scripts) e PEFT (ai-toolkit), e coprono 280 o 448 moduli; una sola include il text encoder.

### Generazioni
| Generazione | Blocchi | Origine | Note |
|---|---|---|---|
| Anima 2B: base, aesthetic, turbo | 28 | CircleStone Labs | turbo è distillato |
| Anima-2.9B (agosto 2026, v1.1 a settembre) | 40 | community | 12 blocchi inseriti copiando quelli vicini; corrispondenza 28→40 pubblicata con il modello |
| Anima-3.8B / "Pro52" | 52 | community | 40→52 ricostruita dalla community confrontando i pesi; la v1.1 ha un "Semantic Connector" (Qwen3.5 4B, chiavi `semantic_attentions.*` e connector) dentro il DiT |

I file da 40 e 52 blocchi sono stati scaricati in `~/Modelli/Anima/` e i dati di queste generazioni verificati sui file reali (M0.7).

### Profilo di architettura
L'app non codifica l'architettura a mano. Usa un **profilo di architettura** dichiarativo, con il numero di blocchi letto dal file:

```python
@dataclass(frozen=True)
class ArchProfile:
    name: str                       # "anima-28", "anima-40", "anima-52"
    detect: Callable[[set[str]], bool]   # riconosce l'architettura dalle chiavi
    block_count: int                # letto dal file, non presunto
    block_of: Callable[[str], str]  # chiave -> gruppo ("blocks.12", "embed", "final", ...)
    block_order: tuple[str, ...]    # ordine degli slider nella UI
    lora_key_map: Callable[[str], str | None]  # chiave LoRA -> chiave del checkpoint
    preserved: tuple[str, ...]      # chiavi da conservare e non unire alla cieca (llm_adapter, Semantic Connector)
```

I **manifest** di corrispondenza tra generazioni (blocchi vecchi, blocchi nuovi, posizioni di inserimento, blocco di origine di ogni blocco nuovo) sono file di dati, non codice. Si compongono (28→40 + 40→52 = 28→52). Profili e manifest nuovi si aggiungono senza toccare il motore.

### Mappa dei blocchi ricavata dai dati
Nessuno ha documentato cosa fa ciascuno dei blocchi di Anima, e la tradizione di SDXL (IN, MID, OUT) non vale per un DiT. La mappa si costruisce dai dati: per ogni LoRA si misura dove si concentra la modifica (norma per blocco e componente), poi si confrontano i gruppi (personaggi contro stili, concetti, dettaglio). Serve varietà: le 262 LoRA dell'utente sono quasi tutte di personaggi, fatte nello stesso modo (r32, α16, attention + MLP); l'utente scarica da Civitai altre LoRA di tipi e trainer diversi. La Libreria LoRA (tipo di ogni LoRA) aiuta a formare i gruppi. Le ipotesi della mappa si confermano poi con l'Effective Block Analyzer di F7.

## 3. Architettura

```
anima_merger_studio/
├── pyproject.toml
├── launcher.py                 # bootstrap: Python di sistema, nessuna dipendenza
├── src/anima_merger/
│   ├── bootstrap/              # installazione riprendibile del runtime
│   │   ├── plan.py             # planner puro: stato → step mancanti
│   │   └── runner.py           # esecuzione step + file marker
│   ├── core/                   # nessun import Qt, testabile da solo
│   │   ├── io.py               # lettura lazy safetensors (lettore nostro, senza mmap), scrittura a stream
│   │   ├── arch/               # ArchProfile, profili Anima 28/40/52, manifest (dati)
│   │   ├── lora_format.py      # lettura kohya/PEFT, conversione tra i due
│   │   ├── precision.py        # dtype, lettura di modelli quantizzati, salvataggio fp8
│   │   ├── remap.py            # F8: rimappatura tra generazioni
│   │   ├── safety.py           # controlli di compatibilità prima di ogni operazione
│   │   ├── weights.py          # BlockWeights, preset, interpolazione, pesi casuali con seed
│   │   ├── methods.py          # weighted sum, add difference, SLERP, Model Stock, cosine
│   │   ├── merge_ckpt.py       # F1
│   │   ├── lora_apply.py       # F2
│   │   ├── lora_merge.py       # F3: merge, sottrazione, resize
│   │   ├── lora_extract.py     # F4 (SVD, eventualmente low-rank su GPU)
│   │   ├── analyze.py          # F5
│   │   ├── compat.py           # F6: misure, confronto tra epoche, suggerimenti
│   │   ├── compat_fix.py       # F6: ortogonalizzazione, proiezione nel null space
│   │   └── jobs.py             # Job, progress callback, cancellazione
│   ├── library/                # Libreria LoRA: indice, metadati, trigger word, tipo, anteprime
│   ├── history/                # Storico dei merge, ricerca, ricette, lettura dei metadati PNG
│   ├── guide/                  # testi delle spiegazioni (dati, non codice), avvisi automatici
│   ├── preview/                # F7: comandi di generazione, profili VRAM, griglie XYZ, analisi dei blocchi
│   ├── runtime_scripts/        # girano nel venv con torch e sd-scripts: generate.py (da Lora Studio)
│   ├── cli.py                  # stesse operazioni da terminale (utile per test e batch)
│   └── ui/                     # PySide6
│       ├── main_window.py
│       ├── pages/              # una pagina per ciascuna funzione F1–F8, Libreria, Storico
│       ├── widgets/
│       │   ├── block_weights.py   # slider per blocco + preset + incolla stringa
│       │   ├── model_picker.py    # drag&drop, recenti, info rapide
│       │   ├── heatmap.py         # visualizzazione per blocco
│       │   ├── image_grid.py      # griglie XYZ e immagini delle differenze
│       │   └── help_card.py       # scheda di spiegazione di un parametro
│       ├── worker.py           # QThread per i job, segnali progress/done/error
│       └── style.py            # QProxyStyle (titoli QGroupBox con emoji)
└── tests/
```

### Principi
- **`core` è indipendente dalla UI**: ogni operazione è una funzione pura `(input, opzioni, progress, cancel) -> risultato`. La GUI e la CLI la chiamano allo stesso modo.
- **Memoria**: tensori letti uno per volta con un lettore nostro (senza mmap, vedi M0.8a), calcolo per singolo tensore, scrittura progressiva. Picco di RAM pari a circa un tensore, non a un modello intero. Device a scelta (CPU/CUDA) e dtype di calcolo fp32, salvataggio in fp16/bf16/fp32 (fp8 facoltativo).
- **Riproducibilità**: ogni file prodotto salva nei metadati safetensors la "ricetta" (sorgenti con hash, metodo, pesi per blocco, seed per i pesi casuali, versione dell'app). La ricetta si può ricaricare nella UI, anche dallo Storico o da un'immagine generata.
- **Cancellazione sicura**: si scrive su `*.partial`, rinominato solo a fine job.
- **Codice riusato da Lora Studio**: copiato e adattato, non importato; i test vengono copiati insieme al codice.

## 4. Runtime auto-installato

Il `launcher.py` gira con il Python di sistema. Il planner puro calcola solo gli step mancanti:

1. controllo hardware (GPU NVIDIA o AMD, versione CUDA, VRAM, spazio su disco)
2. creazione del venv (Python ≤ 3.13 per sicurezza con torch)
3. installazione di torch dall'indice giusto (cu12x, ROCm o CPU)
4. `requirements.lock` con versioni fissate

   Per la 0.1 (deciso il 2026-11-14, M3.3): torch arriva dai requisiti di sd-scripts al commit fissato, provati solo su Linux con NVIDIA; la scelta dell'indice per AMD e per Windows e il file con le versioni fissate sono rimandati; per il venv si accetta anche Python 3.14, con cui la generazione è stata provata in M3.0.
5. sd-scripts a un commit fissato, per F7 (come in Lora Studio)
6. modelli per F7: si collegano quelli che l'utente ha già (accettati dopo verifica di dimensione e SHA-256), altrimenti si scaricano nella cartella dati
7. file marker per ogni step con l'hash di versione: se la versione cambia, l'installazione riparte dallo step giusto

Se il processo viene interrotto, al riavvio si riprende da dove si era fermato. La UI mostra l'avanzamento in una finestra di setup. Le operazioni F1–F6 e F8 non richiedono sd-scripts né i modelli di inferenza: chi non vuole le anteprime può saltare gli step 5 e 6.

## 5. UI e spiegazioni

- **Barra laterale** con le pagine: Merge, Applica LoRA, Merge LoRA, Estrai LoRA, Analisi, Compatibilità, Anteprima, Converti, Libreria LoRA, Storico, Coda, Impostazioni
- **Due modalità**:
  - *Semplice*: pochi controlli, metodi automatici (Model Stock, cosine) e preset descritti a parole ("più stile di B, mantieni la composizione di A")
  - *Avanzata*: griglia completa per blocchi × 4 componenti più gli extra, filtro per nome di tensore, metodi manuali
- **Scheda di spiegazione** su ogni parametro: cosa fa (una riga senza gergo), effetto tipico sul risultato, quando alzarlo o abbassarlo e i segnali di eccesso, e un'etichetta di affidabilità:
  - **certo**: è matematica (forza 0 = LoRA assente, la concatenazione non perde nulla)
  - **probabile**: esperienza comune sui modelli di diffusione, o misurato sulla mappa dei blocchi
  - **da verificare su Anima**: ipotesi non ancora confermate
- **Avvisi automatici** dalle analisi e dai controlli di sicurezza ("somma delle forze 2,3: rischio di immagini bruciate", "questa LoRA non ha moduli adaLN: il cursore non ha effetto", "LoRA a 28 blocchi su un modello a 40: verrà rimappata")
- **Libreria LoRA**: nome reale (dai metadati di training o da Civitai), trigger word, tag di training, anteprime, ricerca e filtri, tipo (personaggio, stile, concetto, dettaglio; dedotto quando possibile e modificabile), generazione e formato rilevati. Le informazioni da Civitai si cercano per hash solo se l'utente lo attiva (sezione 8)
- **Storico**: tutti i merge e le operazioni, ricercabili, con richiamo delle impostazioni; import delle ricette di altri strumenti (metadati di SuperMerger, workflow ComfyUI) dove il formato lo permette
- **Widget pesi per blocco**: slider nell'ordine del profilo (28, 40 o 52 blocchi), con preset, import ed export come stringa compatta e "applica analisi", che propone i pesi a partire dalla differenza per blocco
- **Coda dei job**: più operazioni e griglie in sequenza, con progresso, log e cancellazione
- **i18n**: italiano e inglese con un catalogo proprio senza Qt (`i18n/`, deciso in M4.4d al posto di `QTranslator`, usato solo per i testi standard di Qt), testi delle spiegazioni compresi

## 6. Fasi

| Fase | Contenuto | Fatto quando |
|------|-----------|--------------|
| **0. Ricognizione** | header dei file reali (fatto), `ArchProfile` multi-generazione, manifest, mappa dei blocchi dalle LoRA | profili che riconoscono i file di test a 28, 40 e 52 blocchi; prima mappa dei blocchi |
| **1. Core + CLI** | io, formati LoRA, precisione, rimappatura e conversione (F8), controlli di sicurezza, metodi (weighted sum, add difference, SLERP, Model Stock, cosine), F1, F5, ricette | merge per blocco e conversioni da CLI con test numerici |
| **2. LoRA e compatibilità** | F2, F3 (merge, sottrazione, resize), F4, analisi LoRA, F6 con rimedi e confronto tra epoche | round-trip estrai → applica; F6 riconosce conflitti costruiti apposta; i rimedi riducono il conflitto misurato |
| **3. Runtime e anteprime** | planner + runner + setup, F7 dal codice di Lora Studio: merge temporaneo, griglie XYZ, Effective Block Analyzer, esplorazione casuale | installazione pulita e ripresa dopo kill; griglia di confronto reale con 2 LoRA |
| **4. GUI e guida** | pagine F1–F8, Libreria, Storico, modalità Semplice/Avanzata, schede, avvisi, heatmap | tutte le operazioni utilizzabili dalla GUI con spiegazioni |
| **5. Rifinitura** | i18n, preset, recenti, packaging | release 0.1 |
| *Dopo (0.2+)* | TIES/DARE/DELLA, train difference, ottimizzazione automatica dei pesi (bayesiana con punteggio estetico), LoRA attiva solo per una parte degli step, "Adjust" di dettaglio/contrasto/colore (da ricercare con la mappa dei blocchi) | — |

**Valutate e non adottate** (motivi nel documento della ricerca): ZipLoRA (richiede un addestramento), K-LoRA (lavora durante la generazione, non sui file), fusione di `up` e `down` con zero-padding (non corretta), file "all-in-one" (Anima usa file separati).

## 7. Test

- Unit test sul core con **modelli sintetici minuscoli**, generati con le stesse chiavi dei profili Anima (28, 40 e 52 blocchi) ma tensori piccoli: veloci e deterministici
- Proprietà da verificare: α=0 → A identico, α=1 → B identico; bake + estrazione al rank pieno ≈ identità; somma dei pesi conservata; rimappatura 28→40→52 uguale a 28→52; conversione PEFT → kohya → PEFT identica; resize al rank pieno ≈ identità
- F6 su LoRA sintetiche con conflitti noti: stessa direzione, opposte, ortogonali; i rimedi rendono ortogonali le modifiche dove previsto
- Controlli di sicurezza: ogni combinazione incompatibile nota viene rifiutata con il suo messaggio
- Test della UI headless con `QT_QPA_PLATFORM=offscreen`
- Test del planner di bootstrap come funzione pura (stato in → step out)
- F7 e le prove su modelli reali sono test manuali con limite di memoria, registrati in `DOCS/milestones.md`

## 8. Questioni aperte

1. ~~Formato dei checkpoint~~: solo DiT, verificato (vedi `DOCS/anima-format.md`).
2. ~~Formati LoRA~~: kohya e PEFT, verificati sui file reali.
3. ~~Licenza~~: **GPL-3.0-or-later**, decisa il 2026-10-30 (compatibile con il codice riusato da Lora Studio). Restano da riportare in `THIRD_PARTY_NOTICES.md` le parti di terzi del codice copiato.
4. ~~Anteprima nella 0.1~~: sì, anticipata (F7).
5. ~~Prefisso del checkpoint in output~~: **`net.` per default**, con l'opzione "mantieni il prefisso del modello A". sd-scripts e ComfyUI accettano entrambi i prefissi e sd-scripts salva con `net.`; le chiavi `llm_adapter` vanno sempre mantenute, perché ComfyUI riconosce Anima da quelle (dettagli in `DOCS/anima-format.md`). Forge non ancora verificato.
6. Quanto dell'effetto di una LoRA leggera sopravvive all'arrotondamento bf16 dopo il bake.
7. ~~Manifest delle generazioni~~: **file di dati nostri con solo i numeri**, presi da `expand_manifest.json` di Anima-2.9B e dai metadati di Anima-3.8B, e confermati sui pesi reali (M0.7, dettagli in `DOCS/anima-format.md`). Licenza da riguardare prima di un'eventuale pubblicazione.
8. ~~Generazioni a 40 e 52 blocchi in sd-scripts~~: al commit fissato (`690ea7f`) la configurazione ha `num_blocks: 28` e un modello a 40 blocchi viene rifiutato con un errore; **basta che il nostro script di generazione legga il numero di blocchi dal file**, senza cambiare commit (provato su Anima-2.9B in M3.0, 2026-11-14). I 52 blocchi non sono provati.
9. **Civitai nella Libreria**: la ricerca per hash invia gli hash dei file a un servizio esterno, quindi resta disattivata finché l'utente non la attiva. Da verificare se funziona senza chiave API; se servisse una chiave, va in `data/config` dentro la cartella dell'app, in chiaro, e l'app lo spiega (decisione C di M5r9, 2026-12-17: tutti i dati nella cartella dell'app, niente portachiavi di sistema; `CLAUDE.md` lo ricorda).
