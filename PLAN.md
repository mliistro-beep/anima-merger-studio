# Anima Merger Studio — Piano

App desktop (PySide6) per unire, applicare, estrarre e analizzare checkpoint e LoRA del modello di diffusione **Anima**, con controllo per blocco e runtime auto-installato. Vuole essere completa ma adatta anche ai meno esperti: spiega in modo pratico l'effetto dei parametri, prevede quali LoRA si mescolano male e permette di verificarlo con anteprime generate.

## 1. Funzionalità

| # | Operazione | Input | Output |
|---|------------|-------|--------|
| F1 | Merge di checkpoint | 2–3 checkpoint + pesi per blocco | checkpoint `.safetensors` |
| F2 | LoRA → checkpoint ("bake") | checkpoint + N LoRA con forza per blocco | checkpoint |
| F3 | Merge di LoRA | N LoRA + pesi, rank di destinazione | LoRA |
| F4 | Estrazione LoRA | checkpoint base + checkpoint tunato, rank | LoRA |
| F5 | Analisi | checkpoint o LoRA (uno o due) | report a schermo + export JSON/CSV |
| F6 | Compatibilità LoRA | 2 o più LoRA con le forze previste | rapporto con semaforo, heatmap per blocco e suggerimenti |
| F7 | Anteprima | checkpoint (anche prodotto dall'app) + LoRA + prompt e seed | immagini e griglie di confronto |

### Metodi di merge (F1, F3)
- **Weighted sum**: `A·(1−α) + B·α`
- **Add difference**: `A + (B − C)·α`
- **Train difference** (in un secondo momento)
- Per i LoRA: concatenazione dei rank (senza perdite) oppure fusione con SVD fino al rank scelto, con l'energia conservata indicata per ogni modulo. Non si fondono `up` e `down` separatamente, perché il risultato non è la somma delle modifiche

### Analisi (F5)
- **Metadati**: header safetensors, metadati di training (`ss_*`), dtype, numero di parametri, dimensione
- **Struttura**: architettura rilevata, elenco blocchi, chiavi mancanti o in più rispetto al riferimento
- **LoRA**: rank/alpha per modulo, norma effettiva di ciascun modulo (`‖B·A‖·alpha/rank`), heatmap per blocco che mostra *dove* agisce la LoRA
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

### Anteprima (F7)
Anticipata rispetto al primo piano, riusando il codice di Anima LoRA Studio (`~/Sviluppo/anima_lora_trainer_app`):
- `runtime_scripts/generate.py` (inferenza con `anima_minimal_inference` di sd-scripts, sampler ER-SDE/Euler, profili di memoria con ripiego automatico in caso di out-of-memory), `profile_choice.py`, `samplers.py`
- `preview/vram_profile.py`, `preview/inference_command.py`, `system/gpu_info.py`, `system/gpu_memory.py`, `system/background_task.py`, `system/memory_safety.py`
- `runtime/install_plan.py` e `runtime/installer.py` (sd-scripts a un commit fissato, marker per step, file dei modelli collegati con verifica SHA-256)

Da estendere: più LoRA per immagine (sd-scripts lo supporta: `--lora_weight` e `--lora_multiplier` accettano più valori), DiT a scelta (`--dit`, quindi anche un checkpoint appena creato), griglie a seed fisso (A, B, A+B, risultato del merge, forze diverse). L'inferenza di sd-scripts tiene solo le chiavi `lora_unet_*`: le LoRA PEFT vanno convertite in formato kohya prima di generare, altrimenti sarebbero ignorate senza avviso.

## 2. Il modello Anima

> **Verificato sui file reali il 2026-10-30**: dettagli in [DOCS/anima-format.md](DOCS/anima-format.md). Il checkpoint contiene solo il DiT (2,09B parametri, bf16), con 28 blocchi da 16 matrici, più embedder, `final_layer` e un `llm_adapter` di 6 blocchi. Ci sono due prefissi in uso (`net.` e `model.diffusion_model.`). Text encoder Qwen3 0.6B e VAE sono file separati. Le LoRA arrivano in due formati, kohya (sd-scripts) e PEFT (ai-toolkit), e coprono 280 o 448 moduli; una sola include il text encoder.

Anche così l'app non codifica l'architettura a mano. Usa un **profilo di architettura** dichiarativo:

```python
@dataclass(frozen=True)
class ArchProfile:
    name: str                       # "anima-v1"
    detect: Callable[[set[str]], bool]   # riconosce l'architettura dalle chiavi
    block_of: Callable[[str], str]  # chiave -> gruppo ("blocks.12", "embed", "final", ...)
    block_order: tuple[str, ...]    # ordine degli slider nella UI
    lora_key_map: Callable[[str], str | None]  # chiave LoRA -> chiave del checkpoint
```

Profili aggiuntivi (varianti di Anima, formati LoRA di trainer diversi come kohya, diffusers o ComfyUI) si aggiungono senza toccare il motore.

### Mappa dei blocchi ricavata dai dati
Nessuno ha documentato cosa fa ciascuno dei 28 blocchi di Anima, e la tradizione di SDXL (IN, MID, OUT) non vale per un DiT. La mappa si costruisce dai dati: per ogni LoRA si misura dove si concentra la modifica (norma per blocco e componente), poi si confrontano i gruppi (personaggi contro stili, concetti, dettaglio). Serve varietà: le 262 LoRA dell'utente sono quasi tutte di personaggi, fatte nello stesso modo (r32, α16, attention + MLP); l'utente scarica da Civitai altre LoRA di tipi e trainer diversi. Le ipotesi della mappa si confermano poi con F7 (stesso seed, un blocco alla volta).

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
│   │   ├── io.py               # lettura lazy safetensors (safe_open), scrittura a stream
│   │   ├── arch/               # ArchProfile + profili Anima
│   │   ├── lora_format.py      # lettura kohya/PEFT, conversione verso kohya
│   │   ├── weights.py          # BlockWeights, preset, interpolazione
│   │   ├── merge_ckpt.py       # F1
│   │   ├── lora_apply.py       # F2
│   │   ├── lora_merge.py       # F3
│   │   ├── lora_extract.py     # F4 (SVD, eventualmente low-rank su GPU)
│   │   ├── analyze.py          # F5
│   │   ├── compat.py           # F6: misure di compatibilità e suggerimenti
│   │   └── jobs.py             # Job, progress callback, cancellazione
│   ├── guide/                  # testi delle spiegazioni (dati, non codice), avvisi automatici
│   ├── preview/                # F7: comandi di generazione, profili VRAM, griglie (da Lora Studio)
│   ├── runtime_scripts/        # girano nel venv con torch e sd-scripts: generate.py (da Lora Studio)
│   ├── cli.py                  # stesse operazioni da terminale (utile per test e batch)
│   └── ui/                     # PySide6
│       ├── main_window.py
│       ├── pages/              # una pagina per ciascuna funzione F1–F7
│       ├── widgets/
│       │   ├── block_weights.py   # slider per blocco + preset + incolla stringa
│       │   ├── model_picker.py    # drag&drop, recenti, info rapide
│       │   ├── heatmap.py         # visualizzazione per blocco
│       │   └── help_card.py       # scheda di spiegazione di un parametro
│       ├── worker.py           # QThread per i job, segnali progress/done/error
│       └── style.py            # QProxyStyle (titoli QGroupBox con emoji)
└── tests/
```

### Principi
- **`core` è indipendente dalla UI**: ogni operazione è una funzione pura `(input, opzioni, progress, cancel) -> risultato`. La GUI e la CLI la chiamano allo stesso modo.
- **Memoria**: tensori letti uno per volta con `safe_open`, calcolo per singolo tensore, scrittura progressiva. Picco di RAM pari a circa un tensore, non a un modello intero. Device a scelta (CPU/CUDA) e dtype di calcolo fp32, salvataggio in fp16/bf16/fp32.
- **Riproducibilità**: ogni file prodotto salva nei metadati safetensors la "ricetta" (sorgenti con hash, metodo, pesi per blocco, versione dell'app). La ricetta si può ricaricare nella UI.
- **Cancellazione sicura**: si scrive su `*.partial`, rinominato solo a fine job.
- **Codice riusato da Lora Studio**: copiato e adattato, non importato; i test vengono copiati insieme al codice.

## 4. Runtime auto-installato

Il `launcher.py` gira con il Python di sistema. Il planner puro calcola solo gli step mancanti:

1. controllo hardware (GPU NVIDIA o AMD, versione CUDA, VRAM, spazio su disco)
2. creazione del venv (Python ≤ 3.13 per sicurezza con torch)
3. installazione di torch dall'indice giusto (cu12x, ROCm o CPU)
4. `requirements.lock` con versioni fissate
5. sd-scripts a un commit fissato, per F7 (come in Lora Studio)
6. modelli per F7: si collegano quelli che l'utente ha già (accettati dopo verifica di dimensione e SHA-256), altrimenti si scaricano nella cartella dati
7. file marker per ogni step con l'hash di versione: se la versione cambia, l'installazione riparte dallo step giusto

Se il processo viene interrotto, al riavvio si riprende da dove si era fermato. La UI mostra l'avanzamento in una finestra di setup. Le operazioni F1–F6 non richiedono sd-scripts né i modelli di inferenza: chi non vuole le anteprime può saltare gli step 5 e 6.

## 5. UI e spiegazioni

- **Barra laterale** con le pagine: Merge, Applica LoRA, Merge LoRA, Estrai LoRA, Analisi, Compatibilità, Anteprima, Coda, Impostazioni
- **Due modalità**:
  - *Semplice*: pochi controlli e preset descritti a parole ("più stile di B, mantieni la composizione di A")
  - *Avanzata*: griglia completa 28 blocchi × 4 componenti più gli extra
- **Scheda di spiegazione** su ogni parametro: cosa fa (una riga senza gergo), effetto tipico sul risultato, quando alzarlo o abbassarlo e i segnali di eccesso, e un'etichetta di affidabilità:
  - **certo**: è matematica (forza 0 = LoRA assente, la concatenazione non perde nulla)
  - **probabile**: esperienza comune sui modelli di diffusione, o misurato sulla mappa dei blocchi
  - **da verificare su Anima**: ipotesi non ancora confermate
- **Avvisi automatici** dalle analisi ("somma delle forze 2,3: rischio di immagini bruciate", "questa LoRA non ha moduli adaLN: il cursore non ha effetto")
- **Widget pesi per blocco**: slider nell'ordine del profilo, con preset, import ed export come stringa compatta e "applica analisi", che propone i pesi a partire dalla differenza per blocco
- **Coda dei job**: più operazioni in sequenza, con progresso, log e cancellazione
- **i18n**: italiano e inglese fin dall'inizio (`QTranslator`), testi delle spiegazioni compresi

## 6. Fasi

| Fase | Contenuto | Fatto quando |
|------|-----------|--------------|
| **0. Ricognizione** | header dei file reali (fatto), `ArchProfile`, mappa dei blocchi dalle LoRA | profilo che riconosce tutti i file di test; prima mappa dei blocchi |
| **1. Core + CLI** | io, formati LoRA, F1, F5, ricette | merge per blocco da CLI con test numerici |
| **2. LoRA** | F2, F3, F4, analisi LoRA, F6 | round-trip estrai → applica; F6 riconosce conflitti costruiti apposta |
| **3. Runtime e anteprime** | planner + runner + setup, F7 dal codice di Lora Studio | installazione pulita e ripresa dopo kill; griglia di confronto con 2 LoRA |
| **4. GUI e guida** | pagine F1–F7, modalità Semplice/Avanzata, schede, avvisi, heatmap | tutte le operazioni utilizzabili dalla GUI con spiegazioni |
| **5. Rifinitura** | i18n, preset, recenti, packaging | release 0.1 |
| *Dopo* | TIES/DARE/SLERP, train difference | — |

## 7. Test

- Unit test sul core con **modelli sintetici minuscoli**, generati con le stesse chiavi del profilo Anima ma tensori piccoli: veloci e deterministici
- Proprietà da verificare: α=0 → A identico, α=1 → B identico; bake + estrazione al rank pieno ≈ identità; somma dei pesi conservata
- F6 su LoRA sintetiche con conflitti noti: stessa direzione, opposte, ortogonali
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
