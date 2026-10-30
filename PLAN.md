# Anima Merger Studio — Piano

App desktop (PySide6) per unire, applicare, estrarre e analizzare checkpoint e LoRA del modello di diffusione **Anima**, con controllo per blocco e runtime auto-installato.

## 1. Funzionalità

| # | Operazione | Input | Output |
|---|------------|-------|--------|
| F1 | Merge di checkpoint | 2–3 checkpoint + pesi per blocco | checkpoint `.safetensors` |
| F2 | LoRA → checkpoint ("bake") | checkpoint + N LoRA con forza per blocco | checkpoint |
| F3 | Merge di LoRA | N LoRA + pesi, rank di destinazione | LoRA |
| F4 | Estrazione LoRA | checkpoint base + checkpoint tunato, rank | LoRA |
| F5 | Analisi | checkpoint o LoRA (uno o due) | report a schermo + export JSON/CSV |

### Metodi di merge (F1, F3)
- **Weighted sum**: `A·(1−α) + B·α`
- **Add difference**: `A + (B − C)·α`
- **Train difference** (in un secondo momento)
- Per i LoRA: concatenazione dei rank (senza perdite) oppure fusione con SVD fino al rank scelto

### Analisi (F5)
- **Metadati**: header safetensors, metadati di training (`ss_*`), dtype, numero di parametri, dimensione
- **Struttura**: architettura rilevata, elenco blocchi, chiavi mancanti o in più rispetto al riferimento
- **LoRA**: rank/alpha per modulo, norma effettiva di ciascun modulo (`‖B·A‖·alpha/rank`), heatmap per blocco che mostra *dove* agisce la LoRA
- **Confronto tra due modelli**: differenza per blocco (norma L2 di Δ, similarità coseno) per capire quali blocchi cambiano davvero. Serve anche a scegliere i pesi per blocco del merge
- **Controlli di integrità**: NaN/Inf, tensori a zero, dtype incoerenti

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
│   │   ├── weights.py          # BlockWeights, preset, interpolazione
│   │   ├── merge_ckpt.py       # F1
│   │   ├── lora_apply.py       # F2
│   │   ├── lora_merge.py       # F3
│   │   ├── lora_extract.py     # F4 (SVD, eventualmente low-rank su GPU)
│   │   ├── analyze.py          # F5
│   │   └── jobs.py             # Job, progress callback, cancellazione
│   ├── cli.py                  # stesse operazioni da terminale (utile per test e batch)
│   └── ui/                     # PySide6
│       ├── main_window.py
│       ├── pages/              # una pagina per ciascuna funzione F1–F5
│       ├── widgets/
│       │   ├── block_weights.py   # slider per blocco + preset + incolla stringa
│       │   ├── model_picker.py    # drag&drop, recenti, info rapide
│       │   └── heatmap.py         # visualizzazione per blocco
│       ├── worker.py           # QThread per i job, segnali progress/done/error
│       └── style.py            # QProxyStyle (titoli QGroupBox con emoji)
└── tests/
```

### Principi
- **`core` è indipendente dalla UI**: ogni operazione è una funzione pura `(input, opzioni, progress, cancel) -> risultato`. La GUI e la CLI la chiamano allo stesso modo.
- **Memoria**: tensori letti uno per volta con `safe_open`, calcolo per singolo tensore, scrittura progressiva. Picco di RAM pari a circa un tensore, non a un modello intero. Device a scelta (CPU/CUDA) e dtype di calcolo fp32, salvataggio in fp16/bf16/fp32.
- **Riproducibilità**: ogni file prodotto salva nei metadati safetensors la "ricetta" (sorgenti con hash, metodo, pesi per blocco, versione dell'app). La ricetta si può ricaricare nella UI.
- **Cancellazione sicura**: si scrive su `*.partial`, rinominato solo a fine job.

## 4. Runtime auto-installato

Il `launcher.py` gira con il Python di sistema. Il planner puro calcola solo gli step mancanti:

1. controllo hardware (GPU NVIDIA o AMD, versione CUDA, VRAM, spazio su disco)
2. creazione del venv (Python ≤ 3.13 per sicurezza con torch)
3. installazione di torch dall'indice giusto (cu12x, ROCm o CPU)
4. `requirements.lock` con versioni fissate
5. file marker per ogni step con l'hash di versione: se la versione cambia, l'installazione riparte dallo step giusto

Se il processo viene interrotto, al riavvio si riprende da dove si era fermato. La UI mostra l'avanzamento in una finestra di setup.

## 5. UI

- **Barra laterale** con le pagine: Merge, Applica LoRA, Merge LoRA, Estrai LoRA, Analisi, Coda, Impostazioni
- **Widget pesi per blocco**: uno slider per gruppo nell'ordine del profilo, con:
  - preset (piatto, solo input, solo output, rampa, …)
  - import ed export come stringa compatta per copia/incolla
  - "applica analisi", che propone i pesi a partire dalla differenza per blocco
- **Coda dei job**: più operazioni in sequenza, con progresso, log e cancellazione
- **i18n**: italiano e inglese fin dall'inizio (`QTranslator`)

## 6. Fasi

| Fase | Contenuto | Fatto quando |
|------|-----------|--------------|
| **0. Ricognizione** | Scaricare Anima + 2–3 LoRA reali, dump delle chiavi, scrivere `ArchProfile` | profilo che riconosce tutti i file di test |
| **1. Core + CLI** | io, F1, F5 (metadati e struttura), ricette | merge per blocco da CLI con test numerici |
| **2. LoRA** | F2, F3, F4, analisi LoRA | round-trip: estrai → applica ≈ originale entro una tolleranza |
| **3. Bootstrap** | planner + runner + finestra di setup | installazione pulita e ripresa dopo kill |
| **4. GUI** | pagine F1–F5, widget pesi, coda, heatmap | tutte le operazioni utilizzabili dalla GUI |
| **5. Rifinitura** | i18n, preset, recenti, packaging | release 0.1 |
| *Dopo* | TIES/DARE/SLERP, anteprima immagini via ComfyUI/diffusers | — |

## 7. Test

- Unit test sul core con **modelli sintetici minuscoli**, generati con le stesse chiavi del profilo Anima ma tensori piccoli: veloci e deterministici
- Proprietà da verificare: α=0 → A identico, α=1 → B identico; bake + estrazione al rank pieno ≈ identità; somma dei pesi conservata
- Test della UI headless con `QT_QPA_PLATFORM=offscreen`
- Test del planner di bootstrap come funzione pura (stato in → step out)

## 8. Questioni aperte

1. Formato dei checkpoint Anima in circolazione: solo DiT o file "all-in-one" con TE e VAE? Il merge riguarda solo il DiT?
2. Quali formati di LoRA supportare per primi (kohya/sd-scripts, diffusers, ComfyUI)?
3. Licenza dell'app e distribuzione (repo pubblico, eseguibile?)
4. Serve un'anteprima con generazione di immagini già nella 0.1 o può aspettare?
