# Riga di comando

Le stesse operazioni da un terminale.

[Manuale d'uso](index.md)

Ogni operazione della finestra si può eseguire anche da un terminale, con gli stessi controlli e
la stessa sicurezza: la finestra stessa esegue i suoi lavori così. Dalla cartella dell'app:

```bash
data/venv/bin/anima-merger --help
data/venv/bin/anima-merger merge --help
```

Funziona anche `python3 launcher.py COMANDO ...`, che prima installa il runtime se manca.
L'aiuto dei comandi è in inglese.

| Comando | Che cosa fa |
| --- | --- |
| `merge` | merge di due o più checkpoint, con pesi per blocco |
| `bake` | applica una o più LoRA dentro un checkpoint |
| `lora-merge` | unisce più LoRA in una |
| `lora-resize` | abbassa il rank di una LoRA |
| `extract` | estrae una LoRA dalla differenza tra due checkpoint |
| `convert` | cambia la precisione, il formato della LoRA o il prefisso di un file |
| `remap` | porta una LoRA su una generazione più grande |
| `analyze`, `compare` | guarda dentro un file; confronta due checkpoint |
| `inspect` | dice che cos'è ogni file di modello, dalla sua intestazione |
| `blockmap` | mostra dove ogni LoRA cambia il modello, per blocco e parte |
| `compat`, `compat-fix` | controlla delle LoRA usate insieme; corregge un conflitto |
| `recipe` | mostra la ricetta conservata in un file fatto dall'app |
| `generate`, `grid`, `blocks`, `explore` | le anteprime |
| `setup`, `models` | installa il runtime; collega o scarica i modelli delle anteprime |
| `library`, `history` | la Libreria LoRA e lo Storico |
| `license` | la licenza, l'avviso e i crediti |
| `gui` | apre la finestra |

`anima-merger COMANDO --help` elenca le opzioni di un comando; le opzioni sono le stesse dei campi
della pagina, e le loro schede sono nelle pagine di questo manuale (*Riga di comando* sotto ogni
opzione).
