# Anima Merger Studio

[English](README.md)

Un'app desktop per fare merge, bake, conversioni e controlli di checkpoint e LoRA del modello di
immagini Anima, con pesi per blocco, e una spiegazione semplice di ogni opzione che dice quanto è
certo che funzioni.

![La pagina Analisi: l'energia di una LoRA blocco per blocco, con il resoconto e le sue etichette di affidabilità](DOCS/images/analysis.png)

Licenza: GPL-3.0-or-later. Piattaforma: Linux (x86_64). Python 3.12 o più recente.

## Cosa puoi fare

| | |
| --- | --- |
| **Unire checkpoint con pesi per blocco.** Miscela, somma di una differenza, slerp, Model Stock e altro, con un peso per ciascuno dei 28, 40 o 52 blocchi, scritto come testo o impostato casella per casella. Preset, e preset tuoi salvati.<br><br>![Merge](DOCS/images/merge.png) | **Vedere se le LoRA si ostacolano.** Una spia per ogni coppia, e mappe di calore di dove due LoRA mettono la loro energia e di dove spingono nelle stesse direzioni. Un conflitto si può correggere riscrivendo la LoRA senza la parte che ha in comune con l'altra.<br><br>![Compatibilità](DOCS/images/compatibility.png) |
| **Vedere in anteprima l'effetto.** Immagini e griglie XYZ generate con il tuo checkpoint e le tue LoRA: forza, seed, passi, sampler e altro sugli assi. Le immagini conservano le loro impostazioni.<br><br>![Griglia di anteprima](DOCS/images/preview.png) | **Tenere in ordine le tue LoRA.** La Libreria scansiona le tue cartelle e mostra parole di attivazione, tag, dati di addestramento, epoche, immagini e, se vuoi, la pagina Civitai di ogni file. Le copie dello stesso file compaiono una volta sola.<br><br>![Libreria LoRA](DOCS/images/library.png) |
| **Ritrovare quello che hai fatto.** Lo Storico elenca ogni lavoro con il suo comando, i file e le immagini, e riporta le sue impostazioni nella pagina. Ogni file scritto dall'app conserva la sua ricetta.<br><br>![Storico](DOCS/images/history.png) | **Portare una LoRA su una generazione più recente.** Rimappa una LoRA da 28 blocchi (Anima 2B) a 40 (2.9B) o 52 (3.8B), e cambia la precisione, il formato o il prefisso delle chiavi di un file.<br><br>![Rimappatura](DOCS/images/remap.png) |

Inoltre: applicare una o più LoRA dentro un checkpoint (bake), unire più LoRA in una, ridurre una
LoRA a un rango più basso, estrarre una LoRA dalla differenza tra due checkpoint, confrontare due
checkpoint. Ogni operazione si può lanciare anche dal terminale (`anima-merger --help`).

## Onesta per scelta

Ogni opzione, avviso ed errore ha una scheda che dice cosa fa, l'effetto probabile, quando usarla
e un'etichetta di affidabilità:

- **certo**: misurato o esatto (per esempio, un peso di 0 restituisce il modello A invariato);
- **probabile**: ben fondato, ma non misurato su Anima;
- **da verificare su Anima**: un'ipotesi ragionevole che nessuno ha ancora controllato su immagini
  di Anima.

Le etichette restano in italiano in tutte le lingue. L'app non presenta mai un'ipotesi come un
fatto.

<img src="DOCS/images/guide.png" alt="La scheda del metodo di merge, con un'etichetta per ogni metodo" width="560">

## Requisiti

- Linux x86_64, con Python 3.12 o più recente (con `venv`) e git.
- Circa 7 GB di spazio libero su disco per il runtime che l'app installa (un ambiente Python con
  torch e sd-scripts), più 1,5 GB per il text encoder e il VAE delle anteprime.
- I tuoi checkpoint e LoRA di Anima, come file `.safetensors`. Gli altri formati (`.ckpt`, `.pt`,
  `.bin`) non vengono mai caricati.
- Solo per le anteprime: una scheda grafica NVIDIA con un driver della serie 580 o più recente
  (CUDA 13; provato con il 595), e circa 5,3 GB di memoria video, oppure 1,3 GB con il profilo a
  bassa memoria e 6,4 GB di RAM. Merge, bake, conversioni e analisi girano sul processore.

Non serve nessun account. Le ricerche su Civitai nella Libreria restano spente finché non le
accendi.

## Installazione e avvio

```bash
git clone https://github.com/mliistro-beep/anima-merger-studio.git
cd anima-merger-studio
python3 launcher.py
```

Il primo avvio installa il runtime in `data/` accanto al launcher (diversi GB, ci vuole un po');
se viene interrotto, l'avvio successivo riprende da dove si era fermato. Gli avvii seguenti aprono
direttamente l'app. Tutto quello che l'app scrive (impostazioni, cache, immagini generate,
Libreria, Storico) resta in `data/`.

- `python3 launcher.py --add-to-menu`: aggiunge l'app al menu delle applicazioni.
- `python3 launcher.py --uninstall`: rimuove l'app e tutto quello che ha scritto. Le tue cartelle
  di LoRA, modelli, immagini e risultati non vengono toccate.

## Primi passi

1. Scegli una pagina nella barra laterale: Merge, Bake LoRA, Analisi, Compatibilità, Anteprima,
   Libreria LoRA...
2. Premi **?** accanto a qualsiasi opzione per leggerne la scheda. L'app parte in modalità
   semplice; spunta **Modalità avanzata** in basso per avere tutte le opzioni.
3. Per le anteprime, apri **Runtime e modelli...** nella pagina Anteprima: scarica il text encoder
   e il VAE dalla pagina di Anima su Hugging Face, oppure usa i file che hai già.
4. **Controlla** prova un lavoro senza scrivere nulla; **Avvia** lo esegue. I risultati vengono
   scritti in un file temporaneo e rinominati solo quando il lavoro è completo: i tuoi file di
   partenza non vengono mai modificati.

Il [manuale d'uso](DOCS/manual/it/index.md) mostra ogni pagina passo per passo, con tutte le sue opzioni.

## Limiti noti

- Provata solo su Linux. Windows e macOS non sono ancora supportati.
- Le mappe tra le generazioni (28, 40 e 52 blocchi) vengono dai metadati dei modelli Anima 2.9B e
  3.8B: la corrispondenza è esatta, ma la generazione per cui era stata fatta una vecchia LoRA è
  spesso un'ipotesi, e l'effetto sulle immagini è da verificare.
- Cosa fa ogni blocco nelle immagini di Anima non è noto: l'app mostra misure, non promesse.
- L'elenco dei difetti noti è nel [CHANGELOG](CHANGELOG.md).

## Licenza

Anima Merger Studio è software libero sotto la GNU General Public License, versione 3 o
successive ([LICENSE](LICENSE)). I modelli Anima hanno una loro licenza non commerciale e non
fanno parte di questo repository. Le licenze delle librerie e dei dati che l'app usa sono in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Per gli sviluppatori

Configurazione, test e controlli: [DOCS/CONTRIBUTING.md](DOCS/CONTRIBUTING.md) (in inglese). Il
progetto è in [PLAN.md](PLAN.md) e l'avanzamento in [DOCS/milestones.md](DOCS/milestones.md).

Autore: Mauro Liistro.
