# Manuale d'uso

[English](../en/index.md) · [README](../../../README.it.md)

Anima Merger Studio fa merge, bake, conversioni e controlli di checkpoint e LoRA del modello di
immagini Anima, con pesi per blocco. Questo manuale mostra a cosa serve ogni pagina e come
usarla, passo per passo. Sotto i passi, ogni pagina elenca le sue opzioni con il testo delle loro
schede nell'app.

## Installazione e avvio

Ti servono Linux (x86\_64) con Python 3.12 o più recente e git:

```bash
git clone https://github.com/mliistro-beep/anima-merger-studio.git
cd anima-merger-studio
python3 launcher.py
```

Il primo avvio installa quello che serve all'app (un ambiente Python con torch e sd-scripts,
circa 7 GB) nella cartella `data` accanto al launcher; se viene interrotto, l'avvio successivo
riprende da dove era arrivato. Tutto quello che l'app scrive resta in `data`: impostazioni,
cache, immagini generate, la Libreria e lo Storico. `python3 launcher.py --add-to-menu` aggiunge
l'app al menu delle applicazioni; `python3 launcher.py --uninstall` rimuove l'app e `data`, e
lascia stare le tue cartelle di modelli, LoRA, immagini e risultati.

## Come funziona la finestra

- **Pagine.** La barra laterale le raggruppa: *Modelli* (operazioni che scrivono un file),
  *Controlli* (leggono e misurano), *Archivio* (le tue LoRA, quello che hai fatto, i lavori).
- **Modalità semplice e avanzata.** L'app parte in modalità semplice, con solo le opzioni che
  servono alla maggior parte delle persone. Spunta **Modalità avanzata** in basso a destra per
  avere tutte le opzioni. Passare dall'una all'altra non fa perdere quello che hai scritto.
- **I pulsanti ?.** Ogni opzione, avviso ed errore ha una scheda: che cosa fa, l'effetto
  probabile, quando usarla e un'etichetta di affidabilità.
- **Controlla e Avvia.** **Controlla** prova tutto il lavoro senza scrivere nulla e dice cosa
  correggere. **Avvia** lo esegue nella [Coda](queue.md).
- **I tuoi file sono al sicuro.** I file di partenza vengono solo letti, mai modificati. Un
  risultato viene scritto con un nome temporaneo che finisce in `.partial` e rinominato solo
  quando è completo; un lavoro annullato o non riuscito non lascia nulla di scritto a metà.
  Vengono letti solo file `.safetensors`.
- **Ricette.** Ogni file che l'app scrive conserva come è stato fatto (file di partenza con i
  loro hash, metodo, pesi, versione dell'app). **Carica la ricetta...** rimette quelle
  impostazioni nella pagina.

## Le etichette di affidabilità

![La scheda del metodo di merge](../../images/guide.png)

- **certo**: misurato o esatto (per esempio, un peso 0 dà il modello A invariato).
- **probabile**: ben fondato, non misurato su Anima.
- **da verificare su Anima**: un'ipotesi ragionevole che nessuno ha ancora controllato sulle
  immagini di Anima.

## Pagine

Modelli:

- [Merge](merge.md): merge di checkpoint con pesi per blocco.
- [Bake LoRA](bake.md): scrivere delle LoRA dentro un checkpoint.
- [Merge LoRA](lora-merge.md): unire più LoRA in una.
- [Resize LoRA](lora-resize.md): abbassare il rank di una LoRA.
- [Estrai LoRA](extract.md): una LoRA dalla differenza tra due checkpoint.
- [Converti e rimappa](convert.md): precisione, formato, prefisso; LoRA su una generazione più
  grande.

Controlli:

- [Analisi](analysis.md): guardare dentro un file, o confrontare due checkpoint.
- [Compatibilità](compatibility.md): le LoRA si ostacolano?
- [Correggi conflitto](compat-fix.md): riscrivere una LoRA senza quello che condivide con
  un'altra.
- [Anteprima](preview.md): immagini, griglie, analisi dei blocchi, merge casuali.

Archivio:

- [Libreria LoRA](library.md): le tue LoRA con parole trigger, tag e immagini.
- [Storico](history.md): quello che hai fatto, e le sue impostazioni.
- [Coda](queue.md): i lavori e il loro registro.
- [Impostazioni](settings.md): cartelle, scheda grafica, lingua, Civitai.

Inoltre:

- [Runtime e modelli](runtime.md): quello che serve alle anteprime.
- [Problemi e cosa fare](problems.md): gli errori più comuni in parole semplici.
- [Riga di comando](command-line.md): le stesse operazioni da un terminale.
