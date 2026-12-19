# Libreria LoRA

Sfoglia le tue LoRA con le parole di attivazione, i tag e le anteprime.

[Manuale d'uso](index.md)

![La Libreria LoRA con un addestramento selezionato](../../images/library.png)

## A cosa serve

La Libreria legge le cartelle di LoRA che le indichi ed elenca ogni addestramento una volta
sola, con le sue epoche, la generazione, le parole trigger, i tag, i dati di addestramento e le
immagini. Puoi aggiungere il tuo tipo, i tuoi tag e le tue note. Le copie dello stesso file in
altre cartelle vengono mostrate, non elencate due volte.

## Per cominciare, passo per passo

1. **Cartelle...**: aggiungi le cartelle dove tieni le tue LoRA.
2. **Scansiona**: la Libreria legge i file; l'avanzamento è nella [Coda](queue.md). Premilo di
   nuovo dopo aver aggiunto nuove LoRA.
3. Cerca per nome, parola trigger, tag o nota, oppure filtra per tipo, generazione e formato.
4. Seleziona un addestramento. La lista **Epoca** mostra i suoi file; **Usa questa epoca**
   sceglie quella che la Libreria mostra. Le schede contengono i tuoi dati (**Tipo**,
   **Parole trigger**, **I tuoi tag**, **Nota**, poi **Salva**) e quello che dice il file
   (**Generale**, **Addestramento**, **Epoche**, **Tag**, **Immagini**, **Civitai**).

Da qui una LoRA va direttamente nelle altre pagine: **Analizza**, **Rimappa...**,
**Prova nell'Anteprima**, **Aggiungi a Compatibilità**. **Tieni solo questa epoca...** e
**Sposta nel cestino...** fanno pulizia nella cartella di un addestramento; tutti e due chiedono
prima di fare qualsiasi cosa, e i file finiscono nel cestino, non vengono cancellati per sempre.

Le ricerche su Civitai sono spente finché non le accendi nelle [Impostazioni](settings.md),
scheda *Libreria e Civitai*. A quel punto la Libreria chiede a Civitai di un file tramite il suo
hash: non serve un account.

## Opzioni

<!-- generated: the options of the page, from the guide cards; do not edit by hand -->

### Libreria LoRA

*Riga di comando:* `argomento ACTION`

**Che cosa fa.** La Libreria elenca le LoRA delle cartelle che scegli, una voce per addestramento: le epoche di uno stesso addestramento (stessa cartella, stesso nome di output) stanno insieme, con l'ultima epoca in vista, oppure quella che hai scelto. Con loro restano il tipo, le parole trigger, i tag e la nota che scrivi tu.

**Effetto tipico.** Di ogni file si leggono solo l'intestazione e i piccoli tensori alpha: nessuna LoRA viene mai modificata, spostata o cancellata. Quello che la Libreria sa sta in library.json nella cartella dei dati. Senza un'azione il comando mostra le cartelle, quanti addestramenti e file ci sono e i dati che aspettano un file sparito.

**Quando usarlo.** Aggiungi le cartelle in cui tieni le LoRA (i tuoi addestramenti, la cartella loras di Krita o di ComfyUI), scansionale, poi trova una LoRA per nome, parola trigger, tag o tipo invece di aprire un file alla volta.

**Affidabilità.** certo

**Valori:**

- **folders** (certo): Elenca le cartelle della Libreria; add CARTELLA e remove CARTELLA le cambiano. Sottocartelle e collegamenti a cartelle sono compresi. Togliere una cartella toglie i suoi file dalla Libreria; i tuoi dati restano, in attesa.
- **scan** (certo): Legge i file nuovi e quelli cambiati. La prima scansione di qualche centinaio di LoRA dura circa un minuto; le successive leggono solo quello che è cambiato (secondi). Ctrl+C la ferma e tiene quello che ha letto.
- **list** (certo): Una riga per addestramento: tipo, generazione, formato, numero di epoche, parole trigger e cartella. Nella pagina la casella Cerca trova parole in nomi, parole trigger, tag, tipo e nota; Tipo, Generazione, Formato e Cartella filtrano; Dati in attesa elenca i dati che aspettano un file sparito.
- **show** (certo): Un addestramento con le sue epoche e tutto quello che dice uno dei suoi file: nome reale, generazione, formato, rank e alpha, parte text encoder, dataset, tag delle didascalie, impostazioni dichiarate, SHA-256 se è noto.
- **set** (certo): Scrive i tuoi dati sull'addestramento di un file. Nella pagina: la tendina Epoca (o la scheda Epoche) sceglie il file; la scheda I tuoi dati, la prima (Tipo; Parole trigger, che sostituiscono le parole proposte, e Usa le parole proposte per tornare a quelle; I tuoi tag; Nota; poi Salva), Usa questa epoca per fare di quel file l'epoca scelta, Mostra l'ultima epoca per dimenticarla. Con Solo questo file i dati vanno solo su quel file e prevalgono su quelli del suo addestramento.
- **forget** (certo): Dimentica i dati che aspettano un file sparito: nella pagina Dimentica per quelli scelti in Dati in attesa, Dimentica tutto per tutti. I dati il cui file c'è non vengono mai toccati.
- **import-labels** (certo): Prende i tipi da un file di etichette (un CSV con path,type,note e una riga per cartella, il file della mappa dei blocchi) per gli addestramenti che non hanno ancora un tipo; i tipi che hai scelto restano.

<!-- end of the generated options -->
