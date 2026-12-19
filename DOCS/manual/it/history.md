# Storico

Ritrova quello che hai creato in passato e recupera le sue impostazioni.

[Manuale d'uso](index.md)

![La pagina Storico con una voce selezionata](../../images/history.png)

## A cosa serve

Ogni lavoro che l'app esegue viene scritto nello Storico: il comando, quando è stato eseguito,
come è finito, i file che ha letto (con i loro hash) e quelli che ha scritto, con la prima
immagine per un'anteprima. Ritrovi un merge del mese scorso, vedi come è stato fatto e lo rifai
con una modifica.

## Ritrovare e riusare un lavoro, passo per passo

1. Scrivi nel campo di ricerca (un nome di file, parte di un percorso, un hash, un errore),
   oppure filtra per comando, esito o origine.
2. Seleziona una voce per vederne il dettaglio.
3. **Carica nella pagina** apre la pagina di quell'operazione con le stesse impostazioni. Per
   un'immagine, **Usa nell'Anteprima** rimette le sue impostazioni nella pagina Anteprima.
4. Copia la riga di comando per eseguire lo stesso lavoro in un terminale.

**Aggiungi file** mette nello Storico file fatti da questa app che non ci sono (per esempio file
fatti su un altro computer): la loro ricetta viene letta dal file. **Togli dallo Storico** toglie
voci dalla lista; nessun modello o immagine viene cancellato.

## Opzioni

<!-- generated: the options of the page, from the guide cards; do not edit by hand -->

### Storico

*Riga di comando:* `argomento ACTION`

**Che cosa fa.** Lo Storico elenca le operazioni eseguite dall'app, dalla finestra o dal terminale (merge, bake, lora-merge, lora-resize, extract, convert, remap, compat, compat-fix, analyze, compare, blockmap, generate, grid, blocks, explore): riga di comando, cartella, ora d'inizio, durata, esito (finita, fallita, annullata), ultimo errore, file scritti e modelli letti.

**Effetto tipico.** Ogni operazione si registra da sola quando finisce, quindi non devi fare nulla. Lo Storico legge ed elenca soltanto: non sposta, non cambia e non cancella mai un file, e i file potrebbero essere stati spostati o cancellati nel frattempo. È conservato in history.jsonl nella cartella dei dati, privato per te (contiene percorsi completi, mai messi nei file che l'app condivide); si tengono le ultime 10.000 voci (meno solo se sono molto grandi: il file resta sotto circa 48 MB). Senza un'azione il comando mostra le ultime 20 voci.

**Quando usarlo.** Ritrovare come è stato fatto un modello o un'immagine, quali modelli ha letto un'esecuzione, perché è fallita o dove sono finiti i suoi file.

**Dettagli.** Riga di comando, esito, tempi e file scritti sono certi. Lo SHA-256 di un modello letto viene dalla ricetta salvata nel file scritto: certo per quel file; senza un file così (un'esecuzione fallita, un'anteprima, un'analisi), o quando due modelli letti hanno lo stesso nome di file, risulta 'non noto'. Un controllo (il pulsante Controlla) e i comandi che mostrano o preparano soltanto non vengono registrati. Se il file dello Storico non si può scrivere l'operazione va avanti lo stesso e un avviso lo dice.

**Affidabilità.** certo

**Valori:**

- **list** (certo): Le voci, dalla più recente, una per riga: id breve, ora locale, esito, comando, durata, primo file scritto o l'errore. Nella pagina sono tutte elencate, con la casella Cerca e i filtri Esito, Comando e Origine.
- **search** (certo): Le voci che contengono TEXT (maiuscole e minuscole non contano) nella riga di comando, in un percorso, in un hash o nell'errore: per esempio il nome di un modello, per vedere ogni esecuzione che l'ha letto o scritto.
- **show** (certo): Tutto di una voce: la riga di comando intera, la cartella, i file scritti con la loro dimensione, i modelli letti con lo SHA-256 quando è noto, e l'errore. Bastano i primi caratteri dell'id (almeno 4) quando una sola voce comincia così.
- **add** (certo): Aggiunge file fatti prima dello Storico, o con altri programmi: un .safetensors con una ricetta di questa app (l'operazione e i modelli della sua ricetta), oppure un .png con le impostazioni di questa app (certo) o i parameters di A1111 / Forge (probabile). Non si esegue nessun comando: la voce è segnata "aggiunta", la sua ora è quella del file e la durata non è nota. I modelli che nomina si cercano per SHA-256 (certo) o per nome (probabile) nella Libreria LoRA e accanto al file; uno non trovato viene lasciato fuori. Un file già nello Storico non si aggiunge due volte; un .safetensors senza ricetta di questa app viene rifiutato, con il motivo.

<!-- end of the generated options -->
