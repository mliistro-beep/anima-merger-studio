# Compatibilità

Controlla se le LoRA si ostacolano a vicenda e manda una coppia a Correggi conflitto.

[Manuale d'uso](index.md)

![La pagina Compatibilità con le mappe a calore di una coppia](../../images/compatibility.png)

## A cosa serve

Due LoRA che spingono nelle stesse direzioni negli stessi blocchi possono rovinarsi a vicenda
quando le usi insieme. Questa pagina lo misura dai soli pesi, prima di generare qualsiasi cosa.
La seconda modalità, **Epoche di una LoRA**, confronta le epoche di un addestramento: quali
meritano un'anteprima e quali mostrano segni di sovraddestramento.

## Un controllo tipico, passo per passo

1. Lascia **LoRA usate insieme** e aggiungi da 2 a 8 LoRA in **LoRA da controllare**, ognuna con
   la **Forza** che useresti.
2. Premi **Controlla**. Il resoconto dà una luce per coppia: verde (si toccano appena), gialla,
   rossa (spingono nelle stesse direzioni).
3. **Mappe a calore della coppia**: scegli una coppia per vedere, blocco per blocco, quale LoRA
   ha più energia e dove le due si sovrappongono più di quanto darebbe il caso.
4. Poi, secondo quello che ti serve: **Usa nel Merge LoRA** (uniscile), **Prova nell'Anteprima**
   (guarda immagini con tutte e due) oppure **Correggi conflitto** per una coppia rossa.

I numeri sono misure esatte dei pesi (certo); se una sovrapposizione rovini le immagini non si
sa (da verificare su Anima). La prova finale è un'anteprima.

## Opzioni

<!-- generated: the options of the page, from the guide cards; do not edit by hand -->

### LoRA da controllare

*Riga di comando:* `--lora`

**Che cosa fa.** Una LoRA che pensi di usare insieme alle altre della lista: in un merge, oppure caricarla insieme alle altre in Krita o ComfyUI. Il controllo prende da 2 a 8 LoRA; ognuna ha la sua Forza, i suoi Pesi per blocco e il suo Fatta per.

**Effetto tipico.** Ogni coppia viene misurata solo dai pesi, senza generare un'immagine: il coseno (le due LoRA spingono gli stessi pesi nello stesso verso?), la sovrapposizione oltre il caso (usano le stesse direzioni?) e la forza della loro somma, su tutto il modello, per blocco, per parte del blocco e nei moduli che leggono il prompt. Ogni misura ha una luce, verde, gialla o rossa. I numeri sono certi; cosa significa una luce per le immagini è da verificare su Anima, e i limiti delle luci sono una prima taratura. Le LoRA vengono solo lette e non si scrive niente se non salvi il risultato. Ci vogliono pochi secondi per coppia (probabile).

**Quando usarlo.** Prima di unire delle LoRA o di caricarle insieme: una luce rossa dice dove e perché potrebbero scontrarsi, e i suggerimenti dicono cosa provare.

**Affidabilità.** da verificare su Anima

### Forza

*Riga di comando:* `--strength`

**Che cosa fa.** Quanto forte verrà usata la LoRA della riga (predefinito 1).

**Effetto tipico.** Il controllo misura le LoRA come le combinerebbe un merge con queste forze, quindi una forza più bassa rende la somma più piccola. Una forza negativa sottrae la LoRA e trasforma un coseno di +1 in -1. Il numero si scrive con il punto (0.8).

**Quando usarlo.** Dai le forze che pensi di usare: in un merge, oppure come forze delle LoRA in Krita o ComfyUI.

**Affidabilità.** certo

### Pesi per blocco della LoRA

*Riga di comando:* `--weights`

**Che cosa fa.** Con quale forza ogni blocco del transformer usa la LoRA della riga. Il pulsante Pesi... apre l'editor (modalità avanzata).

**Effetto tipico.** Il controllo misura le LoRA con questi pesi applicati, come farebbe un merge. I pesi di ogni LoRA si scrivono per la generazione su cui le LoRA sono misurate (28, 40 o 52 blocchi): la generazione più grande tra loro. Un testo che va bene solo per la generazione della sua LoRA viene rifiutato, e il messaggio dice quale LoRA ha deciso la generazione. Il pulsante aspetta che tutte le LoRA della lista siano state lette.

**Quando usarlo.** Dai i pesi per blocco che pensi di usare. Cosa fa ogni blocco su Anima non è verificato.

**Affidabilità.** da verificare su Anima

### Generazione della LoRA

*Riga di comando:* `--source-blocks`

**Che cosa fa.** Per quale generazione di Anima (28, 40 o 52 blocchi) è stata fatta la LoRA della riga (modalità avanzata, campo Fatta per).

**Effetto tipico.** Se lasci Automatica si usa il timbro lasciato dalla rimappatura di questa app; se non c'è, la generazione più piccola che contiene i blocchi del file, che è un'ipotesi e il rapporto lo dice (probabile). Le LoRA sono misurate sulla generazione più grande tra loro; una LoRA fatta per meno blocchi viene spostata lì in memoria con la mappatura della pagina Converti e rimappa: la mappatura è certa, ma quanto bene una LoRA così funzioni sul modello più grande è da verificare su Anima.

**Quando usarlo.** Sceglila se sai per quale generazione è stata fatta una LoRA, soprattutto se tocca solo i primi blocchi.

**Affidabilità.** da verificare su Anima

### Checkpoint base

*Riga di comando:* `--base`

**Che cosa fa.** Facoltativo: il checkpoint di Anima su cui userai le LoRA, della stessa generazione delle LoRA.

**Effetto tipico.** Con il base il rapporto dice anche quanto è grande la somma degli aggiornamenti rispetto ai pesi che cambia, per esempio 'the sum changes the weights it touches by 1.0%'. Contano solo i tensori che qualche LoRA tocca, non tutto il checkpoint, quindi il numero è più grande della modifica dell'intero modello; non ha ancora una luce. Legge quei tensori del checkpoint: circa 20 secondi su un disco veloce con il file già in cache, di più su un disco lento (probabile). Un checkpoint di un'altra generazione, o senza le forme che le LoRA cambiano, viene rifiutato.

**Quando usarlo.** Indicalo quando vuoi sapere quanto le LoRA insieme cambiano il modello; lascialo vuoto per un controllo più rapido.

**Affidabilità.** probabile

### Epoche di una LoRA

*Riga di comando:* `--epochs`

**Che cosa fa.** Le epoche di un addestramento da confrontare: nella pagina la modalità Epoche di una LoRA, una cartella (fino a 200 file) oppure da 2 a 30 file; lo stesso da riga di comando.

**Effetto tipico.** Risponde, solo dai pesi, a come cambia la LoRA da un'epoca all'altra, quali epoche vale la pena provare in anteprima e se le ultime mostrano un segno di stracottura. Un segno o una candidata è un risultato, non un errore. I numeri sono certi; cosa significano per le immagini è da verificare su Anima.

**Quando usarlo.** Dopo un addestramento, per scegliere le epoche da provare con un'immagine di prova invece di provarle tutte. Indica la cartella in cui l'addestramento ha salvato le epoche, oppure scegline alcune.

**Affidabilità.** da verificare su Anima

### Mappe a calore della coppia

*Riga di comando:* `--heatmap`

**Che cosa fa.** Due mappe della coppia scelta nella lista (prima la coppia peggiore): l'energia di ogni LoRA per blocco e la sovrapposizione oltre il caso per blocco.

**Effetto tipico.** La prima mappa confronta dove le due LoRA mettono la loro energia: ogni blocco è la quota della prima LoRA meno la quota della seconda, in punti percentuali dell'energia di ciascuna, quindi un blocco positivo è dove la prima è più forte. La seconda mappa è la sovrapposizione oltre il caso, da 0 a 1, solo nei blocchi in cui entrambe le LoRA hanno una quota reale della loro energia: gli altri non vengono giudicati nemmeno dal rapporto e non mostrano dati. Passa il mouse su una cella per leggerne il valore. I numeri sono certi; se una sovrapposizione alta rovini le immagini, e cosa fa ogni blocco su Anima, è da verificare su Anima.

**Quando usarlo.** Guarda i blocchi in cui la sovrapposizione è alta: lì le due LoRA con più probabilità si fanno concorrenza, ed è lì che i pesi per blocco di un suggerimento tengono fuori una delle due.

**Dettagli.** Nel terminale la tabella della coppia peggiore ha una barra per blocco: + dove le due LoRA spingono nella stessa direzione, - dove spingono in direzioni opposte. Nella sua colonna del semaforo G, Y e R sono verde, giallo e rosso, e . segna un blocco dove una LoRA ha una quota piccola della sua energia, che non viene giudicato.

**Affidabilità.** da verificare su Anima

### Salva JSON

*Riga di comando:* `--json`

**Che cosa fa.** Salva tutto il rapporto in un file JSON, per un programma o per un confronto successivo: il controllo delle LoRA, oppure il confronto delle epoche (un documento di tipo suo, compat\_epochs).

**Effetto tipico.** Il file si scrive dal risultato già calcolato: non si rilegge niente. Deve essere un file nuovo che finisce in .json, in una cartella che esiste; non si sovrascrive mai niente. Il documento ha uno schema\_version (ora 1), nessuna data e nessun nome di cartella, solo i nomi dei file, quindi si può condividere. Un numero che non è definito vale null.

**Quando usarlo.** Usalo per tenere le misure di una combinazione, o per confrontarle con i tuoi script.

**Affidabilità.** certo

### Salva CSV

*Riga di comando:* `--csv`

**Che cosa fa.** Salva le misure come tabella: per le LoRA una riga per coppia e ambito (totale, blocco, componente, prompt, text encoder), con i numeri e le luci; per le epoche una riga per epoca e ambito (totale, blocco, componente).

**Effetto tipico.** La tabella si scrive dal risultato già calcolato. Deve essere un file nuovo che finisce in .csv, in una cartella che esiste; non si sovrascrive mai niente.

**Quando usarlo.** Usalo per ordinare o disegnare le misure in un foglio di calcolo.

**Affidabilità.** certo

<!-- end of the generated options -->
