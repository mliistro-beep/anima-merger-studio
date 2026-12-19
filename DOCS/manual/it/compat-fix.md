# Correggi conflitto

Riscrive una LoRA senza la parte che ha in comune con un'altra.

[Manuale d'uso](index.md)

![La pagina Correggi conflitto](../../images/fix-conflict.png)

## A cosa serve

Quando la pagina [Compatibilità](compatibility.md) mostra due LoRA che spingono nelle stesse
direzioni, questa pagina ne riscrive una senza le direzioni che condivide con l'altra. L'altra
LoRA, il riferimento, non viene cambiata.

## Una correzione tipica, passo per passo

1. **Riferimento (resta com'è)**: la LoRA il cui effetto deve restare intero.
2. **LoRA da correggere**: la LoRA da riscrivere. (Il pulsante **Correggi conflitto** della
   pagina Compatibilità le riempie tutte e due.)
3. **Quantità**: 1 toglie tutta la parte condivisa; un valore più piccolo, come 0,5, ne toglie
   la metà.
4. **File di uscita**, poi **Controlla** e **Avvia**.
5. **Controlla di nuovo la coppia** apre Compatibilità con il riferimento e la LoRA corretta,
   per vedere quanta sovrapposizione è rimasta.

Una LoRA corretta perde anche una parte del suo effetto. Provala nell'[Anteprima](preview.md)
insieme al riferimento prima di farci affidamento.

## Opzioni

<!-- generated: the options of the page, from the guide cards; do not edit by hand -->

### Riferimento (resta com'è)

*Riga di comando:* `--keep`

**Che cosa fa.** La LoRA che resta com'è: la correzione toglie dall'altra LoRA la parte che ha in comune con questa.

**Effetto tipico.** Il file viene solo letto, mai cambiato. Deve essere una LoRA .safetensors fatta per Anima, della stessa generazione della LoRA da correggere: la correzione non rimappa, quindi una LoRA da 28 blocchi e una da 40 vengono rifiutate, e il modulo lo dice. Contano solo le direzioni della sua modifica, non la sua forza: la correzione dà lo stesso risultato a qualunque forza userai poi il riferimento.

**Quando usarlo.** Scegli la LoRA il cui aspetto ti importa di più, per esempio il personaggio, e correggi l'altra, per esempio lo stile. Dalla pagina Compatibilità, il pulsante Correggi conflitto di un suggerimento la mette qui per te.

**Affidabilità.** certo

### LoRA da correggere

*Riga di comando:* `--fix`

**Che cosa fa.** La LoRA che viene riscritta come un file nuovo, senza la parte della sua modifica che sta lungo la modifica del riferimento.

**Effetto tipico.** Il file viene solo letto: il risultato è il file di uscita. Rank, alpha, forme e nomi di ogni modulo restano quelli di questa LoRA; in un modulo corretto cambia solo una delle sue due matrici. Deve essere un file diverso dal riferimento, con un contenuto diverso: lo stesso file due volte non lascia niente da togliere e il modulo lo rifiuta; una sua copia si riconosce dalle impronte, quindi Avvia la rifiuta, ma non con Non calcolare l'impronta dei file di partenza. Due epoche dello stesso addestramento sono quasi la stessa cosa, quindi della corretta non resterebbe quasi niente: il controllo avvisa quando ne resta meno del 40%.

**Quando usarlo.** Scegli la LoRA che sei disposto a cambiare. Tieni l'originale: la LoRA corretta è un file nuovo e niente viene sovrascritto.

**Dettagli.** Rifiutati, con cosa fare: un modulo di rank oltre 1024 che va misurato (abbassalo con la pagina Resize LoRA); un risultato con valori che non entrano in fp16 (scrivilo in fp32 o bf16). In nessuno dei due casi viene scritto qualcosa.

**Affidabilità.** certo

### Quantità

*Riga di comando:* `--amount`

**Che cosa fa.** Quanta parte comune viene tolta, da 0 (niente) a 1 (tutta, il valore predefinito).

**Effetto tipico.** Con 1, il lato output e tutte le direzioni, il coseno della coppia e la sua sovrapposizione nei moduli corretti vanno circa a 0 (certo: segue dalla matematica, a meno dell'arrotondamento del tipo di uscita). Un numero più piccolo toglie solo quella quota della parte comune, quindi la LoRA da correggere cambia meno e il conflitto viene solo ridotto. 0.33 è la proiezione morbida dell'articolo (NP-LoRA, arXiv 2511.11051), che l'ha tarata su SDXL con LoRA di soggetto e di stile di rank 8: se per Anima sia meglio 0.33 o 1 è da verificare. Su una coppia vera (un personaggio e una seconda LoRA dello stesso soggetto, coseno 0.083 prima della correzione) la quantità 1 ha dato immagini più pulite e nitide della coppia originale, alle forze 1 e 0.5 (da verificare su Anima: una sola coppia).

**Quando usarlo.** Comincia con 1, usa Controlla per vedere quanto resta della LoRA da correggere, poi genera un'immagine di prova con tutte e due le LoRA. Prova 0.33 se la LoRA corretta ha perso troppo del suo aspetto.

**Dettagli.** In una prova reale il rimedio ha tolto gli artefatti del conflitto (sfocatura, sporcizia, deformazioni) ma non il sovraccarico di due LoRA dello stesso soggetto a piena forza: per quello abbassa le forze (da verificare su Anima, una coppia).

**Affidabilità.** da verificare su Anima

### Lato

*Riga di comando:* `--side`

**Che cosa fa.** Quale lato di ogni modulo viene corretto (modalità Avanzata).

**Effetto tipico.** output (il predefinito) toglie la parte della modifica che scrive nelle stesse direzioni di uscita del riferimento, e cambia solo le matrici up. input toglie la parte lungo le direzioni di ingresso, come nell'articolo, e cambia solo le matrici down. Le LoRA addestrate dallo stesso punto di partenza (per esempio lo stesso seed) condividono gran parte delle direzioni di ingresso, e il lato input allora cancella molto di una LoRA che non c'entra: su alcune LoRA vere addestrate con lo stesso seed il lato output ha tenuto il 92-96% della modifica dove il lato input ha tenuto il 33-38% (probabile: pochi file). Il lato input punta al coseno; la sovrapposizione mostrata dalla pagina Compatibilità può salire o scendere.

**Quando usarlo.** Lascia output a meno che tu voglia seguire esattamente l'articolo e le tue LoRA siano state addestrate da punti di partenza diversi.

**Affidabilità.** da verificare su Anima

**Valori:**

- **output** (probabile): Predefinito: cambia le matrici up; tiene quasi tutta una LoRA che non c'entra addestrata con lo stesso seed (misurato su pochi file).
- **input** (da verificare su Anima): Come nell'articolo: cambia le matrici down; con LoRA addestrate dallo stesso seed può cancellare molto della LoRA da correggere.

### Direzioni

*Riga di comando:* `--directions`

**Che cosa fa.** Quante delle direzioni più forti del riferimento vengono tolte in ogni modulo (modalità Avanzata): vuoto per tutte, o un numero intero da 1 a 1024.

**Effetto tipico.** Ogni modulo del riferimento scrive lungo poche direzioni, la più forte per prima. Con tutte se ne va l'intera parte comune; con un numero come 4 se ne va solo la parte lungo le sue 4 direzioni più forti, quindi la LoRA da correggere viene toccata meno e si toglie meno conflitto. Un modulo che ha meno direzioni del numero perde tutte le sue. I numeri del controllo sono misurati (certo); quale numero sia meglio per le immagini è da verificare su Anima.

**Quando usarlo.** Lascialo vuoto. Prova un numero piccolo se la LoRA corretta ha perso troppo e il conflitto sembra stare solo nelle direzioni più forti.

**Affidabilità.** da verificare su Anima

### Blocchi da correggere

*Riga di comando:* `--blocks`

**Che cosa fa.** Corregge solo alcuni blocchi del transformer (modalità Avanzata): numeri di blocco e intervalli compresi, separati da virgole, per esempio 0-13,20. Vuoto corregge tutti i blocchi.

**Effetto tipico.** Vengono corretti solo i moduli di quei blocchi; ogni altro modulo viene copiato com'è (convertito se la precisione di uscita è diversa). Il coseno e la sovrapposizione di tutta la coppia allora non vanno a 0, perché i blocchi copiati tengono quello che hanno in comune con il riferimento (certo: segue dalla costruzione); il rapporto lo dice, e la sua tabella per blocco mostra i blocchi corretti che scendono. Un blocco che la generazione delle LoRA non ha (per esempio 30 con 28 blocchi) viene rifiutato.

**Quando usarlo.** Usalo quando la pagina Compatibilità mostra che le due LoRA si scontrano solo in pochi blocchi, per esempio 14-18: il resto della LoRA da correggere resta intatto.

**Affidabilità.** certo

### Riferimento fatto per

*Riga di comando:* `--keep-source-blocks`

**Che cosa fa.** La generazione per cui è stato fatto il riferimento, se la conosci (modalità Avanzata): Automatica, 28, 40 o 52 blocchi.

**Effetto tipico.** Con Automatica si usa il segno lasciato da una rimappatura precedente, altrimenti la generazione più piccola che contiene i blocchi del file, che è una stima e il controllo lo dice (probabile). Le due LoRA devono essere della stessa generazione: la correzione non rimappa. Le generazioni sotto quello che chiedono i blocchi del file sono spente nella lista, con il motivo nel suggerimento.

**Quando usarlo.** Lascia Automatica a meno che il modulo dica che le due LoRA sono di due generazioni e tu sappia che la stima è sbagliata, per esempio una LoRA fatta per 40 blocchi che ha moduli solo nei primi 28.

**Affidabilità.** probabile

### LoRA da correggere fatta per

*Riga di comando:* `--fix-source-blocks`

**Che cosa fa.** La generazione per cui è stata fatta la LoRA da correggere, se la conosci (modalità Avanzata): Automatica, 28, 40 o 52 blocchi.

**Effetto tipico.** Come per il riferimento: con Automatica il segno di una rimappatura precedente, altrimenti la generazione più piccola che contiene i blocchi del file (una stima, detta nel controllo). Le due LoRA devono essere della stessa generazione. Se sono davvero di due generazioni, rimappane prima una con la pagina Converti e rimappa.

**Quando usarlo.** Lascia Automatica a meno che la stima sia sbagliata.

**Affidabilità.** probabile

### Precisione

*Riga di comando:* `--precision`

**Che cosa fa.** Il tipo di numeri in cui viene salvata la LoRA corretta (modalità Avanzata).

**Effetto tipico.** keep (il predefinito) usa il tipo della LoRA da correggere; fp32, bf16 e fp16 la convertono. Non c'è fp8: i valori di una LoRA sono troppo piccoli. I calcoli si fanno in float32; bf16 e fp16 poi arrotondano i numeri corretti, quindi il coseno dopo la correzione può non essere esattamente 0: il controllo avvisa quando non lo è, e fp32 lo tiene a 0. Cosa fa l'arrotondamento alle immagini è da verificare su Anima.

**Quando usarlo.** Lascia keep a meno che tu abbia un motivo. Scegli fp32 se il controllo avvisa che l'arrotondamento ha lasciato una parte del conflitto.

**Affidabilità.** da verificare su Anima

**Valori:**

- **keep** (certo): Predefinito: il tipo della LoRA da correggere.
- **fp32** (certo): Converte il risultato in fp32; il coseno dopo la correzione resta a 0.
- **bf16** (da verificare su Anima): Converte il risultato in bf16; l'arrotondamento può lasciare una piccola parte del conflitto, e il suo effetto sulle immagini non è verificato.
- **fp16** (da verificare su Anima): Converte il risultato in fp16; l'arrotondamento può lasciare una piccola parte del conflitto, e il suo effetto sulle immagini non è verificato.

### Metadati

*Riga di comando:* `--metadata`

**Che cosa fa.** Cosa contengono i metadati della LoRA corretta oltre alla ricetta (modalità Avanzata).

**Effetto tipico.** La ricetta viene sempre salvata (la vedi con Mostra ricetta). first (il predefinito) copia i metadati della LoRA da correggere senza le impronte, ss\_network\_args e le voci di rank e alpha, di cui la correzione non risponde. merged non è una copia: contiene la ricetta, la versione del modello base e il modulo di rete quando sono testo semplice, e le frequenze dei tag. minimal è lo stesso senza i tag. all tiene i metadati di tutte e due le LoRA sotto i prefissi lora1. e lora2., più la ricetta. first e all copiano i testi come sono, senza controllare cosa dicono; le voci con caratteri di controllo o troppo lunghe vengono saltate, con un avviso. Dei metadati troppo grandi vengono rifiutati.

**Quando usarlo.** Lascia first a meno che tu voglia uno degli altri. merged è la scelta più sicura quando non ti fidi dei metadati dei file di partenza, perché non copia testo libero. Se i metadati sono troppo grandi, usa minimal.

**Affidabilità.** certo

### Non calcolare l'impronta dei file di partenza

*Riga di comando:* `--no-hash`

**Che cosa fa.** Non calcola l'impronta SHA-256 delle due LoRA (modalità Avanzata).

**Effetto tipico.** Il lavoro è più veloce: di solito l'impronta di tutte e due le LoRA viene calcolata per la ricetta, e questo rilegge i file. Con questa opzione la ricetta non registra impronte, e due file diversi con lo stesso contenuto non vengono scoperti.

**Quando usarlo.** Usala solo se non ti serve dimostrare in seguito quali file esatti sono stati usati.

**Affidabilità.** certo

### Rapporto JSON

*Riga di comando:* `--json`

**Che cosa fa.** Scrive anche il rapporto completo e la ricetta in un file JSON (modalità Avanzata, facoltativo).

**Effetto tipico.** Deve essere un file nuovo che finisce in .json, in una cartella che esiste, e non il file di uscita: il modulo lo controlla, e il comando lo ricontrolla prima di ogni lavoro, e non sovrascrive mai un file. Un problema di questo campo ferma solo Avvia: Controlla non scrive mai il rapporto, quindi si può ancora usare. Avvia lo scrive dopo la LoRA; Controlla non lo scrive mai, quindi puoi ripetere il controllo quante volte vuoi. Se il JSON non si può scrivere in quel momento, la LoRA resta, completa e usabile, e il messaggio lo dice.

**Quando usarlo.** Usalo per tenere i numeri della correzione (prima e dopo, per tutto il modello, ogni blocco e ogni componente) per un confronto successivo o per un foglio di calcolo.

**Affidabilità.** certo

### File di uscita

*Riga di comando:* `--out`

**Che cosa fa.** La nuova LoRA in cui viene scritta la correzione.

**Effetto tipico.** Il file non deve esistere: niente viene mai sovrascritto, e le tue due LoRA vengono solo lette. Il nome deve finire in .safetensors, la cartella deve esistere e il nome non può essere quello di una delle due LoRA. Il programma scrive prima un file che finisce in .partial accanto alla destinazione e lo rinomina solo quando tutto è scritto, quindi un file con il nome finale è sempre completo. Prima di scrivere calcola la dimensione esatta del risultato dalle intestazioni dei due file e si ferma se la cartella non ha abbastanza spazio libero. La ricetta viene salvata dentro il file: Carica ricetta la rimette nel modulo.

**Quando usarlo.** Scegli sempre un nome nuovo, per esempio il nome della LoRA da correggere con -fixed in fondo. Un file .partial rimasto sul disco è l'avanzo di un lavoro interrotto bruscamente: si può cancellare quando nessun altro lavoro sta scrivendo in quella cartella. Finché il campo è vuoto, Sfoglia... si apre nella cartella della LoRA da correggere (se quel file non c'è ancora, dove la finestra di sistema era l'ultima volta).

**Affidabilità.** certo

### Controlla

*Riga di comando:* `--check`

**Che cosa fa.** Legge i fattori di tutte e due le LoRA, calcola la correzione e scrive il suo rapporto, poi si ferma: nessuna LoRA viene creata (il pulsante Controlla).

**Effetto tipico.** A differenza del Controlla di quasi tutte le pagine, questo legge i fattori, quindi ci mette di più (il tempo cresce con la dimensione dei file). Mostra cosa è stato capito, gli errori e gli avvisi trovati, con l'etichetta di affidabilità di ogni avviso, e il rapporto: prima e dopo, per tutto il modello, per ogni blocco e per ogni componente, il coseno, la sovrapposizione delle direzioni di uscita sopra il caso e la quota della LoRA da correggere che resta, con i moduli corretti e copiati, la dimensione esatta del file e lo spazio su disco. Un lavoro vero non ha bisogno di un controllo prima: calcola e scrive in un solo passaggio. Il controllo non calcola le impronte, quindi per due file diversi con lo stesso contenuto passa (il rapporto dice che resta poco) mentre Avvia li rifiuta, a meno che sia spuntato Non calcolare l'impronta dei file di partenza. Non scrive niente, nemmeno il rapporto JSON.

**Quando usarlo.** Usalo per vedere quanto conflitto se ne va e quanto resta della LoRA da correggere prima di scriverla: i numeri sono misurati sui pesi, quindi sono certi; cosa fa la correzione alle immagini è da verificare su Anima.

**Affidabilità.** da verificare su Anima

<!-- end of the generated options -->
