# Merge

Unisce due o più checkpoint in uno solo, con pesi per blocco.

[Manuale d'uso](index.md)

![La pagina Merge con due checkpoint e i pesi per blocco](../../images/merge.png)

## A cosa serve

Serve a miscelare due modelli (per esempio un modello base e uno di stile), ad aggiungere a un
altro modello quello che un fine-tune ha imparato rispetto alla sua base, oppure a prendere
alcuni blocchi da un modello e altri dall'altro. I file di partenza vengono solo letti: il
risultato è un file nuovo.

## Un merge tipico, passo per passo

1. **Modello A** e **Modello B**: premi **Sfoglia...** (o **Recenti**) e scegli i due
   checkpoint. La riga sotto ogni percorso dice che file è, per esempio
   *Checkpoint, Anima 2B, 28 blocchi, BF16*. Se i modelli hanno un numero diverso di blocchi,
   metti per primo, come A, quello più grande.
2. **Metodo**: lascia *Miscela (weighted\_sum)*. Un peso 0 dà A invariato, 1 dà B.
3. **Pesi**: scegli *Per blocco: caselle e testo*. Scrivi i pesi come testo, per esempio
   `global=0.3, blocks.8-19=0.7` (30% di B ovunque, 70% nei blocchi da 8 a 19), oppure imposta
   le caselle una per una, oppure scegli un **Preset** e premi **Applica il preset**.
   **Salva come preset...** conserva i tuoi pesi per la prossima volta.
4. **File di uscita**: scegli dove salvare il nuovo file `.safetensors`.
5. Premi **Controlla**: prova tutto il lavoro senza scrivere nulla e dice cosa correggere. Poi
   premi **Avvia**. Il lavoro gira nella [Coda](queue.md); il file viene scritto con un nome
   temporaneo `.partial` e prende il suo nome vero solo quando è completo.

**Prova nell'Anteprima** apre la pagina [Anteprima](preview.md) con questo merge come merge
temporaneo: le immagini vengono fatte in memoria, prima di scrivere un file grande.
**Carica la ricetta...** rilegge le impostazioni da un file fatto da questa app, così puoi
cambiare un valore e rifare il merge.

Gli altri metodi (aggiunta della differenza, slerp, i metodi automatici coseno e Model Stock) e
tutte le opzioni sono spiegati qui sotto e nelle schede **?** della pagina.

## Opzioni

<!-- generated: the options of the page, from the guide cards; do not edit by hand -->

### Modelli

*Riga di comando:* `argomento MODEL`

**Che cosa fa.** I checkpoint da combinare, nell'ordine dei loro ruoli: A per primo, poi B, poi C o gli altri, come dice il metodo.

**Effetto tipico.** L'ordine che dai è l'ordine dei ruoli. A decide anche la struttura e, di norma, il tipo con cui è salvato il risultato.

**Quando usarlo.** Metti per primo, come A, il modello più grande (quello con più blocchi). Il numero di modelli dipende dal metodo: 2 per weighted\_sum, slerp, cosine\_a e cosine\_b; 3 per add\_difference; almeno 3 per model\_stock. Un numero sbagliato per il metodo ferma il comando con codice 2.

**Affidabilità.** certo

### Metodo

*Riga di comando:* `--method`

**Che cosa fa.** Il modo in cui i modelli vengono combinati.

**Effetto tipico.** Cambia la formula con cui i valori dei modelli diventano i valori del risultato. Nessuno ha misurato come si comportano i merge di Anima sulle immagini: l'etichetta di ogni metodo dice quanto è noto.

**Quando usarlo.** Il predefinito è weighted\_sum, il modo più semplice e prevedibile per mescolare due modelli. Per weighted\_sum, add\_difference e slerp i pesi sono obbligatori; per i metodi automatici (cosine e Model Stock) il predefinito è global=1, cioè il risultato automatico completo.

**Affidabilità.** da verificare su Anima

**Valori:**

- **weighted\_sum** (certo): Ogni valore è A x (1 - w) + B x w; con w = 0 si ottiene A esattamente, con w = 1 si ottiene B esattamente. È il modo semplice e prevedibile per mescolare due modelli.
- **add\_difference** (probabile): A + (B - C) x w: prende ciò che B ha imparato sopra la sua base C e lo aggiunge ad A (per esempio C = base, B = un fine-tune, A = un altro modello). Con w = 0 si ottiene A. Servono tre modelli della stessa famiglia e il suo effetto sulle immagini di Anima non è verificato.
- **slerp** (da verificare su Anima): Va da A a B lungo un arco invece che in linea retta. Su due modelli vicini dà quasi lo stesso risultato della somma pesata (misurato su base v1.0 e aesthetic v1.1: differenza di circa 0,001%). L'effetto sulle immagini non è verificato. Se un tensore è zero, o A e B sono quasi uguali o esattamente opposti, per quel tensore si usa la somma pesata.
- **model\_stock** (da verificare su Anima): Fa la media di due o più modelli addestrati e sposta il modello di riferimento (l'ancora) solo quanto concordano tra loro: se puntano in direzioni diverse l'ancora resta com'è. Servono l'ancora e almeno due altri modelli, cioè almeno 3 modelli in tutto. Con w = 0 si ottiene l'ancora. Descritto in un articolo (arXiv 2403.19522) che ha provato altri modelli: l'effetto sulle immagini di Anima non è verificato.
- **cosine\_a** (da verificare su Anima): Confronta ogni tensore di A e di B in un primo passaggio. I tensori simili restano come in A, quelli più diversi vengono presi da B. Con w = 0 si ottiene A. L'affermazione che dia risultati migliori non è verificata su Anima.
- **cosine\_b** (da verificare su Anima): Come cosine\_a con i ruoli scambiati: i tensori simili vengono presi da B, quelli più diversi restano come in A. Con w = 0 si ottiene A. L'affermazione che dia risultati migliori non è verificata su Anima.

### Pesi (testo)

*Riga di comando:* `--weights`

**Che cosa fa.** I pesi del merge, scritti come testo: quanto ogni blocco prende dal secondo modello.

**Effetto tipico.** Nella forma con nome si elenca solo ciò che si vuole cambiare, per esempio global=0.5, blocks.0-13=0.2, blocks.14-27=0.8 (per un modello a 28 blocchi). global è il peso di tutto; blocks.A-B è un intervallo di blocchi (estremi inclusi); blocks.12 è un blocco solo e vince sul suo intervallo. I gruppi (x\_embedder, t\_embedder, llm\_adapter, final\_layer) seguono global se non li imposti. I componenti (self\_attn, cross\_attn, adaln, mlp) moltiplicano il peso dei loro tensori: il blocco 5 a 0.6 con mlp=0.5 dà 0.3 per l'mlp del blocco 5. La chiave di un solo tensore, senza il prefisso del file, imposta quel tensore da solo. Si accettano anche numeri negativi.

**Quando usarlo.** Serve per weighted\_sum, add\_difference e slerp, perché un valore predefinito sarebbe un'ipotesi. Con weighted\_sum 0 dà A senza cambiamenti e 1 dà B. Prima di lavorare il comando stampa i pesi nella forma con nome: leggi quella riga, perché fa vedere un valore letto male. Che cosa faccia ciascun blocco sulle immagini di Anima non è verificato.

**Dettagli.** In alternativa all'espressione con nome si può dare un elenco semplice: un numero per ogni blocco o gruppo, nell'ordine dei cursori (per esempio 0.5,0.5,0.3,...). I numeri usano il punto come separatore decimale (0.5, non 0,5).\
Scegli un modo in Come si danno i pesi: per blocco, un preset o casuali. Il limite da -10 a 10 vale anche per il prodotto di un blocco e di una componente. Una lista che sembra di decimali scritti con la virgola, come 0,1,0,1, è rifiutata: scrivi 0.0,1.0. I preset regolano llm\_adapter a parte dalla cross-attention.

**Affidabilità.** da verificare su Anima

### Preset dei pesi

*Riga di comando:* `--preset`

**Che cosa fa.** Una forma di pesi pronta, che dipende solo dalla posizione dei blocchi.

**Effetto tipico.** Dà un peso a ogni blocco secondo una curva sulla loro posizione, dal primo all'ultimo, uguale per 28, 40 e 52 blocchi. Valore più basso e Valore più alto fissano il valore in basso e in alto della forma (predefiniti 0 e 1). I preset usano solo la posizione: che cosa faccia ogni blocco su Anima non è verificato, quindi nessun preset dichiara un significato.

**Quando usarlo.** Usalo per provare in fretta una distribuzione dei pesi senza scriverla a mano. Scegli un modo in Come si danno i pesi: per blocco, un preset o casuali.

**Affidabilità.** da verificare su Anima

**Valori:**

- **flat** (da verificare su Anima): Lo stesso valore ovunque: il Valore più alto; il Valore più basso non si usa.
- **initial\_blocks** (da verificare su Anima): Alto sul primo terzo dei blocchi, basso sul resto.
- **central\_blocks** (da verificare su Anima): Alto sul terzo centrale dei blocchi, basso sul resto.
- **final\_blocks** (da verificare su Anima): Alto sull'ultimo terzo dei blocchi, basso sul resto.
- **ramp\_up** (da verificare su Anima): Sale in linea retta dal basso del primo blocco all'alto dell'ultimo.
- **ramp\_down** (da verificare su Anima): Scende in linea retta dall'alto del primo blocco al basso dell'ultimo.

### Seme dei pesi casuali

*Riga di comando:* `--random-seed`

**Che cosa fa.** Pesi casuali ma ripetibili, generati da un numero intero.

**Effetto tipico.** Lo stesso seme, gli stessi limiti (Valore più basso e Valore più alto, predefiniti 0 e 1) e la stessa struttura del modello danno sempre gli stessi pesi, e il seme viene salvato nella ricetta. Il seme è un numero intero da 0 a 9223372036854775807.

**Quando usarlo.** È uno strumento di esplorazione, non una ricetta per un buon modello: serve a provare molte combinazioni e a poter rifare quella che è piaciuta. Scegli un modo in Come si danno i pesi: per blocco, un preset o casuali.

**Affidabilità.** certo

### Valore più basso

*Riga di comando:* `--low`

**Che cosa fa.** Il valore più basso dei pesi con un preset o con i pesi casuali.

**Effetto tipico.** Fissa il peso in fondo alla forma del preset o il minimo dei pesi casuali. Il predefinito è 0.

**Quando usarlo.** Conta solo con un preset o con i pesi casuali. Con il preset flat non si usa, perché il suo valore ovunque è il Valore più alto.

**Dettagli.** Un valore basso sopra quello alto è rifiutato.

**Affidabilità.** certo

### Valore più alto

*Riga di comando:* `--high`

**Che cosa fa.** Il valore più alto dei pesi con un preset o con i pesi casuali.

**Effetto tipico.** Fissa il peso in cima alla forma del preset o il massimo dei pesi casuali. Il predefinito è 1. Con il preset flat è il valore di tutti i blocchi.

**Quando usarlo.** Conta solo con un preset o con i pesi casuali.

**Affidabilità.** certo

### Precisione di uscita

*Riga di comando:* `--precision`

**Che cosa fa.** Il tipo di numeri con cui viene salvato il risultato.

**Effetto tipico.** Cambia il tipo con cui è salvato ogni tensore del risultato: un tipo più piccolo riduce il file ma può perdere dettaglio (vedi le singole scelte). Pochi tensori (buffer, Semantic Connector) vengono copiati da A con il loro tipo, e un avviso lo dice.

**Quando usarlo.** Lascia keep se non hai un motivo. Scegli un tipo più piccolo solo per ridurre il file.

**Affidabilità.** da verificare su Anima

**Valori:**

- **keep** (certo): Predefinito: ogni tensore resta del tipo che ha in A.
- **fp32** (certo): Converte il risultato in fp32.
- **bf16** (certo): Converte il risultato in bf16.
- **fp16** (certo): Converte il risultato in fp16; rifiuta un valore che non può contenere e indica il tensore.
- **fp8** (da verificare su Anima): (F8\_E4M3) Riduce molto il file ma perde dettaglio: su un checkpoint reale il 10% dei valori è diventato zero e l'errore relativo era del 2,7%; un valore oltre 448 in modulo è rifiutato. L'effetto sulle immagini non è verificato.

### Tieni il prefisso di A

*Riga di comando:* `--keep-prefix`

**Che cosa fa.** Mantiene il prefisso dei nomi dei tensori di A invece di scrivere net.

**Effetto tipico.** Senza questa opzione il risultato usa il prefisso net. (quello dei file base v1.0). Con l'opzione resta quello di A, per esempio model.diffusion\_model., che è quello dei file aesthetic v1.1. Entrambi i prefissi si sono caricati negli strumenti controllati.

**Quando usarlo.** Usala se il programma in cui userai il file si aspetta il prefisso di A. In caso contrario lascia il predefinito.

**Affidabilità.** probabile

### Blocchi nuovi

*Riga di comando:* `--new-blocks`

**Che cosa fa.** Che cosa ricevono i blocchi che ha solo A, quando A ha più blocchi di un altro modello.

**Effetto tipico.** Decide se i blocchi che ha solo A restano come sono o vengono mescolati con un blocco dell'altro modello.

**Quando usarlo.** Conta solo se A ha più blocchi di un altro modello (per esempio A a 40 blocchi e B a 28). Lascia keep\_a se non sai perché cambiarlo.

**Affidabilità.** da verificare su Anima

**Valori:**

- **keep\_a** (certo): Predefinito: lascia quei blocchi come sono in A, senza mescolare niente.
- **from\_source** (da verificare su Anima): Li mescola con il blocco da cui sono stati copiati nell'altro modello.

### Senza impronte dei file

*Riga di comando:* `--no-hash`

**Che cosa fa.** Non calcola l'impronta SHA-256 dei file di partenza.

**Effetto tipico.** Il merge è più veloce: di norma l'impronta di ogni file di partenza si calcola per la ricetta e questo richiede di leggerlo un'altra volta, lento sui file grandi. Con questa opzione la ricetta non registra nessuna impronta.

**Quando usarlo.** Usala solo se non ti serve poter dimostrare dopo quali file esatti hai usato: senza impronta non si può più.

**Affidabilità.** certo

### File di uscita

*Riga di comando:* `--out`

**Che cosa fa.** Il nuovo file in cui viene scritto il risultato del merge.

**Effetto tipico.** Il file non deve esistere: non si sovrascrive mai niente e i file di partenza vengono solo letti. Il nome deve finire in .safetensors e la cartella deve esistere. Il programma scrive prima un file con estensione .partial accanto alla destinazione e lo rinomina solo a lavoro finito, quindi un file con il nome finale è sempre completo.

**Quando usarlo.** Scegli sempre un nome nuovo. Un file .partial rimasto sul disco è l'avanzo di un lavoro interrotto bruscamente (per esempio mancanza di corrente): occupa solo spazio ed è sicuro cancellarlo quando nessun altro lavoro scrive in quella cartella. Finché il campo è vuoto, Sfoglia... si apre nella cartella del modello A (se quel file non c'è ancora, dove la finestra di sistema era l'ultima volta).

**Dettagli.** I metadati di A non vengono copiati: il risultato è un modello nuovo, con la sua ricetta. Lo SHA-256 delle sorgenti ha aggiunto circa 20 secondi per due modelli da 4 GB dove è stato misurato; un disco più lento ci mette di più.

**Affidabilità.** certo

### Solo controlli

*Riga di comando:* `--check`

**Che cosa fa.** Esegue tutti i controlli di sicurezza e si ferma, senza creare niente.

**Effetto tipico.** Mostra che cosa ha capito e che cosa ha trovato. Il File di uscita serve comunque, così vengono segnalati anche i problemi della destinazione: file che esiste già, nome che non finisce in .safetensors, destinazione uguale a un file di partenza, cartella non scrivibile (un controllo anticipato: la scrittura vera ha l'ultima parola) o avanzi .partial accanto. Il controllo non scrive niente.

**Quando usarlo.** Usala prima di un merge lungo, per scoprire i problemi subito.

**Dettagli.** Nella pagina il risultato mostra la stima e lo spazio libero sul disco. Finché l'elenco sopra i pulsanti nomina un problema, Controlla e Avvia restano spenti, e la riga accanto ai pulsanti dice quante cose ci sono da sistemare (o l'altro motivo: un file o una ricetta in lettura, il modulo in controllo).

**Affidabilità.** certo

<!-- end of the generated options -->
