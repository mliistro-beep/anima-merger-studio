# Anteprima

Genera immagini di prova e griglie per vedere che effetto ha una modifica.

[Manuale d'uso](index.md)

![La pagina Anteprima con una griglia: la forza di una LoRA sulle colonne, il seme sulle righe](../../images/preview.png)

## A cosa serve

Le altre pagine misurano i pesi; questa mostra le immagini. Fa un'immagine, una griglia di
immagini, un'analisi dei blocchi di una LoRA o una serie di merge casuali, con il tuo checkpoint
e le tue LoRA. Ogni immagine conserva le sue impostazioni, e lo [Storico](history.md) può
riportarle indietro.

Prima della prima immagine, apri **Runtime e modelli...** (vedi [Runtime e modelli](runtime.md)):
l'anteprima ha bisogno del text encoder e del VAE di Anima, e di una scheda grafica.

## Una prima immagine, passo per passo

1. Scegli la modalità **Immagine**.
2. **Checkpoint**: il modello. Aggiungi delle LoRA se vuoi: le loro parole trigger vanno prima
   del prompt.
3. **Prompt**: che cosa deve mostrare l'immagine, per esempio `1girl, smile`.
4. **Controlla** dice che cosa verrebbe usato e quanta memoria serve; **Avvia** fa l'immagine.
   L'immagine compare nella pagina e viene salvata nella cartella delle immagini indicata in
   alto.

## Le altre modalità

- **Griglia**: fino a tre assi. Per esempio la forza di una LoRA su **X** (0; 0,5; 1) e il seme
  su **Y** (1; 2) danno le sei immagini qui sopra. Altri assi: passi, CFG, sampler, checkpoint,
  parole del prompt, la scala di alcuni blocchi.
- **Blocchi**: quali blocchi di una LoRA contano per un'immagine. Fa un'immagine per ogni gruppo
  di blocchi cambiato e mette in ordine i gruppi secondo quanto cambia l'immagine.
- **Esplora**: un certo numero di merge dei tuoi checkpoint con pesi per blocco casuali,
  un'immagine ciascuno. **Salva questo merge** porta nella pagina [Merge](merge.md) i pesi di
  un'immagine che ti piace.

Una griglia lunga si può fermare; **Riprendi la griglia** continua dalle immagini già fatte.

## Opzioni

<!-- generated: the options of the page, from the guide cards; do not edit by hand -->

### Immagine

#### Checkpoint

*Riga di comando:* `--model`

**Che cosa fa.** Il checkpoint Anima che fa l'immagine (.safetensors, solo letto).

**Effetto tipico.** Il numero di blocchi (28, 40 o 52) si legge dal file, e ogni LoRA deve essere fatta per la stessa generazione. Text encoder e VAE non sono nel checkpoint: sono i due modelli di Runtime e modelli. Un checkpoint con il Semantic Connector (Anima-3.8B v1.1) è rifiutato: richiede un text encoder che le anteprime non usano. Anima-3.8B senza connector funziona, ma è pensato anche per Qwen3.5 4B, che l'app non usa: altrove, con quel text encoder, può seguire meglio il prompt (probabile).

**Quando usarlo.** Scegli il checkpoint che vuoi vedere, per esempio quello che hai appena unito o in cui hai applicato delle LoRA.

**Dettagli.** Sono accettati solo i nomi che finiscono in .safetensors minuscolo: un file che finisce in .SAFETENSORS va rinominato, perché sd-scripts aprirebbe gli altri nomi con il caricatore pickle. Un nome come x-00001-of-00002.safetensors è rifiutato, anche come primo modello di un merge temporaneo, perché sd-scripts lo prenderebbe per una parte di un modello diviso e caricherebbe anche gli altri file: rinomina il file.

**Affidabilità.** probabile

#### Merge temporaneo

*Riga di comando:* `--merge`

**Che cosa fa.** Al posto di un checkpoint, due o più checkpoint uniti in memoria mentre il modello si carica; il modello unito non viene salvato.

**Effetto tipico.** Permette di vedere un merge senza prima scrivere un file da 4 GB o più. Con due checkpoint da 28 blocchi costa da 16 a 27 secondi in più, con uno da 52 e uno da 40 circa 50 (poche misure: probabile). Con il profilo di memoria standard non serve più RAM che per un solo modello; con i profili più leggeri sì. Nella pagina Anteprima arriva dalla pagina Merge (Prova nell'Anteprima) e si vede al posto del campo Checkpoint, con Usa un checkpoint per tornare indietro; nel terminale due checkpoint prendono il posto del modello.

**Quando usarlo.** Usalo per provare un merge, poi salva quello che ti piace con la pagina Merge.

**Dettagli.** Se la RAM libera basta per l'immagine ma non per il merge, non parte niente e il messaggio lo dice: salva il merge con la pagina Merge, poi scegli il file salvato come checkpoint. Nell'unica prova reale l'immagine del merge temporaneo è uguale, pixel per pixel, a quella fatta dal file salvato (probabile: una prova, due checkpoint da 28 blocchi); se il merge non si potesse applicare, la corsa si ferma con un errore invece di fare un'immagine del solo primo modello (certo). Se la memoria della scheda grafica finisce e si prova un profilo più leggero, il merge si rifà da capo. Nel PNG il modello è 'temporary merge of A + B', e il JSON dell'app contiene i nomi dei file delle sorgenti con il loro SHA-256 (salvo che le impronte siano saltate), il metodo e i pesi: quanto basta per rifare il merge.

**Affidabilità.** probabile

#### Prompt

*Riga di comando:* `--prompt`

**Che cosa fa.** Cosa deve mostrare l'immagine, fino a 4000 caratteri.

**Effetto tipico.** Anima legge bene i prompt a tag (per esempio: 1girl, smile, outdoors). Il prompt inviato davvero è mostrato sotto i campi: prima vengono le parole trigger delle LoRA, e il modello del prompt, se ne hai scritto uno, gli sta intorno.

**Quando usarlo.** Sempre. Tieni all'inizio le parole più importanti.

**Affidabilità.** probabile

#### Prompt negativo

*Riga di comando:* `--negative`

**Che cosa fa.** Cosa tenere fuori dall'immagine (facoltativo), fino a 4000 caratteri.

**Effetto tipico.** L'immagine viene spinta lontano da queste parole quanto dice il CFG; con un CFG di 1 il prompt negativo non conta (probabile).

**Quando usarlo.** Aggiungi quello che continua a comparire e non vuoi, per esempio: lowres, blurry.

**Affidabilità.** probabile

#### Seed

*Riga di comando:* `--seed`

**Che cosa fa.** Il rumore di partenza dell'immagine: un numero intero da 0 a 4294967295; vuoto vale 42. Seed casuale ne mette uno nuovo nel campo.

**Effetto tipico.** Lo stesso seed con le stesse scelte e gli stessi file dà la stessa immagine sullo stesso computer con lo stesso profilo di memoria (probabile); un altro seed dà un'altra immagine. Il rumore è quello di ComfyUI: con lo stesso modello, testo, dimensioni, passi, CFG, sampler e flow shift (in ComfyUI lo scheduler simple) si ottiene la stessa immagine di ComfyUI e Krita, con piccole differenze nei dettagli; con ER-SDE un dettaglio può cambiare in modo visibile, per esempio l'espressione, mentre Euler è il più vicino (probabile: misurato una volta per sampler, a 25 e 30 passi, su una scheda NVIDIA). Le immagini ER-SDE fatte con una versione dell'app precedente a questo rumore vengono diverse con lo stesso seed; quelle Euler cambiano poco.

**Quando usarlo.** Tieni il seed quando confronti una modifica (una forza, una LoRA, un merge); cambialo per vedere altre immagini.

**Affidabilità.** probabile

#### Larghezza

*Riga di comando:* `--width`

**Che cosa fa.** La larghezza dell'immagine in pixel: un multiplo di 32 da 256 a 4096 (modalità Avanzata, con la dimensione Personalizzata).

**Effetto tipico.** Immagini più grandi costano più tempo e memoria; l'immagine non viene mai rimpicciolita per starci. Lontano da un megapixel Anima compone peggio (probabile).

**Quando usarlo.** Usa una delle dimensioni pronte, salvo che ti serva un'altra forma.

**Affidabilità.** probabile

#### Altezza

*Riga di comando:* `--height`

**Che cosa fa.** L'altezza dell'immagine in pixel: un multiplo di 32 da 256 a 4096 (modalità Avanzata, con la dimensione Personalizzata).

**Effetto tipico.** Come per la larghezza: più grande costa più tempo e memoria, e lontano da un megapixel Anima compone peggio (probabile).

**Quando usarlo.** Usa una delle dimensioni pronte, salvo che ti serva un'altra forma.

**Affidabilità.** probabile

#### Passi

*Riga di comando:* `--steps`

**Che cosa fa.** Quante volte l'immagine viene rifinita, da 1 a 200; vuoto vale 30.

**Effetto tipico.** Più passi costano tempo in proporzione e danno sempre meno dopo circa 30 (probabile).

**Quando usarlo.** Abbassali per prove veloci, alzali un poco per un'immagine finale.

**Affidabilità.** probabile

#### CFG

*Riga di comando:* `--cfg`

**Che cosa fa.** Quanto l'immagine segue il prompt rispetto al prompt negativo, da 0 a 30; vuoto vale 6.5.

**Effetto tipico.** Valori più alti seguono di più il prompt e possono bruciare i colori; a 1 il prompt negativo non conta e l'immagine richiede metà del tempo (probabile).

**Quando usarlo.** Alzalo quando il prompt viene ignorato, abbassalo quando i colori sono troppo forti.

**Affidabilità.** probabile

#### Sampler

*Riga di comando:* `--sampler`

**Che cosa fa.** Come si toglie il rumore a ogni passo.

**Effetto tipico.** Con lo stesso seed l'immagine cambia un poco da un sampler all'altro.

**Quando usarlo.** Tieni quello predefinito. Per confrontarti con ComfyUI o Krita usa lo stesso sampler nei due programmi.

**Affidabilità.** probabile

**Valori:**

- **er\_sde** (probabile): Il predefinito: aggiunge un po' di rumore a ogni passo e di solito dà più dettaglio. Il rumore si estrae sulla scheda video, come in ComfyUI: su una scheda di altro tipo lo stesso seed può dare un'altra immagine.
- **euler** (probabile): Il più semplice: non aggiunge rumore durante i passi, quindi dipende meno dalla scheda video; immagini un po' più morbide.

#### Flow shift

*Riga di comando:* `--flow-shift`

**Che cosa fa.** Come il rumore si distribuisce sui passi, sopra 0 e fino a 20; vuoto vale 3, il valore con cui si usa Anima.

**Effetto tipico.** Il suo effetto sulle immagini di Anima non è stato misurato.

**Quando usarlo.** Cambialo solo per sperimentare.

**Affidabilità.** da verificare su Anima

#### File dell'immagine

*Riga di comando:* `--out`

**Che cosa fa.** Il PNG da scrivere (modalità Avanzata). Vuoto: l'app lo chiama MODEL\_sSEED\_DATE-TIME.png nella cartella delle immagini delle impostazioni, altrimenti in quella predefinita (generated, nella cartella dati dentro la cartella dell'app).

**Effetto tipico.** Il file deve essere nuovo: non si scrive mai sopra un file che esiste. L'immagine si scrive prima in un file .partial e si rinomina quando è completa; un'esecuzione annullata toglie la sua immagine non finita.

**Quando usarlo.** Lascialo vuoto, salvo che tu voglia un nome tuo. Con un nome tuo, dopo l'immagine il pulsante Ancora con un altro seed resta spento: il file a quel punto esiste, e ogni nuova immagine ha bisogno di un nome nuovo.

**Dettagli.** Se il nome scelto dall'app c'è già, si aggiunge -2, -3 e così via prima di .png. Se mentre l'immagine si fa compare un file con il suo nome, l'immagine finita non viene cancellata né scritta sopra quel file: resta come NOME.png.partial e il messaggio dice dove; per tenerla rinominala con un nome .png.

**Affidabilità.** certo

#### Non calcolare le impronte

*Riga di comando:* `--no-hash`

**Che cosa fa.** Salta lo SHA-256 del checkpoint e delle LoRA, scritto nei metadati dell'immagine.

**Effetto tipico.** L'immagine parte prima, perché i file non vengono letti un'altra volta, e i suoi metadati non hanno impronte. L'immagine in sé è la stessa.

**Quando usarlo.** Usalo per tante prove veloci; lascialo spento per un'immagine che tieni.

**Affidabilità.** certo

#### Controlla

*Riga di comando:* `--check`

**Che cosa fa.** Mostra cosa verrebbe usato e si ferma: il checkpoint e i suoi blocchi, ogni LoRA, il text encoder e il VAE, la dimensione e i valori, e il profilo di memoria per la memoria libera adesso.

**Effetto tipico.** Nessuna impronta, nessun file scritto, nulla avviato. La memoria è quella libera adesso: un altro programma può prenderla prima che tu avvii. Se manca qualcosa dice cosa fare.

**Quando usarlo.** Prima della prima immagine, o quando un'immagine non riesce.

**Affidabilità.** certo

### Griglia

#### X: che cosa cambia lungo le colonne

*Riga di comando:* `--x`

**Che cosa fa.** Che cosa cambia da una colonna all'altra, e i suoi valori separati da virgole, per esempio il seed 1,2,3. Ogni combinazione dei valori di X, Y e Z è un'immagine. Seed casuali mette nei valori fino a 20 seed diversi.

**Effetto tipico.** I nomi sono: seed, passi, CFG, sampler, prompt (cerca e sostituisci: il primo valore deve essere nel prompt, e in ogni immagine quel testo è sostituito dal suo valore) e la forza di ogni LoRA; in modalità Avanzata anche flow shift, checkpoint (file scelti con Aggiungi checkpoint...; un percorso con una virgola non si può usare, perché il comando legge una virgola come la fine di un valore) e la scala di alcuni blocchi; con un merge temporaneo l'asse checkpoint lascia il posto al peso (il peso globale del merge), al metodo e al preset del merge. L'asse peso prende il posto di tutti i pesi del merge: i pesi della pagina Merge non si usano in quella griglia, e la pagina lo dice; l'asse preset sostituisce un preset, non i pesi scritti o casuali, tiene il valore inferiore e quello superiore della pagina Merge e non può andare con l'asse peso; un asse metodo vuole metodi che accettano i modelli del merge. Un cambio di seed, passi, CFG, sampler, flow shift o prompt non costa nessun caricamento del modello; un cambio di forza, checkpoint, scala, peso, metodo o preset costa un caricamento per valore, tranne la scala 1, che è la LoRA così com'è.

**Quando usarlo.** Comincia con la sola X, per esempio quattro seed casuali, poi aggiungi Y per confrontare due cose insieme.

**Dettagli.** Un valore non si può ripetere su un asse, nemmeno scritto in un altro modo, come 4 e 4.0, e una virgola non può stare dentro un valore. I valori fuori dai limiti di un'immagine sono rifiutati prima di partire, con il nome del valore.

**Affidabilità.** certo

#### Y: che cosa cambia lungo le righe

*Riga di comando:* `--y`

**Che cosa fa.** Che cosa cambia da una riga all'altra, con i suoi valori, come per X. Non usato la lascia fuori.

**Effetto tipico.** Le immagini sono le combinazioni di X e Y: tre valori su X e quattro su Y fanno 12 immagini.

**Quando usarlo.** Per vedere come due cose lavorano insieme, per esempio la forza di una LoRA contro il CFG.

**Affidabilità.** certo

#### Z: un foglio per ogni valore

*Riga di comando:* `--z`

**Che cosa fa.** Una terza cosa che cambia, con i suoi valori, come per X. Prima di Z va usata Y.

**Effetto tipico.** Ogni valore di Z ha un foglio suo, con la X e la Y di quel valore.

**Quando usarlo.** Di rado: tre assi moltiplicano in fretta le immagini.

**Affidabilità.** certo

#### Blocchi dell'asse scala

*Riga di comando:* `--scale-blocks`

**Che cosa fa.** Con l'asse scala: i blocchi della LoRA che scala, come blocchi e intervalli, per esempio 12-15 oppure 8-11,16-19. Tutta la lista è una sola selezione, scalata insieme; i valori dell'asse sono le scale, per esempio 0,0.5,1.

**Effetto tipico.** Si scalano solo i blocchi principali del transformer: le altre parti della LoRA restano a piena forza, quindi 0 non toglie tutta la LoRA. Quello che fa il comando è certo; quanto un blocco scalato cambi una vera immagine Anima è da verificare su Anima.

**Quando usarlo.** Per vedere che cosa fanno alcuni blocchi di una LoRA, confrontandoli a 0, a metà e a piena forza.

**Dettagli.** Al massimo 256 voci, con blocchi da 0 a 255. Sono rifiutati prima di partire, ognuno con cosa fare: l'asse scala insieme all'asse dei checkpoint, perché i blocchi di una LoRA dipendono dal modello; blocchi oltre la fine del modello o in cui la LoRA non ha pesi, perché l'immagine sarebbe uguale a quella non scalata; la stessa LoRA data due volte; forza 0 sulla LoRA scalata.

**Affidabilità.** da verificare su Anima

#### LoRA dell'asse scala

*Riga di comando:* `--scale-lora`

**Che cosa fa.** Quale LoRA della lista scala l'asse scala, contando da 1.

**Effetto tipico.** Le altre LoRA restano come sono in ogni immagine.

**Quando usarlo.** Scegli la LoRA che studi.

**Affidabilità.** certo

#### Controlla

*Riga di comando:* `--check`

**Che cosa fa.** Mostra gli assi, il numero di immagini, i caricamenti del modello, una stima del tempo, la cartella e il profilo di memoria, poi si ferma.

**Effetto tipico.** Non si calcola nessuna impronta, non si scrive e non si avvia nulla. La stima non è una promessa: un'altra scheda grafica o un altro profilo di memoria la cambiano.

**Quando usarlo.** Prima di una griglia grande, per vedere quanto tempo può richiedere.

**Affidabilità.** certo

### Blocchi

#### Gruppi

*Riga di comando:* `--groups`

**Che cosa fa.** In quante serie di blocchi consecutivi si dividono i blocchi in cui la LoRA ha pesi, il più possibile uguali, un'immagine ciascuna (predefinito 4, al massimo 98).

**Effetto tipico.** Più gruppi dicono con più precisione dove lavora la LoRA, ma ogni gruppo è un'immagine in più, e ogni immagine ricarica il modello.

**Quando usarlo.** Comincia con 4; poi dividi il gruppo che conta di più con una lista di blocchi in modalità Avanzata.

**Affidabilità.** certo

#### Valore

*Riga di comando:* `--value`

**Che cosa fa.** Per quanto vengono moltiplicati i blocchi di ogni gruppo, da -10 a 10: 0 li toglie (il predefinito), 0.5 li dimezza, un valore negativo li sottrae. 1 non cambierebbe nulla e viene rifiutato.

**Effetto tipico.** Moltiplica i pesi lora\_up di quei blocchi, il che equivale a una forza propria per loro nel modo in cui sd-scripts applica una LoRA (probabile; la corrispondenza con altri programmi è da verificare su Anima).

**Quando usarlo.** Tieni 0 per vedere che cosa fa ogni gruppo; prova 0.5 per vedere un cambiamento più morbido.

**Affidabilità.** da verificare su Anima

#### Blocchi da provare

*Riga di comando:* `--blocks`

**Che cosa fa.** Al posto dei gruppi (modalità Avanzata): blocchi scelti da te, come blocchi e intervalli, per esempio 0-10,18-27; ogni voce fa un'immagine.

**Effetto tipico.** I blocchi di una voce in cui la LoRA non ha pesi vengono lasciati fuori; una voce senza nessuno di essi, o oltre l'ultimo blocco, viene rifiutata prima di partire. Si scalano solo i blocchi principali del transformer: le altre parti della LoRA restano a piena forza.

**Quando usarlo.** Dopo una prima analisi a gruppi, per guardare da vicino il gruppo che contava.

**Affidabilità.** certo

#### Controlla

*Riga di comando:* `--check`

**Che cosa fa.** Mostra i gruppi di blocchi, il numero di immagini, i caricamenti del modello, una stima del tempo, la cartella e il profilo di memoria, poi si ferma.

**Effetto tipico.** Non si calcola nessuna impronta, non si scrive e non si avvia nulla. La stima non è una promessa.

**Quando usarlo.** Prima dell'analisi, per vedere i gruppi e quanto tempo può richiedere.

**Affidabilità.** certo

### Esplora

#### Checkpoint da unire

*Riga di comando:* `--merge`

**Che cosa fa.** I checkpoint uniti in ogni tentativo, nell'ordine dei loro ruoli (A per primo), scelti con Aggiungi checkpoint...: 2 o 3 nella pagina, quanti ne tiene la pagina Merge. Il campo Checkpoint del modulo in questa modalità non si usa.

**Effetto tipico.** Ogni tentativo li unisce in memoria con pesi casuali suoi e fa un'immagine; non si salva nulla finché non salvi il merge che ti piace nella pagina Merge.

**Quando usarlo.** Aggiungi i checkpoint che vuoi mescolare, per primo quello da cui parti.

**Affidabilità.** certo

#### Metodo del merge

*Riga di comando:* `--method`

**Che cosa fa.** Come vengono combinati i checkpoint: i metodi della pagina Merge (tre in modalità Semplice, tutti in Avanzata).

**Effetto tipico.** Con i metodi automatici (Model Stock, cosine) i pesi casuali scalano il risultato automatico di ogni blocco (probabile). Che cosa faccia ogni metodo su Anima è da verificare su Anima: vedi le schede della pagina Merge.

**Quando usarlo.** Tieni weighted\_sum per cominciare: è il più facile da leggere.

**Affidabilità.** da verificare su Anima

#### Peso più basso

*Riga di comando:* `--low`

**Che cosa fa.** Il peso più basso che un blocco può avere, da -10 a 10 (predefinito 0). Per weighted\_sum è la quota del secondo modello in quel blocco.

**Effetto tipico.** Tra 0 e 1 è l'intervallo normale; fuori il merge va oltre i modelli, e spesso l'immagine si rompe (probabile).

**Quando usarlo.** Alzalo, per esempio a 0.3, per tenere un po' del secondo modello in ogni blocco.

**Affidabilità.** probabile

#### Peso più alto

*Riga di comando:* `--high`

**Che cosa fa.** Il peso più alto che un blocco può avere, da -10 a 10 (predefinito 1), non sotto il più basso.

**Effetto tipico.** Tra 0 e 1 è l'intervallo normale; fuori il merge va oltre i modelli, e spesso l'immagine si rompe (probabile).

**Quando usarlo.** Abbassalo, per esempio a 0.7, per tenere un po' del primo modello in ogni blocco.

**Affidabilità.** probabile

#### Tentativi

*Riga di comando:* `--count`

**Che cosa fa.** Quanti merge si provano, un'immagine ciascuno: da 1 a 100 (predefinito 8).

**Effetto tipico.** Ogni tentativo fa il suo merge e ricarica il modello, circa 40 s per il merge e 10 s per il caricamento su una RTX 3060, poi i passi (probabile). Da 8 a 12 è un buon primo tentativo.

**Quando usarlo.** Comincia con 8; ripeti con un nuovo seed di esplorazione per averne altri.

**Affidabilità.** probabile

#### Seed di esplorazione

*Riga di comando:* `--explore-seed`

**Che cosa fa.** Il numero da cui vengono i pesi casuali di ogni tentativo. Nuovo seed ne mette uno nuovo nel campo; un campo vuoto ne riceve uno all'avvio, che resta nel campo.

**Effetto tipico.** Lo stesso seed di esplorazione con gli stessi checkpoint, metodo, limiti e tentativi dà gli stessi merge, quindi una corsa si può ripetere; più tentativi tengono i primi. Non è il seed delle immagini: quello è il campo Seed.

**Quando usarlo.** Tienilo per ripetere o riprendere una corsa; premi Nuovo seed per provare altri merge.

**Affidabilità.** certo

#### Blocchi che ha solo il modello più grande

*Riga di comando:* `--new-blocks`

**Che cosa fa.** Con checkpoint di generazioni diverse (modalità Avanzata): keep\_a tiene i valori di A, from\_source li mescola con il blocco da cui erano stati copiati.

**Effetto tipico.** Lo stesso della pagina Merge; from\_source è da verificare su Anima.

**Quando usarlo.** Tieni keep\_a se non unisci generazioni diverse.

**Affidabilità.** da verificare su Anima

#### Controlla

*Riga di comando:* `--check`

**Che cosa fa.** Mostra i merge, il seed di esplorazione, il numero di immagini, i caricamenti del modello, una stima del tempo, la cartella e il profilo di memoria, poi si ferma.

**Effetto tipico.** Non si calcola nessuna impronta, non si scrive e non si avvia nulla. La stima non è una promessa.

**Quando usarlo.** Prima di un'esplorazione lunga, per vedere quanto tempo può richiedere.

**Affidabilità.** certo

<!-- end of the generated options -->
