# Resize LoRA

Abbassa il rank di una LoRA per ottenere un file più piccolo.

[Manuale d'uso](index.md)

![La pagina Resize LoRA](../../images/resize.png)

## A cosa serve

Una LoRA addestrata a un rank alto spesso è più grande del necessario. Il resize la riscrive a
un rank più basso: un file più piccolo che conserva la maggior parte dell'effetto. La tabella
del risultato dice, modulo per modulo, quanta parte della LoRA è stata conservata.

## Un resize tipico, passo per passo

1. **LoRA da ridimensionare**: scegli il file. La riga sotto mostra il suo rank.
2. **Rank**: il nuovo rank, per esempio 16 o 32. In modalità avanzata un **Metodo del rank**
   può invece scegliere il rank modulo per modulo, in base a quanta parte di ogni modulo
   conserva.
3. **File di uscita**, poi **Controlla** e **Avvia**.

Confronta il risultato con l'originale nella pagina [Anteprima](preview.md) (una griglia con le
due LoRA) prima di cancellare qualcosa.

## Opzioni

<!-- generated: the options of the page, from the guide cards; do not edit by hand -->

### LoRA da ridimensionare

*Riga di comando:* `argomento LORA`

**Che cosa fa.** La LoRA di cui vuoi abbassare il rank.

**Effetto tipico.** Il file viene solo letto, mai cambiato: il risultato è un file nuovo. Deve essere una LoRA .safetensors fatta per Anima, nel formato kohya o PEFT; un checkpoint o un altro tipo di file viene rifiutato, e la riga sotto il campo dice perché. La pagina legge l'intestazione del file quando lo scegli, così vedi il suo formato, il suo rank e almeno quanti blocchi contiene. Viene accettata anche una LoRA che ha solo una parte text encoder (nessun modulo del transformer), come la prende il comando: conta come la generazione di base.

**Quando usarlo.** Scegli la LoRA che vuoi più leggera e tieni l'originale: un rank più basso perde ciò che non riesce a contenere, e niente lo riporta indietro.

**Affidabilità.** certo

### Rank

*Riga di comando:* `--rank`

**Che cosa fa.** Il rank della LoRA ridimensionata: lo stesso per ogni modulo con il metodo fixed, il massimo che un modulo può avere con gli altri metodi.

**Effetto tipico.** Un numero intero da 1 a 4096. Con il metodo fixed, il predefinito, ogni modulo riceve questo rank e il campo è obbligatorio: senza, la pagina ti dice di scriverne uno. Con un altro metodo del rank il campo è facoltativo ed è solo il massimo che un modulo può avere; se lo lasci vuoto, il massimo è il rank più grande presente nel file. Un modulo non supera mai il proprio rank: chiedere più di quanto un modulo ha non è un errore, il modulo tiene il suo rank e non perde niente, e il controllo dice quanti moduli erano in questo caso. Un rank più basso dà un file più piccolo e tiene meno dell'aggiornamento; Controlla legge i fattori, quindi ti dice quanto se ne tiene (l'energia, in totale e per i moduli più deboli) prima di scrivere qualsiasi cosa. Controlla non scrive niente, nemmeno la tabella, quindi puoi ripeterlo con un altro rank quante volte vuoi.

**Quando usarlo.** Scrivi il rank che vuoi, per esempio 16, ed esegui Controlla: cambia il rank e ripetilo finché dimensione ed energia tenuta ti vanno bene. Al rank che la LoRA ha già, o sopra, riottieni la LoRA a meno degli arrotondamenti in virgola mobile (certo), un buon modo per vedere che nient'altro cambia. Confronta il risultato con la LoRA originale prima di fidartene.

**Affidabilità.** certo

### Metodo del rank

*Riga di comando:* `--rank-method`

**Che cosa fa.** Come si sceglie il rank di ogni modulo (modalità Avanzata).

**Effetto tipico.** fixed (il predefinito) dà a ogni modulo il Rank. Gli altri metodi guardano i valori singolari di ogni modulo, cioè quanto del suo aggiornamento tiene ogni direzione, e danno a ogni modulo il rank che gli serve, con il Rank come massimo: un modulo che ha bisogno di poco ne riceve poco. Il controllo di questa pagina legge i fattori (a differenza della pagina Merge LoRA), quindi mostra i rank esatti, la dimensione del file e l'energia tenuta. Un modulo senza aggiornamento da tenere prende rank 1 con questi metodi; con fixed resta a quel rank. Quanto bene funzioni ogni metodo su Anima è da verificare; i rank che danno derivano dai pesi.

**Quando usarlo.** Lascia fixed a meno che tu voglia un file più piccolo senza un rank troppo alto per i moduli semplici. Su una LoRA vera di rank 32, fixed 16 ha tenuto l'88% dell'energia e sv\_fro 0.95 il 91%, con un file un po' più piccolo (probabile, una sola LoRA): prova le tue LoRA con Controlla prima di decidere. I metodi hanno bisogno di un numero (vedi Numero del metodo).

**Dettagli.** Su una LoRA reale sv\_fro 0,95 ha cambiato l'aspetto in modo visibile, una resa più 3D e plasticosa, pur tenendo quasi tutta l'energia: confronta con l'originale prima di buttarlo (probabile, una LoRA).

**Affidabilità.** da verificare su Anima

**Valori:**

- **fixed** (certo): Lo stesso rank per ogni modulo (serve il Rank e nessun numero); un modulo che ne ha meno tiene il suo.
- **sv\_ratio** (probabile): Tiene i valori singolari più grandi del primo diviso per il numero (sopra 1; 2 tiene i valori grandi almeno la metà del più grande).
- **sv\_cumulative** (probabile): Tiene il minor numero di valori la cui somma raggiunge la quota che dai (sopra 0, fino a 1) della somma di tutti.
- **sv\_fro** (probabile): Tiene il minor numero di valori i cui quadrati raggiungono il numero al quadrato della somma di tutti i quadrati (sopra 0, fino a 1). È la regola con lo stesso nome in kohya, quindi valgono le guide scritte per quella: 0.95 tiene il 90.25% dell'energia, e valori intorno a 0.9-0.95 sono i più usati (probabile).
- **sv\_knee** (probabile): Trova il ginocchio della curva dell'energia cumulativa del modulo e lo moltiplica per il numero (sopra 0; 1 è il ginocchio stesso, 0.5 la metà, 2 il doppio). È un'euristica che si adatta alla forma di ogni modulo, senza promesse sulle immagini. Su una curva piatta dà 1, e solo il numero lo alza.

### Numero del metodo

*Riga di comando:* `--rank-param`

**Che cosa fa.** Il numero che serve al metodo del rank scelto (modalità Avanzata).

**Effetto tipico.** sv\_ratio vuole un numero sopra 1, sv\_cumulative e sv\_fro sopra 0 e al massimo 1, sv\_knee sopra 0 (certo). Con il metodo fixed non c'è numero: il campo è spento, e quello che hai scritto resta lì ma non viene mandato. Un numero fuori dal suo intervallo viene rifiutato e il messaggio dice l'intervallo. Il numero si scrive con il punto (0.95); un testo troppo lungo per essere un numero viene rifiutato.

**Quando usarlo.** Per sv\_fro prova valori tra 0.9 e 0.95, i più usati (probabile). I numeri che il comando dà come esempio per gli altri metodi (0.95 per sv\_cumulative, 2 per sv\_ratio, 1 per sv\_knee) sono solo esempi, senza garanzie sulle immagini.

**Affidabilità.** probabile

### Fatta per

*Riga di comando:* `--source-blocks`

**Che cosa fa.** Per quale generazione di Anima (28, 40 o 52 blocchi) è stata fatta la LoRA (modalità Avanzata).

**Effetto tipico.** Se lasci Automatica si usa il segno lasciato dalla rimappatura di questa app; se non c'è, la più piccola generazione che contiene i blocchi del file, che è una stima e il controllo lo dice (probabile). La generazione è quella che il controllo e la ricetta del risultato riportano. Una generazione sotto quella che il file contiene viene rifiutata: la pagina spegne quelle voci, dice perché quando ci passi sopra con il puntatore e non cambia mai da solo ciò che hai scelto, nemmeno se poi cambi la LoRA; ti dice invece che cosa non va.

**Quando usarlo.** Sceglila se sai per quale generazione è stata fatta la LoRA, soprattutto se tocca solo i primi blocchi: così la generazione non dipende dalla stima.

**Affidabilità.** probabile

### Lascia fuori la parte text encoder

*Riga di comando:* `--no-te`

**Che cosa fa.** Lascia fuori dal risultato la parte text encoder della LoRA (i suoi moduli lora\_te\_\*) (modalità Avanzata).

**Effetto tipico.** Senza questa opzione la parte text encoder viene ridimensionata con la stessa regola del resto. Se Krita o un altro programma applica una parte text encoder per Anima è da verificare su Anima, e il controllo avvisa. Con l'opzione il risultato non ne ha, e un avviso dice che la LoRA ne aveva una. Il formato PEFT non può contenere una parte text encoder: PEFT con una LoRA che ne ha una richiede questa opzione, oppure il formato kohya, e la pagina te lo dice prima di avviare. Una LoRA che ha solo una parte text encoder non può lasciarla fuori: non resterebbe niente da scrivere, e la pagina lo dice.

**Quando usarlo.** Usala se non sei sicuro che il tuo programma usi una parte text encoder, o se vuoi il formato PEFT, e tieni la LoRA originale per il text encoder.

**Affidabilità.** da verificare su Anima

### Metadati

*Riga di comando:* `--metadata`

**Che cosa fa.** Che cosa contengono i metadati della LoRA ridimensionata oltre alla ricetta (modalità Avanzata).

**Effetto tipico.** La ricetta viene sempre salvata (la vedi con Mostra la ricetta). first (il predefinito) copia i metadati della LoRA senza le impronte, ss\_network\_args e il vecchio rank e alpha, che non sarebbero più veri; rank e alpha vengono scritti di nuovo se ogni modulo finisce con lo stesso rank. merged non è una copia: contiene la ricetta, rank e alpha quando ogni modulo ha lo stesso rank, la versione del modello base e il modulo di rete quando sono testo semplice, e le frequenze dei tag. minimal è lo stesso senza i tag. all tiene i metadati della LoRA sotto il prefisso lora1., più la ricetta. first e all copiano i testi così come sono, senza controllare che cosa dicono; le voci con caratteri di controllo o troppo lunghe vengono saltate, con un avviso. Metadati troppo grandi vengono rifiutati.

**Quando usarlo.** Lascia first a meno che tu voglia uno degli altri. merged è la scelta più sicura quando non ti fidi dei metadati della LoRA di partenza, perché non copia nessun testo libero. Se i metadati sono troppo grandi, usa minimal.

**Affidabilità.** certo

### Formato

*Riga di comando:* `--format`

**Che cosa fa.** Il formato del file della LoRA ridimensionata (modalità Avanzata).

**Effetto tipico.** kohya (il predefinito) è il formato usuale dei programmi di addestramento, con l'alpha; peft è l'altro. Entrambi portano lo stesso aggiornamento (certo). Il formato PEFT non può contenere una parte text encoder: con una LoRA che ne ha una, la pagina ti chiede di lasciare fuori quella parte o di scegliere kohya, e il comando rifiuta il ridimensionamento se non lo fai.

**Quando usarlo.** Lascia kohya a meno che il programma che userai voglia PEFT.

**Affidabilità.** certo

### Precisione

*Riga di comando:* `--precision`

**Che cosa fa.** Il tipo di numeri in cui è salvata la LoRA ridimensionata (modalità Avanzata).

**Effetto tipico.** keep (il predefinito) usa il tipo dei fattori della LoRA; fp32, bf16 e fp16 lo convertono. Non c'è fp8: i valori di una LoRA sono troppo piccoli (certo, misurato su una LoRA vera: circa il 14% dei valori è diventato zero). L'energia tenuta si misura sui fattori in float32, prima dell'arrotondamento: l'arrotondamento a bf16 o fp16 aggiunge la sua perdita a quella del rank più basso, e quello che fa alle immagini è da verificare su Anima.

**Quando usarlo.** Lascia keep a meno che tu abbia un motivo, per esempio un file più piccolo con fp16 o bf16.

**Affidabilità.** da verificare su Anima

**Valori:**

- **keep** (certo): Predefinito: il tipo dei fattori della LoRA.
- **fp32** (certo): Converte il risultato in fp32.
- **bf16** (da verificare su Anima): Converte il risultato in bf16; l'arrotondamento può cambiare i valori piccoli, e il suo effetto sulle immagini non è verificato.
- **fp16** (da verificare su Anima): Converte il risultato in fp16; l'arrotondamento può cambiare i valori piccoli, e il suo effetto sulle immagini non è verificato.

### Non calcolare l'impronta del file di partenza

*Riga di comando:* `--no-hash`

**Che cosa fa.** Non calcola l'impronta SHA-256 della LoRA (modalità Avanzata).

**Effetto tipico.** Il lavoro è più veloce: normalmente l'impronta della LoRA viene calcolata per la ricetta, e questo legge il file una volta in più. Con questa opzione la ricetta non registra nessuna impronta.

**Quando usarlo.** Usala solo se non ti serve poter dimostrare dopo quale file esatto è stato usato.

**Affidabilità.** certo

### File della tabella (CSV)

*Riga di comando:* `--csv`

**Che cosa fa.** Una tabella con una riga per modulo: il suo vecchio rank, il suo nuovo rank e l'energia tenuta (modalità Avanzata, facoltativa).

**Effetto tipico.** Le colonne sono module, part (dit per il transformer, te per il text encoder), old\_rank, new\_rank ed energy\_kept (la quota tenuta, da 0 a 1; vuota quando non è nota). Deve essere un file nuovo che finisce in .csv, in una cartella che esiste, e non il file di uscita: la pagina lo controlla, e il comando lo ricontrolla prima di qualsiasi lavoro e non sovrascrive mai un file. La tabella la scrive Avvia, dopo la LoRA; Controlla non la scrive mai. Se a quel punto la tabella non si può scrivere, la LoRA resta, completa e utilizzabile, e il messaggio lo dice. I nomi che un foglio di calcolo potrebbe leggere come formula ricevono un apice iniziale.

**Quando usarlo.** Usala per vedere in un foglio di calcolo quali moduli perdono di più, prima di decidere un rank.

**Affidabilità.** certo

### File di uscita

*Riga di comando:* `--out`

**Che cosa fa.** La nuova LoRA in cui viene scritto il ridimensionamento.

**Effetto tipico.** Il file non deve esistere: non si sovrascrive mai niente e la LoRA di partenza viene solo letta. Il nome deve finire in .safetensors, la cartella deve esistere e il nome non può essere quello della LoRA stessa. Il programma scrive prima un file con estensione .partial accanto alla destinazione e lo rinomina solo a lavoro finito, quindi un file con il nome finale è sempre completo. Prima di scrivere confronta la dimensione massima che il risultato può avere con lo spazio libero della cartella e si ferma se non basta.

**Quando usarlo.** Scegli sempre un nome nuovo. Un file .partial rimasto sul disco è l'avanzo di un lavoro interrotto bruscamente (per esempio mancanza di corrente): occupa solo spazio ed è sicuro cancellarlo quando nessun altro lavoro scrive in quella cartella. Finché il campo è vuoto, Sfoglia... si apre nella cartella della LoRA da ridimensionare (se quel file non c'è ancora, dove la finestra di sistema era l'ultima volta).

**Affidabilità.** certo

### Controlla

*Riga di comando:* `--check`

**Che cosa fa.** Legge i fattori della LoRA, stampa che cosa darebbe il ridimensionamento e si ferma: non viene creata nessuna LoRA (il pulsante Controlla).

**Effetto tipico.** A differenza di Controlla nelle altre pagine, questo legge i fattori, quindi ci mette di più (il tempo cresce con la dimensione del file). Mostra che cosa è stato capito, gli errori e gli avvisi trovati, con l'etichetta di affidabilità di ogni avviso, i rank esatti prima e dopo, la dimensione del file e l'energia tenuta, in totale e per i moduli più deboli, e lo spazio su disco necessario contro quello libero. Un lavoro vero non ha bisogno di un controllo prima: legge i fattori da solo prima di scrivere. Il file di uscita serve comunque, quindi viene segnalato anche un problema sulla destinazione. Se trova errori, il controllo lo dice sopra il testo; gli avvisi non lo fanno fallire. Non scrive niente, nemmeno il file della tabella: lo scrive Avvia, quindi puoi ripetere il controllo con un altro rank quante volte vuoi. La stima dello spazio non conta il carico del file system: lascia un po' di margine.

**Quando usarlo.** Usalo per provare un rank o un metodo del rank prima di scrivere la LoRA: i numeri che dà sono misurati sui pesi, quindi sono certi, e quello che la perdita fa alle immagini è da verificare su Anima.

**Affidabilità.** da verificare su Anima

<!-- end of the generated options -->
