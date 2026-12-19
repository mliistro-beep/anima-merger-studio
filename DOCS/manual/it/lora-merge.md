# Merge LoRA

Combina più LoRA in un unico file LoRA.

[Manuale d'uso](index.md)

## A cosa serve

Unisce due o più LoRA in un solo file, ognuna con la sua forza e, se vuoi, i suoi pesi per
blocco. Serve a conservare una combinazione che carichi sempre insieme, o a fare una sola LoRA
più piccola a partire da più LoRA.

## Un merge di LoRA tipico, passo per passo

1. **Aggiungi LoRA** per ogni LoRA e dai a ognuna una **Forza**.
2. **Modalità**: *concat* tiene ogni LoRA com'è, una accanto all'altra: esatto, ma il file
   cresce con ogni LoRA. *svd* calcola una nuova LoRA del **Rank** che scegli: un file più
   piccolo, vicino alla somma ma non uguale.
3. **File di uscita**, poi **Controlla** e **Avvia**.

Prima del merge, la pagina [Compatibilità](compatibility.md) ti dice se le LoRA spingono nelle
stesse direzioni e possono ostacolarsi. Il suo pulsante **Usa nel Merge LoRA** riempie questa
pagina con le LoRA che ha controllato.

## Opzioni

<!-- generated: the options of the page, from the guide cards; do not edit by hand -->

### LoRA da unire

*Riga di comando:* `--lora`

**Che cosa fa.** Una LoRA da mettere nella LoRA unita. Ne serve almeno una e in un merge ne entrano fino a 26; ognuna ha la sua Forza, i suoi Pesi per blocco e il suo campo Fatta per.

**Effetto tipico.** La LoRA unita contiene la somma degli aggiornamenti di tutte le LoRA, ognuna con la sua forza e i suoi pesi per blocco, quindi l'ordine dell'elenco non cambia la somma (certo, sui pesi). L'ordine conta però in due punti, che usano la prima LoRA dell'elenco: la modalità dei metadati first e la precisione keep (il tipo dei fattori della prima LoRA). Con una LoRA sola si cambia la sua forza, la si inverte o si azzerano alcuni blocchi. Lo stesso file può comparire due volte nell'elenco (per esempio con pesi per blocco diversi): il controllo lo ricorda soltanto. Tutte le LoRA devono essere state fatte per lo stesso modello Anima: moduli con dimensioni diverse in due LoRA vengono rifiutati dal controllo.

**Quando usarlo.** Usala per unire uno stile e un personaggio in un solo file, o per preparare una LoRA da caricare come una sola. Forza 1 per due LoRA equivale a caricarle entrambe a piena forza (certo, sui pesi). 0.5 e 0.5 non è la media che ci si può aspettare: dimezza gran parte di ciò che ogni LoRA ha di suo, perché due LoRA, anche dello stesso soggetto, cambiano il modello in direzioni quasi scorrelate (probabile, studio di due LoRA dello stesso soggetto); in una prima prova 0.4 e 0.4 hanno dato buoni risultati (probabile, una sola prova: prova con le tue LoRA).

**Affidabilità.** probabile

### Forza

*Riga di comando:* `--strength`

**Che cosa fa.** Quanto forte viene usata la LoRA della riga (predefinito 1).

**Effetto tipico.** 0 non ne usa niente, 0.5 ne usa metà, più di 1 la esagera e un numero negativo la sottrae. Il numero si scrive con il punto (0.8). Alla forza si moltiplica alpha / rank del file (per esempio rank 32 e alpha 16 danno 0,5), come fa ComfyUI, quindi il risultato è quello che si vedrebbe caricando la LoRA lì. Se tutte le forze sono 0, o tutti i pesi per blocco sono 0, non resta niente da unire e Controlla lo rifiuta; il modulo ti avvisa quando tutte le forze sono 0. La parte text encoder della LoRA, se ce l'ha, prende solo la forza: i pesi per blocco riguardano il transformer.

**Quando usarlo.** Abbassala per dare meno spazio a una LoRA quando ne unisci più di una; usa un valore negativo per sottrarne una. Vale per la riga in cui si trova.

**Dettagli.** Un valore oltre il float32 nel risultato di solito viene da una forza o da pesi per blocco enormi; solo altrimenti da un file danneggiato.

**Affidabilità.** certo

### Pesi per blocco della LoRA

*Riga di comando:* `--weights`

**Che cosa fa.** Quanto ogni blocco del transformer prende la LoRA della riga. Il pulsante Pesi... apre l'editor (modalità Avanzata).

**Effetto tipico.** Si scrivono come testo (global=0.5, blocks.0-13=0.2) o come elenco semplice, come i pesi della pagina Merge. Il predefinito è global=1: ogni blocco per intero. Un blocco con peso 0 non prende niente da quella LoRA. In questa pagina non c'è un checkpoint, quindi i pesi di ogni LoRA si scrivono per la generazione in cui finisce il merge (28, 40 o 52 blocchi): la più grande tra le LoRA. Un testo valido solo per la generazione della sua LoRA viene rifiutato, e il messaggio dice quale LoRA ha deciso la generazione. Il pulsante aspetta che ogni LoRA dell'elenco sia stata letta, perché solo allora quella generazione è nota.

**Quando usarlo.** Abbassa i blocchi dove non vuoi l'effetto di una LoRA. Che cosa fa ogni blocco su Anima non è verificato.

**Affidabilità.** da verificare su Anima

### Generazione della LoRA

*Riga di comando:* `--source-blocks`

**Che cosa fa.** Per quale generazione di Anima (28, 40 o 52 blocchi) è stata fatta la LoRA della riga (modalità Avanzata, campo Fatta per).

**Effetto tipico.** Se lasci Automatica si usa il segno lasciato dalla rimappatura di questa app; se non c'è, la più piccola generazione che contiene i blocchi del file, che è una stima e il controllo lo dice (probabile). Il merge finisce nella generazione più grande tra le LoRA; una LoRA fatta per meno blocchi viene spostata lì in memoria con la mappatura della pagina Converti e rimappa: la mappatura è certa, ma quanto bene una LoRA così funzioni sul modello più grande è da verificare su Anima. Una generazione sotto quella che il file contiene viene rifiutata, e il messaggio dice che cosa scegliere.

**Quando usarlo.** Sceglila se sai per quale generazione è stata fatta una LoRA, soprattutto se tocca solo i primi blocchi: così il risultato, e la generazione per cui si scrivono i pesi, non dipendono dalla stima.

**Affidabilità.** da verificare su Anima

### Modalità

*Riga di comando:* `--mode`

**Che cosa fa.** Come si combinano le LoRA: Concat tiene tutto, SVD rende più piccola la LoRA unita.

**Effetto tipico.** Concat mette i rank delle LoRA uno accanto all'altro: non si perde niente e il rank di un modulo è la somma dei rank (il merge viene rifiutato se supera 4096; usa SVD o unisci meno LoRA). SVD riduce la somma al rank che dai e perde ciò che tengono le parti più piccole. A lavoro finito il risultato dice quanto dell'aggiornamento resta, in totale e per modulo, e avvisa sotto il 90% in un modulo. Controlla non lo misura.

**Quando usarlo.** Lascia Concat se non vuoi perdere niente, e scegli SVD quando vuoi un file più piccolo o un rank più basso.

**Dettagli.** Come appare in Krita o in un altro programma il risultato dell'una o dell'altra modalità è da verificare su Anima; la misura di quanto tiene SVD (data a lavoro finito) è certa, quello che la perdita fa alle immagini no. In Concat il file pesa circa quanto la somma delle LoRA e si comporta come caricarle insieme alle stesse forze (certo sui pesi; in una prova reale in Krita il soggetto è rimasto stabile). Con SVD il risultato nomina anche i 5 moduli che tengono meno energia. Due LoRA dello stesso soggetto cambiano il modello in direzioni quasi diverse (coseno 0,08), quindi la media 0,5 + 0,5 dimezza quasi tutto ciò che ognuna ha di suo, mentre 1 + 1 equivale a caricarle insieme a piena forza; in una prova 0,4 + 0,4 ha dato buoni risultati (probabile).

**Affidabilità.** da verificare su Anima

**Valori:**

- **Concat** (certo): Mette i rank uno accanto all'altro: si comporta come caricare insieme le LoRA con le stesse forze (certo, sui pesi). Il file è grande più o meno come la somma delle LoRA.
- **SVD** (da verificare su Anima): Riduce la somma al rank che scegli e perde le parti più piccole. La misura di quanto resta è certa; quello che la perdita fa alle immagini è da verificare su Anima.

### Rank

*Riga di comando:* `--rank`

**Che cosa fa.** Il rank della LoRA unita. Si chiede solo con la modalità SVD, e lì è obbligatorio.

**Effetto tipico.** Un numero intero da 1 a 4096. Un rank più basso dà un file più piccolo e tiene meno dell'aggiornamento (a lavoro finito il risultato dice quanto). Non viene mai indovinato: SVD senza rank viene rifiutato, e così un rank con Concat (allora il campo è spento e quello che hai scritto resta lì). Con un metodo del rank diverso da fixed, il rank è il massimo che un modulo può avere.

**Quando usarlo.** Scrivi il rank che vuoi per la LoRA unita, per esempio 32. Controlla non misura quanto perde SVD: lo si vede solo quando il lavoro finisce. Quindi tieni un rank alto per non perdere dettaglio e confronta il risultato con le LoRA di partenza.

**Affidabilità.** certo

### Metodo del rank

*Riga di comando:* `--rank-method`

**Che cosa fa.** Come si sceglie il rank di ogni modulo con la modalità SVD (modalità Avanzata).

**Effetto tipico.** fixed (il predefinito) dà a ogni modulo il Rank. Gli altri metodi guardano i valori singolari di ogni modulo e gli danno il rank che richiedono, con il Rank come massimo: un modulo che ne richiede poco ne riceve poco. I rank sono detti come minimo, mediana e massimo; Controlla non legge i fattori, quindi con un metodo mostra i rank e la dimensione più grandi possibili, e l'esecuzione vera è più piccola. Un modulo vuoto, senza aggiornamento da tenere, prende rank 1. Quanto bene ogni metodo mantenga le immagini su Anima è da verificare; i rank che danno derivano dai pesi.

**Quando usarlo.** Lascia fixed a meno che tu voglia un file più piccolo senza un rank troppo alto per i moduli semplici. I metodi hanno bisogno di un numero (vedi Numero del metodo).

**Affidabilità.** da verificare su Anima

**Valori:**

- **fixed** (certo): Ogni modulo prende il Rank (o meno, quando il modulo non può contenerne tanto).
- **sv\_ratio** (probabile): Tiene i valori singolari più grandi del primo diviso per il numero (sopra 1; 2 è solo l'esempio del comando, senza garanzie sulle immagini).
- **sv\_cumulative** (probabile): Tiene il minor numero di valori la cui somma raggiunge la quota che dai della somma di tutti (sopra 0, fino a 1; 0.95 è solo l'esempio del comando, senza garanzie sulle immagini).
- **sv\_fro** (probabile): Lo stesso sui quadrati: i quadrati dei valori tenuti raggiungono la quota al quadrato di tutti, quindi il numero è la quota della dimensione dell'aggiornamento che resta (sopra 0, fino a 1; da 0.9 a 0.95 sono i più usati, probabile).
- **sv\_knee** (probabile): Trova il ginocchio della curva dell'energia cumulativa del modulo e lo moltiplica per il numero (sopra 0; 1 è il ginocchio stesso, l'esempio del comando, senza garanzie sulle immagini). È un'euristica che si adatta alla forma di ogni modulo, senza promesse sulle immagini.

### Numero del metodo del rank

*Riga di comando:* `--rank-param`

**Che cosa fa.** Il numero che serve al metodo del rank scelto (modalità Avanzata, campo Numero del metodo).

**Effetto tipico.** sv\_ratio vuole un numero sopra 1, sv\_cumulative e sv\_fro sopra 0 e al massimo 1, sv\_knee sopra 0 (certo). Con il metodo fixed non c'è numero: il campo è spento e non si manda niente. Un numero fuori dal suo intervallo viene rifiutato e il messaggio dice l'intervallo. Il numero si scrive con il punto (0.95).

**Quando usarlo.** Solo da 0.9 a 0.95 per sv\_fro risultano i più usati (probabile). I numeri che il comando dà come esempio per gli altri metodi (0.95 per sv\_cumulative, 2 per sv\_ratio, 1 per sv\_knee) sono solo esempi, senza garanzie sulle immagini.

**Affidabilità.** probabile

### Lascia fuori la parte text encoder

*Riga di comando:* `--no-te`

**Che cosa fa.** Lascia fuori dal risultato la parte text encoder delle LoRA (i loro moduli lora\_te\_\*) (modalità Avanzata).

**Effetto tipico.** Senza questa opzione la parte text encoder viene unita come il resto, con la sola forza di ogni LoRA (i pesi per blocco riguardano il transformer). Se Krita o un altro programma applica una parte text encoder per Anima è da verificare su Anima, e il controllo avvisa. Con l'opzione la LoRA unita non ne ha, e un avviso nomina ogni LoRA che ne aveva una. Il formato PEFT non può contenere una parte text encoder: PEFT con una LoRA che ne ha una richiede questa opzione, oppure il formato kohya.

**Quando usarlo.** Usala se non sei sicuro che il tuo programma usi una parte text encoder, o se vuoi il formato PEFT, e tieni le LoRA originali per il text encoder.

**Affidabilità.** da verificare su Anima

### Metadati

*Riga di comando:* `--metadata`

**Che cosa fa.** Che cosa contengono i metadati della LoRA unita oltre alla ricetta (modalità Avanzata).

**Effetto tipico.** La ricetta viene sempre salvata (la vedi con Mostra la ricetta). merged (il predefinito) tiene le chiavi di addestramento su cui tutte le LoRA concordano e somma i tag; un avviso nomina le chiavi lasciate fuori perché differiscono. minimal è lo stesso senza i tag. first copia i metadati della prima LoRA senza l'impronta, il rank, l'alpha e gli argomenti di rete, che non sarebbero più veri. all tiene i metadati di ogni LoRA sotto lora1., lora2. e così via. first e all copiano i testi così come sono, senza controllare che cosa dicono; le voci con caratteri di controllo o troppo lunghe vengono saltate, con un avviso. Metadati troppo grandi vengono rifiutati.

**Quando usarlo.** Lascia merged a meno che tu voglia uno degli altri. Se i metadati sono troppo grandi, usa merged o minimal.

**Affidabilità.** certo

### Formato

*Riga di comando:* `--format`

**Che cosa fa.** Il formato del file della LoRA unita (modalità Avanzata).

**Effetto tipico.** kohya (il predefinito) è il formato usuale dei programmi di addestramento, con l'alpha; peft è l'altro. Entrambi portano lo stesso aggiornamento (certo). Il formato PEFT non può contenere una parte text encoder: con una LoRA che ne ha una, il modulo ti chiede di lasciare fuori quella parte o di scegliere kohya, e il comando rifiuta il merge se non lo fai.

**Quando usarlo.** Lascia kohya a meno che il programma che userai voglia PEFT.

**Affidabilità.** certo

### Precisione

*Riga di comando:* `--precision`

**Che cosa fa.** Il tipo di numeri in cui è salvata la LoRA unita (modalità Avanzata).

**Effetto tipico.** keep (il predefinito) usa il tipo dei fattori della prima LoRA; fp32, bf16 e fp16 lo convertono. Non c'è fp8: i valori di una LoRA sono troppo piccoli (certo, misurato su una LoRA vera: circa il 14% dei valori è diventato zero). L'arrotondamento a bf16 o fp16 aggiunge la sua perdita a quella di SVD; quello che fa alle immagini è da verificare su Anima.

**Quando usarlo.** Lascia keep a meno che tu abbia un motivo, per esempio un file più piccolo con fp16 o bf16.

**Affidabilità.** da verificare su Anima

**Valori:**

- **keep** (certo): Predefinito: il tipo dei fattori della prima LoRA.
- **fp32** (certo): Converte il risultato in fp32.
- **bf16** (da verificare su Anima): Converte il risultato in bf16; l'arrotondamento può cambiare i valori piccoli, e il suo effetto sulle immagini non è verificato.
- **fp16** (da verificare su Anima): Converte il risultato in fp16; l'arrotondamento può cambiare i valori piccoli, e il suo effetto sulle immagini non è verificato.

### Non calcolare le impronte dei file di partenza

*Riga di comando:* `--no-hash`

**Che cosa fa.** Non calcola l'impronta SHA-256 delle LoRA (modalità Avanzata).

**Effetto tipico.** Il lavoro è più veloce: normalmente l'impronta di ogni LoRA viene calcolata per la ricetta, e questo legge ogni file una volta in più. Con questa opzione la ricetta non registra nessuna impronta.

**Quando usarlo.** Usala solo se non ti serve poter dimostrare dopo quali file esatti sono stati usati.

**Affidabilità.** certo

### File di uscita

*Riga di comando:* `--out`

**Che cosa fa.** La nuova LoRA in cui viene scritto il merge.

**Effetto tipico.** Il file non deve esistere: non si sovrascrive mai niente e le LoRA di partenza vengono solo lette. Il nome deve finire in .safetensors e la cartella deve esistere. Il programma scrive prima un file con estensione .partial accanto alla destinazione e lo rinomina solo a lavoro finito, quindi un file con il nome finale è sempre completo. Prima di scrivere confronta la dimensione del risultato con lo spazio libero della cartella e si ferma se non basta.

**Quando usarlo.** Scegli sempre un nome nuovo. Un file .partial rimasto sul disco è l'avanzo di un lavoro interrotto bruscamente (per esempio mancanza di corrente): occupa solo spazio ed è sicuro cancellarlo quando nessun altro lavoro scrive in quella cartella. Finché il campo è vuoto, Sfoglia... si apre nella cartella della prima LoRA dell'elenco (se quel file non c'è ancora, dove la finestra di sistema era l'ultima volta).

**Affidabilità.** certo

### Solo controlli

*Riga di comando:* `--check`

**Che cosa fa.** Esegue tutti i controlli e si ferma, senza creare niente (il pulsante Controlla).

**Effetto tipico.** Stampa che cosa è stato capito (la generazione per cui è fatta ogni LoRA e quella in cui finisce il merge) e che cosa è stato trovato, con l'etichetta di affidabilità di ogni avviso, e lo spazio su disco necessario contro quello libero. Il file di uscita serve comunque, quindi viene segnalato anche un problema sulla destinazione. Se trova errori, il controllo lo dice sopra il testo; gli avvisi non lo fanno fallire. La stima dello spazio non conta le intestazioni dei file né il carico del file system: lascia un po' di margine. Con un metodo del rank i rank e la dimensione mostrati sono i più grandi possibili.

**Quando usarlo.** Usalo prima di un lavoro lungo, per trovare subito un problema di dimensioni, spazio o file.

**Affidabilità.** certo

<!-- end of the generated options -->
