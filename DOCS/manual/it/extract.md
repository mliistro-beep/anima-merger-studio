# Estrai LoRA

Crea una LoRA dalla differenza tra due checkpoint.

[Manuale d'uso](index.md)

## A cosa serve

Quando un checkpoint con fine-tune è stato fatto da una base che hai anche tu, la differenza tra
i due si può salvare come LoRA: un file piccolo che porta il fine-tune sulla base, con una forza
che puoi cambiare.

## Un'estrazione tipica, passo per passo

1. **Checkpoint base**: il modello da cui è partito il fine-tune.
2. **Checkpoint addestrato**: il modello con il fine-tune. Devono essere tutti e due della stessa
   generazione.
3. **Rank**: un rank più alto conserva più differenza e dà un file più grande.
4. **File di uscita**, poi **Controlla** e **Avvia**.

Una LoRA estratta da due checkpoint che non sono base e fine-tune l'uno dell'altro è valida, ma
il suo effetto è difficile da prevedere. Il file della tabella (modalità avanzata) dice quanta
parte della differenza ha conservato ogni modulo.

## Opzioni

<!-- generated: the options of the page, from the guide cards; do not edit by hand -->

### Checkpoint base

*Riga di comando:* `--base`

**Che cosa fa.** Il modello da cui parti: la LoRA è ciò che bisogna aggiungergli per ottenere il checkpoint addestrato.

**Effetto tipico.** Il file viene solo letto, mai cambiato. Deve essere un checkpoint .safetensors di Anima; una LoRA o un altro tipo di file viene rifiutato, e la riga sotto il campo dice perché. La pagina legge l'intestazione quando lo scegli, così vedi quanti blocchi ha. Base e addestrato devono essere della stessa generazione (lo stesso numero di blocchi) e devono essere due file diversi; un prefisso delle chiavi diverso va bene.

**Quando usarlo.** Scegli il modello da cui è partito l'addestramento o il merge, per esempio il modello base di Anima. L'ordine conta: vedi la riga sotto il checkpoint addestrato.

**Affidabilità.** certo

### Checkpoint addestrato

*Riga di comando:* `--tuned`

**Che cosa fa.** Il modello addestrato o ottenuto con un merge a partire dalla base: la LoRA porta la base verso di lui.

**Effetto tipico.** Il file viene solo letto, mai cambiato. Deve essere un checkpoint .safetensors della stessa generazione della base, con le stesse forme. Per ogni modulo l'estrazione prende la differenza addestrato meno base e ne tiene un'approssimazione che il rank riesce a contenere. Un modulo piccolo ha la migliore possibile (nessun'altra matrice di quel rank è più vicina); uno grande ne ha una veloce e casuale, che può tenere un po' meno: sul puro rumore, il caso più difficile, circa il 90% di quello che terrebbe la migliore. I numeri riportati sono quelli del file scritto. Un modulo identico nei due file non ha niente da estrarre: resta fuori dalla LoRA e viene contato.

**Quando usarlo.** Scegli il modello di cui vuoi il cambiamento come LoRA, per esempio un fine-tune o un checkpoint in cui hai applicato una LoRA.

**Affidabilità.** certo

### Rank

*Riga di comando:* `--rank`

**Che cosa fa.** Il rank della LoRA estratta: lo stesso per ogni modulo con il metodo fixed, il massimo che un modulo può avere con gli altri metodi.

**Effetto tipico.** Un numero intero da 1 a 4096; se lo lasci vuoto, 32. Un modulo non supera mai la propria dimensione. Un rank più alto tiene di più della differenza e dà un file più grande. Con sv\_ratio o sv\_fro il rank è solo il massimo che un modulo può avere: lasciato a 32, la regola non può superare 32, quindi alzalo (per esempio 128). Controlla legge solo le intestazioni, quindi ti dice la dimensione massima ma non quanto della differenza viene tenuto: l'energia tenuta è nel risultato di Avvia.

**Quando usarlo.** Parti dal valore predefinito e guarda l'energia tenuta nel risultato. Per un modello ottenuto applicando una LoRA alla base basta il rank di quella LoRA. Per un fine-tune completo vedi la scheda del limite sulla riga sotto il rank.

**Dettagli.** Al rank pieno, un'estrazione seguita da un bake restituisce il modello addestrato. Una LoRA incorporata in un checkpoint bf16 si ritrova a meno dell'arrotondamento bf16 del bake, che pesa di più nei moduli dove la LoRA cambia poco il peso (probabile, misurato su una coppia). Con il metodo fisso la ricetta non registra l'energia tenuta: è nel risultato.

**Affidabilità.** probabile

### Metodo del rank

*Riga di comando:* `--rank-method`

**Che cosa fa.** Come si sceglie il rank di ogni modulo (modalità Avanzata).

**Effetto tipico.** fixed (il predefinito) dà a ogni modulo il Rank. sv\_ratio e sv\_fro guardano i valori singolari di ogni modulo, cioè quanto della sua differenza tiene ogni direzione, e danno a ogni modulo il rank che gli serve, con il Rank come massimo. sv\_cumulative e sv\_knee sono nell'elenco ma spenti: hanno bisogno di tutti i valori singolari di un modulo, e un'estrazione a rank basso non li ha mai. Per usarli, estrai a un rank alto (per esempio 128) e poi usa la pagina Resize LoRA con quella regola, che la calcola in modo esatto (certo). Quanto bene funzioni ogni metodo su Anima è da verificare; i rank che danno derivano dai pesi.

**Quando usarlo.** Lascia fixed a meno che tu voglia che ogni modulo riceva solo quello che gli serve. Con sv\_ratio o sv\_fro alza il Rank, altrimenti non possono superare 32.

**Affidabilità.** da verificare su Anima

**Valori:**

- **fixed** (certo): Lo stesso rank per ogni modulo (il Rank, 32 se vuoto), e nessun numero.
- **sv\_ratio** (probabile): Tiene i valori singolari più grandi del primo diviso il numero (sopra 1).
- **sv\_fro** (probabile): Tiene il minor numero di valori i cui quadrati raggiungono il numero al quadrato della somma di tutti i quadrati (sopra 0, fino a 1), come in kohya: 0.95 tiene il 90.25% dell'energia.

### Numero del metodo

*Riga di comando:* `--rank-param`

**Che cosa fa.** Il numero di cui ha bisogno il metodo del rank scelto (modalità Avanzata).

**Effetto tipico.** sv\_ratio vuole un numero sopra 1, sv\_fro sopra 0 e al massimo 1 (certo). Con il metodo fixed non c'è numero: il campo è spento, e quello che hai scritto resta lì ma non viene inviato. Un numero fuori dal suo intervallo viene rifiutato e il messaggio dice l'intervallo. Un numero si scrive con il punto (0.95).

**Quando usarlo.** Per sv\_fro prova valori tra 0.9 e 0.95 (probabile, dalle guide scritte per kohya).

**Affidabilità.** probabile

### Gruppi

*Riga di comando:* `--include`

**Che cosa fa.** Altri gruppi di moduli da estrarre oltre ad attenzione e MLP, che ci sono sempre (modalità Avanzata).

**Effetto tipico.** adaLN aggiunge i moduli di modulazione di ogni blocco; llm\_adapter aggiunge i moduli dell'adattatore tra il text encoder e il transformer. Ognuno rende il file più grande. Se Krita e gli altri programmi applichino queste parti di una LoRA per Anima è da verificare su Anima: un programma che le ignora dà le stesse immagini che senza.

**Quando usarlo.** Lasciali spenti a meno che il modello addestrato abbia cambiato quelle parti e il tuo programma le usi.

**Affidabilità.** da verificare su Anima

### Formato

*Riga di comando:* `--format`

**Che cosa fa.** Il formato del file della LoRA estratta (modalità Avanzata).

**Effetto tipico.** kohya (il predefinito) è il formato che scrive la maggior parte dei programmi di addestramento, con l'alpha; peft è l'altro. Entrambi portano lo stesso aggiornamento (certo).

**Quando usarlo.** Lascia kohya a meno che il programma che userai voglia PEFT.

**Affidabilità.** certo

### Precisione

*Riga di comando:* `--precision`

**Che cosa fa.** Il tipo di numeri in cui viene salvata la LoRA estratta (modalità Avanzata).

**Effetto tipico.** keep (il predefinito) usa il tipo più ampio in cui il checkpoint addestrato salva i suoi pesi; fp32, bf16 e fp16 lo convertono. Non c'è fp8: i valori di una LoRA sono troppo piccoli (certo). I calcoli si fanno in float32: arrotondare a bf16 o fp16 aggiunge una perdita propria, e cosa fa alle immagini è da verificare su Anima.

**Quando usarlo.** Lascia keep a meno che tu voglia un file più piccolo.

**Affidabilità.** da verificare su Anima

**Valori:**

- **keep** (certo): Predefinito: il tipo più ampio dei pesi del checkpoint addestrato.
- **fp32** (certo): Converte il risultato in fp32.
- **bf16** (da verificare su Anima): Converte il risultato in bf16; l'arrotondamento può cambiare i valori piccoli, e il suo effetto sulle immagini non è verificato.
- **fp16** (da verificare su Anima): Converte il risultato in fp16; l'arrotondamento può cambiare i valori piccoli, e il suo effetto sulle immagini non è verificato.

### Non calcolare l'impronta dei checkpoint

*Riga di comando:* `--no-hash`

**Che cosa fa.** Non calcola l'impronta SHA-256 dei due checkpoint (modalità Avanzata).

**Effetto tipico.** Il lavoro è più veloce: di norma per la ricetta si calcola l'impronta di entrambi i checkpoint, che vengono letti una volta in più, una lettura completa in più di due file grandi. Con questa opzione la ricetta non registra impronte, e caricando la ricetta in seguito non si può provare che i file trovati siano gli stessi.

**Quando usarlo.** Usala solo se non ti serve provare in seguito quali file esatti sono stati usati.

**Affidabilità.** certo

### File della tabella (CSV)

*Riga di comando:* `--csv`

**Che cosa fa.** Una tabella con una riga per ogni modulo della LoRA: il gruppo, il blocco, il rank, l'energia tenuta e quanto è cambiato (modalità Avanzata, facoltativo).

**Effetto tipico.** Le colonne sono module, group (attn\_mlp, adaln, llm\_adapter), block (vuota per un modulo fuori dai blocchi), rank, energy\_kept (da 0 a 1) e relative\_change (la grandezza della differenza divisa per quella del peso della base). Deve essere un file nuovo che finisce in .csv, in una cartella che esiste, e non il file di uscita: la pagina lo controlla, e il comando lo ricontrolla prima di qualsiasi lavoro, e non sovrascrive mai un file. La tabella la scrive Avvia, dopo la LoRA; Controlla non la scrive mai, perché la tabella ha bisogno dei pesi. Se allora la tabella non si può scrivere, la LoRA resta, completa e usabile, e il messaggio lo dice.

**Quando usarlo.** Usala per vedere, in un foglio di calcolo, quali blocchi sono cambiati di più e quali moduli perdono di più.

**Dettagli.** Per avere la tabella dopo che non si è potuta scrivere, rifai l'estrazione con un nuovo nome.

**Affidabilità.** certo

### File di uscita

*Riga di comando:* `--out`

**Che cosa fa.** La nuova LoRA in cui viene scritta l'estrazione.

**Effetto tipico.** Il file non deve esistere: non si sovrascrive mai niente e i due checkpoint vengono solo letti. Il nome deve finire in .safetensors, la cartella deve esistere e il nome non può essere quello di un checkpoint. Il programma scrive prima un file con estensione .partial accanto alla destinazione e lo rinomina solo a lavoro finito, quindi un file con il nome finale è sempre completo. Prima di scrivere confronta la dimensione massima che il risultato può avere con lo spazio libero della cartella e si ferma se non basta.

**Quando usarlo.** Scegli sempre un nome nuovo. Un file .partial rimasto sul disco è l'avanzo di un lavoro interrotto bruscamente (per esempio mancanza di corrente): occupa solo spazio ed è sicuro cancellarlo quando nessun altro lavoro scrive in quella cartella.

**Affidabilità.** certo

### Controlla

*Riga di comando:* `--check`

**Che cosa fa.** Legge le intestazioni dei due checkpoint, scrive cosa farebbe l'estrazione e si ferma: non viene creata nessuna LoRA (il pulsante Controlla).

**Effetto tipico.** È veloce, perché non legge nessun peso. Mostra cosa ha capito, gli errori e gli avvisi trovati, con l'etichetta di affidabilità di ogni avviso, i moduli che verrebbero estratti, i rank, la dimensione massima del file e lo spazio su disco necessario confrontato con quello libero. Non può dire l'energia tenuta, i moduli identici o il cambiamento di ogni blocco: servono i pesi, e li mostra il risultato di Avvia. Un lavoro vero non ha bisogno di un controllo prima. Non scrive niente, nemmeno il file della tabella. La stima dello spazio non conta il consumo extra del file system: lascia un po' di margine.

**Quando usarlo.** Usalo per vedere che i due checkpoint vanno d'accordo e che sul disco c'è posto prima di avviare l'estrazione, che legge per intero entrambi i file e richiede qualche minuto.

**Affidabilità.** certo

<!-- end of the generated options -->
