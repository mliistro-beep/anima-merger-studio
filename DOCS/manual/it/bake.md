# Bake LoRA

Applica una o più LoRA dentro un checkpoint.

[Manuale d'uso](index.md)

![La pagina Bake LoRA](../../images/bake.png)

## A cosa serve

Il bake scrive l'effetto di una o più LoRA dentro i pesi di un checkpoint, così il risultato
funziona senza caricare le LoRA. È utile per condividere un solo file, per usare la LoRA in uno
strumento che non sa caricarla, o per fare poi un merge del risultato nella pagina
[Merge](merge.md).

## Un bake tipico, passo per passo

1. **Checkpoint**: scegli il modello base.
2. **Aggiungi LoRA** per ogni LoRA da applicare (vengono applicate nell'ordine della lista;
   **Su** e **Giù** lo cambiano). Dai a ognuna una **Forza**: 1 è la forza per cui la LoRA è
   stata addestrata, 0,5 la metà. **Pesi...** imposta una forza per blocco, se ti serve.
3. **File di uscita**: il nuovo checkpoint.
4. **Controlla**, poi **Avvia**. Il lavoro gira nella [Coda](queue.md).

Una LoRA fatta per una generazione precedente di Anima (con meno blocchi) si può applicare a un
checkpoint più grande: **Generazione della LoRA** (modalità avanzata) dice per quale è stata
fatta. Prima del bake, una rapida [Anteprima](preview.md) con la LoRA alla forza che vuoi ti dice
se l'effetto è quello che ti aspetti.

## Opzioni

<!-- generated: the options of the page, from the guide cards; do not edit by hand -->

### Checkpoint

*Riga di comando:* `argomento CHECKPOINT`

**Che cosa fa.** Il checkpoint in cui incorporare le LoRA (viene solo letto).

**Effetto tipico.** Il file viene solo letto: il risultato è scritto in un file nuovo (File di uscita). Un checkpoint contiene solo il transformer, quindi la parte text encoder di una LoRA non può entrarci (vedi Cartella del text encoder).

**Quando usarlo.** Ogni LoRA dell'elenco si applica a questo checkpoint, nell'ordine dell'elenco.

**Affidabilità.** certo

### LoRA da incorporare

*Riga di comando:* `--lora`

**Che cosa fa.** Una LoRA da incorporare nel checkpoint, così lo stile o il personaggio fa parte del modello.

**Effetto tipico.** Per ogni peso che la LoRA tocca, il nuovo file contiene W + forza x peso del blocco x (alpha / rank) x (up @ down): la stessa formula di ComfyUI (certo). I calcoli sono in float32 e il risultato è arrotondato una sola volta al tipo di uscita. Si possono incorporare fino a 25 LoRA in un lavoro: si applicano nell'ordine dato e i loro aggiornamenti si sommano. Lo stesso file può comparire due volte (per esempio con pesi per blocco diversi): un avviso lo ricorda.

**Quando usarlo.** Usala quando vuoi non dover caricare nessuna LoRA al momento di generare. Ogni LoRA dell'elenco ha i propri campi: Forza, Pesi per blocco della LoRA e Generazione della LoRA.

**Dettagli.** Un modello incorporato è vicino ma non identico, bit per bit, alla stessa LoRA applicata al caricamento del modello: chi esegue il modello somma l'aggiornamento con la sua precisione e il suo ordine (probabile; la differenza è sotto l'arrotondamento di bf16 o fp16, da verificare su Anima). Una LoRA incorporata non si può più togliere né regolare: tieni il checkpoint e la LoRA originali. Il bake conviene per un modello da condividere, o per LoRA che usi sempre insieme. Una forza negativa sottrae l'effetto di una LoRA, per esempio lo stile che una LoRA di personaggio si porta dietro: il calcolo è certo, l'effetto sulle immagini è da verificare su Anima. Nelle prove reali il modello con la LoRA incorporata ha dato immagini uguali o migliori della stessa LoRA caricata (probabile: tre LoRA, un modello), e le trigger word della LoRA servono ancora con il modello incorporato (probabile).

**Affidabilità.** da verificare su Anima

### Forza della LoRA

*Riga di comando:* `--strength`

**Che cosa fa.** Quanto forte viene applicata la LoRA che precede l'opzione (predefinito 1).

**Effetto tipico.** 0 non cambia niente, 0.5 è metà della LoRA, più di 1 la esagera e un numero negativo la sottrae. Alla forza si moltiplica alpha / rank del file (per esempio rank 32 e alpha 16 danno 0,5), come fa ComfyUI: il risultato è quello che si vedrebbe caricando la LoRA lì.

**Quando usarlo.** Alza sopra 1 solo se vuoi esagerare la LoRA; usa un valore negativo per sottrarla. Vale solo per la LoRA della sua riga.

**Dettagli.** Se il file ha un tensore alpha si usa quello, anche 0, che vuol dire forza 0; se non ce l'ha la scala è 1. L'alpha scritto nei metadati dell'addestramento non cambia nulla.

**Affidabilità.** certo

### Pesi per blocco della LoRA

*Riga di comando:* `--weights`

**Che cosa fa.** Quanto ogni blocco del transformer prende dalla LoRA che precede l'opzione.

**Effetto tipico.** Si scrive come testo (global=0.5, blocks.0-13=0.2; il punto è il separatore decimale) o come elenco semplice, esattamente come i pesi della pagina Merge. Il predefinito è global=1: ogni blocco al massimo. Un blocco con peso 0 non riceve niente da quella LoRA (i suoi fattori non vengono nemmeno letti).

**Quando usarlo.** Abbassa i blocchi di cui non vuoi l'effetto della LoRA. Che cosa faccia ciascun blocco su Anima non è verificato.

**Affidabilità.** da verificare su Anima

### Generazione della LoRA

*Riga di comando:* `--source-blocks`

**Che cosa fa.** Per quale generazione di Anima (28, 40 o 52 blocchi) è stata fatta la LoRA che precede l'opzione.

**Effetto tipico.** Se non lo dai, si usa il segno lasciato da 'remap'; se manca, la generazione più piccola che contiene i blocchi del file, che è un'ipotesi e il riepilogo lo dice (probabile). Una LoRA fatta per meno blocchi del checkpoint viene spostata in memoria con la mappa di 'remap': la mappa è certa, ma quanto bene funzioni una LoRA così sul modello più grande è da verificare su Anima. Una LoRA fatta per più blocchi del checkpoint viene rifiutata.

**Quando usarlo.** Daglielo se sai per quale generazione è stata fatta la LoRA, soprattutto se tocca solo i primi blocchi: così non dipende dall'ipotesi.

**Affidabilità.** da verificare su Anima

### Precisione di uscita

*Riga di comando:* `--precision`

**Che cosa fa.** Il tipo di numeri con cui viene salvato il checkpoint.

**Effetto tipico.** Cambia il tipo con cui è salvato ogni tensore del checkpoint. Arrotondare a bf16 o fp16 può cancellare un aggiornamento piccolo: il riepilogo stampa la perdita media e quella peggiore degli aggiornamenti, una stima dei numeri e non delle immagini. È lo stesso arrotondamento che fanno ComfyUI e Krita quando caricano una LoRA su un modello bf16 (probabile), quindi non è un difetto dell'incorporamento.

**Quando usarlo.** Lascia keep se non hai un motivo per cambiare. Il riepilogo dice quanto si perde: è un'informazione, non un invito a cambiare tipo.

**Dettagli.** Misurato sulla LoRA blb: in bf16 si perde la parte della modifica più piccola della risoluzione di un peso, il 12% in media. fp32 serve solo ai programmi che eseguono il modello in fp32, come ComfyUI con --fp32-unet; altrimenti raddoppia il file. Salvare il bake in fp32 non cambia le immagini in ComfyUI e Krita, che caricano Anima in bf16: i due file confrontati coincidevano al bit dopo l'arrotondamento (certo per quei file; che i due programmi carichino in bf16 è probabile); raddoppia solo il file.

**Affidabilità.** da verificare su Anima

**Valori:**

- **keep** (certo): Predefinito: ogni tensore resta del tipo che ha nel checkpoint.
- **fp32** (certo): Converte il risultato in fp32.
- **bf16** (certo): Converte il risultato in bf16; può cancellare un aggiornamento piccolo della LoRA (vedi il riepilogo).
- **fp16** (certo): Converte il risultato in fp16; può cancellare un aggiornamento piccolo della LoRA (vedi il riepilogo).
- **fp8** (da verificare su Anima): Perde dettaglio e il suo effetto sulle immagini non è verificato.

### Tieni il prefisso del checkpoint

*Riga di comando:* `--keep-prefix`

**Che cosa fa.** Mantiene il prefisso dei nomi dei tensori del checkpoint invece di scrivere net.

**Effetto tipico.** Senza questa opzione il risultato usa il prefisso net. Con l'opzione resta quello del checkpoint (per esempio model.diffusion\_model.). Il prefisso net. è quello dei file base v1.0 e model.diffusion\_model. quello dei file aesthetic v1.1; entrambi si sono caricati negli strumenti controllati (probabile).

**Quando usarlo.** Usala se il programma in cui userai il file si aspetta il prefisso del checkpoint. In caso contrario lascia il predefinito.

**Affidabilità.** probabile

### Senza impronte dei file

*Riga di comando:* `--no-hash`

**Che cosa fa.** Non calcola l'impronta SHA-256 dei file di partenza.

**Effetto tipico.** Il lavoro è più veloce: di norma l'impronta del checkpoint e di ogni LoRA si calcola per la ricetta e questo richiede di leggere ogni file un'altra volta. Con questa opzione la ricetta non registra nessuna impronta.

**Quando usarlo.** Usala solo se non ti serve poter dimostrare dopo quali file esatti hai usato.

**Affidabilità.** certo

### Cartella per la parte text encoder

*Riga di comando:* `--te-dir`

**Che cosa fa.** Una cartella dove salvare a parte la parte text encoder di ogni LoRA.

**Effetto tipico.** Un checkpoint contiene solo il transformer, quindi la parte text encoder di una LoRA (i moduli lora\_te\_\*) non può entrarci e, con questo campo vuoto, viene lasciata fuori con un avviso. Con una cartella qui, per ogni LoRA che ha questa parte l'app scrive anche CARTELLA/\<nome della LoRA\>-te.safetensors, con solo quella parte, copiata esattamente com'è (certo). La forza NON viene applicata: la scegli tu quando carichi quel file come LoRA nel programma che esegue il text encoder. La cartella deve esistere; i file esistenti non vengono mai sovrascritti; due LoRA i cui nomi darebbero lo stesso file vengono rifiutate prima di scrivere.

**Quando usarlo.** Usala se una LoRA ha anche la parte text encoder e vuoi conservarla. Questi file sono scritti prima del checkpoint e rimossi se l'incorporamento fallisce o viene annullato prima della pubblicazione del checkpoint. Se si ferma dopo, restano entrambi e il messaggio lo dice.

**Affidabilità.** certo

### File di uscita

*Riga di comando:* `--out`

**Che cosa fa.** Il nuovo checkpoint in cui viene scritto il risultato.

**Effetto tipico.** Il file non deve esistere: non si sovrascrive mai niente e i file di partenza vengono solo letti. Il nome deve finire in .safetensors e la cartella deve esistere. Il programma scrive prima un file con estensione .partial accanto alla destinazione e lo rinomina solo a lavoro finito, quindi un file con il nome finale è sempre completo.

**Quando usarlo.** Scegli sempre un nome nuovo. Un file .partial rimasto sul disco è l'avanzo di un lavoro interrotto bruscamente (per esempio mancanza di corrente): occupa solo spazio ed è sicuro cancellarlo quando nessun altro lavoro scrive in quella cartella. Finché il campo è vuoto, Sfoglia... si apre nella cartella del checkpoint (se quel file non c'è ancora, dove la finestra di sistema era l'ultima volta).

**Affidabilità.** certo

### Solo controlli

*Riga di comando:* `--check`

**Che cosa fa.** Esegue tutti i controlli e si ferma, senza creare niente.

**Effetto tipico.** Mostra che cosa ha capito e che cosa ha trovato, e lo spazio su disco necessario rispetto a quello libero. Il File di uscita serve comunque, così viene segnalato anche un problema di destinazione. Il controllo non scrive niente. La stima dello spazio non conta le intestazioni dei file né il sovraccarico del file system: lascia un po' di margine.

**Quando usarlo.** Usala prima di un lavoro lungo, per scoprire subito un problema di spazio o di file.

**Affidabilità.** certo

<!-- end of the generated options -->
