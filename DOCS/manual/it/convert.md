# Converti e rimappa

Cambia la precisione, il formato o il prefisso di un file, oppure rimappa una LoRA su una generazione più grande (per esempio da 28 a 40 blocchi, il 2.9B).

[Manuale d'uso](index.md)

![La pagina Converti e rimappa, mentre rimappa una LoRA da 28 a 40 blocchi](../../images/remap.png)

## A cosa serve

- **Cambia la precisione**: per esempio da fp32 a bf16, per dimezzare le dimensioni di un file.
- **Cambia il formato della LoRA** o **Cambia il prefisso delle chiavi**: per uno strumento che
  vuole una LoRA scritta in un altro modo.
- **Rimappa una LoRA su una generazione più grande**: usare una LoRA fatta per Anima 2B
  (28 blocchi) sul 2.9B (40 blocchi) o sul 3.8B (52 blocchi). La corrispondenza viene dai
  metadati dei modelli Anima; quanto bene la LoRA funziona sul modello più grande va verificato
  con un'anteprima.

## Una rimappatura tipica, passo per passo

1. **File da convertire**: scegli la LoRA.
2. **Operazione**: *Rimappa una LoRA su una generazione più grande*.
3. **Generazione di arrivo**: 40 o 52 blocchi.
4. **File di uscita**, poi **Avvia**.

Le scelte che non vanno bene per il file sono disattivate; **Mostra perché** ne elenca i motivi.
Nella [Libreria LoRA](library.md), il pulsante **Rimappa...** apre questa pagina con la LoRA
scelta.

## Opzioni

<!-- generated: the options of the page, from the guide cards; do not edit by hand -->

### Converti

#### File da convertire

*Riga di comando:* `argomento FILE`

**Che cosa fa.** Il checkpoint o la LoRA da convertire (viene solo letto).

**Effetto tipico.** Il file di partenza non viene mai modificato: il risultato va in un file nuovo (File di uscita). Che cosa cambia dipende dall'Operazione scelta: Nuova precisione, Nuovo formato della LoRA (una LoRA) o Nuovo prefisso delle chiavi (un checkpoint).

**Quando usarlo.** La pagina fa un cambiamento alla volta: lo scegli in Operazione. Sotto i campi una riga dice quante scelte non sono disponibili per il file; Mostra perché apre il motivo di ciascuna, che compare anche passando il mouse sulla voce spenta.

**Affidabilità.** certo

#### Cambia la precisione

*Riga di comando:* `--precision`

**Che cosa fa.** Riscrive tutti i tensori in virgola mobile con un altro tipo di numeri (checkpoint o LoRA).

**Effetto tipico.** Riscrive con un altro tipo tutti i tensori in virgola mobile (checkpoint o LoRA). I file 'fp8 scaled' di ComfyUI sono rifiutati. I tensori che non sono in virgola mobile sono copiati così come sono. Un avviso dice quanti valori sono diventati zero.

**Quando usarlo.** Scegli un tipo più piccolo per ridurre il file. La pagina fa un cambiamento alla volta: lo scegli in Operazione.

**Dettagli.** Misurato sui pesi (certo; l'effetto sulle immagini è da verificare su Anima): fp32 raddoppia il file senza migliorare un modello già in bf16; bf16 e fp16 cambiano pochissimo anima\_baseV10 (in fp16 diventano zero 7945 valori su 2,09 miliardi, meno dello 0,0004%); fp8 dimezza il file di bf16 ma azzera circa il 10% dei valori, con un errore del 2,7%, ed è permesso solo per i checkpoint, con un avviso; su una LoRA azzererebbe il 14% con un errore del 6,5%, quindi è rifiutato: usa fp16 o bf16. Il text encoder e i modelli che non sono Anima non si convertono. Il riconoscimento di un file fp8 scaled di ComfyUI è un controllo in buona fede, non una garanzia.

**Affidabilità.** da verificare su Anima

**Valori:**

- **bf16** (certo): Dimezza un file fp32; tiene l'intervallo dei valori ma ha meno cifre.
- **fp16** (certo): Dimezza un file fp32; rifiuta un valore che non può contenere e indica il tensore.
- **fp8** (da verificare su Anima): (F8\_E4M3) Solo per i checkpoint, mai per una LoRA, perché i suoi valori sono piccoli (su una LoRA reale circa il 14% dei valori è diventato zero). Anche su un checkpoint perde dettaglio (10% dei valori a zero, errore relativo del 2,7%); un valore oltre 448 in modulo è rifiutato. L'effetto sulle immagini non è verificato.

#### Cambia il formato della LoRA

*Riga di comando:* `--format`

**Che cosa fa.** Converte una LoRA tra i due formati: kohya e peft.

**Effetto tipico.** L'effetto della LoRA è lo stesso (certo): i tensori vengono solo rinominati. Da kohya a PEFT la forza (alpha / rank) viene moltiplicata nelle matrici up, perché i file PEFT non hanno alpha, quindi i numeri dentro cambiano un poco per l'arrotondamento nel tipo salvato. Una LoRA con una parte text encoder non può andare a PEFT (la parte andrebbe persa) e viene rifiutata.

**Quando usarlo.** Usala quando il programma che userai vuole l'altro formato. La pagina fa un cambiamento alla volta: lo scegli in Operazione.

**Affidabilità.** certo

#### Cambia il prefisso

*Riga di comando:* `--prefix`

**Che cosa fa.** Rinomina i nomi dei tensori di un checkpoint con il prefisso scelto (net. o model.diffusion\_model.).

**Effetto tipico.** Cambiano solo i nomi: i byte di ogni tensore restano gli stessi (certo). net. è il prefisso dei file base v1.0 e model.diffusion\_model. quello dei file aesthetic v1.1; entrambi si sono caricati negli strumenti controllati (probabile). Scegliere il prefisso che il file ha già viene rifiutato, perché non c'è niente da fare.

**Quando usarlo.** Usala quando il programma che userai si aspetta l'altro prefisso. La pagina fa un cambiamento alla volta: lo scegli in Operazione.

**Dettagli.** Vanno bene entrambi i prefissi, ma un file ne ha uno solo: un checkpoint i cui nomi li mescolano è rifiutato.

**Affidabilità.** probabile

#### File di uscita

*Riga di comando:* `--out`

**Che cosa fa.** Il nuovo file in cui viene scritto il risultato della conversione.

**Effetto tipico.** Il file non deve esistere: non si sovrascrive mai niente e il file di partenza viene solo letto. Il nome deve finire in .safetensors e la cartella deve esistere. Il programma scrive prima un file con estensione .partial accanto alla destinazione e lo rinomina solo a lavoro finito, quindi un file con il nome finale è sempre completo. I metadati della sorgente restano, tranne le impronte che smettono di essere vere.

**Quando usarlo.** Scegli sempre un nome nuovo. Un file .partial rimasto sul disco è l'avanzo di un lavoro interrotto bruscamente (per esempio mancanza di corrente): occupa solo spazio ed è sicuro cancellarlo quando nessun altro lavoro scrive in quella cartella. Finché il campo è vuoto, Sfoglia... si apre nella cartella del file da convertire (se quel file non c'è ancora, dove la finestra di sistema era l'ultima volta).

**Affidabilità.** certo

### Rimappa

#### Generazione di arrivo

*Riga di comando:* `--blocks`

**Che cosa fa.** La generazione di Anima verso cui spostare la LoRA, come numero di blocchi (28, 40 o 52).

**Effetto tipico.** Rinomina i blocchi dei moduli della LoRA, così può essere usata con il modello più grande. Cambiano solo i nomi: ogni tensore è copiato com'è. La mappa tra le generazioni è certa. Deve essere più grande della generazione di partenza, mai più piccola. I metadati (ss\_network\_\*, modelspec.\*) restano come li ha scritti lo strumento di addestramento e non vengono aggiornati.

**Quando usarlo.** Usala per usare con un modello a più blocchi una LoRA fatta per uno più piccolo. Quanto bene funzioni una LoRA spostata sul modello più grande è da verificare su Anima. Un checkpoint non si espande da solo: i suoi blocchi nuovi sarebbero solo copie di quelli vecchi, e un modello con copie non è un vero modello più grande. Per un checkpoint fai un merge con un modello più grande, messo per primo come A.

**Affidabilità.** da verificare su Anima

#### Generazione di partenza

*Riga di comando:* `--source-blocks`

**Che cosa fa.** Per quale generazione di Anima (28, 40 o 52 blocchi) è stata fatta la LoRA, se lo sai.

**Effetto tipico.** Vince sempre sul resto. Se lo lasci vuoto si usa il segno che questa app ha scritto nel file se la LoRA era già stata rimappata, altrimenti la generazione più piccola che contiene i blocchi del file: è solo il minimo, un'ipotesi, perché il file non lo dice. Il comando stampa la sorgente usata e ogni avviso.

**Quando usarlo.** Daglielo se lo sai. Una LoRA fatta per una generazione più grande che tocca solo i primi blocchi sembra una più piccola: con la sorgente sbagliata i blocchi finiscono nei posti sbagliati.

**Affidabilità.** da verificare su Anima

<!-- end of the generated options -->
