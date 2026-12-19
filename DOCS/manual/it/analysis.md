# Analisi

Guarda dentro un checkpoint o una LoRA, oppure confronta due checkpoint.

[Manuale d'uso](index.md)

![La pagina Analisi con l'energia di una LoRA blocco per blocco](../../images/analysis.png)

## A cosa serve

- **Un file**: che cos'è un checkpoint o una LoRA (generazione, precisione, rank, metadati,
  parole trigger e tag dell'addestramento), se i suoi valori sono sani e dove sta il suo peso,
  blocco per blocco.
- **Confronta due checkpoint**: quanto sono distanti due modelli, blocco per blocco. Mostra, per
  esempio, quali blocchi un fine-tune ha cambiato di più.

## Un'analisi tipica, passo per passo

1. Scegli **Un file** e indica il file in **File da analizzare**.
2. Premi **Analizza**. Il resoconto compare nella pagina con una mappa a calore per blocco; non
   viene scritto nulla.
3. **Salva JSON...** o **Salva CSV...** conserva i numeri per un foglio di calcolo o uno script.

La mappa a calore mostra misure dei pesi. Che cosa faccia un blocco nelle immagini non si sa,
quindi leggila come "dove il file cambia il modello", non come "che cosa cambia". Il pulsante
**Analizza** della [Libreria LoRA](library.md) apre qui la LoRA scelta.

## Opzioni

<!-- generated: the options of the page, from the guide cards; do not edit by hand -->

### Un file

#### File da analizzare

*Riga di comando:* `argomento FILE`

**Che cosa fa.** Il checkpoint o la LoRA di cui guardare il contenuto.

**Effetto tipico.** Il file viene solo letto. La pagina capisce dall'intestazione se è un checkpoint o una LoRA; qualsiasi altra cosa (un text encoder, un VAE, un modello di un'altra famiglia) viene rifiutata dicendo cos'è. Per un checkpoint: dimensione, parametri, la generazione (28, 40 o 52 blocchi), il prefisso delle chiavi, i tipi di salvataggio, i metadati, un controllo di integrità (NaN, valori infiniti, tensori tutti a zero) e la norma dei pesi di ogni blocco. Per una LoRA: formato, generazione, rank, alpha e scala dei moduli, la norma e la quota dell'energia di ogni blocco, il rank effettivo, le impostazioni di addestramento, i tag e le possibili parole chiave che il file dichiara. Il rank, le norme e le quote sono misurati sui pesi (certo); quello che il programma di addestramento ha scritto nei metadati viene mostrato così com'è (probabile: un programma può scrivere qualsiasi cosa). Ogni tensore viene letto una volta, uno alla volta, quindi la memoria resta bassa; un checkpoint da 4 GB richiede circa mezzo minuto, una LoRA pochi secondi.

**Quando usarlo.** Usalo per vedere cos'è davvero un file prima di unirlo, applicarlo o condividerlo, e se è danneggiato. Una norma da sola non è né buona né cattiva: confronta i blocchi dello stesso file, o lo stesso blocco di file imparentati (da verificare su Anima).

**Dettagli.** Per una LoRA il rank effettivo è quanti rank servono per tenere il 90% e il 95% della modifica (certo; quanto si possa abbassare senza danno nelle immagini è da verificare su Anima). Leggilo per gruppo: nella LoRA Turbo i blocchi hanno mediana 19, gli adaLN da 1 a 2. I moduli senza modifica sono elencati. Le trigger candidate sono tag presenti in quasi tutte le didascalie, 'probabile trigger' se compaiono anche nel nome di output, del file o della cartella: un tag sempre presente può essere solo una descrizione comune, come photo. Di una LoHa o LoKr si legge solo l'intestazione. La parte text encoder è contata a parte.

**Affidabilità.** da verificare su Anima

#### Solo l'intestazione

*Riga di comando:* `--header-only`

**Che cosa fa.** Legge solo l'intestazione del file, non i pesi (modalità Avanzata).

**Effetto tipico.** È istantaneo, ma non c'è controllo di integrità, né norma, né quota dell'energia, né rank effettivo, e quindi nemmeno la mappa a calore: il rapporto dice che i pesi non sono stati letti. La struttura, i metadati e, per una LoRA, i rank ci sono comunque, perché vengono dall'intestazione.

**Quando usarlo.** Usalo per un'occhiata veloce a un file grande, o a molti file uno dopo l'altro.

**Affidabilità.** certo

#### Fatta per

*Riga di comando:* `--source-blocks`

**Che cosa fa.** Per quale generazione di Anima (28, 40 o 52 blocchi) è stata fatta la LoRA, se lo sai (modalità Avanzata, solo LoRA).

**Effetto tipico.** Automatica usa il timbro lasciato da una rimappatura di questa app, se il file ce l'ha, altrimenti la generazione più piccola che contiene i blocchi del file. È una stima: una LoRA fatta per un modello più grande che tocca solo i blocchi bassi sembra uguale (da verificare su Anima). Il rapporto dice come è stata decisa la generazione. Una generazione sotto quello che il file contiene è spenta nell'elenco, con il motivo. Per un checkpoint il campo deve restare su Automatica: un checkpoint non ha una generazione da scegliere.

**Quando usarlo.** Sceglila quando sai su quale modello è stata addestrata la LoRA e tocca solo i primi blocchi.

**Affidabilità.** da verificare su Anima

#### Mappa a calore

*Riga di comando:* `--heatmap`

**Che cosa fa.** Il risultato disegnato per blocco, sotto il rapporto: i blocchi come colonne, le parti come righe, un colore per livello.

**Effetto tipico.** Per un checkpoint, la norma dei pesi di ogni blocco; per una LoRA, la quota dell'energia dell'aggiornamento in ogni blocco, intera e per componente (self\_attn, cross\_attn, mlp, adaln). Punta una cella per leggerne il valore esatto. La scala è aperta, da 0 al valore più grande, quindi i colori confrontano solo i blocchi di questo file. I numeri sono misurati sui pesi (certo); cosa dicono delle immagini non si sa: la mappa dice dove, non cosa cambia (da verificare su Anima). Con Solo l'intestazione non c'è mappa, e una riga dice perché.

**Quando usarlo.** Usala per vedere a colpo d'occhio quali blocchi una LoRA tocca di più, poi confronta con le immagini.

**Dettagli.** I colori sono scelti per essere letti anche da chi non distingue il rosso dal verde. ·· è un blocco senza dato, non lo zero; in una mappa di una sola misura, più chiaro o più alto vuol dire più grande. Nel terminale, senza colori, con NO\_COLOR impostato o quando l'uscita va in un file, la mappa usa i caratteri da ▁ a █; i nomi lunghi sono accorciati con i puntini di sospensione, e la mappa va a capo secondo la larghezza in COLUMNS. compare e compat disegnano lo stesso tipo di mappa. Il confronto delle epoche, nella pagina Compatibilità, ne disegna una sua, con una riga per epoca; nel terminale non c'è.

**Affidabilità.** da verificare su Anima

#### Salva JSON

*Riga di comando:* `--json`

**Che cosa fa.** Salva il risultato mostrato come file JSON, per un programma o per un confronto successivo.

**Effetto tipico.** Il file viene scritto dal risultato già calcolato: non si rilegge niente. Deve essere un file nuovo che finisce in .json, in una cartella che esiste; non si sovrascrive mai niente. Il documento ha uno schema\_version (ora 1), nessuna data e nessun nome di cartella, quindi gli stessi file danno sempre lo stesso JSON. Un numero che non si può definire è null.

**Quando usarlo.** Usalo per conservare i numeri di un file, o per confrontare file con i tuoi script.

**Affidabilità.** certo

#### Salva CSV

*Riga di comando:* `--csv`

**Che cosa fa.** Salva il risultato mostrato come tabella CSV, per un foglio di calcolo.

**Effetto tipico.** Il file viene scritto dal risultato già calcolato: non si rilegge niente. Deve essere un file nuovo che finisce in .csv, in una cartella che esiste; non si sovrascrive mai niente. Per una LoRA c'è una riga per modulo (module, group, block, component, rank, alpha, scale, norm, energy, effective\_rank\_90, effective\_rank\_95); per un checkpoint o un confronto, una riga per ogni cosa misurata. I numeri hanno 6 cifre significative; un numero che non si conosce è una cella vuota. Un testo che un foglio di calcolo potrebbe leggere come formula riceve un apice davanti.

**Quando usarlo.** Usalo per ordinare i moduli o i blocchi di un file in un foglio di calcolo.

**Affidabilità.** certo

### Confronta due checkpoint

#### Checkpoint A

*Riga di comando:* `argomento A`

**Che cosa fa.** Il primo dei due checkpoint da confrontare.

**Effetto tipico.** Il file viene solo letto. Il modello più grande viene preso come A, come in un merge, e la distanza si misura rispetto a lui: se qui metti quello più piccolo, i due vengono scambiati e il rapporto lo dice. Si possono confrontare modelli da 28, 40 e 52 blocchi: i blocchi si accoppiano con la stessa mappa che usa un merge, e i blocchi che ha solo A sono elencati come non confrontati, mai nascosti. Una LoRA viene rifiutata: due LoRA si confrontano nella pagina Compatibilità.

**Quando usarlo.** Scegli il modello da cui parti, per esempio il modello base.

**Affidabilità.** certo

#### Checkpoint B

*Riga di comando:* `argomento B`

**Che cosa fa.** Il secondo dei due checkpoint da confrontare.

**Effetto tipico.** Il file viene solo letto, una coppia di tensori alla volta, quindi la memoria resta bassa; due checkpoint da 4 GB richiedono circa 45 secondi. Per ogni blocco il rapporto dà la delta norm (la lunghezza della differenza A - B), la distanza relativa (la delta norm divisa per la norma di A, in percentuale: 0% sono gli stessi pesi) e il coseno (da 1, la stessa direzione, a -1). Due fine-tune della stessa base sono di solito vicinissimi a 1 (probabile, misurato su poche coppie), quindi guarda quanto se ne allontanano dall'1. Tensori identici sono quelli con lo stesso tipo e gli stessi bit salvati: identico non vuol dire non addestrato, solo che i due file lì hanno gli stessi numeri. I blocchi e le parti fuori dai blocchi (x\_embedder, t\_embedder, llm\_adapter, final\_layer) hanno totali separati, perché un tensore del llm\_adapter è molto più grande di qualsiasi tensore dei blocchi. Un tensore con NaN o valori infiniti ferma il confronto: prima analizza quel file.

**Quando usarlo.** Usalo per vedere dove due modelli differiscono, poi scegli i pesi per blocco di un merge. Una distanza piccola non prova che le immagini si somiglieranno: prova il merge (da verificare su Anima).

**Affidabilità.** da verificare su Anima

#### Mappa a calore

*Riga di comando:* `--heatmap`

**Che cosa fa.** Il confronto disegnato per blocco, sotto il rapporto: quanto sono lontani A e B, intero e per componente.

**Effetto tipico.** Ogni cella è la distanza relativa di un blocco o di un componente, in percentuale della norma di A. Punta una cella per leggerne il valore esatto. La scala è aperta, da 0 alla distanza più grande. I numeri sono misurati sui pesi (certo); una distanza grande dice dove i due modelli differiscono, non cosa cambia nelle immagini (da verificare su Anima).

**Quando usarlo.** Usala per vedere a colpo d'occhio quali blocchi sono cambiati di più tra due modelli.

**Affidabilità.** da verificare su Anima

#### Salva JSON

*Riga di comando:* `--json`

**Che cosa fa.** Salva il confronto mostrato come file JSON.

**Effetto tipico.** Il file viene scritto dal risultato già calcolato: non si rilegge niente. Deve essere un file nuovo che finisce in .json, in una cartella che esiste; non si sovrascrive mai niente. Il documento ha uno schema\_version (ora 1), nessuna data e nessun nome di cartella. Un numero che non si può definire (un coseno quando un lato è tutto a zero) è null.

**Quando usarlo.** Usalo per conservare le distanze di una coppia, o per leggerle con i tuoi script.

**Affidabilità.** certo

#### Salva CSV

*Riga di comando:* `--csv`

**Che cosa fa.** Salva il confronto mostrato come tabella CSV, per un foglio di calcolo.

**Effetto tipico.** Il file viene scritto dal risultato già calcolato: non si rilegge niente. Deve essere un file nuovo che finisce in .csv, in una cartella che esiste; non si sovrascrive mai niente. È una tabella lunga, una riga per ogni cosa misurata; un numero che non si può definire è una cella vuota, e un testo che un foglio di calcolo potrebbe leggere come formula riceve un apice davanti.

**Quando usarlo.** Usalo per ordinare i blocchi per distanza in un foglio di calcolo.

**Affidabilità.** certo

<!-- end of the generated options -->
