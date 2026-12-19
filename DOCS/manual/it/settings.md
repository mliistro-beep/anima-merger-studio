# Impostazioni

Cartelle, scheda grafica e lingua.

[Manuale d'uso](index.md)

## A cosa serve

La pagina Impostazioni ha quattro schede:

- **Generale**: la cartella dei dati, la cartella delle immagini generate, la scheda grafica
  usata dalle anteprime (quando il computer ne ha più di una) e la lingua della finestra
  (italiano o inglese).
- **Modelli delle anteprime**: il text encoder e il VAE che usano le anteprime, e il loro stato.
  **Runtime e modelli...** li collega o li scarica (vedi [Runtime e modelli](runtime.md)).
- **Cartelle e recenti**: da dove parte il pulsante Sfoglia per i nuovi checkpoint e le nuove
  LoRA, e **Svuota i recenti** (svuota la lista; nessun file viene cancellato).
- **Libreria e Civitai**: se la [Libreria LoRA](library.md) può chiedere a Civitai dei tuoi
  file, quali siti di Civitai e il livello più alto delle immagini che può scaricare. I livelli
  per adulti restano nascosti finché non li sblocchi.

Premi **Salva** dopo una modifica; **Ricarica** rimette quello che è salvato.

## Opzioni

<!-- generated: the options of the page, from the guide cards; do not edit by hand -->

### Cartella dati

*Riga di comando:* `--data-dir`

**Che cosa fa.** Usa questa cartella per l'ambiente Python dell'app, sd-scripts e i modelli scaricati, e la salva nel file delle impostazioni.

**Effetto tipico.** La cartella deve essere un percorso completo in cui altri utenti non possono scrivere; l'installazione di torch si ferma prima di cominciare se sul disco ci sono meno di 12 GB liberi. Non si può dare mentre è impostata la variabile ANIMA\_MERGER\_DATA\_DIR, perché vincerebbe la variabile. La cartella viene salvata solo dopo che ha passato tutti i controlli. La pagina Impostazioni ha lo stesso campo, che vale dal successivo avvio dell'app.

**Quando usarlo.** Quando la cartella predefinita è su un disco senza spazio. Scegli un disco locale: l'ambiente da solo occupa circa 6 GB.

**Affidabilità.** certo

<!-- end of the generated options -->
