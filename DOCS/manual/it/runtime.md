# Runtime e modelli

Quello che serve alle anteprime, e dove controllarlo.

[Manuale d'uso](index.md)

![La parte Runtime della finestra Runtime e modelli](../../images/runtime.png)

Merge, bake, conversioni e analisi non hanno bisogno d'altro che dell'app. Le anteprime hanno
bisogno anche di:

- **Il runtime**: un ambiente Python con torch e sd-scripts, che il primo avvio installa in
  `data`.
- **Il text encoder e il VAE** di Anima (circa 1,5 GB in tutto).
- **Una scheda grafica NVIDIA** con un driver della serie 580 o più recente, e circa 5,3 GB di
  memoria video (1,3 GB con il profilo a bassa memoria, che usa invece più RAM).

## La finestra Runtime e modelli

Si apre con **Runtime e modelli...** nella pagina [Anteprima](preview.md) o nelle
[Impostazioni](settings.md), scheda *Modelli delle anteprime*.

- **Runtime** mostra il file delle impostazioni, la cartella dei dati, la scheda grafica, lo
  spazio libero e se manca un passo dell'installazione. **Verifica della GPU: passata** vuol dire
  che torch vede la scheda grafica. Se manca un passo, **Copia il comando** copia il comando che
  lo installa, da incollare in un terminale.
- **Modelli per le anteprime**: il text encoder e il VAE si possono scaricare dalla pagina di
  Anima su Hugging Face con **Scarica...**, oppure, se li hai già, scegliere con
  **Scegli file...**. I file trovati sul computer vengono proposti con **Usa questo**. Un file
  viene collegato solo dopo aver controllato il suo SHA-256, così un file sbagliato o
  danneggiato non viene mai usato. **Scollega** dimentica il collegamento e lascia il file dov'è.
- **Verifica** controlla di nuovo i file collegati; **Rileggi** guarda di nuovo il runtime e i
  file dopo che hai cambiato qualcosa fuori dall'app.
