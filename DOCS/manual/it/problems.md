# Problemi e cosa fare

Gli errori più comuni, in parole semplici.

[Manuale d'uso](index.md)

Quando un lavoro non si può fare, l'app dice che cosa non va e che cosa puoi fare; il **?**
accanto al messaggio apre la sua scheda. Un lavoro che si ferma non lascia mai un file scritto a
metà: un risultato esiste solo quando è completo. Ecco i casi più comuni.

## Il file non viene accettato

- **"Il file non si può leggere come modello"**: il percorso è sbagliato, il file non è un
  modello `.safetensors` oppure è danneggiato. I file `.ckpt`, `.pt` o `.bin` non vengono mai
  aperti, perché possono eseguire codice. Un file ComfyUI *fp8 scaled* viene rifiutato apposta:
  usa la versione non scalata del modello.
- **"Il file non è un modello Anima che questa versione sa usare"**: il file è un altro modello
  (Flux, SDXL...), una LoRA dove serve un checkpoint o il contrario, oppure un file incompleto.
  La pagina [Analisi](analysis.md) mostra che cos'è un file.
- **"La LoRA non si può leggere"**: sono supportate solo le LoRA low-rank semplici fatte per
  Anima. LoHa, LoKr, DoRA e OFT no.
- **"Il file è cambiato o un valore non si legge"**: il file si stava ancora copiando o
  scaricando, oppure è danneggiato. Aspetta che la copia finisca, o scaricalo di nuovo.

## I file non vanno insieme

- **Generazioni diverse**: checkpoint e LoRA devono essere della stessa generazione di Anima
  (28, 40 o 52 blocchi). Una LoRA si può portare a una generazione più grande con
  [Converti e rimappa](convert.md), mai a una più piccola. Un checkpoint prende più blocchi solo
  con un merge con un checkpoint più grande.
- **Pesi per blocco**: un peso che non è un numero, un blocco che il modello non ha, oppure pesi
  salvati per un'altra generazione. Guarda il valore indicato dal messaggio: quasi sempre è un
  errore di battitura.

## Il risultato non si può scrivere

- Spazio libero finito, una cartella in cui non puoi scrivere o un nome di file troppo lungo.
  Scegli un'altra cartella o un nome più corto. I tuoi file di partenza non vengono mai
  sovrascritti: scegli un nome nuovo per il risultato.

## Le anteprime non partono

- Apri [Runtime e modelli](runtime.md): potrebbero mancare il runtime, il text encoder o il VAE,
  oppure torch potrebbe non vedere la scheda grafica (**Verifica della GPU**).
- Memoria video insufficiente: altri programmi potrebbero occupare la scheda grafica. Chiudili,
  scegli un'immagine più piccola o usa il profilo a bassa memoria.
- La pagina [Coda](queue.md) mostra il registro del lavoro: le ultime righe dicono perché lo
  script si è fermato.

## Un lavoro non si ferma

- L'annullamento richiede un momento, mentre il lavoro fa pulizia. Se la finestra dice che un
  lavoro si sta ancora fermando, aspetta un minuto. Se un lavoro non finisce mai, termina il
  processo `anima-merger` dal gestore delle attività; un file che finisce in `.partial` è
  incompleto e si può cancellare.

## Le impostazioni, la Libreria o lo Storico non si leggono

- Un file delle impostazioni, della Libreria o dello Storico danneggiato non viene mai
  sovrascritto, perché contiene le tue note e le tue scelte. Il messaggio indica il file:
  correggilo a mano, oppure rinominalo per ripartire da vuoto.
