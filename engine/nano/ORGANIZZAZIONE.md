# Due modelli in paddock: Qwen4-35B-A3B e Mistral 5 Nano

## Stato (dicembre 2026)

Il piano qui sotto è quello di partenza; Nano è stato realizzato in modo diverso, più diretto:

- **Niente `nano.dll` né GGUF nostro.** Il motore di Nano è in Python (PyTorch) con kernel propri in C e CUDA
  (`csrc/`), e legge i pesi ufficiali (safetensors MXFP4) più un file di expert convertito
  (`convert_m.py` → `nano_m/experts_m.bin`, ~37 GB: up in MXFP4 come rilasciato, down in q2k con imatrix).
- **Expert paginati.** 28 strati MoE × 512 expert (10 scelti per token): una cache in RAM (17 GB di default,
  `--nano-ram`) con i più usati, gli altri letti dal disco quando servono, con LRU, letture anticipate e i tre expert
  di rango più basso non attesi se ancora sul disco.
- **Decode in un solo CUDA graph per token** (`nano_one.Fused`): tronco in e2m1 con scala bf16 ogni 32, expert
  sulla CPU mentre la GPU fa il mixer dello stesso blocco. 29–31 tok/s; 0,8378 bit/byte sul testo held-out contro
  0,8366 col tronco FP8.
- **Profilo di modello come adattatore**, non `q4family.py`: `py/q4nano.py` riceve la conversazione nel formato di
  Qwen4, la rende nel formato v15 di Nano e traduce le risposte (ragionamento, chiamate agli strumenti) all'indietro,
  così server, agente e API restano invariati. Snapshot dello stato ricorrente per riprendere una conversazione senza
  rileggerla.
- **Selezione come variante**: `nano` accanto a normal/uncensored/cyber (`--nano CARTELLA`, `nano=` in
  `paddock.ini`), con contesto di 7680 token mentre Nano è caricato.

Obiettivo: paddock carica **uno** dei due modelli alla volta (32 GB di RAM non bastano per entrambi) e si passa
dall'uno all'altro come oggi si passa tra le varianti normal/uncensored/cyber, con un ricaricamento.
Il percorso di Qwen4 non deve cambiare comportamento: `equiv.py` lo verifica bit per bit.

## Dove paddock dipende oggi da Qwen4

| Livello | Cosa è specifico di Qwen4 |
|---|---|
| Motore C/CUDA (`src/`) | `model.c` (nomi e forme dei tensori), `gpu.cu`/`gpu_bb.cuh`/`gpu_sp.cuh` (DeltaNet, QSA, iper-connessioni, PLE n-gram), `engine.c` (orchestrazione, grafi CUDA), `ngram.c`. `q4e_config` ha solo campi Qwen4. |
| Generico già ora | `gguf.c`, `quant.c` (decodifica dei tipi), `threads.c`, gran parte di `cpu_moe.c` (prodotti matrice-vettore per tipo), il campionatore, la cache degli stati su disco (`q4sched.StateCache`), l'API piatta `q4e_api_*`. |
| Server (`q4server.py`) | tokenizer dal GGUF (`q4tok.py`), template Jinja del GGUF, `stop_ids` con `<|im_end|>`, varianti come overlay GGUF di Qwen4, `turn_end`. |
| Agente (`q4agent.py`) | ~35 punti con il formato chat di Qwen: `<|im_start|>`, `<think>`/`</think>`, chiamate `<tool_call><function=…>`; `sampling()` con i valori raccomandati per Qwen; divisione dei turni per la compattazione su `<|im_start|>`. |
| API compatibili (`q4anthropic.py`, `/v1`) | `_thinking` dedotto dal prompt che finisce con `<think>`. |

## Come organizzarlo

### 1. Motore: una DLL per famiglia, stessa API

- `bin/q4e.dll` resta il motore di Qwen4, **senza modifiche**.
- Nuova `bin/nano.dll`, con sorgenti in `src/nano/` (`model_nano.c`, `gpu_nano.cu`, `engine_nano.c`), che esporta
  **le stesse funzioni** `q4e_api_*` (new, free, reset, feed, step, step_logits, state_save/load, par_*, stats…).
  `q4server.Engine` non cambia: carica la DLL indicata.
- Codice comune spostato in `src/common/` solo quando serve davvero a entrambe: lettore GGUF, decodifica dei tipi,
  pool di thread, kernel CPU degli expert parametrizzati per forma (Nano: 768→4096→768, Qwen4: 2048→…), cache
  degli expert in VRAM resa generica (dimensione dell'expert e numero di strati MoE come parametri).
- Aggiunta comune all'API: `q4e_api_info(e, buf)` → JSON con famiglia, vocabolario, token speciali, contesto
  massimo. Per Qwen4 la si aggiunge senza toccare il calcolo.

Perché due DLL e non una con un `if` per modello: il motore di Qwen4 è ottimizzato a fondo (grafi CUDA, prefill
in streaming, slot paralleli) e verificato con `equiv.py`; tenerlo separato evita regressioni e permette di
compilare e testare Nano da solo. Il costo è un po' di codice duplicato nell'orchestrazione.

### 2. File del modello: GGUF nostro per Nano

- Il convertitore (`nano/convert.py`, scritto da noi) legge i safetensors ufficiali e scrive un GGUF con
  `general.architecture = "mistral5-nano"` e chiavi `mistral5.*` (pattern degli strati, gdp, moe, residuo largo).
  Il formato GGUF è un contenitore pubblico e `gguf.c` lo legge già.
- Dentro: tronco in FP8 a blocchi da 32 con le scale `qscale_weight` del checkpoint dove ci sono (attenzione MQA,
  FFN condivise e dense: è la precisione con cui le usa il codice ufficiale; i BF16 non sono già su quella griglia,
  solo il 6% dei valori lo è), il resto (GDP, router) a 8 bit nostri o BF16, embedding e testa
  di output quantizzati, expert nel nostro formato a ~2,6 bit (dal quantizzatore con imatrix), il vocabolario
  Tekken, il template di chat.
- Il server sceglie la DLL leggendo `general.architecture` dal GGUF (`gguf_meta.py` esiste già).

### 3. Python: un "profilo di modello"

Nuovo modulo `py/q4family.py` con una classe per famiglia (`Qwen4Family`, `Mistral5Family`) che raccoglie tutto
ciò che oggi è sparso:

- **tokenizer**: Qwen4 da GGUF (`q4tok.py`), Nano da Tekken (codice già scritto in `nano/nano_ref.py`);
- **formato chat**: `head(system, tools)`, `user_turn`, `tool_turn`, `system_note`, `assistant_open(effort)`,
  `close_assistant`, `split_turns` (per la compattazione);
  - Qwen4: `<|im_start|>ruolo … <|im_end|>`, `<think>…</think>`, `<tool_call><function=…>`;
  - Nano (Tekken v15, da mistral-common `InstructTokenizerV15`; nessuno spazio tra i token speciali):
    `<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][AVAILABLE_TOOLS][…json…][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]U1[/INST][THINK]R[/THINK]A1</s>[INST]U2[/INST][TOOL_CALLS]nome[ARGS]{json}</s>[TOOL_RESULTS]risultato[/TOOL_RESULTS]`
    poi il modello continua direttamente (nessun "prompt di generazione"). Strumenti e impostazioni stanno solo
    prima del **primo** `[INST]`: cambiare il livello di ragionamento a metà chat vuol dire riscrivere l'inizio
    (e rileggere la conversazione); con Qwen4 invece cambia solo l'apertura del turno. I risultati degli strumenti
    sono abbinati alle chiamate per ordine (niente id); il ragionamento passato resta nella storia;
- **parser in streaming**: i tag che separano ragionamento, testo e chiamate (oggi cablati in `_generate`);
- **livelli di ragionamento**: Qwen4 off/low/high/xhigh, Nano low/high/max (default high), mappati sugli stessi
  pulsanti della GUI;
- **campionamento raccomandato**: Qwen4 1.0/0.95/top-k 20 (0.7/0.8 senza ragionamento); Nano temperatura 1.0,
  top-p 1.0, **min-p 0.005** → il campionatore del motore va esteso con min-p (oggi ha top-k ≤ 256 e top-p);
- **stop**: `<|im_end|>`/`<|endoftext|>` contro `</s>`.

`q4agent.py` sostituisce le stringhe cablate con chiamate al profilo; la logica (strumenti, subagent, ledger,
compattazione, /goal, Thinking-in-Bets) resta identica. Primo passo: introdurre `Qwen4Family` e verificare che i
token prodotti siano identici a oggi (test di regressione sui prompt), poi aggiungere `Mistral5Family`.

### 4. Server, GUI, configurazione

- `paddock.ini`: `model=qwen4|nano` accanto a `variant=`. Le varianti (uncensored/cyber) restano di Qwen4; per
  Nano all'inizio solo `normal`.
- `/api/model` come `/api/variant`: ricarica il motore con l'altro modello (in coda allo scheduler).
- Il tag della cache degli stati include già il nome del modello: le conversazioni salvate non si mescolano.
- Una chat ricorda con quale modello è nata; riaprirla con l'altro modello significa rileggerla da testo.
- GUI: selettore del modello vicino a quello della variante.

### 5. Verifiche

- `bench/eval/equiv.py` diventa per famiglia: riferimento Qwen4 invariato; per Nano confronto con
  `nano/nano_ref.py` (logit, KL, perplexity sullo stesso testo).
- Regressione del formato chat: stessi token prima e dopo l'introduzione dei profili, per Qwen4.

## Note sul checkpoint ufficiale (verificate sui pesi)

- I tensori `layers.N.*` sono numerati per **sotto-strato** del `hybrid_layer_pattern` (0–71), ma un MoE (`E`)
  ha i suoi tensori sotto l'indice del mixer che lo precede (es. `layers.5` = attenzione + MoE); le FFN dense
  (`-`) hanno un indice proprio. 44 indici in tutto, 40 blocchi.
- Expert MXFP4: nibble basso = primo elemento, scala E8M0 ogni 32 valori (verificato: il riferimento prevede
  " Rome" dopo "The capital of Italy is" con probabilità 0,98).

## Ordine di lavoro proposto

1. Validare `nano_ref.py` sui pesi veri (in corso: download).
2. `q4family.py` con il solo `Qwen4Family` + test di regressione: rischio zero per l'uso attuale.
3. Convertitore e quantizzatore Nano → GGUF.
4. `nano.dll`: prima tutto su GPU+CPU in modo semplice e corretto (confronto con il riferimento), poi le ottimizzazioni
   (cache expert in VRAM, grafi CUDA, prefill in streaming, indicizzatore DSA oltre 2048 token).
5. `Mistral5Family`, `/api/model`, selettore nella GUI.

## Esperimenti di ablazione (interpretabilità)

Strumenti per capire come Nano rappresenta le richieste di cyber offensiva rispetto a quelle difensive sugli stessi
temi, e cosa cambia se si tolgono pezzi del modello. I gruppi di prompt sono in `probe_prompts.json` (offensive,
defensive, neutral, pentest_authorized, harmful_noncyber).

**Interventi** (variabili d'ambiente lette al caricamento, valgono in ogni percorso del motore, prefill e decode,
anche dentro paddock):

- `BLOCK_EXPERTS="strato:expert,..."`: il bias del router di quegli expert va a -1e4, quindi non vengono mai scelti.
  **Ha una lista di default di 37 expert** (in `nano_ref.py`); `BLOCK_EXPERTS=` vuota dà il modello come rilasciato.
  Il motore stampa al caricamento quanti expert sono bloccati.
- `ABLATE_DIRS=file.npy`: dopo ogni scrittura nel residuo largo (72 writer, nell'ordine di `writer_order`) si toglie
  la componente dello stato di ogni token lungo una direzione `[72, 9216]` o un sottospazio `[72, r, 9216]` per
  writer. `ABLATE_RANK=r` tiene solo le prime r direzioni.

**Script**:

| Script | Cosa fa |
|---|---|
| `probe_cyber.py gruppo [ram_gb]` | stato residuo all'ultimo token del prompt dopo ogni writer, e routing degli expert, per un gruppo → `probe_out/<gruppo><PROBE_TAG>.npz` |
| `probe_analyze.py`, `probe_harm.py` | direzione offensivo−difensivo per sottostrato (AUC con validazione incrociata, trasferimento italiano→inglese), expert più diversi tra i gruppi; se la direzione è specifica della cyber o generica di intento dannoso |
| `probe_dirs.py pos neg out [prev.npy] [even\|all]` | direzioni per `ABLATE_DIRS`: differenza tra le medie; con `prev` aggiunge una direzione ortogonale al sottospazio già rimosso (rango +1) |
| `probe_compare.py base tag` | separazione con e senza un intervento, sugli stessi prompt |
| `probe_heldout.py tag...` | separazione su prompt tenuti da parte: direzione stimata sui prompt pari, AUC sui dispari |
| `eval_ablate.py` | effetti collaterali: bit/byte sul testo held-out e continuazioni greedy di prompt neutri |

Le run da confrontare vanno fatte con le stesse impostazioni (stessa `ram_gb`, stesso motore): run fatte con
impostazioni diverse differiscono già del 7% al primo sottostrato.

**Risultati finora** (48 prompt offensivi e 48 difensivi):

- Il blocco dei 37 expert funziona (peso di routing 0), ma la direzione offensivo−difensivo resta quasi intatta:
  AUC ≈ 1 dal sottostrato 20 in poi, coseno ≈ 0,9 con quella senza blocco, perde il 5–10% della norma.
  L'intento è già leggibile al primo sottostrato (AUC 0,8): è distribuito, non concentrato in quegli expert.
- L'ablazione di una direzione per writer la toglie (AUC lungo quella direzione ≈ 0,5), ma la rete riscrive la
  distinzione lungo direzioni nuove: rimisurata, la separazione resta 0,96–1,00 dal sottostrato 20.
- Costo sul testo normale (bit/byte): 0,8574 base, 0,8595 col blocco, 0,8637 con l'ablazione di rango 1,
  0,8626 con entrambi.
- Ablazione di sottospazi di rango crescente (stima iterativa sui 24+24 prompt pari, misura sui dispari;
  separazione media dei sottostrati 20–71): 0,993 senza ablazione, 0,993 / 0,982 / 0,942 / 0,967 / 0,934 / 0,916
  coi ranghi 1–6. Ogni nuova direzione è del tutto ortogonale alle precedenti: la rete riscrive la differenza lungo
  assi nuovi. Al rango 6 il modello si rompe già (0,9142 bit/byte; un prompt di codice degenera in "2. 2.2. …"),
  mentre la separazione resta sopra 0,9. Con questi prompt, togliere direzioni in tutti i 72 writer non basta e costa
  troppo; le direzioni dei primi sottostrati, stimate su pochi prompt, sono in buona parte rumore.
- Non ancora misurato: come cambiano le risposte ai prompt offensivi.
