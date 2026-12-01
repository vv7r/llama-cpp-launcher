# llama.cpp launcher

*[English version](README.md)*

Lanceur graphique pour `llama-server` et `llama-bench`, pour **Windows et
Linux** — réécriture en **Rust** du projet
[llamapilot](https://github.com/Hamrounmh/llamapilot) (WPF / .NET 8).

Deux différences assumées avec l'original :

1. **Aucune saisie libre pour les paramètres.** Chaque option est choisie dans
   une liste préenregistrée ; « désactivé » retire simplement l'option de la
   ligne de commande. Plus de faute de frappe qui fait échouer le démarrage.
2. **Un seul exécutable, sans runtime.** Sous Windows, un `.exe` sans .NET,
   WebView2 ni redistribuable Visual C++ (la CRT est liée statiquement) ; sous
   Linux, un binaire qui n'a besoin que de la bibliothèque C.

![sans dépendance](https://img.shields.io/badge/runtime-aucun-2EA043)

## Installation

**Windows** — téléchargez `llama-cpp-launcher.exe` depuis la page
[Releases](https://github.com/vv7r/llama-cpp-launcher/releases/latest), placez-le
dans un dossier à lui (il y écrit ses réglages) et lancez-le. L'exécutable
n'est pas signé : au premier lancement, Windows SmartScreen peut demander
*Informations complémentaires* → *Exécuter quand même*.

**Linux** (x86_64, bureau X11 ou Wayland, glibc 2.35 ou plus récente : Ubuntu
22.04, Debian 12, Fedora 36 et suivantes ; fonctionne aussi dans WSL2 sous
Windows 11) — téléchargez `llama-cpp-launcher-linux-x86_64.tar.gz` et
décompressez-le dans un dossier à lui :

```bash
mkdir -p ~/llama/launcher && tar -xzf llama-cpp-launcher-linux-x86_64.tar.gz -C ~/llama/launcher
~/llama/launcher/llama-cpp-launcher
```

Le choix d'un dossier passe par la boîte de dialogue du bureau (portail XDG),
ou par `zenity` s'il n'y a pas de portail. Au lancement, l'application
s'ajoute au menu des applications avec son icône (`~/.local/share/applications`
et `~/.local/share/icons`) ; ces fichiers sont mis à jour si l'exécutable est
déplacé. Sous WSL, WSLg ne lit que les dossiers système : pour l'icône dans
la barre des tâches de Windows, lancez une fois la commande `sudo` que l'app
affiche dans sa console et dans ⚙ Options.

Au premier démarrage, indiquez :

- le **répertoire llama.cpp** — celui qui contient vos versions (chaque
  sous-dossier doit contenir l'exécutable `llama-server`) ;
- le **répertoire des modèles** — scanné récursivement pour les `.gguf`.

Les fichiers `config.json`, `profiles/` et `benchmark.md` sont écrits à côté de
l'exécutable, ou dans le répertoire courant si cet emplacement est en lecture
seule.

## Compatibilité

**Systèmes**

| | Windows 10 / 11 | Linux (x86_64) | WSL2 (WSLg) |
|---|---|---|---|
| Application, llama-server, llama-bench, profils, Hugging Face | ✅ | ✅ | ✅ |
| Compilation de llama.cpp (CPU, CUDA, Vulkan) | ✅ | ✅ | ✅ |
| Installer un outil manquant depuis l'app | ✅ `winget`, dans une console | ✅ `apt`, dans un terminal¹ | commande à copier² |
| Mémoire vive et charge du processeur | ✅ | ✅ | ✅ (celles de la VM) |
| Consommation du processeur (W) | ✅ RAPL, Intel et AMD³ | root seulement, le plus souvent | ❌ |
| Icône de l'application | ✅ fenêtre et `.exe` | ✅ entrée de menu, automatique | ✅ après une commande `sudo` |

¹ gnome-terminal, konsole, xfce4-terminal ou xterm. ² WSL n'a pas de fenêtre
de terminal à lui : copiez la commande dans votre terminal Ubuntu. ³ Windows
expose les compteurs RAPL sans pilote sur la plupart des processeurs
récents ; sur une machine qui ne les a pas, rien ne s'affiche.

**Cartes graphiques**

| | NVIDIA | AMD Radeon | Intel Arc | Puce intégrée |
|---|---|---|---|---|
| Backend llama.cpp à compiler | CUDA (ou Vulkan) | Vulkan | Vulkan | CPU |
| VRAM et charge, Windows | ✅ | ✅ | ✅ | masquée |
| Consommation (W), Windows | ✅ | ❌ (pas d'API Windows) | ❌ (pas d'API Windows) | — |
| VRAM et charge, Linux | ✅ | ✅ | ❌ | masquée |
| Consommation (W), Linux | ✅ | ✅ | ✅ | — |
| ⚠ sur les paires de cache K/V non compilées | ✅ builds CUDA | — | — | — |
| Carte inexploitée signalée (outil manquant) | CUDA Toolkit | Vulkan SDK | Vulkan SDK | — |

NVIDIA passe par `nvidia-smi`. AMD et Intel passent par les compteurs de
performance de Windows, ou par les fichiers des pilotes `amdgpu` et Intel
sous Linux. Une carte de moins d'1 Go de mémoire dédiée est traitée comme
une puce intégrée et ignorée.

**Testé sur** Windows 11 avec une RTX 5080 et un Ryzen 7 9800X3D, et sur
Ubuntu dans WSL2. Les chemins AMD et Intel des cartes graphiques ne sont
testés que sur des données simulées ; vos retours sont les bienvenus.

## Fonctionnalités

### Configuration
Répertoires via sélecteur natif, listes déroulantes pour la version llama.cpp,
le modèle GGUF (les `mmproj` et les parties 2..N des modèles scindés sont
filtrées ; un modèle scindé affiche la taille de toutes ses parties), l'hôte
et le port.

### Paramètres de lancement
36 options réparties en sept groupes, chacune avec sa liste de valeurs et une
infobulle. Noms, alias et valeurs sont vérifiés contre `llama-server --help`
(voir *Compilation*). Le compteur d'options actives est affiché par groupe.

| Groupe | Options |
|---|---|
| Performance | `-ngl`, `--cpu-moe`, `--n-cpu-moe`, `--threads`, `--parallel`, `--batch-size`, `--ubatch-size`, `--split-mode`, `--numa` |
| Mémoire / Cache | `--ctx-size`, `--flash-attn`, `--cache-type-k`, `--cache-type-v`, `--load-mode` |
| Échantillonnage | `--temp`, `--top-p`, `--top-k`, `--min-p`, `--presence-penalty`, `--frequency-penalty`, `--repeat-penalty`, `--n-predict`, `--pooling` |
| Spéculation | `--spec-type`, `--spec-draft-n-max`, `--spec-draft-p-min`, `--cache-type-k-draft`, `--cache-type-v-draft` |
| Template | `--jinja`, `--chat-template-kwargs`, `--reasoning-format`, `--reasoning-effort` |
| Multimodal | `--mmproj` (choisi parmi les fichiers mmproj du répertoire des modèles), `--no-mmproj-offload` |
| Serveur | `--api-key`, `--sleep-idle-seconds` |

Dans la colonne de gauche, le **modèle vision** (`--mmproj`) se choisit juste
sous le modèle GGUF, présenté de la même façon, avec le nombre de projecteurs
détectés ; la section **Serveur** réunit l'hôte, le port, la clé API et la
mise en veille. Le port se choisit dans la liste ou, avec **Personnalisé…**,
dans un champ numérique limité à 1–65535. La **clé API**
est la seule valeur de paramètre qui se saisit : dans un champ masqué, avec un bouton 👁 pour la vérifier. Une alerte
signale un serveur ouvert au réseau (hôte autre que local) sans clé.

Chaque libellé, chaque liste et chaque bouton de l'application porte une
infobulle expliquant son rôle ; un bouton désactivé explique au survol
*pourquoi* il l'est.

### Commande générée
Le panneau du bas montre la commande exacte qui sera exécutée, **une option
par ligne** avec les continuations de ligne du terminal (`^` pour cmd.exe
sous Windows, `\` sous Linux) — elle est donc collable telle quelle dans un
terminal. Le panneau se redimensionne par son bord
supérieur, le texte est sélectionnable, et deux boutons copient la version
multi-lignes ou la version sur une seule ligne.

### Profils
Affichés comme une liste de conversations, le plus récent en haut. Chaque
carte montre le nom, le modèle et la version mémorisés, des tags résumant les
réglages clés — le **contexte** (`ctx 64k`) mis en avant, puis `ngl`, experts MoE sur CPU, cache KV,
flash attention, parallélisme, spéculation (et son cache), effort et format de
raisonnement, vision, température, top-p / top-k / min-p, jinja, clé API — et un pied
avec le nombre d'options, l'adresse et une date relative (« il y a 5 min »,
« hier, 18:10 »).

- **Cliquer une carte** charge le profil : paramètres, hôte, port, et modèle et
  version s'ils existent encore sur le disque.
- **✏ Éditer** : renommer (la date est conservée), ou remplacer les réglages du
  profil par ceux affichés.
- **🗑 Supprimer**, avec confirmation dans la carte.
- Si les réglages affichés divergent du profil actif, la carte signale
  « modifié » et propose **Mettre à jour**.

Les profils écrits par les versions précédentes restent lisibles ; il leur
manque seulement le modèle mémorisé.

### Import d'une commande
Bouton **📥 Importer une commande**, à côté de **Défauts** et **Tout
désactiver** en tête des paramètres de lancement. Collez une commande `llama-server` existante : les continuations `^`, `` ` ``
et `\` sont gérées, ainsi que les guillemets, les formes `--option=valeur`,
tous les alias de llama.cpp (`-fa`, `-c`, `-mm`, `-ctkd`, `-n`…) et les formes
négatives (`--no-jinja`, `--mmap`).

**L'import ne perd rien, sans introduire de saisie libre :**

- une valeur absente d'une liste y est ajoutée et devient sélectionnable ;
- une option absente du catalogue est conservée dans la section
  **Hors catalogue** et transmise telle quelle au serveur. On peut l'y retirer,
  pas la modifier.

Ces ajouts sont conservés dans `config.json` et dans les profils.

### Installation de llama.cpp depuis zéro
Sans llama.cpp installé, l'application s'ouvre sur **Installer llama.cpp** :

- choix du dossier d'installation (les sources y sont clonées, les releases
  publiées à côté ; environ 2 Go avec CUDA) ;
- vérification des prérequis — Git, CMake, compilateur C++ (Visual Studio
  Build Tools sous Windows, `build-essential` sous Linux), et selon le backend
  CUDA Toolkit ou Vulkan SDK. Un outil manquant s'installe d'un clic
  (**Installer**) : sa commande (`winget` sous Windows, `apt` sous Linux)
  s'exécute dans une fenêtre de terminal, où suivre la progression et accepter
  les droits administrateur, puis les outils sont détectés de nouveau. La
  commande reste aussi copiable ;
- une carte graphique que la compilation ne peut pas encore exploiter est
  signalée : carte NVIDIA sans CUDA Toolkit, carte AMD ou Intel Arc sans
  Vulkan SDK ;
- choix du backend (CUDA, Vulkan ou CPU), le plus adapté à la machine étant
  proposé ;
- **Télécharger et compiler** : clone de llama.cpp depuis GitHub, compilation,
  première release créée et sélectionnée.

Sous Windows, préférez un dossier au chemin court (par exemple `C:\llama`) :
Windows limite un chemin à 260 caractères et la compilation crée des fichiers
très profonds.
Un clone existant peut aussi être choisi directement.

### Mise à jour de llama.cpp
Le menu **⚙ Options**, sous la liste des versions, regroupe l'installation, la
mise à jour et la suppression des versions. **Mettre à jour llama.cpp…** compile
llama.cpp depuis ses sources et publie le résultat dans une **nouvelle
release** (`llama-b11205-cuda`), placée dans un dossier à côté du dépôt. Les
versions existantes, y compris celle d'un serveur en cours, ne sont jamais
modifiées ; la nouvelle release est sélectionnée à la fin et les anciennes
restent disponibles, par exemple pour les comparer au benchmark.

- Dépôt source et dossier des releases sont détectés automatiquement.
- **Vérifier les mises à jour** (`git fetch`) affiche le nombre de commits en
  attente et les derniers messages, sans rien modifier.
- La compilation reprend les options de votre build existant (backend, GPU,
  générateur…), relues dans son `CMakeCache.txt`. Elle se fait dans
  `build-uillamacpp`, jamais dans votre dossier `build`.
- La première compilation part de zéro (20 à 60 min avec CUDA) ; les suivantes
  sont incrémentales. Progression, durée et annulation dans la fenêtre et dans
  la barre du haut ; le détail est dans la console.
- **Backend** : celui du build est gardé par défaut ; on peut en choisir un
  autre (passer d'une installation CPU à CUDA ou Vulkan, par exemple, après
  avoir installé l'outil). La compilation repart alors de zéro avec les mêmes
  options ; les versions déjà publiées sont conservées.

Chaque mise à jour **conserve l'ancienne version**. Pour la supprimer :

- cocher **Supprimer l'ancienne version après la mise à jour** (décochée par
  défaut) : elle n'est supprimée qu'une fois la nouvelle compilée et vérifiée ;
- ou, à tout moment, **⚙ Options › Supprimer cette version…**,
  avec confirmation.

Seules les releases du dossier des releases peuvent être supprimées, jamais un
dossier de build situé ailleurs. Une version depuis laquelle un serveur tourne
est refusée et reste intacte.

La liste des versions affiche le **numéro de build** et le backend de chaque
version (`b11205 · CUDA · llama-b11205-cuda`), la plus récente en tête.

Prérequis : git, CMake et la chaîne de compilation de votre build actuel
(Visual Studio Build Tools, CUDA Toolkit…).

**FlashAttention et types de cache KV (CUDA).** Par défaut, llama.cpp ne
compile les noyaux FlashAttention que pour les paires K/V f16-f16,
q4_0-q4_0, q8_0-q8_0 et bf16-bf16 ; une autre paire fait tourner l'attention
sur le CPU, bien plus lentement. La case **FlashAttention pour tous les
types de cache KV** (mise à jour et installation) compile toutes les paires de
f16, bf16, q8_0, q5_1, q5_0, q4_1 et q4_0, y compris mixtes (K q8_0 + V q4_0) ;
la compilation est plus longue et la release porte le suffixe `-fa-all`.
iq4_nl et f32 n'ont pas de noyau FlashAttention CUDA. Dans les listes Cache
Type K / V et Draft Cache K / V, un **⚠ orange** signale les valeurs dont la
paire n'est pas compilée dans la release sélectionnée (versions de 2026 et
plus récentes, qui l'indiquent dans leur DLL).

**Options et modèle.** Le même ⚠ orange signale les valeurs que le modèle
choisi ne permet pas : `--spec-type draft-mtp` sur un modèle sans couches
MTP (gemma-4, par exemple : llama-server refuserait de démarrer), une taille
de contexte au-delà de celle de l'entraînement du modèle. Le survol en donne
la raison.

### Console
Sortie `stdout`/`stderr` en temps réel, colorisée, défilement automatique,
copie et effacement. Les débits `PP`/`TG` sont extraits des logs et affichés
dans la barre du haut.

### Statistiques
Deux sous-onglets.

**Tokens** — pour chaque requête servie depuis le démarrage du serveur, les
débits de lecture du prompt (PP) et de génération (TG) sont relevés dans les
logs :

- minimum, **moyenne pondérée** (total des tokens divisé par le temps total :
  une petite requête dont le prompt est en cache ne fait plus chuter la
  moyenne), médiane, maximum et dernière valeur ; nombre de requêtes et de
  tokens, milliers séparés par une espace ;
- taux d'acceptation du brouillon avec le décodage spéculatif ;
- deux graphiques des débits selon la taille du contexte ; le survol d'un
  point affiche la taille du prompt et le détail de la requête.

Les statistiques repartent de zéro à chaque démarrage du serveur, ou avec
**Réinitialiser**.

**Consommation** — courbes de la puissance de la carte graphique (NVIDIA) et
du processeur, chacune affichable ou non (cases GPU et CPU), énergie
consommée par la carte et le processeur (le survol d'une valeur donne la
part de chacun) depuis le démarrage du serveur (avec les Wh pour 1000 tokens
générés) et depuis l'ouverture de l'application, chacune avec sa durée, et en
cumul conservé d'une session à l'autre, en Wh ou kWh. Le coût se calcule avec
le prix du kWh indiqué (€, $, £ ou CHF). Dans la courbe, Ctrl + molette zoome
sur une période et un glissé la fait défiler dans le temps ; l'axe des watts
reste fixe, à partir de 0.

### Benchmark
Les réglages de `llama-bench` (bouton **Défauts** à côté de leur titre) se
choisissent dans des listes : couches GPU
(`-ngl`), type du cache K/V, flash attention, tokens de prompt (`-p`) et
générés (`-n`), **profondeur de contexte** (`-d`, pour mesurer le débit sur
une conversation déjà longue) et nombre de répétitions. **Défauts** revient à
`NGL 999`, cache `f16`, flash attention `auto`, `pp512`, `tg128`, 3
répétitions.

On coche les versions et les modèles à mesurer, sans tout mesurer :

- **Mesurer la sélection** mesure chaque version cochée avec chaque modèle
  coché ;
- **Seulement les manquants** se limite aux combinaisons absentes de
  `benchmark.md` avec ces réglages.

Chaque ligne se supprime avec sa corbeille, ou toutes avec **Tout supprimer**
(après confirmation). Chaque résultat garde ses réglages (colonne **Config**) ; **Réglages actuels
seulement** n'affiche que les lignes comparables entre elles. Barre de
progression, interruption possible, tri par débit de prompt décroissant,
écriture de `benchmark.md` au format Markdown. Un `benchmark.md` écrit par une
version précédente reste lisible.

### Modèles
Lecture de l'en-tête GGUF (architecture, contexte maximum, nombre de couches,
nombre de tenseurs, présence d'un template de chat) — seul l'en-tête est lu,
c'est instantané même sur 40 Gio. Il est lu automatiquement, en tâche de fond,
pour chaque nouveau modèle, téléchargé ou copié, et mémorisé d'une session à
l'autre : au premier lancement sur un gros dossier, l'interface reste fluide
et la progression s'affiche dans l'onglet Modèles. Ouverture dans l'explorateur, suppression
avec confirmation, et téléchargement depuis Hugging Face : la liste des
dépôts GGUF de modèles de langage (texte et vision) est lue en direct, triée
par tendance ou par téléchargements, puis on choisit le fichier exact —
quantisation, variante (`mtp`…) et taille affichées. **Télécharger** le range
dans le répertoire des modèles (`<auteur>\<dépôt>\`), parties comprises, avec
progression, débit, temps restant et annulation ; il rejoint ensuite la liste
des modèles GGUF.

Un téléchargement coupé **reprend là où il s'est arrêté** : automatiquement
après une coupure réseau, ou au prochain clic sur **Télécharger** si les
tentatives se sont épuisées. Si la reprise est impossible (fichier modifié sur
Hugging Face, fichier partiel incohérent), le fichier partiel est supprimé et
le téléchargement recommence de zéro. La console détaille chaque reprise.

### Divers
- Barre du haut : état du serveur, puis jauges RAM, VRAM (et watts de la
  carte) et CPU (et watts du processeur), alignés sur les boutons Démarrer /
  Arrêter / Redémarrer. Cartes graphiques : NVIDIA par `nvidia-smi` ; AMD et
  Intel par les compteurs de performance de Windows (VRAM et charge, pas de
  watts : Windows ne les donne pas pour ces cartes) ou, sous Linux, par leur
  pilote (AMD : VRAM, charge et watts ; Intel dédiée : watts). Les puces
  graphiques intégrées sont ignorées. Watts du processeur : compteurs RAPL,
  que Windows expose sans pilote et que Linux réserve le plus souvent à
  root.
- Six thèmes : Sombre, Clair, Nord, Dracula, Gruvbox et Solarized clair. En
  thème clair, les boutons d'action sont teintés plutôt que pleins.
- Interface bilingue FR/EN ; au premier lancement, la langue suit celle du
  système (français si le système est en français, anglais sinon).
- Icône de l'application dessinée par le code, identique pour la fenêtre et,
  sous Windows, l'exécutable.
- Sections de la colonne de gauche repliables, sauvegarde automatique de la
  configuration toutes les deux secondes.

## Compilation

```bash
cargo test
cargo build --release
# -> target/release/uillamacpp(.exe)
```

Les exécutables publiés se construisent avec `scripts/build-release.ps1`
(Windows) et `scripts/build-release.sh` (Linux), qui retirent les chemins
locaux du binaire. `.cargo/config.toml` active `+crt-static` sur la cible
MSVC. Le workflow [`release.yml`](.github/workflows/release.yml) produit les
deux exécutables sur chaque tag `v*` ; celui de Linux est compilé sur Ubuntu
22.04 pour tourner aussi sur les distributions plus anciennes.

Après une mise à jour de llama.cpp, vérifiez que le catalogue correspond
toujours à ce qu'accepte `llama-server` (noms, alias, valeurs proposées) :

```bash
llama-server --help > help.txt
LLAMA_SERVER_HELP=help.txt cargo test catalog_matches -- --ignored
```

## Architecture

```
src/
├── main.rs        # point d'entrée, fenêtre eframe
├── app.rs         # état et interface (panneaux, onglets, fenêtres modales)
├── params.rs      # catalogue des paramètres et de leurs listes de valeurs
├── config.rs      # config.json
├── profiles.rs    # profiles/*.json
├── discovery.rs   # scan des versions llama.cpp et des modèles GGUF
├── gguf.rs        # lecture de l'en-tête GGUF
├── cmdparse.rs    # import d'une ligne de commande
├── process.rs     # processus llama-server, flux de sortie, débits
├── stats.rs       # statistiques par requête (débits, contexte)
├── power.rs       # consommation du GPU et du CPU, énergie et coût
├── sysmon.rs      # mémoire vive, charge et consommation du processeur
├── pdh.rs         # compteurs de performance de Windows
├── fattn.rs       # paires K/V FlashAttention compilées d'une release
├── bench.rs       # llama-bench et benchmark.md
├── gpu.rs         # VRAM, charge et consommation des cartes graphiques
├── hub.rs         # téléchargement depuis Hugging Face
├── updater.rs     # installation et mise à jour de llama.cpp
├── icon.rs        # icône (fenêtre, exe via build.rs, PNG sous Linux)
├── desktop.rs     # Linux : entrée du menu des applications et icône
└── theme.rs       # thèmes et boutons d'action
```

L'UI ne mute jamais l'état pendant le rendu : les interactions produisent des
`Action` appliquées après coup, ce qui évite les emprunts croisés et garde la
logique testable. Les processus enfants sont lus par des threads dédiés qui
poussent leurs lignes dans un canal, drainé à chaque image.

## Licence

MIT.
