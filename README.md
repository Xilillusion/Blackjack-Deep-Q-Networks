# Blackjack Deep Q-Networks

A Double DQN implementation for learning optimal Blackjack basic strategy and card-counting deviations across multiple deck environments and casino rule sets.

> **House Edge Reality:** Even with optimal basic strategy or card counting (without bet sizing), the expected value per hand remains slightly negative (`~ -0.005` to `-0.025` EV depending on rules and deck penetration)—playing flat-bet Blackjack indefinitely will still lose money over time.

## Project Structure

- `blackjack.py`: Blackjack simulator supporting multiple deck models (`InfiniteDeck`, `ShuffleDeck`, `TrueCountDeck`, `ExactCountDeck`) and casino rules (`EuropeanGame`, `AmericanGame`), with support for Hit, Stand, Double, and Surrender (splitting is not yet implemented).
- `DQN.py`: Double DQN agent (`FNN`, `ReplayBuffer`, `DQNAgent`), state encoder (`get_state`), early-stopping training loop (`train`), greedy evaluator (`evaluate`), and basic-strategy table checker (`sanity_check`).
- `tuner.py`: Multi-process & distributed hyperparameter tuner powered by Optuna (`TPESampler` + `MedianPruner`) and `click` CLI, supporting local SQLite, shared network logs (`JournalStorage`), and PostgreSQL/MySQL backends.

## State Representation & Architecture

Unlike simple scalar encodings, the state vector is explicitly structured for fast neural network convergence:

- **Player Hand (`19` dims):** One-hot encoding of current hand total (`2` through `20`; `21` and busts are terminal).
- **Hand & Action Flags (`3` dims):** Binary indicators for `usable_ace`, `can_double`, and `can_surrender`.
- **Dealer Upcard (`10` dims):** One-hot encoding of dealer's visible card (`Ace` through `10`).
- **Deck / Card-Counting Features (`0`, `1`, or `10` dims):**
  - `InfiniteDeck` / `ShuffleDeck` (`32` total dims): No deck-composition features (`(64, 64)` MLP).
  - `TrueCountDeck` (`33` total dims): Normalized Hi-Lo True Count (`(64, 64)` MLP).
  - `ExactCountDeck` (`42` total dims): Remaining card ratios for ranks `A` through `10` (`(128, 64)` MLP).

### Key RL Details
- **Double DQN + Smooth L1 Loss:** Decouples action selection (online network) from value evaluation (target network), masking terminal next-state actions to `{Hit, Stand}`.
- **Adaptive LR & Early Stopping:** Uses `ReduceLROnPlateau` on validation Decision EV and halts training when validation EV stops improving (`patience=3`).
- **CPU-Optimized Throughput:** Small MLP architectures run fastest on single-threaded CPU workers (`torch.set_num_threads(1)`), scaling linearly across physical cores via `ProcessPoolExecutor`.

## Game Rules

- **European (`EuropeanGame`)**
  - **No Peek (ENHC):** Dealer does not check for Blackjack until after the player acts; player loses doubled bets if dealer reveals a natural Blackjack.
  - **S17:** Dealer stands on soft 17.
  - **Surrender:** Late surrender allowed on first two cards except against a dealer Ace.
- **American (`AmericanGame`)**
  - **Peek:** Dealer peeks on `Ace` or `10`; player loses initial bet immediately if dealer has Blackjack.
  - **H17:** Dealer hits on soft 17.
  - **Surrender:** Late surrender allowed on first two cards against any upcard.

## Setup with `uv`

This project uses [`uv`](https://docs.astral.sh/uv/) for fast dependency and virtual environment management.

1. **Install `uv`** (if not already installed):
```bash
# macOS / Linux
curl -LsSf [https://astral.sh/uv/install.sh](https://astral.sh/uv/install.sh) | sh

# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm [https://astral.sh/uv/install.ps1](https://astral.sh/uv/install.ps1) | iex"
```

2. **Initialize environment and install dependencies**:
```bash
uv init --no-readme
uv add torch numpy tqdm optuna click

```

*(Optional)* If you plan to run multi-machine distributed tuning with PostgreSQL:
```bash
uv add psycopg2-binary

```

## Usage

### 1. Hyperparameter Tuning & Full Training (`tuner.py`)

`tuner.py` is the main entry point. It runs a multi-process Optuna hyperparameter search, automatically retrains a fresh agent using the best configuration found, saves the model weights (`best_<Deck>_<Game>.pth`), evaluates its greedy policy over a large test sample, and prints the learned Basic Strategy table.

#### Command-Line Options

| Option | Required / Default | Purpose |
| :--- | :--- | :--- |
| `--deck` | **Required** | Deck environment: `Infinite` (`InfiniteDeck`), `Shuffle` (`ShuffleDeck`), `TrueCount` (`TrueCountDeck`), or `ExactCount` (`ExactCountDeck`). Case-insensitive. |
| `--game` | **Required** | Casino ruleset: `European` (`EuropeanGame`, S17 / No-Peek) or `American` (`AmericanGame`, H17 / Peek). Case-insensitive. |
| `--n-suits` | `0` | Number of individual 13-card suits added to the shoe (useful for single-suit / non-standard deck experiments). |
| `--n-decks` | `6` | Number of standard 52-card decks in the shoe (total suits = `n_suits + 4 * n_decks`). Ignored by `InfiniteDeck`. |
| `--workers` | `5` | Number of parallel CPU worker processes (`ProcessPoolExecutor`). Recommended: `physical_cores - 2`. |
| `--trials` | `50` | Total target Optuna trials across all local and remote workers. |
| `--val-start` | `150000` | Number of warm-up training episodes before periodic validation and early stopping begin; also scales the $\epsilon$-decay horizon. |
| `--episodes` | `300000` | Maximum of training episodes and testing episodes. |
| `--storage` | `dqn_optuna.db` | Optuna backend target: local SQLite path (`*.db`), shared network log (`*.log` via `JournalStorage`), or database URI (`postgresql+psycopg2://...`). |
| `--secondary` | `False` (flag) | Marks the instance as a secondary worker node in multi-machine runs, skipping final retraining and evaluation once `--trials` is reached. |

#### Common Workflows

* **Basic Strategy on an Infinite Deck (Single-Machine Default)**
```bash
  uv run tuner.py --deck Infinite --game European

```

* **Hi-Lo True Count Agent on a 6-Deck Shoe**
```bash
uv run tuner.py --deck TrueCount --game American

```

* **Full Deck-Composition (`ExactCount`) Agent with Extended Warm-Up**
```bash
uv run tuner.py --deck ExactCount --game European --n-suits 0 --n-decks 6 --workers 8 --trials 80 --val-start 250000 --episodes 500000 --storage dqn_optuna.db

```


* **Multi-Machine Distributed Tuning (PostgreSQL or Shared SMB Log)**
```bash
# Primary node: coordinates search, retrains best model, saves checkpoint, and runs sanity check
uv run tuner.py --deck ExactCount --game European --workers 8 --trials 100 \
  --storage "postgresql+psycopg2://optuna:optuna@192.168.1.100:5432/optuna"

# Secondary node(s): contributes trials to the shared study and exits cleanly when finished
uv run tuner.py --deck ExactCount --game European --workers 6 --trials 100 --secondary \
  --storage "postgresql+psycopg2://optuna:optuna@192.168.1.100:5432/optuna"

```

* **Inspect All CLI Flags**
```bash
uv run tuner.py --help

```

---

### 2. Single-Thread Throughput Benchmark (`DQN.py`)

Running `DQN.py` directly executes a standalone worst-case single-thread benchmark (`ExactCountDeck`, `batch_size=1024`, `max_memory=80000`, `(128, 64)` MLP) to measure per-core training speed (`it/s`) and verify environment setup before launching multi-worker tuning:

```bash
uv run DQN.py

```

---

### 3. Using the Environment & Trained Agent Programmatically

You can import `blackjack.py` and `DQN.py` directly into custom evaluation or simulation scripts:

## To-Do

* [ ] Implement pair splitting (`action == 4` in `blackjack.py`)
* [ ] Add bet-sizing network / Kelly criterion wrapper for positive-count advantage play

