import click
from tqdm import tqdm
import multiprocessing as mp
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import optuna
from optuna.storages import JournalStorage, RDBStorage, BaseStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock

import torch
torch.set_num_threads(1)

from DQN import DQNAgent, train, evaluate, sanity_check
from blackjack import InfiniteDeck, ShuffleDeck, TrueCountDeck, ExactCountDeck, EuropeanGame, AmericanGame

TARGET_UPDATE_CHOICES = [250, 500, 1000, 1500]
MAX_MEMORY_CHOICES = [15_000, 20_000, 35_000, 50_000]

DECK_MAP = {
    "infinitedeck": InfiniteDeck,
    "infinite": InfiniteDeck,
    "shuffledeck": ShuffleDeck,
    "shuffle": ShuffleDeck,
    "truecountdeck": TrueCountDeck,
    "truecount": TrueCountDeck,
    "exactcountdeck": ExactCountDeck,
    "exactcount": ExactCountDeck,
}

GAME_MAP = {
    "europeangame": EuropeanGame,
    "european": EuropeanGame,
    "americangame": AmericanGame,
    "american": AmericanGame,
}

_DONE_COUNTER = None


def _init_worker(lock, done_counter):
    global _DONE_COUNTER
    tqdm.set_lock(lock)
    _DONE_COUNTER = done_counter


def decode_params(raw: dict, state_size: int, hidden_dims: tuple) -> dict:
    return {
        "state_size": state_size,
        "hidden_dims": hidden_dims,
        "batch_size": 2 ** raw["batch_pow"],
        "learning_rate": raw["learning_rate"],
        "target_interval": TARGET_UPDATE_CHOICES[raw["target_update_idx"]],
        "decay_ratio": raw["decay_ratio"],
        "max_memory": MAX_MEMORY_CHOICES[raw["max_memory_idx"]],
    }


def _make_storage(storage_target: str = "dqn_optuna.db") -> BaseStorage:
    """Create an Optuna storage backend from a file path or database URI.

    Supported formats:
        1. ``*.log`` -> JournalStorage (ideal for shared network folders / SMB).
        2. ``postgresql://...`` or ``mysql://...`` -> Remote RDBStorage.
        3. ``*.db`` -> Local SQLite RDBStorage.
    """
    if storage_target.endswith(".log"):
        return JournalStorage(
            JournalFileBackend(storage_target, lock_obj=JournalFileOpenLock(storage_target))
        )
    if "://" in storage_target:
        return RDBStorage(
            url=storage_target,
            engine_kwargs={"pool_pre_ping": True},
        )
    if storage_target.endswith(".db"):
        return RDBStorage(
            url=f"sqlite:///{storage_target}",
            engine_kwargs={"connect_args": {"timeout": 60}},
        )
    raise ValueError(f"Unsupported storage target: {storage_target}")


def _run_optuna_worker(
    worker_id: int,
    max_trials: int,
    storage_target: str,
    study_name: str,
    deck_type,
    game_type,
    n_suits: int,
    n_decks: int,
    action_size: int,
    state_size: int,
    hidden_dims: tuple,
    val_start: int,
    episodes: int,
):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    storage = _make_storage(storage_target)
    base_pos = worker_id * 2 + 1

    def objective(trial: optuna.Trial) -> float:
        deck = deck_type(n_suits=n_suits, n_decks=n_decks)
        local_game = game_type(deck)
        raw = {
            "batch_pow": trial.suggest_int("batch_pow", 8, 10),
            "learning_rate": trial.suggest_float("learning_rate", 2e-4, 3e-3, log=True),
            "target_update_idx": trial.suggest_int("target_update_idx", 0, len(TARGET_UPDATE_CHOICES) - 1),
            "decay_ratio": trial.suggest_float("decay_ratio", 0.4, 1.0, step=0.2),
            "max_memory_idx": trial.suggest_int("max_memory_idx", 0, len(MAX_MEMORY_CHOICES) - 1),
        }
        params = decode_params(raw, state_size, hidden_dims)
        agent = DQNAgent(action_size=action_size, val_start=val_start, **params)
        return train(
            agent,
            local_game,
            episodes=episodes,
            val_start=val_start,
            trial=trial,
            pos=base_pos,
            desc=f"W{worker_id}|T#{trial.number:<2}",
        )

    study = optuna.load_study(study_name=study_name, storage=storage)
    while True:
        # Global stopping condition shared across local workers and remote nodes
        if len(study.get_trials(deepcopy=False)) >= max_trials:
            break
        study.optimize(objective, n_trials=1, n_jobs=1)
        with _DONE_COUNTER.get_lock():
            _DONE_COUNTER.value += 1


def tune_hyperparameters(
    deck_type,
    game_type,
    n_suits: int,
    n_decks: int,
    action_size: int,
    state_size: int,
    episodes: int,
    hidden_dims: tuple,
    n_trials: int,
    n_workers: int,
    val_start: int,
    storage_target: str,
):
    study_name = f"dqn_{deck_type.__name__}_{game_type.__name__}"
    storage = _make_storage(storage_target)

    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction="maximize",
        load_if_exists=True,
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=2),
    )

    lock = mp.RLock()
    done_counter = mp.Value("i", 0)
    tqdm.set_lock(lock)

    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_worker,
        initargs=(lock, done_counter),
    ) as executor:
        futures = [
            executor.submit(
                _run_optuna_worker,
                i, n_trials, storage_target, study_name, deck_type, game_type, n_suits, n_decks, action_size, state_size, hidden_dims, val_start, episodes
            )
            for i in range(n_workers)
        ]
        pending = set(futures)
        # Track overall completed trials across all local and distributed workers
        with tqdm(total=n_trials, desc="Global trials", position=0) as pbar:
            while pending:
                completed, pending = wait(
                    pending,
                    timeout=1.0,
                    return_when=FIRST_COMPLETED,
                )
                global_done = min(
                    n_trials,
                    sum(t.state.is_finished() for t in study.get_trials(deepcopy=False)),
                )
                if global_done > pbar.n:
                    pbar.update(global_done - pbar.n)
                for future in completed:
                    future.result()

    best_params = decode_params(study.best_params, state_size, hidden_dims)
    print(f"\n=== Optuna Best Decision EV: {study.best_value:+.5f} ===")
    print("Best Hyperparameters:", best_params)
    return best_params


@click.command()
@click.option(
    "--deck",
    type=click.Choice(["InfiniteDeck", "Infinite", "ShuffleDeck", "Shuffle", "TrueCountDeck", "TrueCount", "ExactCountDeck", "ExactCount"], case_sensitive=False),
    required=True,
    help="Deck environment type.",
)
@click.option(
    "--game",
    type=click.Choice(["EuropeanGame", "European", "AmericanGame", "American"], case_sensitive=False),
    required=True,
    help="Game rule variant.",
)
@click.option("--n-suits", type=int, default=0, show_default=True, help="Number of suits used.")
@click.option("--n-decks", type=int, default=6, show_default=True, help="Number of decks used.")
@click.option("--workers", type=int, default=5, show_default=True, help="Number of parallel worker processes.")
@click.option("--trials", type=int, default=50, show_default=True, help="Total target Optuna trials across all nodes.")
@click.option("--episodes", type=int, default=500_000, show_default=True, help="Max episode count for training.")
@click.option("--val-start", type=int, default=150_000, show_default=True, help="Episode count before validation starts.")
@click.option("--storage", type=str, default="dqn_optuna.db", show_default=True, help="Optuna storage target: '*.db', '*.log', or DB URI.")
@click.option("--secondary", is_flag=True, help="Run as a secondary worker node (skips final retraining and evaluation).")
def main(deck: str, game: str, n_suits: int, n_decks: int, workers: int, trials: int, episodes: int, val_start: int, storage: str, secondary: bool):
    """Optuna hyperparameter tuner for Blackjack DQN."""
    deck_type = DECK_MAP[deck.lower()]
    game_type = GAME_MAP[game.lower()]
    action_size = 4

    if deck_type == InfiniteDeck:
        state_size, hidden_dims = 32, (64, 64)
    elif deck_type == ShuffleDeck:
        state_size, hidden_dims = 32, (64, 64)
    elif deck_type == TrueCountDeck:
        state_size, hidden_dims = 33, (64, 64)
    elif deck_type == ExactCountDeck:
        state_size, hidden_dims = 42, (128, 64)
    else:
        raise ValueError(f"Unsupported deck_type: {deck_type}")

    # 1. Run Optuna to search for the best hyperparameters
    best_params = tune_hyperparameters(
        deck_type=deck_type,
        game_type=game_type,
        n_suits=n_suits,
        n_decks=n_decks,
        action_size=action_size,
        state_size=state_size,
        episodes=episodes,
        hidden_dims=hidden_dims,
        n_trials=trials,
        n_workers=workers,
        val_start=val_start,
        storage_target=storage,
    )

    # 2. Only the primary node retrains, saves, and runs the final evaluation
    if not secondary:
        deck_obj = deck_type(n_suits=n_suits, n_decks=n_decks)
        game_obj = game_type(deck_obj)
        agent = DQNAgent(action_size=action_size, val_start=val_start, **best_params)
        train(agent, game_obj, episodes=episodes, val_start=val_start, pos=0, desc="Retrain")
        save_path = f"best_{deck_type.__name__}_{game_type.__name__}.pth"
        agent.save_model(save_path)

        # 3. Final large-sample test + basic strategy table check
        deck_obj.reset()
        test_overall, test_decision = evaluate(agent, game_obj, episodes=episodes, pos=0, desc="Testing")
        print(f"\n[Final Test | Random Seed] Overall EV: {test_overall:+.5f} | Decision EV: {test_decision:+.5f}")
        sanity_check(agent, game_obj)


if __name__ == "__main__":
    main()