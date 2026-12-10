import multiprocessing as mp
from tqdm import tqdm
import optuna
from concurrent.futures import ProcessPoolExecutor

import torch
torch.set_num_threads(1)

from DQN import DQNAgent, train, evaluate, sanity_check
from blackjack import InfiniteDeck, ShuffleDeck, TrueCountDeck, ExactCountDeck, EuropeanGame, AmericanGame

LR_CHOICES = [1e-4, 3e-4, 5e-4, 1e-3, 2e-3, 3e-3]
TARGET_UPDATE_CHOICES = [250, 500, 1000, 1500]
DECAY_RATIO_CHOICES = [0.5, 0.6, 0.7, 0.8]
MAX_MEMORY_CHOICES = [15_000, 20_000, 50_000, 80_000]


def decode_params(raw: dict, state_size: int, hidden_dims: tuple) -> dict:
    return {
        "state_size": state_size,
        "hidden_dims": hidden_dims,
        "batch_size": 2 ** raw["batch_pow"],
        "learning_rate": LR_CHOICES[raw["lr_idx"]],
        "target_interval": TARGET_UPDATE_CHOICES[raw["target_update_idx"]],
        "decay_ratio": DECAY_RATIO_CHOICES[raw["decay_ratio_idx"]],
        "max_memory": MAX_MEMORY_CHOICES[raw["max_memory_idx"]],
    }


def _make_storage(db_path: str = "dqn_optuna.db") -> optuna.storages.RDBStorage:
    return optuna.storages.RDBStorage(
        url=f"sqlite:///{db_path}",
        engine_kwargs={"connect_args": {"timeout": 60}},
    )


def _run_optuna_worker(
    worker_id: int,
    worker_trials: int,
    lock,
    db_path: str,
    study_name: str,
    deck_type,
    game_type,
    n_suits: int,
    n_decks: int,
    action_size: int,
    state_size: int,
    hidden_dims: tuple,
):
    tqdm.set_lock(lock)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    storage = _make_storage(db_path)
    base_pos = worker_id * 2

    def objective(trial: optuna.Trial) -> float:
        deck = deck_type(suit=n_suits, deck=n_decks)
        local_game = game_type(deck)
        episodes = 250_000
        raw = {
            "episodes": episodes,
            "batch_pow": trial.suggest_int("batch_pow", 8, 10),
            "lr_idx": trial.suggest_int("lr_idx", 0, len(LR_CHOICES) - 1),
            "target_update_idx": trial.suggest_int("target_update_idx", 0, len(TARGET_UPDATE_CHOICES) - 1),
            "decay_ratio_idx": trial.suggest_int("decay_ratio_idx", 0, len(DECAY_RATIO_CHOICES) - 1),
            "max_memory_idx": trial.suggest_int("max_memory_idx", 0, len(MAX_MEMORY_CHOICES) - 1),
        }
        params = decode_params(raw, state_size, hidden_dims)
        agent = DQNAgent(action_size=action_size, **params)
        return train(
            agent,
            local_game,
            episodes=episodes,
            trial=trial,
            pos=base_pos,
            desc=f"W{worker_id}|T#{trial.number:<2}",
        )

    study = optuna.load_study(study_name=study_name, storage=storage)
    study.optimize(objective, n_trials=worker_trials, n_jobs=1)


def tune_hyperparameters(
    deck_type, game_type, n_suits, n_decks, action_size, state_size, hidden_dims=(64, 64), n_trials=20, n_workers=4
):
    db_path = "dqn_optuna.db"
    study_name = f"dqn_{deck_type.__name__}_{game_type.__name__}"
    storage = _make_storage(db_path)

    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction="maximize",
        load_if_exists=True,
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1),
    )

    trials_per_worker = [n_trials // n_workers + (1 if i < n_trials % n_workers else 0) for i in range(n_workers)]

    with mp.Manager() as manager:
        lock = manager.RLock()
        tqdm.set_lock(lock)
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            futures = [
                executor.submit(
                    _run_optuna_worker,
                    i, wt, lock, db_path, study_name, deck_type, game_type, n_suits, n_decks, action_size, state_size, hidden_dims
                )
                for i, wt in enumerate(trials_per_worker) if wt > 0
            ]
            for f in futures:
                f.result()

    best_params = decode_params(study.best_params, state_size, hidden_dims)
    print(f"\n=== Optuna Best Decision EV: {study.best_value:+.5f} ===")
    print("Best Hyperparameters:", best_params)
    return best_params


if __name__ == "__main__":
    deck_type = InfiniteDeck
    game_type = EuropeanGame  # AmericanGame
    n_suits = 16
    n_decks = 0
    action_size = 4

    if deck_type in (InfiniteDeck, ShuffleDeck):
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
        hidden_dims=hidden_dims,
        n_trials=30,
        n_workers=5,
    )

    # 2. Save the best model
    deck = deck_type(suit=n_suits, deck=n_decks)
    game = game_type(deck)
    agent = DQNAgent(action_size=action_size, **best_params)
    train(agent, game, episodes=300_000, pos=0, desc="Retrain")
    save_path = f"best_{deck_type.__name__}_{game_type.__name__}.pth"
    agent.save_model(save_path)

    # 3. Final large-sample test + basic strategy table check
    deck.reset()
    test_overall, test_decision = evaluate(agent, game, 500_000, pos=0, desc="Final Eval")
    print(f"\n[Final Test | Random Seed] Overall EV: {test_overall:+.5f} | Decision EV: {test_decision:+.5f}")
    sanity_check(agent, game)