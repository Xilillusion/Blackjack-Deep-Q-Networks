import os
import random

from tqdm import tqdm
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

import optuna

from blackjack import (
    InfiniteDeck,
    ShuffleDeck,
    TrueCountDeck,
    ExactCountDeck,
    EuropeanGame,
    AmericanGame,
)

class FNN(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dims=(64, 64)):
        """Initialize a feed-forward neural network.

        Args:
            input_dim: Number of features in each input state.
            output_dim: Number of output values, one per action.
            hidden_dims: Sizes of the two hidden layers.
        """
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dims[0]),
            nn.ReLU(),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.ReLU(),
            nn.Linear(hidden_dims[1], output_dim),
        )

    def forward(self, x):
        """Compute output Q-values for a batch of states.

        Args:
            x: State tensor shaped ``(batch_size, input_dim)``.

        Returns:
            A tensor of Q-values shaped ``(batch_size, output_dim)``.
        """
        return self.model(x)

class ReplayBuffer:
    def __init__(self, capacity: int, state_dim: int):
        """Initialize a fixed-size replay buffer.

        Args:
            capacity: Maximum number of transitions to retain.
            state_dim: Number of features in each state.
        """
        self.capacity = capacity
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.bool_)
        self.ptr = 0
        self.size = 0

    def push(self, state, action, reward, next_state, done):
        """Store a transition, overwriting the oldest entry when full.

        Args:
            state: State observed before the action.
            action: Action selected by the agent.
            reward: Reward received after the action.
            next_state: State observed after the action.
            done: Whether the transition ended the episode.
        """
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_states[self.ptr] = next_state
        self.dones[self.ptr] = done
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        """Randomly sample a batch of transitions.

        Args:
            batch_size: Number of transitions to sample.

        Returns:
            State, action, reward, next-state, and done arrays.
        """
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            self.states[idx],
            self.actions[idx],
            self.rewards[idx],
            self.next_states[idx],
            self.dones[idx],
        )

class DQNAgent:
    def __init__(
            self,
            action_size,
            state_size=0,
            episodes=250_000,
            hidden_dims=(64, 64),
            max_memory=15000,
            batch_size=512,
            decay_ratio=0.5,
            epsilon_min=0.1,
            learning_rate=3e-3,
            learning_rate_min=1e-5,
            target_interval=1000,
        ):
        """Initialize the DQN agent and its neural networks.

        Args:
            action_size: Number of actions the agent can select.
            state_size: Number of features in each state.
            hidden_dims: Sizes of the network hidden layers.
            max_memory: Maximum replay-buffer capacity.
            batch_size: Number of transitions per optimization batch.
            epsilon_min: Minimum exploration probability.
            decay_ratio: Ratio used to decay exploration and learning rate.
            learning_rate: Initial optimizer learning rate.
            learning_rate_min: Minimum optimizer learning rate.
            target_interval: Training steps between target-network updates.
        """
        self.state_size = state_size
        self.action_size = action_size

        # Counters
        self.epsilon = 1.0  # Initial exploration rate
        self.training_steps = 0  # Counter for training steps
        decay_steps = max(1, int(episodes * decay_ratio))
        self.epsilon_step = (1.0 - epsilon_min) / decay_steps
        self.lr_step = (learning_rate - learning_rate_min) / decay_steps

        # Hyperparameters
        self.gamma = 1.0    # Fixed discount factor for episodic tasks
        self.batch_size = batch_size
        self.epsilon_min = epsilon_min
        self.decay_ratio = decay_ratio
        self.learning_rate = learning_rate
        self.learning_rate_min = learning_rate_min
        self.target_interval = target_interval
        self.memory = ReplayBuffer(max_memory, state_size)

        self.device = torch.device("cpu")
        self.model = FNN(state_size, action_size, hidden_dims).to(self.device)
        self.target_model = FNN(state_size, action_size, hidden_dims).to(self.device)
        self.target_model.load_state_dict(self.model.state_dict())
        
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        self.criterion = nn.SmoothL1Loss()

    def _update_params(self):
        """Decays exploration and learning-rate parameters."""
        self.epsilon = max(self.epsilon_min, self.epsilon - self.epsilon_step)
        self.optimizer.param_groups[0]['lr'] = max(self.learning_rate_min, self.optimizer.param_groups[0]['lr'] - self.lr_step)

    def remember(self, state, action, reward, next_state, done):
        """Add one transition to the replay buffer.

        Args:
            state: State observed before the action.
            action: Action selected by the agent.
            reward: Reward received after the action.
            next_state: State observed after the action.
            done: Whether the transition ended the episode.
        """
        self.memory.push(state, action, reward, next_state, done)

    def act(self, state, points=None, can_double=False, can_surrender=False, greedy=False):
        """Select an action for the current state.

        Args:
            state: Encoded state accepted by the policy network.
            points: Optional player hand total used to restrict actions.
            can_double: Whether doubling is currently available.
            can_surrender: Whether surrender is currently available.
            greedy: Whether to select the highest-Q action without exploration.

        Returns:
            An action index: hit, stand, double, or surrender.
        """
        if points is not None and points <= 11:
            valid_actions = [0, 2] if can_double else [0]
        else:
            valid_actions = [0, 1]
            if can_double:
                valid_actions.append(2)
            if can_surrender:
                valid_actions.append(3)

        if not greedy and random.random() <= self.epsilon:
            return random.choice(valid_actions)

        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q_values = self.model(state_t)[0, valid_actions]
        return valid_actions[int(torch.argmax(q_values).item())]

    def replay(self):
        """Train the policy network from replayed transitions.

        Repeated replay steps update the policy network and may copy its
        parameters to the target network at the configured interval.
        """
        if self.memory.size < self.batch_size:
            return

        states_np, actions_np, rewards_np, next_states_np, dones_np = self.memory.sample(self.batch_size)

        states = torch.from_numpy(states_np)
        actions = torch.from_numpy(actions_np)
        rewards = torch.from_numpy(rewards_np)
        next_states = torch.from_numpy(next_states_np)
        dones = torch.from_numpy(dones_np)

        q_values = self.model(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            best_next_actions = self.model(next_states)[:, :2].argmax(dim=1, keepdim=True)
            next_q_values = self.target_model(next_states).gather(1, best_next_actions).squeeze(1)
            target = rewards + self.gamma * next_q_values * (~dones)

        loss = self.criterion(q_values, target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.training_steps += 1
        if self.training_steps % self.target_interval == 0:
            self.target_model.load_state_dict(self.model.state_dict())
        self._update_params()
    
    def save_model(self, path):
        """Save policy, target, and training state to disk.

        Args:
            path: Destination checkpoint path.
        """
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'target_model_state_dict': self.target_model.state_dict(),
            'training_steps': self.training_steps,
            'epsilon': self.epsilon
        }, path)
    
    def load_model(self, path):
        """Load a saved agent checkpoint when the path exists.

        Args:
            path: Checkpoint path to load.
        """
        if os.path.exists(path):
            checkpoint = torch.load(path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.target_model.load_state_dict(checkpoint.get('target_model_state_dict', checkpoint['model_state_dict']))
            self.training_steps = checkpoint.get('training_steps', 0)
            self.epsilon = checkpoint.get('epsilon', self.epsilon)
            self._update_params()


def get_state(game):
    """Encode a blackjack game state as a numerical feature list.

    Args:
        game: Blackjack game instance containing the player hand, dealer
            upcard, deck, and available actions.

    Returns:
        A flat feature list containing the hand one-hot vector, ace and
        action flags, dealer-upcard one-hot vector, and deck features.
    """
    points_oh = [0.0] * 19
    points_oh[game.player_hand.points - 2] = 1.0
    upcard_oh = [0.0] * 10
    upcard_oh[game.upcard - 1] = 1.0
    feats = game.deck.get_features()

    return [
        *points_oh,
        game.player_hand.usable_ace,
        game.can_double,
        game.can_surrender,
        *upcard_oh,
        *feats,
    ]


def train(
        agent,
        game,
        episodes: int = 250_000,
        patience: int = 2,
        val_times: int = 5,
        val_seed: int = 42,
        trial: optuna.Trial | None = None,
        pos: int = 0,
        desc: str = "Training",
    ):
    """Train a DQN agent with periodic validation and early stopping.

    Args:
        agent: DQN agent to train.
        game: Blackjack game used for episodes and evaluation.
        episodes: Maximum number of training episodes.
        patience: Validation failures allowed before early stopping.
        val_times: Number of target validation checkpoints.
        val_seed: Random seed used for validation games.
        trial: Optional Optuna trial for reporting and pruning.

    Returns:
        The best decision expected value observed during validation.
    """
    # Validation settings
    curr_patience = 0
    log_interval = episodes // 500
    val_episodes = episodes // 5
    val_start = episodes // 2
    val_interval = max(1, (episodes - val_start) // val_times)

    agent.model.train()
    total_reward = 0.0  # Only for convergence monitoring
    best_ev = -float("inf")
    best_model = None

    ep = 0
    with tqdm(total=episodes, desc=desc, position=pos, leave=False) as pbar:
        while ep < episodes:
            done, reward = game.reset()
            if done:
                continue

            ep += 1
            state = get_state(game)
            while not done:
                action = agent.act(
                    state,
                    points=game.player_hand.points,
                    can_double=game.can_double,
                    can_surrender=game.can_surrender
                )
                done, reward = game.play(action)
                next_state = [0.0] * agent.state_size if done else get_state(game)
                
                agent.remember(state, action, reward, next_state, done)
                state = next_state
            agent.replay()
            
            total_reward += reward

            # Log cumulative expected value at regular intervals
            if ep % log_interval == 0:
                pbar.set_postfix({"EV": f"{total_reward / ep:+.4f}", "Best": f"{best_ev:+.4f}"})
                pbar.update(log_interval)

            if ep < val_start or (ep - val_start) % val_interval != 0:
                continue
            # Validate the agent's performance
            _, decision_ev = evaluate(agent, game, val_episodes, seed=val_seed, desc="Validating", pos=pos+1)

            # Report intermediate result to Optuna and check for pruning
            if trial is not None:
                trial.report(decision_ev, step=ep)
                if trial.should_prune():
                    raise optuna.TrialPruned()

            # Save the model if it has the best overall expected value so far
            if decision_ev > best_ev:
                best_ev = decision_ev
                best_model = {k: v.cpu().clone() for k, v in agent.model.state_dict().items()}
                curr_patience = patience  # Reset patience after a successful validation
                continue

            curr_patience -= 1
            if curr_patience == 0:
                break

    if best_model is not None:
        agent.model.load_state_dict(best_model)
    return best_ev


def evaluate(agent, game, episodes, seed=None, desc="Evaluating", pos=1):
    """Evaluate an agent greedily over a fixed number of episodes.

    Args:
        agent: DQN agent to evaluate.
        game: Blackjack game used for evaluation.
        episodes: Number of episodes to play.
        seed: Optional seed for reproducible evaluation.

    Returns:
        A tuple containing overall expected value and decision-only
        expected value.
    """
    agent.model.eval()

    # Set random seeds for reproducibility
    py_state, np_state = random.getstate(), np.random.get_state()
    random.seed(seed)
    np.random.seed(seed)
    game.deck.reset()

    total_reward = 0.0
    decision_reward = 0.0
    decision_hands = 0

    for _ in tqdm(range(episodes), desc=desc, position=pos, leave=False):
        done, reward = game.reset()
        if not done:
            decision_hands += 1
            state = get_state(game)
            while not done:
                action = agent.act(
                    state,
                    points=game.player_hand.points,
                    can_double=game.can_double,
                    can_surrender=game.can_surrender,
                    greedy=True
                )
                done, reward = game.play(action)
                if not done:
                    state = get_state(game)
            decision_reward += reward

        total_reward += reward
    
    random.setstate(py_state)
    np.random.set_state(np_state)

    overall_ev = total_reward / episodes
    decision_ev = decision_reward / max(1, decision_hands)

    agent.model.train()
    return overall_ev, decision_ev

def sanity_check(agent, game):
    """Print a basic-strategy table and key policy checkpoints.

    Args:
        agent: Trained DQN agent whose greedy actions are inspected.
        game: Blackjack game providing the rules and deck feature shape.
    """
    agent.model.eval()
    action_chars = {0: "H", 1: "S", 2: "D", 3: "R"}
    upcards = [2, 3, 4, 5, 6, 7, 8, 9, 10, 1]
    headers = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "A"]

    feat_len = agent.state_size - 32
    if feat_len == 0:
        deck_feats = []
    elif feat_len == 1:
        deck_feats = [0.0]  # True Count = 0
    elif feat_len == 10:
        deck_feats = [1.0 / 13.0] * 9 + [4.0 / 13.0]
    else:
        deck_feats = [0.0] * feat_len

    is_european = game.__class__.__name__ == "EuropeanGame"

    def predict(player_points: int, usable_ace: int, upcard: int) -> str:
        """Encode a hand and return its greedy action symbol.

        Args:
            player_points: Player hand total.
            usable_ace: Whether the hand contains a usable ace.
            upcard: Dealer upcard rank.

        Returns:
            The action character: H, S, D, or R.
        """
        points_oh = [0.0] * 19
        points_oh[player_points - 2] = 1.0
        upcard_oh = [0.0] * 10
        upcard_oh[upcard - 1] = 1.0
        can_double = 1.0
        can_surrender = 0.0 if (is_european and upcard == 1) else 1.0

        state = [
            *points_oh,
            usable_ace,
            can_double,
            can_surrender,
            *upcard_oh,
            *deck_feats,
        ]
        action = agent.act(
            state,
            points=player_points,
            can_double=bool(can_double),
            can_surrender=bool(can_surrender),
            greedy=True,
        )
        return action_chars[action]

    print(f"\n=== Basic Strategy Sanity Check ({game.__class__.__name__} | {game.deck.__class__.__name__}) ===")
    header_str = "Hand | " + " ".join(f"{h:>2}" for h in headers)
    print(header_str)
    print("-" * len(header_str))

    # 1. Hard Totals (5 to 20)
    for total in range(5, 21):
        row = [predict(player_points=total, usable_ace=0, upcard=u) for u in upcards]
        print(f"H{total:<3} | " + " ".join(f"{c:>2}" for c in row))

    print("-" * len(header_str))

    # 2. Soft Totals
    for soft_total in range(13, 21):
        row = [predict(player_points=soft_total, usable_ace=1, upcard=u) for u in upcards]
        print(f"S{soft_total:<3} | " + " ".join(f"{c:>2}" for c in row))

    # 3. Key Checkpoints
    checks = [
        ("Hard 11 vs 6 (D)", predict(11, 0, 6), {"D"}),
        ("Hard 16 vs 10 (R/H)", predict(16, 0, 10), {"R", "H"}),
        ("Hard 12 vs 4 (S)", predict(12, 0, 4), {"S"}),
        ("Hard 17 vs 10 (S)", predict(17, 0, 10), {"S"}),
        ("Soft 18 vs 9 (H)", predict(18, 1, 9), {"H"}),
        ("Hard 20 vs 6 (S)", predict(20, 0, 6), {"S"}),
    ]
    print("\n--- Key Checkpoints ---")
    for label, got, expected in checks:
        status = "OK" if got in expected else f"FAIL (got {got})"
        print(f"  {label:<24}: {status}")

    agent.model.train()

if __name__ == "__main__":
    # Worst-case single-thread benchmark
    import time

    # Single-threaded setup for benchmarking worst-case scenario
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    # 1. Setup the environment and network for the worst-case scenario
    deck = ExactCountDeck(suit=0, deck=6)
    game = EuropeanGame(deck)
    action_size = 4
    state_size = 42
    hidden_dims = (128, 64)

    # 2. Select the most computationally intensive hyperparameters from the Optuna search space
    worst_case_params = {
        "state_size": state_size,
        "hidden_dims": hidden_dims,
        "batch_size": 1024,          # 2 ** 10
        "learning_rate": 3e-4,
        "target_interval": 250,
        "decay_ratio": 0.8,
        "max_memory": 80_000, 
    }

    agent = DQNAgent(action_size=action_size, **worst_case_params)

    print("=== Worst-Case Single-Thread Benchmark ===")
    print(f"Env: {deck.__class__.__name__} | Net: {state_size}->{hidden_dims}->{action_size}")
    print(f"Params: batch_size={worst_case_params['batch_size']}, max_memory={worst_case_params['max_memory']}")

    t0 = time.perf_counter()
    best_ev = train(agent, game, episodes=250_000)
    elapsed = time.perf_counter() - t0

    print(f"\n[Done] Best Decision EV: {best_ev:+.5f}")
    print(f"Total Time (Train + 5x Val): {elapsed:.2f}s ({elapsed / 60:.2f} min)")
    print(f"Effective Overall Throughput: {200_000 / elapsed:.2f} it/s")