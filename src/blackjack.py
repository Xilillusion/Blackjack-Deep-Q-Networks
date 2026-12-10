import random

ONE_SUIT = list(range(1,10)) + [10]*4
ONE_DECK = ONE_SUIT * 4

BLACKJACK_MULTIPLIER = 1.5
DOUBLE_MULTIPLIER = 2
SURRENDER_MULTIPLIER = -0.5

class Deck:
    def __init__(self, suit=0, deck=0, shuffle_func=None):
        pass
    def observe(self, card: int) -> None:
        pass
    def get_features(self):
        return []


class InfiniteDeck(Deck):
    def __init__(self, suit=0, deck=0, shuffle_func=None):
        self.pile = ONE_SUIT
    
    def reset(self):
        pass

    def deal(self):
        # Draw a card from the deck
        return random.choice(self.pile)


def cut_card_shuffle(percent_left):
    return percent_left < random.uniform(0.2, 0.4)

class ShuffleDeck(Deck):
    def __init__(self, suit=0, deck=0, shuffle_func=cut_card_shuffle):
        if suit == 0 and deck == 0:
            raise ValueError("Deck cannot be initialized with 0 suits and 0 decks.")
            
        self.suit = suit
        self.deck = deck
        self.shuffle_func = shuffle_func

        self.new()

    def new(self):
        self.pile = ONE_DECK * self.deck + ONE_SUIT * self.suit
        random.shuffle(self.pile)

        self.total_cards = len(self.pile)
        self.card_left = self.total_cards

    def reset(self):
        # Create a new deck and shuffle if needed
        if self.shuffle_func(self.card_left/self.total_cards):
            self.new()

    def deal(self):
        if self.card_left <= 1:
            self.new()
        self.card_left -= 1
        return self.pile.pop()

class ExactCountDeck(ShuffleDeck):
    def new(self):
        super().new()
        base = 4 * self.deck + self.suit
        self.rem_counts = [base]*9 + [4*base]

    def get_features(self):
        return [i / self.card_left for i in self.rem_counts]

    def observe(self, card):
        self.rem_counts[card - 1] -= 1

class TrueCountDeck(ShuffleDeck):
    def __init__(
        self,
        suit: int = 0,
        deck: int = 0,
        shuffle_func=cut_card_shuffle,
        weights: tuple[int, ...] = (-1, 1, 1, 1, 1, 1, 0, 0, 0, -1),
    ):
        if len(weights) != 10:
            raise ValueError("Weights must have length 10.")
        super().__init__(suit=suit, deck=deck, shuffle_func=shuffle_func)
        self.weights = weights

    def new(self):
        super().new()
        self.running_count = 0

    def observe(self, card):
        self.running_count += self.weights[card - 1]

    def get_features(self):
        return [self.running_count * 5.2 / max(self.card_left, 26)]

class Hand:
    def __init__(self):
        self.low = 0
        self.usable_ace = 0
        
    def update(self, card):
        # Put the card to the hand and compute the points
        self.low += card

        # Update usable ace status
        had_ace = self.usable_ace or (card == 1)
        self.usable_ace = 1 if had_ace and self.low <= 11 else 0

    @property
    def points(self):
        return self.low + self.usable_ace * 10

class EuropeanGame:
    """
    No peek: Dealer does not peek at downcard
    S17: Dealer stands on soft 17
    """
    def __init__(self, deck: Deck):
        self.deck = deck
        self.reset()

    def _draw(self, hand: Hand) -> int:
        card = self.deck.deal()
        hand.update(card)
        self.deck.observe(card)
        return card

    def reset(self):
        self.deck.reset()
        self.multiplier = 1
        self.is_first_round = 1

        self.player_hand = Hand()
        self.dealer_hand = Hand()

        # Deal initial two cards to player and one upcard to dealer
        card1 = self._draw(self.player_hand)
        card2 = self._draw(self.player_hand)
        self.upcard = self._draw(self.dealer_hand)

        # Check if player has a natural blackjack
        if self.player_hand.points == 21:
            self._draw(self.dealer_hand)
            # Check if dealer has a natural blackjack
            return True, (0 if self.dealer_hand.points == 21 else BLACKJACK_MULTIPLIER)

        self.can_split = card1 == card2
        return False, 0

    def _hit(self, is_double=False):
        self.is_first_round = 0
        self.can_split = False
        if is_double:
            self.multiplier = DOUBLE_MULTIPLIER

        self._draw(self.player_hand)
        points = self.player_hand.points

        if points > 21:
            return True, -self.multiplier
        if is_double or points == 21:
            return self._stand()
        return False, 0
    
    def _stand(self):
        # Check if dealer has a natural blackjack
        self._draw(self.dealer_hand)
        if self.dealer_hand.points == 21:
            return True, -self.multiplier
        
        # Hard 17 and stand on soft 17
        while self.dealer_hand.points < 17:
            self._draw(self.dealer_hand)
        
        p_pts, d_pts = self.player_hand.points, self.dealer_hand.points
        if d_pts > 21 or p_pts > d_pts:
            return True, self.multiplier
        if p_pts < d_pts:
            return True, -self.multiplier
        return True, 0

    def _surrender(self):
        if self.upcard in (1, 10):
            self._draw(self.dealer_hand)
            if self.dealer_hand.points == 21:
                return True, -1.0
        return True, SURRENDER_MULTIPLIER

    @property
    def can_surrender(self):
        return self.is_first_round and self.upcard != 1

    @property
    def can_double(self):
        return self.is_first_round

    def play(self, action: int) -> tuple[bool, float]:
        if action == 0:  # hit
            return self._hit()
        if action == 1:  # stand
            return self._stand()
        if action == 2 and self.can_double:   # double
            return self._hit(is_double=True)
        if action == 3 and self.can_surrender:  # surrender
            return self._surrender()
        if action == 4 and self.can_split:    # split
            raise NotImplementedError
        raise ValueError(f"Illegal action {action}")

class AmericanGame(EuropeanGame):
    """
    Peek: Player loses immediately if dealer has blackjack on initial deal
    H17: Dealer hits on soft 17
    """
    def reset(self):
        done, reward = super().reset()
        if done:
            return done, reward
        
        self.downcard = None
        # Peek for dealer blackjack if upcard is Ace or 10
        if self.upcard in (1, 10):
            self.downcard = self.deck.deal()
            self.dealer_hand.update(self.downcard)
            if self.dealer_hand.points == 21:
                self.deck.observe(self.downcard)
                return True, -self.multiplier

        return False, 0

    def _observe_downcard(self):
        if self.downcard is not None:
            self.deck.observe(self.downcard)
            self.downcard = None

    def _hit(self, is_double=False):
        done, reward = super()._hit(is_double=is_double)
        if done:
            self._observe_downcard()
        return done, reward
    
    def _stand(self):
        self._observe_downcard()
        # Hard 17 and hit on soft 17
        while (
            self.dealer_hand.points < 17 or
            (self.dealer_hand.points == 17 and self.dealer_hand.usable_ace)
        ):
            self._draw(self.dealer_hand)
        
        p_pts, d_pts = self.player_hand.points, self.dealer_hand.points
        if d_pts > 21 or p_pts > d_pts:
            return True, self.multiplier
        if p_pts < d_pts:
            return True, -self.multiplier
        return True, 0

    def _surrender(self):
        self._observe_downcard()
        return True, SURRENDER_MULTIPLIER
