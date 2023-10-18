import numpy as np
import itertools
from dataclasses import dataclass, field
import heapq


@dataclass
class Item:
    weight: int
    profit: int


@dataclass(order=True)
class PrioritizedItem:
    priority: int
    item: Item = field(compare=False)


class KnapSack:
    def __init__(self, profits: list, weights: list, capacity: int):
        self.profits = profits
        self.weights = weights
        self.capacity = capacity
        assert (len(self.weights) == len(self.profits))

    def solve_knapsack_brute_force(self) -> list:
        best_combination: tuple[int, int] = (0, 0)  # weight, profit
        result: list[Item] = []
        for items_number in range(1, len(self.weights) + 1):
            items: list[tuple[int, int]] = zip(self.weights, self.profits)
            items: list[Item] = [Item(item[0], item[1]) for item in items]
            items_permutations: list[Item] = list(itertools.permutations(items, items_number))
            for permutation in items_permutations:
                weights_sum: int = sum([item.weight for item in permutation])
                profits_sum: int = sum([item.profit for item in permutation])
                if weights_sum <= self.capacity and profits_sum > best_combination[1]:
                    best_combination:tuple[int,int] = (weights_sum, profits_sum)
                    result = permutation
        return result

    def solve_knapsack_pw_ratio(self) -> list[Item]:
        items: list[tuple[int, int]] = list(zip(self.weights, self.profits))
        items: list[Item] = [Item(item[0], item[1]) for item in items]

        items_with_priority: list[PrioritizedItem] = list(
            [PrioritizedItem(-(item.profit / item.weight), item) for item in items])
        # convert items_with_priority to priority queue
        heapq.heapify(items_with_priority)
        chosen_items: list[Item] = []
        while items_with_priority:
            popped_item: PrioritizedItem = heapq.heappop(items_with_priority)
            chosen_items_weight: int = sum([item.weight for item in chosen_items])
            if chosen_items_weight + popped_item.item.weight < self.capacity:
                chosen_items.append(popped_item.item)
        return chosen_items


weights = np.array([8, 3, 5, 2])
capacity = 9
profits = np.array([16, 8, 9, 6])
knap_sack = KnapSack(profits, weights, capacity)
print(knap_sack.solve_knapsack_pw_ratio())
print(knap_sack.solve_knapsack_brute_force())
