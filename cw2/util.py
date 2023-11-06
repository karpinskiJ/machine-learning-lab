from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy import ndarray, dtype
from numpy.random import randint
from numpy.typing import NDArray
from matplotlib import pyplot as plt
import random


class Chromosome:
    def __init__(self, length: int, array: ndarray[int] = np.array([])):
        self.length = length
        self.array = randint(0, 2, length) if len(array) == 0 else array

    def decode(self, lower_bound: int, upper_bound: int, aoi: list[int]) -> float:
        sub_array: ndarray[int] = self.array[lower_bound:upper_bound]
        bit_string: str = ''.join(str(i) for i in sub_array)
        integer_value: int = int(bit_string, 2)
        largest_value: int = 2 ** 8  # hardocded as 8 bit integer
        norm: float = self._min_max_norm(integer_value, 0, largest_value, aoi[0], aoi[1])
        return norm

    def _min_max_norm(self, val: int, min_val: int, max_val: int, new_min: int, new_max: int) -> float:
        return (val - min_val) * (new_max - new_min) / (max_val - min_val) + new_min

    def mutation(self, probability: float):
        random_value: float = round(random.uniform(0, 1), 2)
        if random_value <= probability:
            random_gen_id: int = randint(0, self.length - 1)
            self.array[random_gen_id] = not self.array[random_gen_id]

    def crossover(self, other, probability):
        random_value = round(random.uniform(0, 1), 2)
        if random_value <= probability:
            crossover_point = randint(1, self.length - 2)
            children_1_array = np.concatenate([self.array[:crossover_point], other.array[crossover_point:]], axis=0)
            children_2_array = np.concatenate([other.array[:crossover_point], self.array[crossover_point:]], axis=0)
            children_1 = Chromosome(self.length, array=children_1_array)
            children_2 = Chromosome(self.length, array=children_2_array)
            return children_1, children_2
        else:
            return self, other


class GeneticAlgorithm:
    def __init__(self, chromosome_length, obj_func_num_args, objective_function, aoi, population_size=1000,
                 tournament_size=2, mutation_probability=0.05, crossover_probability=0.8, num_steps=30):
        assert chromosome_length % obj_func_num_args == 0, "Number of bits for each argument should be equal"
        self.chromosome_lengths = chromosome_length
        self.obj_func_num_args = obj_func_num_args
        self.bits_per_arg = int(chromosome_length / obj_func_num_args)
        self.objective_function = objective_function
        self.aoi = aoi
        self.tournament_size = tournament_size
        self.mutation_probability = mutation_probability
        self.crossover_probability = crossover_probability
        self.num_steps = num_steps
        self.population_size = population_size
        self.population = [Chromosome(self.chromosome_lengths) for i in range(0, self.population_size)]
        self.trace = []

    def eval_objective_func(self, chromosome):
        x_length = int(self.chromosome_lengths / self.obj_func_num_args)
        x_boundaries = list(range(0, self.chromosome_lengths + x_length, x_length))
        x_s = []
        for i in range(0, self.obj_func_num_args):
            x_s.append(chromosome.decode(x_boundaries[i], x_boundaries[i + 1], aoi=self.aoi))

        return x_s, self.objective_function(x_s)

    def tournament_selection(self):
        selected = []
        for i in range(self.population_size):
            selection = randint(self.population_size)
            for j in randint(0, self.population_size, self.tournament_size - 1):
                if self.eval_objective_func(self.population[j])[1] < \
                        self.eval_objective_func(self.population[selection])[1]:
                    selection = j
            selected.append(self.population[selection])
        return selected

    def reproduce(self, parents):
        new_pop = []
        for i in range(0, self.population_size, 2):
            p1, p2 = parents[i], parents[i + 1]
            children_1, children_2 = p1.crossover(p2, self.crossover_probability)
            children_1.mutation(self.mutation_probability)
            children_2.mutation(self.mutation_probability)
            new_pop.append(children_1)
            new_pop.append(children_2)
        return new_pop

    def plot_func(self):
        X = np.arange(-2, 3, 0.05)
        Y = np.arange(-4, 2, 0.05)
        X, Y = np.meshgrid(X, Y)
        Z = 1.5 - np.exp(-X ** (2) - Y ** (2)) - 0.5 * np.exp(-(X - 1) ** (2) - (Y + 2) ** (2))
        plt.figure()
        plt.contour(X, Y, Z, 10)
        cmaps = [[ii / len(self.trace), 0, 0] for ii in range(len(self.trace))]
        plt.scatter([x[0] for x in self.trace], [x[1] for x in self.trace], c=cmaps, s=0.1)
        plt.show()

    def run(self):
        best_result = (self.population[0], self.eval_objective_func(self.population[0]))
        for i in range(self.num_steps):
            fitness = [self.eval_objective_func(chromosome)[1] for chromosome in self.population]
            for j in range(self.population_size):
                chromosome_score = self.eval_objective_func(self.population[j])
                self.trace.append(chromosome_score[0])
                if chromosome_score[1] < best_result[1][1]:
                    best_result = (self.population[j], chromosome_score)
                    self.trace.append(chromosome_score[0])
                    print(f"NEW BEST : x:{best_result[1][0]}, value:{{best_result[1][1]}} ")
            # select parents
            parents = self.tournament_selection()
            self.population = self.reproduce(parents)
        return best_result[1]
