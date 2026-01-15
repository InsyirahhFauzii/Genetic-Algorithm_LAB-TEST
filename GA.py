# GA_LAB2_modified.py
import random
import numpy as np
import pandas as pd
import streamlit as st

# -----------------------------
# Fixed GA parameters 
# -----------------------------
POP_SIZE = 300          # 1) Population set up
CHROM_LEN = 80          # 3) Length of individuals
TARGET_ONES = 40        # 2) Optimum number of ones (changed from 50 to 40)
MAX_FITNESS = 80        # 4) Fitness value when ones = 40
N_GENERATIONS = 50      # 5) Number of generations

# GA hyperparameters 
TOURNAMENT_K = 3
CROSSOVER_RATE = 0.9
MUTATION_RATE = 1.0 / CHROM_LEN   


# -----------------------------
# GA core functions
# -----------------------------
def fitness(individual: np.ndarray) -> float:
    """
    Fitness peaks when the number of 1s equals TARGET_ONES.
    At ones = 40, fitness = MAX_FITNESS (80).
    """
    ones = int(individual.sum())
    return MAX_FITNESS - abs(ones - TARGET_ONES)


def init_population(pop_size: int, chrom_len: int) -> np.ndarray:
    """Create initial random population of 0/1 bitstrings."""
    return np.random.randint(0, 2, size=(pop_size, chrom_len), dtype=np.int8)


def tournament_selection(pop: np.ndarray, fits: np.ndarray, k: int) -> np.ndarray:
    """Select one parent using tournament selection."""
    idxs = np.random.randint(0, len(pop), size=k)
    best_idx = idxs[np.argmax(fits[idxs])]
    return pop[best_idx].copy()


def single_point_crossover(p1: np.ndarray, p2: np.ndarray):
    """Single-point crossover."""
    if np.random.rand() > CROSSOVER_RATE or CHROM_LEN <= 1:
        return p1.copy(), p2.copy()
    point = np.random.randint(1, CHROM_LEN)
    c1 = np.concatenate([p1[:point], p2[point:]])
    c2 = np.concatenate([p2[:point], p1[point:]])
    return c1, c2


def mutate(individual: np.ndarray) -> np.ndarray:
    """Bit-flip mutation."""
    mask = np.random.rand(CHROM_LEN) < MUTATION_RATE
    individual = individual.copy()
    individual[mask] = 1 - individual[mask]
    return individual


def evolve(pop: np.ndarray, generations: int):
    """
    Run GA for a fixed number of generations.
    Returns best individual, its fitness, and history of best fitness.
    """
    best_fitness_per_gen = []
    best_individual = None
    best_f = float("-inf")

    for _ in range(generations):
        fits = np.array([fitness(ind) for ind in pop])

        # Best in this generation
        gen_best_idx = np.argmax(fits)
        gen_best = pop[gen_best_idx]
        gen_best_f = float(fits[gen_best_idx])
        best_fitness_per_gen.append(gen_best_f)

        # Update global best
        if gen_best_f > best_f:
            best_f = gen_best_f
            best_individual = gen_best.copy()

        # Create next generation
        new_pop = []
        while len(new_pop) < len(pop):
            parent1 = tournament_selection(pop, fits, TOURNAMENT_K)
            parent2 = tournament_selection(pop, fits, TOURNAMENT_K)
            child1, child2 = single_point_crossover(parent1, parent2)
            child1 = mutate(child1)
            child2 = mutate(child2)
            new_pop.append(child1)
            if len(new_pop) < len(pop):
                new_pop.append(child2)

        pop = np.array(new_pop, dtype=np.int8)

    return best_individual, best_f, best_fitness_per_gen


# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(
    page_title="GA  – Bit Pattern (Modified)",
    page_icon="🧬",
    layout="centered"
)

st.title("🧬 Genetic Algorithm – Bit Pattern")
st.write(
    """
**Problem summary (fixed by lab instructions):**

- Population size = **300**  
- Chromosome length = **80 bits**  
- Number of generations = **50**  
- Fitness reaches **maximum 80** when the number of ones in the bitstring is **40**.  
- GA uses **tournament selection, single-point crossover, and bit-flip mutation**.
"""
)

with st.expander("Show GA parameters", expanded=True):
    st.write(
        f"""
- Tournament size: `{TOURNAMENT_K}`  
- Crossover rate: `{CROSSOVER_RATE}`  
- Mutation rate per bit: `{MUTATION_RATE:.4f}`  
- Target ones: `{TARGET_ONES}`  
- Max fitness: `{MAX_FITNESS}`
"""
    )

col1, col2 = st.columns(2)
with col1:
    seed = st.number_input(
        "Random seed (for reproducibility)",
        min_value=0,
        value=42,
        step=1,
    )
with col2:
    run_btn = st.button("Run Genetic Algorithm", type="primary")

if run_btn:
    # Fix random seed
    random.seed(seed)
    np.random.seed(seed)

    # Initialize population and evolve
    population = init_population(POP_SIZE, CHROM_LEN)
    best_ind, best_fit, curve = evolve(population, N_GENERATIONS)

    ones_count = int(best_ind.sum())
    zeros_count = CHROM_LEN - ones_count
    bitstring = "".join(map(str, best_ind.tolist()))

    st.subheader("🏁 Best Individual Found")
    st.metric("Best Fitness", f"{best_fit:.0f}")
    st.write(f"**Ones**: {ones_count} | **Zeros**: {zeros_count} | **Length**: {CHROM_LEN}")
    st.code(bitstring, language="text")

    st.subheader("📉 Convergence (Best Fitness per Generation)")
    history_df = pd.DataFrame({"Best fitness": curve})
    st.line_chart(history_df)

    if best_fit == MAX_FITNESS and ones_count == TARGET_ONES:
        st.success("Perfect solution: 40 ones and fitness 80 ✅")
    else:
        st.info("Near-optimal solution found. Try another seed for different results.")
else:
    st.info("Click **Run Genetic Algorithm** to start the search.")