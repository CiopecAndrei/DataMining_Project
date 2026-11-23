import random

import pandas as pd

from moviematch.data import (
    build_preference_baskets,
    load_dataset,
)
from moviematch.mining import mine_patterns
from moviematch.recommender import recommend_movies


RANDOM_SEED = 42
MIN_INPUT_MOVIES = 3


def evaluate_recommender(
    movies: pd.DataFrame,
    baskets: pd.Series,
    rules: pd.DataFrame,
) -> dict:

    rng = random.Random(RANDOM_SEED)

    total_users = 0
    users_with_recommendations = 0
    hits = 0

    for movie_ids in baskets:

        if len(movie_ids) < MIN_INPUT_MOVIES + 1:
            continue

        total_users += 1

        hidden_movie = rng.choice(movie_ids)

        input_movies = [
            movie_id
            for movie_id in movie_ids
            if movie_id != hidden_movie
        ]

        recommendations = recommend_movies(
            liked_movie_ids=input_movies,
            movies=movies,
            rules=rules,
            top_n=5,
        )

        if not recommendations.empty:
            users_with_recommendations += 1

        if hidden_movie in recommendations["movieId"].values:
            hits += 1

    recall_at_5 = (
        hits / total_users
        if total_users
        else 0
    )

    coverage = (
        users_with_recommendations / total_users
        if total_users
        else 0
    )

    return {
        "users": total_users,
        "hits": hits,
        "recall_at_5": recall_at_5,
        "coverage": coverage,
    }


def main() -> None:
    movies, ratings = load_dataset()

    baskets = build_preference_baskets(ratings)

    _, rules = mine_patterns(baskets)

    results = evaluate_recommender(
        movies,
        baskets,
        rules,
    )

    print("\nEvaluation results")
    print("-" * 30)

    print(f"Users tested: {results['users']:,}")
    print(f"Hits: {results['hits']:,}")

    print(
        f"Recall@5: "
        f"{results['recall_at_5']:.2%}"
    )

    print(
        f"Coverage: "
        f"{results['coverage']:.2%}"
    )


if __name__ == "__main__":
    main()