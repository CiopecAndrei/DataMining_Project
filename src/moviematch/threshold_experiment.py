from moviematch.data import (
    load_dataset,
    build_preference_baskets,
)
from moviematch.evaluation import evaluate_recommender
from moviematch.mining import mine_patterns


def main():
    movies, ratings = load_dataset()
    baskets = build_preference_baskets(ratings)

    configs = [
        (0.03, 0.30, 1.0),
        (0.05, 0.50, 1.5),
        (0.05, 0.50, 2.0),
        (0.07, 0.60, 2.0),
    ]

    print()
    print(
        f"{'Support':<10}"
        f"{'Confidence':<12}"
        f"{'Lift':<8}"
        f"{'Rules':<10}"
        f"{'Recall@5':<12}"
        f"{'Coverage':<12}"
    )

    print("-" * 64)

    for support, confidence, lift in configs:

        _, rules = mine_patterns(
            baskets,
            min_support=support,
            min_confidence=confidence,
            min_lift=lift,
        )

        metrics = evaluate_recommender(
            movies,
            baskets,
            rules,
        )

        print(
            f"{support:<10.2f}"
            f"{confidence:<12.2f}"
            f"{lift:<8.1f}"
            f"{len(rules):<10}"
            f"{metrics['recall_at_5']:<12.2%}"
            f"{metrics['coverage']:<12.2%}"
        )


if __name__ == "__main__":
    main()