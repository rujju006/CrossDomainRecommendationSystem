import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from collections import Counter
import psutil
import os
import gc
from fastembed import TextEmbedding

# Set the style for all plots
plt.style.use('ggplot')
sns.set(font_scale=1.2)
sns.set_style("whitegrid")

# Define color palette for consistency
COLORS = ["#4C72B0", "#55A868", "#C44E52", "#8172B3", "#CCB974", "#64B5CD"]

embedding_model = TextEmbedding()


def load_test_queries():
    """Load test queries from a predefined set or file"""
    return [
        "Recommend some thriller novels by Dan Brown",
        "Movies like Interstellar or Inception",
        "Sci-fi books and movies with time travel elements",
        "Anything by Agatha Christie?",
        "Comedy films starring Jim Carrey",
        "Books similar to The Alchemist",
        "I want something romantic and light-hearted to watch",
        "I'm in the mood for an intense crime thriller",
        "Just finished reading Sapiens, now what?",
        "Looking for a feel-good weekend watch with family",
        "Show me something inspirational based on true stories",
        "Suggest a movie for a long flight — engaging but not too heavy",
        "Any good horror flicks from the 90s?",
        "Animated films by Pixar",
        "Books about Indian mythology",
        "Give me a documentary about climate change",
        "Best biopics to watch",
        "Tell me something by Stephen King",
        "My kid loves animals — any good movies for them?",
        "I'm feeling nostalgic — something from my childhood maybe?",
    ]


def load_ground_truth():
    """
    Load ground truth data for evaluation.
    This would typically come from human annotations or a benchmark dataset.
    For this example, we'll create a synthetic one.
    """
    ground_truth = {
        "Recommend some thriller novels by Dan Brown": {
            "movies": ["The Da Vinci Code", "Angels & Demons", "Inferno", "Solace"],
            "books": ["The Da Vinci Code", "Angels & Demons", "Digital Fortress", "Inferno", "Origin", "Harrys Game"],
            "genres": ["thriller", "mystery", "suspense"],
            "names": ["Dan Brown"]
        },
        "Movies like Interstellar or Inception": {
            "movies": ["Interstellar", "Inception", "Tenet", "The Prestige", "Memento"],
            "books": [],
            "genres": ["sci-fi", "thriller", "mind-bending"],
            "names": ["Christopher Nolan"]
        },
        "Sci-fi books and movies with time travel elements": {
            "movies": ["Back to the Future", "The Time Machine", "Predestination", "Looper"],
            "books": ["The Time Machine", "11/22/63", "Kindred", "The Time Trilogy"],
            "genres": ["sci-fi", "time travel", "adventure"],
            "names": []
        },
        "Anything by Agatha Christie?": {
            "movies": ["Murder on the Orient Express", "Death on the Nile", "Agatha and the Truth of Murder", "Murder by Death"],
            "books": ["Murder on the Orient Express", "And Then There Were None", "The ABC Murders", "Murder Is Easy"],
            "genres": ["mystery", "crime", "detective"],
            "names": ["Agatha Christie"]
        },
        "Sci-Fi films starring Leonardo DiCaprio": {
            "movies": ["Inception"],
            "books": [],
            "genres": ["science fiction", "thriller"],
            "names": ["Leonardo DiCaprio"]
        },
        "Books similar to The Alchemist": {
            "movies": ["Arabian Nights"],
            "books": ["The Alchemist", "Siddhartha", "The Celestine Prophecy", "Notes Of An Alchemist"],
            "genres": ["philosophical", "adventure", "spiritual"],
            "names": []
        },
        "I want something romantic and light-hearted to watch": {
            "movies": ["City Lights", "The Holiday", "Love Actually", "Crazy, Stupid, Love"],
            "books": ["Wedding Season"],
            "genres": ["romantic", "comedy", "drama"],
            "names": []
        },
        "I'm in the mood for an intense crime thriller": {
            "movies": ["Se7en", "Zodiac", "The Departed", "Heat", "Kiss of Death"],
            "books": ["The Girl with the Dragon Tattoo", "Gone Girl"],
            "genres": ["crime", "thriller", "intense"],
            "names": []
        },
        "Just finished reading Sapiens, now what?": {
            "movies": [],
            "books": ["Homo Deus", "Guns, Germs, and Steel"],
            "genres": ["non-fiction", "history", "sociology", "TransHuman"],
            "names": []
        },
        "Looking for a feel-good weekend watch with family": {
            "movies": ["The Incredibles", "Finding Nemo", "Up", "Toy Story", "Another Happy Day"],
            "books": [],
            "genres": ["family", "animation", "adventure"],
            "names": []
        },
        "Show me something inspirational based on true stories": {
            "movies": ["The Pursuit of Happyness", "Schindler's List", "Erin Brockovich", "Dreams"],
            "books": ["Unbroken", "Into the Wild", "Life Lessons and Reflections", "Hugs for Teens"],
            "genres": ["inspirational", "biography", "drama"],
            "names": []
        },
        "Suggest a movie for a long flight — engaging but not too heavy": {
            "movies": ["Forrest Gump", "The Grand Budapest Hotel", "The Secret Life of Walter Mitty"],
            "books": [],
            "genres": ["engaging", "light-hearted", "drama"],
            "names": []
        },
        "Any good horror flicks from the 90s?": {
            "movies": ["Scream", "The Blair Witch Project", "I Know What You Did Last Summer"],
            "books": ["Out Are the Lights"],
            "genres": ["horror", "thriller", "90s"],
            "names": []
        },
        "Animated films by Pixar": {
            "movies": ["Toy Story", "Finding Nemo", "Inside Out", "Up", "The Peanuts Movie"],
            "books": [],
            "genres": ["animation", "family", "adventure"],
            "names": ["Pixar"]
        },
        "Books about Indian mythology": {
            "movies": [],
            "books": ["The Palace of Illusions", "Ramayana", "Mahabharata", "Tales from India"],
            "genres": ["mythology", "Indian", "epic"],
            "names": []
        },
        "Give me a documentary about climate change": {
            "movies": ["An Inconvenient Truth", "Before the Flood", "Chasing Ice", "To the End"],
            "books": ["The Uninhabitable Earth", "Climate Change and the Media", "What We Know about Climate Change", "Our Future Earth"],
            "genres": ["documentary", "climate change", "environment"],
            "names": []
        },
        "Best biopics to watch": {
            "movies": ["The Social Network", "The Theory of Everything", "A Beautiful Mind", "Raging Bull", "Major"],
            "books": [],
            "genres": ["biopic", "drama", "inspirational"],
            "names": []
        },
        "Tell me something by Stephen King": {
            "movies": ["The Shining", "It", "Misery", "Stand by Me", "Bingo"],
            "books": ["The Shining", "It", "Carrie", "Misery", "The Stand", "Animals Smart Kids", "Doctor Sleep", "The Dark Half"],
            "genres": ["horror", "thriller", "suspense"],
            "names": ["Stephen King"]
        },
        "My kid loves animals — any good movies for them?": {
            "movies": ["The Lion King", "Bambi", "Finding Nemo", "Zootopia", "Dumbo"],
            "books": ["Animals Smart Kids"],
            "genres": ["family", "animation", "animals"],
            "names": []
        },
        "I'm feeling nostalgic — something from my childhood maybe?": {
            "movies": ["The Goonies", "Old Joy", "E.T. the Extra-Terrestrial", "Back to the Future", "The Sandlot"],
            "books": ["My Childhood Memories"],
            "genres": ["nostalgic", "adventure", "family"],
            "names": []
        },
    }

    for query in load_test_queries():
        if query not in ground_truth:
            ground_truth[query] = {
                "movies": [],
                "books": [],
                "genres": [],
                "names": []
            }

    return ground_truth


def extract_titles(recommendations):
    """Extract titles from recommendation payloads"""
    titles = []
    for rec in recommendations:
        if hasattr(rec, 'payload'):
            payload = rec.payload or {}
            title = payload.get('title', '')
            if title:
                titles.append(title)
    return titles


"""1. Scalability Evaluation"""


def evaluate_scalability(search_media_func, queries=None, repetitions=1):
    """
    Measure wall clock time and CPU usage for different query loads.
    Modified to compute the average time per query (execution_time / number of queries).
    """
    if queries is None:
        queries = load_test_queries()

    results = {
        "num_queries": [],
        "execution_time": [],
        "avg_time_per_query": [],
        "cpu_usage_percent": []
    }

    for num_queries in [1, 5, 10, 20]:
        test_queries = queries[:num_queries]

        times = []
        cpu_usages = []

        print("Num queries: ", num_queries)

        for _ in range(repetitions):
            gc.collect()

            # Start timing and CPU measurement
            start_time = time.time()
            cpu_usage_start = psutil.cpu_percent(interval=None)

            # Execute queries
            for query in test_queries:
                search_media_func(query)

            cpu_usage_end = psutil.cpu_percent(interval=None)
            end_time = time.time()

            times.append(end_time - start_time)
            # Average the starting and ending CPU usage
            cpu_usages.append((cpu_usage_start + cpu_usage_end) / 2)

        avg_exec_time = np.mean(times)
        results["num_queries"].append(num_queries)
        results["execution_time"].append(avg_exec_time)
        # Compute average time per query.
        results["avg_time_per_query"].append(avg_exec_time / num_queries)
        results["cpu_usage_percent"].append(np.mean(cpu_usages))

    return pd.DataFrame(results)


def plot_scalability_results(scalability_df):
    """Plot scalability evaluation results with total execution time, average time per query, and CPU usage."""

    fig, axes = plt.subplots(3, 1, figsize=(10, 15))

    # Plot total execution time
    sns.lineplot(x="num_queries", y="execution_time", data=scalability_df,
                 marker='o', linewidth=2, markersize=8, ax=axes[0])
    axes[0].set_title("Execution Time vs. Number of Queries", fontsize=16)
    axes[0].set_xlabel("Number of Queries")
    axes[0].set_ylabel("Execution Time (seconds)")
    axes[0].grid(True)

    # Plot average time per query (modified metric)
    sns.lineplot(x="num_queries", y="avg_time_per_query", data=scalability_df,
                 marker='o', linewidth=2, markersize=8, ax=axes[1])
    axes[1].set_title("Average Time per Query vs. Number of Queries", fontsize=16)
    axes[1].set_xlabel("Number of Queries")
    axes[1].set_ylabel("Time per Query (seconds)")
    axes[1].grid(True)

    # Plot CPU usage
    sns.lineplot(x="num_queries", y="cpu_usage_percent", data=scalability_df,
                 marker='o', linewidth=2, markersize=8, ax=axes[2])
    axes[2].set_title("CPU Usage vs. Number of Queries", fontsize=16)
    axes[2].set_xlabel("Number of Queries")
    axes[2].set_ylabel("CPU Usage (%)")
    axes[2].grid(True)

    plt.tight_layout()
    plt.savefig("images/scalability_evaluation.png", dpi=300, bbox_inches='tight')
    plt.show()

    return fig


""" 2. Recommendation Accuracy """


def get_embedding(text: str):
    """
    Generate the embedding for the given text.
    Using the provided snippet: list(list(string.embed(genre))[0])
    """
    return list(list(embedding_model.embed(text))[0])


def cosine_similarity(vec1, vec2):
    dot_product = np.dot(vec1, vec2)
    norm_vec1 = np.linalg.norm(vec1)
    norm_vec2 = np.linalg.norm(vec2)
    if norm_vec1 == 0 or norm_vec2 == 0:
        return 0
    return dot_product / (norm_vec1 * norm_vec2)


def evaluate_accuracy(search_media_func, queries=None, ground_truth=None):
    """
    Compute precision, recall, and F1-score for movies, books, and genres
    to validate recommendation relevance.

    For movies, books, and genres, cosine similarity between embeddings is used
    for approximate matching instead of exact textual matches.
    """
    if queries is None:
        queries = load_test_queries()

    if ground_truth is None:
        ground_truth = load_ground_truth()

    results = {
        "query": [],
        "movies_score": [],
        "books_score": [],
        "genres_score": []
    }

    threshold_movies = 0.7
    threshold_books = 0.7
    threshold_genres = 0.7

    for query in tqdm(queries, desc="Evaluating accuracy"):
        if query not in ground_truth:
            continue

        search_result = search_media_func(query)

        recommended_movies = extract_titles(search_result.get("movies", []))
        recommended_books = extract_titles(search_result.get("books", []))
        extracted_genres = search_result.get("related_genres", [])

        gt_movies = ground_truth[query]["movies"]
        gt_books = ground_truth[query]["books"]
        gt_genres = ground_truth[query]["genres"]

        # print()
        # print("Movies:")
        # print(recommended_movies)
        # print(gt_movies)
        # print()
        # print("Books:")
        # print(recommended_books)
        # print(gt_books)
        # print()
        # print("Genres:")
        # print(extracted_genres)
        # print(gt_genres)
        # print()
        # print()

        movie_match = False
        for rec in recommended_movies:
            rec_emb = get_embedding(rec)
            for gt in gt_movies:
                gt_emb = get_embedding(gt)
                if cosine_similarity(rec_emb, gt_emb) >= threshold_movies:
                    movie_match = True
                    break
            if movie_match:
                break
        movies_score = 1 if movie_match else 0

        book_match = False
        for rec in recommended_books:
            rec_emb = get_embedding(rec)
            for gt in gt_books:
                gt_emb = get_embedding(gt)
                if cosine_similarity(rec_emb, gt_emb) >= threshold_books:
                    book_match = True
                    break
            if book_match:
                break
        books_score = 1 if book_match else 0

        genre_match = False
        for rec in extracted_genres:
            rec_emb = get_embedding(rec)
            for gt in gt_genres:
                gt_emb = get_embedding(gt)
                if cosine_similarity(rec_emb, gt_emb) >= threshold_genres:
                    genre_match = True
                    break
            if genre_match:
                break
        genres_score = 1 if genre_match else 0

        results["query"].append(query)
        results["movies_score"].append(movies_score)
        results["books_score"].append(books_score)
        results["genres_score"].append(genres_score)

    accuracy_df = pd.DataFrame(results)
    return accuracy_df


def plot_accuracy_results(accuracy_df):
    """Plot binary accuracy scores for movies, books, and genres."""

    avg_metrics = {
        "Movies": accuracy_df["movies_score"].mean(),
        "Books": accuracy_df["books_score"].mean(),
        "Genres": accuracy_df["genres_score"].mean()
    }

    plot_data = []
    for category, value in avg_metrics.items():
        plot_data.append({
            "Category": category,
            "Score": value
        })
    plot_df = pd.DataFrame(plot_data)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(x="Category", y="Score", data=plot_df, ax=ax, palette="viridis")
    ax.set_title("Binary Accuracy Scores by Category", fontsize=16)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.grid(True, axis="y")

    plt.tight_layout()
    plt.savefig("images/accuracy_evaluation.png", dpi=300, bbox_inches="tight")
    plt.show()

    return fig


""" 3. Diversity Assessment """


def evaluate_diversity(search_media_func, queries=None):
    """
    Calculate diversity metrics for recommendations.
    """

    if queries is None:
        queries = load_test_queries()

    results = {
        "query": [],
        "movie_genre_diversity": [],
        "book_genre_diversity": []
    }

    all_movie_genres = set()
    all_book_genres = set()
    all_movies = set()
    all_books = set()

    for query in tqdm(queries, desc="Evaluating diversity"):
        search_result = search_media_func(query)

        movies = search_result.get("movies", [])
        books = search_result.get("books", [])

        movie_genres = []
        movie_titles = []
        for movie in movies:
            if hasattr(movie, 'payload'):
                payload = movie.payload or {}
                genres = payload.get("genres", [])
                title = payload.get("title", "")

                if isinstance(genres, str):
                    genres = [genres]

                if genres:
                    movie_genres.extend(genres)
                    all_movie_genres.update(genres)

                if title:
                    movie_titles.append(title)
                    all_movies.add(title)

        # Calculate genre diversity for books
        book_genres = []
        book_titles = []
        for book in books:
            if hasattr(book, 'payload'):
                payload = book.payload or {}
                genres = payload.get("genres", [])
                title = payload.get("title", "")

                if isinstance(genres, str):
                    genres = [genres]

                if genres:
                    book_genres.extend(genres)
                    all_book_genres.update(genres)

                if title:
                    book_titles.append(title)
                    all_books.add(title)

        movie_genre_diversity = calculate_diversity(movie_genres)
        book_genre_diversity = calculate_diversity(book_genres)

        results["query"].append(query)
        results["movie_genre_diversity"].append(movie_genre_diversity)
        results["book_genre_diversity"].append(book_genre_diversity)

    diversity_df = pd.DataFrame(results)
    coverage_results = {
        "Movie Coverage": len(all_movies),
        "Book Coverage": len(all_books)
    }

    return diversity_df, coverage_results


def calculate_diversity(items):
    """Calculate diversity as normalized entropy"""

    if not items:
        return 0

    counts = Counter(items)
    total = sum(counts.values())

    entropy = 0
    for count in counts.values():
        p = count / total
        entropy -= p * np.log2(p)

    max_entropy = np.log2(len(counts)) if counts else 0
    normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0

    return normalized_entropy


def plot_diversity_results(diversity_df, coverage_results):
    """Plot diversity evaluation results"""

    fig, axes = plt.subplots(1, 2, figsize=(18, 6))

    # 1. Boxplot for Genre Diversity Distribution
    diversity_data = diversity_df[["movie_genre_diversity", "book_genre_diversity"]]
    sns.boxplot(data=diversity_data, ax=axes[0], palette=COLORS[:2])
    axes[0].set_title("Genre Diversity Distribution", fontsize=16)
    axes[0].set_ylabel("Diversity Score (Normalized Entropy)")
    axes[0].set_xticklabels(["Movies", "Books"])
    axes[0].set_ylim(0, 1)
    axes[0].grid(True, axis="y")

    # 2. Barplot for Unique Item Coverage (Count of Unique Movies/Books)
    item_coverage_data = pd.DataFrame({
        "Category": ["Movies", "Books"],
        "Item Count": [coverage_results["Movie Coverage"], coverage_results["Book Coverage"]]
    })
    sns.barplot(x="Category", y="Item Count", data=item_coverage_data, ax=axes[1], palette=[COLORS[0], COLORS[1]])
    axes[1].set_title("Unique Items Recommended", fontsize=16)
    axes[1].set_ylabel("Count")
    axes[1].grid(True, axis="y")

    plt.tight_layout()
    plt.savefig("images/diversity_evaluation.png", dpi=300, bbox_inches="tight")
    plt.show()

    return fig


""" 4. Robustness Evaluation """


def load_robustness_test_cases():
    return {
        "ambiguous": [
            "action",
            "romance",
            "something good",
            "thriller",
            "popular"
        ],
        "noisy": [
            "I want to watch a moviie with lots of acton and explosins",
            "book with magic and dragons and stuff you know",
            "somthing like star wars but with more robots and less space",
            "romantic comedy with that actress I can't remember her name",
            "book series fantasy with magic school"
        ],
        "edge": [
            "",                # Empty query
            "zzzzzzzzzzzzzzz", # Nonsense
            "123456789",       # Numbers only
            "!@#$%^&*()",      # Special characters
            "a"                # Single character
        ]
    }


def evaluate_robustness(search_media_func, base_queries=None):
    """
    Test the system with ambiguous and noisy queries
    """

    test_cases = load_robustness_test_cases()

    results = {
        "query_type": [],
        "query": [],
        "movie_count": [],
        "book_count": []
    }

    for query_type, queries in test_cases.items():

        for query in tqdm(queries, desc=f"Evaluating {query_type} queries"):

            search_result = search_media_func(query)

            movies = search_result.get("movies", [])
            books = search_result.get("books", [])

            results["query_type"].append(query_type)
            results["query"].append(query)
            results["movie_count"].append(len(movies))
            results["book_count"].append(len(books))

    robustness_df = pd.DataFrame(results)
    return robustness_df


def plot_robustness_results(robustness_df):
    """Plot robustness evaluation results without similarity scores."""

    fig, axes = plt.subplots(1, 2, figsize=(15, 12))

    grouped = robustness_df.groupby("query_type").agg({
        "movie_count": "mean",
        "book_count": "mean",
    }).reset_index()

    # Plot movie count
    sns.barplot(x="query_type", y="movie_count", data=grouped, palette=COLORS, ax=axes[0])
    axes[0].set_title("Average Movie Count by Query Type", fontsize=16)
    axes[0].set_xlabel("Query Type")
    axes[0].set_ylabel("Movie Count")
    axes[0].grid(True, axis='y')

    # Plot book count
    sns.barplot(x="query_type", y="book_count", data=grouped, palette=COLORS, ax=axes[1])
    axes[1].set_title("Average Book Count by Query Type", fontsize=16)
    axes[1].set_xlabel("Query Type")
    axes[1].set_ylabel("Book Count")
    axes[1].grid(True, axis='y')

    plt.tight_layout()
    plt.savefig("images/robustness_evaluation.png", dpi=300, bbox_inches='tight')
    plt.show()

    return fig


# Main function to run all experiments
def run_all_experiments(search_media_func):
    """Run all experiments and generate a comprehensive report.
       Results are saved to CSV files and loaded if already present.
    """
    print("Starting comprehensive evaluation of the recommendation system...")

    # Ensure the results directory exists.
    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)

    # Load test queries.
    queries = load_test_queries()
    print(f"Loaded {len(queries)} test queries")

    # 1. Scalability Evaluation
    print("\n1. Running Scalability Evaluation...")
    scalability_csv = os.path.join(results_dir, "scalability_results.csv")
    if os.path.exists(scalability_csv):
        scalability_df = pd.read_csv(scalability_csv)
        print("Loaded scalability results from CSV")
    else:
        scalability_df = evaluate_scalability(search_media_func, queries)
        scalability_df.to_csv(scalability_csv, index=False)
        print("Evaluated scalability and saved results to CSV")
    plot_scalability_results(scalability_df)

    # 2. Recommendation Accuracy Evaluation
    print("\n2. Running Recommendation Accuracy Evaluation...")
    accuracy_csv = os.path.join(results_dir, "accuracy_results.csv")
    if os.path.exists(accuracy_csv):
        accuracy_df = pd.read_csv(accuracy_csv)
        print("Loaded accuracy results from CSV")
    else:
        accuracy_df = evaluate_accuracy(search_media_func, queries)
        accuracy_df.to_csv(accuracy_csv, index=False)
        print("Evaluated accuracy and saved results to CSV")
    plot_accuracy_results(accuracy_df)

    # 3. Diversity Assessment
    print("\n3. Running Diversity Assessment...")
    diversity_csv = os.path.join(results_dir, "diversity_results.csv")
    coverage_csv = os.path.join(results_dir, "coverage_results.csv")
    if os.path.exists(diversity_csv) and os.path.exists(coverage_csv):
        diversity_df = pd.read_csv(diversity_csv)
        temp_df = pd.read_csv(coverage_csv)
        coverage_results = temp_df.set_index("metric")["value"].to_dict()
        print("Loaded diversity results from CSV")
    else:
        diversity_df, coverage_results = evaluate_diversity(search_media_func, queries)
        diversity_df.to_csv(diversity_csv, index=False)
        pd.DataFrame(list(coverage_results.items()), columns=["metric", "value"]).to_csv(coverage_csv, index=False)
        print("Evaluated diversity and saved results to CSV")
    plot_diversity_results(diversity_df, coverage_results)

    # 4. Robustness Evaluation
    print("\n5. Running Robustness Evaluation...")
    robustness_csv = os.path.join(results_dir, "robustness_results.csv")
    if os.path.exists(robustness_csv):
        robustness_df = pd.read_csv(robustness_csv)
        print("Loaded robustness results from CSV")
    else:
        robustness_df = evaluate_robustness(search_media_func, queries)
        robustness_df.to_csv(robustness_csv, index=False)
        print("Evaluated robustness and saved results to CSV")
    plot_robustness_results(robustness_df)

    # Create summary report.
    summary = {
        "Scalability": {
            "Avg Response Time (s)": scalability_df["execution_time"].mean(),
            "Max Response Time (s)": scalability_df["execution_time"].max(),
            "Avg Time per Query (s)": scalability_df["avg_time_per_query"].mean(),
            "Avg CPU Usage (%)": scalability_df["cpu_usage_percent"].mean()
        },
        "Accuracy": {
            "Avg Accuracy (Movies)": accuracy_df["movies_score"].mean(),
            "Avg Accuracy (Books)": accuracy_df["books_score"].mean(),
            "Avg Accuracy (Genres)": accuracy_df["genres_score"].mean()
        },
        "Diversity": {
            "Avg Genre Diversity (Movies)": diversity_df["movie_genre_diversity"].mean(),
            "Avg Genre Diversity (Books)": diversity_df["book_genre_diversity"].mean()
        },
        "Robustness": {
            "Noisy Queries": {
                "Avg Movie Count": robustness_df[robustness_df["query_type"] == "noisy"]["movie_count"].mean(),
                "Avg Book Count": robustness_df[robustness_df["query_type"] == "noisy"]["book_count"].mean(),
            },
            "Ambiguous Queries": {
                "Avg Movie Count": robustness_df[robustness_df["query_type"] == "ambiguous"]["movie_count"].mean(),
                "Avg Book Count": robustness_df[robustness_df["query_type"] == "ambiguous"]["book_count"].mean(),
            },
            "Edge Cases": {
                "Avg Movie Count": robustness_df[robustness_df["query_type"] == "edge"]["movie_count"].mean(),
                "Avg Book Count": robustness_df[robustness_df["query_type"] == "edge"]["book_count"].mean(),
            }
        }
    }

    print("\n===== SUMMARY REPORT =====")

    for section, metrics in summary.items():
        print(f"\n{section}:")
        if isinstance(metrics, dict):
            for key, value in metrics.items():
                # If the value is a dict (for the robustness section), iterate one level deeper.
                if isinstance(value, dict):
                    print(f"  {key}:")
                    for sub_key, sub_value in value.items():
                        print(f"    {sub_key}: {sub_value:.4f}")
                else:
                    print(f"  {key}: {value:.4f}")
        else:
            print(f"  {metrics}")

    create_summary_visualization(summary)

    print("\nEvaluation complete! All results saved to the 'results' directory.")
    return summary


def flatten_summary(summary, parent_key='', separator=': '):
    """
    Recursively flattens a nested dictionary. For example, a key in a nested dictionary
    like {'Robustness': {'Noisy Queries': {'Avg Movie Count': 5}}} will become:
    {"Robustness: Noisy Queries: Avg Movie Count": 5}
    """

    items = {}
    for key, value in summary.items():
        new_key = parent_key + separator + key if parent_key else key
        if isinstance(value, dict):
            items.update(flatten_summary(value, new_key, separator=separator))
        else:
            items[new_key] = value
    return items


def create_summary_visualization(summary):
    """Create a summary visualization with key metrics using a flattened summary."""

    flat_summary = flatten_summary(summary)
    summary_df = pd.DataFrame(list(flat_summary.items()), columns=["Metric", "Value"])

    plt.figure(figsize=(15, 10))
    plt.barh(summary_df["Metric"], summary_df["Value"])
    plt.xlabel("Value")
    plt.title("Summary of Key Metrics", fontsize=16)
    plt.grid(axis='x')
    plt.tight_layout()
    plt.savefig("images/summary_metrics.png", dpi=300, bbox_inches='tight')
    plt.show()


if __name__ == "__main__":
    from app import search_media
    run_all_experiments(search_media)
