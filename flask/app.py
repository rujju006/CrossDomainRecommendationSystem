import json
import ast
import re
from functools import lru_cache
from typing import List, Any, Dict
from fastembed import TextEmbedding
from qdrant_client import QdrantClient
from langchain_ollama import ChatOllama
from langchain_core.messages import AIMessage
from langchain_core.prompts import PromptTemplate
from flask import Flask, request, jsonify, render_template, send_from_directory
from qdrant_client.models import Filter, FieldCondition, MatchValue
import numpy as np
from pprint import pprint
from concurrent.futures import ThreadPoolExecutor

app = Flask(__name__, static_folder='.', static_url_path='')
llm = ChatOllama(model="gemma3", temperature=0)
embedding_model = TextEmbedding()
qdrant_movies = QdrantClient("https://944bf045-b160-440d-879a-64d021148378.us-east4-0.gcp.cloud.qdrant.io:6333",
                             api_key='eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.TyfPdLmmo_ckedWs86VK4LWXBEitar8y9HUG1eVZzG0')
qdrant_books = QdrantClient("https://621f36b7-6689-4372-8a7f-eb91b2a9bdd2.us-east4-0.gcp.cloud.qdrant.io:6333",
                            api_key='eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.fQ6kx9z0IyGkv_D2DD4hpELYyBy3Y2JPPqKvIBR3k6c')

@lru_cache(maxsize=128)
def get_genre_embedding(genre: str) -> List[float]:
    return list(list(embedding_model.embed(genre))[0])


def safe_json_loads(response: str) -> List[Any]:
    """
    Attempt to parse a JSON response and return a list.
    If parsing fails, try to recover by removing markdown formatting
    (e.g. triple backticks and an optional "json" tag) and using a fallback heuristic.
    """
    # Try to remove markdown formatting if present
    if "```" in response:
        # Remove markdown block from the entire string if possible
        response = re.sub(r"^(\[)?\s*```(?:json)?\s*\n", "", response)
        response = re.sub(r"\n```(\])?\s*$", "", response)

    try:
        result = json.loads(response)
        if isinstance(result, list):
            return result
        else:
            return []
    except Exception:
        # Try to see if the response is a Python literal (e.g. a list containing a markdown string)
        try:
            literal = ast.literal_eval(response)
            if isinstance(literal, list):
                # If the list contains a single string with markdown, extract the inner JSON
                if len(literal) == 1 and isinstance(literal[0], str) and "```" in literal[0]:
                    content = re.sub(r"^```(?:json)?\s*\n", "", literal[0])
                    content = re.sub(r"\n```$", "", content)
                    result = json.loads(content)
                    if isinstance(result, list):
                        return result
                    else:
                        return []
                else:
                    return literal
            else:
                return []
        except Exception:
            # Fallback: try to manually extract items
            try:
                cleaned = response.strip().lstrip('[').rstrip(']')
                items = [item.strip().strip('"').strip("'") for item in cleaned.split(',') if item.strip()]
                return items
            except Exception:
                return []


def extract_movies(query: str, llm: ChatOllama) -> List[str]:
    """
    Uses the LLM to extract any movie names from the query.
    Returns a list of names (or an empty list if none are found).
    Designed to work well with small Ollama models by using concise prompts.
    """
    # Check if the user query contains any cast name
    prompt_template = PromptTemplate.from_template(
        "Extract any movie names from the following query if present. "
        "Return the names as a JSON list (e.g., [\"Name1\", \"Name2\"]). If none, return [].\n"
        "Query: {query}\n"
        "Please be concise.")

    prompt = prompt_template.invoke({"query": query})
    try:
        ai_msg: AIMessage = llm.invoke(prompt.to_messages())
        title = safe_json_loads(ai_msg.content)
    except Exception as e:
        title = []
    return title


def extract_books(query: str, llm: ChatOllama) -> List[str]:
    """
    Uses the LLM to extract any book names from the query.
    Returns a list of names (or an empty list if none are found).
    Designed to work well with small Ollama models by using concise prompts.
    """
    # Check if the user query contains any cast name
    prompt_template = PromptTemplate.from_template(
        "Extract any book names from the following query if present. "
        "Return the names as a JSON list (e.g., [\"Name1\", \"Name2\"]). If none, return [].\n"
        "Query: {query}\n"
        "Please be concise.")

    prompt = prompt_template.invoke({"query": query})
    try:
        ai_msg: AIMessage = llm.invoke(prompt.to_messages())
        title = safe_json_loads(ai_msg.content)
    except Exception as e:
        title = []
    return title


def extract_names(query: str, llm: ChatOllama) -> List[str]:
    """
    Uses the LLM to extract any author or cast names from the query.
    Returns a list of names (or an empty list if none are found).
    Designed to work well with small Ollama models by using concise prompts.
    """
    # Check if the user query contains any cast name
    prompt_template = PromptTemplate.from_template(
        "Extract any author or cast names from the following query if present. "
        "Return the names as a JSON list (e.g., [\"Name1\", \"Name2\"]). If none, return [].\n"
        "Query: {query}\n"
        "Please be concise.")

    prompt = prompt_template.invoke({"query": query})
    try:
        ai_msg: AIMessage = llm.invoke(prompt.to_messages())
        names = safe_json_loads(ai_msg.content)
    except Exception as e:
        names = []
    return names


def extract_genres(query: str, llm: ChatOllama) -> List[str]:
    """
    Uses the LLM to extract the most relevant genres from the query.
    Returns a list of genres (or an empty list if none are found).
    """
    # Check if the user query contains any genres
    prompt_template = PromptTemplate.from_template(
        "Based on the following query, list the most relevant genres that captures the query intent, find in detail (for movies and books) "
        "Return the genres as a JSON list (e.g., [\"Action\", \"Comedy\"]). If none, return [].\n"
        "Query: {query}\n"
        "Please be concise.")

    prompt = prompt_template.invoke({"query": query})
    try:
        ai_msg: AIMessage = llm.invoke(prompt.to_messages())
        genres = safe_json_loads(ai_msg.content)
    except Exception as e:
        genres = []
    return genres


def cosine_similarity(vec1, vec2):
    dot_product = np.dot(vec1, vec2)
    norm_vec1 = np.linalg.norm(vec1)
    norm_vec2 = np.linalg.norm(vec2)
    if norm_vec1 == 0 or norm_vec2 == 0:
        return 0
    return dot_product / (norm_vec1 * norm_vec2)


def filter_by_genres(results: List[Any], genres: List[str]) -> List[Any]:
    """
    Filters a list of documents based on overlapping genres found in their metadata.
    Expects each document to have a 'metadata' attribute (a dict) with a "genres" key.
    """
    similarity_threshold: float = 0.6
    filtered = []
    if results and results.points:
        query_genre_embeddings = [get_genre_embedding(genre) for genre in genres]

        for hit in results.points or []:
            try:
                metadata = hit.payload or {}
                res_genres = metadata.get("genres") or []

                if len(res_genres) == 0:
                    continue

                if isinstance(res_genres, str):
                    res_genres = [res_genres]


                for query_embedding in query_genre_embeddings:
                    for res_genre in res_genres:
                        res_embedding = get_genre_embedding(res_genre)
                        similarity = cosine_similarity(query_embedding, res_embedding)
                        if similarity >= similarity_threshold:
                            filtered.append(hit)
                            break
                    if hit in filtered:
                        break

            except Exception as e:
                print(f"Error filtering by genre embeddings: {e}")
                pass
    return filtered


def search_media(query: str) -> Dict[str, List[Any]]:
    """
    Given a query string, this method:
      1. Validates the query.
      2. Uses Ollama (via LangChain) to extract any mentioned author/cast names.
      3. Uses Ollama to determine the most relevant genres.
      4. Performs a vector search on the description fields of movies and books stored in Qdrant,
         applying filters for names (if any).
      5. Filters the search results by the extracted genres.
      6. Returns the results as a dictionary: {"movies": [...], "books": [...]}.

    This enhanced version includes error handling and fallback mechanisms to support small Ollama models.
    """
    if not query or not query.strip():
        return {"movies": [], "books": []}

    # Extract names and genres.
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {
            "filter_movies": executor.submit(extract_movies, query, llm),
            "filter_books": executor.submit(extract_books, query, llm),
            "filter_names": executor.submit(extract_names, query, llm),
            "related_genres": executor.submit(extract_genres, query, llm),
        }

    # Wait for all futures to complete and extract results
    results = {key: future.result() for key, future in futures.items()}
    filter_movies = results["filter_movies"]
    filter_books = results["filter_books"]
    filter_names = results["filter_names"]
    related_genres = results["related_genres"]

    # Filter by extracted movie titles
    movie_filter_conditions = []
    if filter_movies and len(filter_movies) > 0:
        try:
            movie_filter_conditions.extend([
                FieldCondition(
                    key="movie",
                    match=MatchValue(value=title)
                )
                for title in filter_movies
            ])
        except Exception as e:
            movie_filter_conditions = None

    # Filter by extracted book titles
    book_filter_conditions = []
    if filter_books and len(filter_books) > 0:
        try:
            book_filter_conditions.extend([
                FieldCondition(
                    key="book",
                    match=MatchValue(value=title)
                )
                for title in filter_books
            ])
        except Exception as e:
            book_filter_conditions = None

    # Build filter dictionaries if names were extracted.
    movie_name_filter_conditions = None
    book_name_filter_conditions = None
    if filter_names and len(filter_names) > 0:
        try:
            movie_name_filter_conditions = Filter(
                should=[
                    FieldCondition(
                        key="cast",
                        match=MatchValue(value=name)
                    )
                    for name in filter_names
                ]
            )
            book_name_filter_conditions = Filter(
                should=[
                    FieldCondition(
                        key="author",
                        match=MatchValue(value=name)
                    )
                    for name in filter_names
                ]
            )
        except Exception as e:
            movie_name_filter_conditions = None
            book_name_filter_conditions = None

    # Combine all movie filter conditions
    all_movie_conditions = []
    # Condition for movies with exact extracted titles
    if movie_filter_conditions:
        all_movie_conditions.extend(movie_filter_conditions)
    # Condition for movies starring or directed by extracted names (OR condition)
    if movie_name_filter_conditions:
        all_movie_conditions.append(Filter(should=movie_name_filter_conditions))

    movies_filter = None
    if all_movie_conditions:
        movies_filter = Filter(should=all_movie_conditions)

    # Combine all book filter conditions
    all_book_conditions = []
    # Condition for books with exact extracted titles
    if book_filter_conditions:
        all_book_conditions.extend(book_filter_conditions)
    # Condition for books by extracted authors (OR condition)
    if book_name_filter_conditions:
        all_book_conditions.append(Filter(should=book_name_filter_conditions))

    books_filter = None
    if all_book_conditions:
        books_filter = Filter(should=all_book_conditions)

    # Perform vector similarity searches with robust exception handling.
    movies_query_vector = list(embedding_model.embed(query))
    movies_results = None
    try:
        if movies_filter:
            movies_results = qdrant_movies.query_points(collection_name="movies", query=movies_query_vector[0],
                                                        query_filter=movies_filter, limit=50)
        else:
            movies_results = qdrant_movies.query_points(collection_name="movies", query=movies_query_vector[0],
                                                        limit=50)
    except Exception as e:
        print(f"Error querying movies: {e}")
        movies_results = None

    if movies_results and not movies_results.points:
        try:
            movies_results = qdrant_movies.query_points(
                collection_name="movies",
                query=movies_query_vector[0],
                limit=50
            )
        except Exception as e:
            print(f"Error during fallback movie query: {e}")
            movies_results = None

    book_query_vector = list(embedding_model.embed(query))
    books_results = None
    try:
        if books_filter:
            books_results = qdrant_books.query_points(collection_name="books", query=book_query_vector[0], limit=50,
                                                     query_filter=books_filter)
        else:
            books_results = qdrant_books.query_points(collection_name="books", query=book_query_vector[0], limit=50)
    except Exception as e:
        print(f"Error querying books: {e}")
        books_results = None
    if not books_results or not books_results.points or len(books_results.points) == 0:
        books_results = qdrant_books.query_points(collection_name="books", query=book_query_vector[0], limit=50)

    if books_results and not books_results.points:
        try:
            books_results = qdrant_movies.query_points(
                collection_name="books",
                query=book_query_vector[0],
                limit=50
            )
        except Exception as e:
            print(f"Error during fallback movie query: {e}")
            books_results = None

    filtered_movies = None
    filtered_books = None
    # Filter the results by genres if any were extracted.
    if related_genres and len(related_genres) > 0:
        if movies_results:
            filtered_movies = filter_by_genres(movies_results, related_genres)
        if books_results:
            filtered_books = filter_by_genres(books_results, related_genres)
    else:
        # If no genres were extracted, return the raw search results
        filtered_movies = movies_results.points if movies_results else []
        filtered_books = books_results.points if books_results else []

    return {"filter_movies": filter_movies, "filter_books": filter_books, "filter_names": filter_names, "related_genres": related_genres, "movies": filtered_movies, "books": filtered_books}

@app.route('/')
def index():
    return render_template('index.html')  # Render the chatbot interface.


@app.route('/chat', methods=['POST'])
def chat():
    user_message = request.json.get('message')
    if not user_message:
        return jsonify({"error": "No message provided"}), 400

    try:
        # Then, search for relevant movies and books
        search_results = search_media(user_message)
        filter_movies = search_results.get("filter_movies", [])
        filter_books = search_results.get("filter_books", [])
        filter_names = search_results.get("filter_names", [])
        related_genres = search_results.get("related_genres", [])
        movies = search_results.get("movies", [])
        books = search_results.get("books", [])

        # Format the search results to include in the response
        formatted_movies = []
        for hit in movies:
            payload = hit.payload or {}
            formatted_movies.append(
                f"Title: {payload.get('title', 'N/A')}, Genres: {payload.get('genres', 'N/A')}, Cast: {payload.get('cast', 'N/A')}, Description: {payload.get('description', 'N/A')[:100]}...")

        formatted_books = []
        for hit in books:
            payload = hit.payload or {}
            formatted_books.append(
                f"Title: {payload.get('title', 'N/A')}, Genres: {payload.get('genres', 'N/A')}, Author: {payload.get('author', 'N/A')}, Description: {payload.get('description', 'N/A')[:100]}...")

        response_data = {
            "filter_movies": filter_movies,
            "filter_books": filter_books,
            "filters_names": filter_names,
            "genres": related_genres,
            "movie_recommendations": formatted_movies[:3],  # Limit to a few recommendations
            "book_recommendations": formatted_books[:3]  # Limit to a few recommendations
        }

        return jsonify({"response": response_data})

    except Exception as e:

        print(f"Error with Ollama LLM: {e}")
        return jsonify({"error": "Failed to get response from chatbot."}), 500


@app.route('/book_movie.csv')
def serve_csv():
    try:
        return send_from_directory('.', 'book_movie.csv')
    except FileNotFoundError:
        return "Error: book_movie.csv not found", 404


def run_tests():
    test_cases = [
        ("Recommend some thriller novels by Dan Brown", "thriller, Dan Brown"),
        ("Movies like Interstellar or Inception", "Inception, Interstellar"),
        ("Sci-fi books and movies with time travel elements", "sci-fi, time travel"),
        ("Anything by Agatha Christie?", "Agatha Christie"),
        ("Comedy films starring Jim Carrey", "comedy, Jim Carrey"),
        ("Books similar to The Alchemist", "The Alchemist"),
        ("I want something romantic and light-hearted to watch", "romantic, light-hearted"),
        ("I'm in the mood for an intense crime thriller", "crime thriller"),
        ("Just finished reading Sapiens, now what?", "Sapiens, similar nonfiction"),
        ("Looking for a feel-good weekend watch with family", "family, feel-good"),
        ("Show me something inspirational based on true stories", "true story, inspirational"),
        ("Suggest a movie for a long flight — engaging but not too heavy", "engaging, not heavy"),
        ("Any good horror flicks from the 90s?", "horror, 1990s"),
        ("Animated films by Pixar", "Pixar, animated"),
        ("Books about Indian mythology", "Indian mythology"),
        ("Give me a documentary about climate change", "documentary, climate change"),
        ("Best biopics to watch", "biopics"),
        ("Tell me something by Stephen King", "Stephen King"),
        ("My kid loves animals — any good movies for them?", "kids, animals"),
        ("I’m feeling nostalgic — something from my childhood maybe?", "nostalgic, childhood"),
    ]

    for i, (query, expected_keywords) in enumerate(test_cases, 1):
        print(f"\n=== Test Case #{i} ===")
        print(f"Query: {query}")
        result = search_media(query)

        # Display extracted filters and recommendations
        print("Extracted Filters:")
        print(f"  - Movies: {result.get('filter_movies', [])}")
        print(f"  - Books: {result.get('filter_books', [])}")
        print(f"  - Names: {result.get('filter_names', [])}")
        print(f"  - Genres: {result.get('related_genres', [])}")

        # Show sample recommendations
        print("\nTop Movie Recommendations:")
        if len(result.get("movies", [])) > 2:
            for hit in result.get("movies", [])[:2]:
                pprint(hit.payload)

        if len(result.get("books", [])) > 2:
            print("\nTop Book Recommendations:")
            for hit in result.get("books", [])[:2]:
                pprint(hit.payload)

        # Simple test assertions
        has_recommendations = result.get("movies") or result.get("books")
        assert has_recommendations, f"Test case #{i} failed: No recommendations found."

    print("\n✅ All test cases ran successfully.")

if __name__ == '__main__':
    # run_tests()
    app.run(debug=True)

