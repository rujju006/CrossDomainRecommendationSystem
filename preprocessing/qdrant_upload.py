"""
Qdrant Data Upload Script

This script provides functions to upload movie and book data to Qdrant Cloud collections.
Before using this script, ensure you have:
1. Created collections in Qdrant Cloud
2. Have your API keys and collection URLs ready
3. Have preprocessed your data with embeddings

Usage:
1. Import this module in your preprocessing notebooks
2. Call the appropriate upload function with your data
3. Monitor the upload progress in the console
"""

from qdrant_client import QdrantClient
from qdrant_client.http import models
from typing import List, Dict, Any
import numpy as np
from tqdm import tqdm
import logging
import pandas as pd
from fastembed import TextEmbedding

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize embedding model
embedding_model = TextEmbedding()

def process_book_data(book_df: pd.DataFrame) -> List[Dict[str, Any]]:
    """
    Process book data from DataFrame to prepare for Qdrant upload.
    
    Args:
        book_df: DataFrame containing book data
        
    Returns:
        List of dictionaries with processed book data
    """
    processed_books = []
    
    for _, row in tqdm(book_df.iterrows(), total=len(book_df), desc="Processing books"):
        # Generate embedding for the book description
        description = row.get('description', '')
        embedding = list(embedding_model.embed(description))[0]
        
        # Process genres (assuming they're stored as a string with commas)
        genres = row.get('genres', '')
        if isinstance(genres, str):
            genres = [g.strip() for g in genres.split(',')]
        
        # Create book data dictionary
        book_data = {
            "title": row.get('title', ''),
            "genres": genres,
            "author": row.get('author', ''),
            "description": description,
            "publisher": row.get('publisher', ''),
            "publication_date": row.get('publication_date', ''),
            "rating": row.get('rating', 0.0),
            "embedding": embedding
        }
        processed_books.append(book_data)
    
    return processed_books

def upload_movies_to_qdrant(
    movies_data: List[Dict[str, Any]],
    collection_name: str,
    url: str,
    api_key: str,
    batch_size: int = 100
) -> None:
    """
    Upload movie data to Qdrant Cloud collection.
    
    Args:
        movies_data: List of dictionaries containing movie data
        collection_name: Name of the Qdrant collection
        url: Qdrant Cloud URL
        api_key: Qdrant Cloud API key
        batch_size: Number of items to upload in each batch
    """
    try:
        # Initialize Qdrant client
        client = QdrantClient(url=url, api_key=api_key)
        
        # Create collection if it doesn't exist
        collections = client.get_collections().collections
        collection_names = [collection.name for collection in collections]
        
        if collection_name not in collection_names:
            client.create_collection(
                collection_name=collection_name,
                vectors_config=models.VectorParams(
                    size=384,  # Adjust based on your embedding size
                    distance=models.Distance.COSINE
                )
            )
            logger.info(f"Created collection: {collection_name}")
        
        # Prepare data for upload
        points = []
        for movie in tqdm(movies_data, desc="Preparing movie data"):
            point = models.PointStruct(
                id=movie.get("id", hash(movie["title"])),  # Use title hash as ID if no ID provided
                vector=movie["embedding"],  # Ensure this is a list of floats
                payload={
                    "title": movie["title"],
                    "genres": movie["genres"],
                    "cast": movie["cast"],
                    "description": movie["description"],
                    "year": movie.get("year"),
                    "rating": movie.get("rating")
                }
            )
            points.append(point)
            
            # Upload in batches
            if len(points) >= batch_size:
                client.upsert(
                    collection_name=collection_name,
                    points=points
                )
                points = []
        
        # Upload remaining points
        if points:
            client.upsert(
                collection_name=collection_name,
                points=points
            )
        
        logger.info(f"Successfully uploaded {len(movies_data)} movies to {collection_name}")
        
    except Exception as e:
        logger.error(f"Error uploading movies: {str(e)}")
        raise

def upload_books_to_qdrant(
    books_data: List[Dict[str, Any]],
    collection_name: str,
    url: str,
    api_key: str,
    batch_size: int = 100
) -> None:
    """
    Upload book data to Qdrant Cloud collection.
    
    Args:
        books_data: List of dictionaries containing book data
        collection_name: Name of the Qdrant collection
        url: Qdrant Cloud URL
        api_key: Qdrant Cloud API key
        batch_size: Number of items to upload in each batch
    """
    try:
        # Initialize Qdrant client
        client = QdrantClient(url=url, api_key=api_key)
        
        # Create collection if it doesn't exist
        collections = client.get_collections().collections
        collection_names = [collection.name for collection in collections]
        
        if collection_name not in collection_names:
            client.create_collection(
                collection_name=collection_name,
                vectors_config=models.VectorParams(
                    size=384,  # Adjust based on your embedding size
                    distance=models.Distance.COSINE
                )
            )
            logger.info(f"Created collection: {collection_name}")
        
        # Prepare data for upload
        points = []
        for book in tqdm(books_data, desc="Preparing book data"):
            point = models.PointStruct(
                id=book.get("id", hash(book["title"])),  # Use title hash as ID if no ID provided
                vector=book["embedding"],  # Ensure this is a list of floats
                payload={
                    "title": book["title"],
                    "genres": book["genres"],
                    "author": book["author"],
                    "description": book["description"],
                    "publisher": book.get("publisher"),
                    "publication_date": book.get("publication_date"),
                    "rating": book.get("rating")
                }
            )
            points.append(point)
            
            # Upload in batches
            if len(points) >= batch_size:
                client.upsert(
                    collection_name=collection_name,
                    points=points
                )
                points = []
        
        # Upload remaining points
        if points:
            client.upsert(
                collection_name=collection_name,
                points=points
            )
        
        logger.info(f"Successfully uploaded {len(books_data)} books to {collection_name}")
        
    except Exception as e:
        logger.error(f"Error uploading books: {str(e)}")
        raise

def upload_books_dataset(
    csv_path: str,
    collection_name: str,
    url: str,
    api_key: str,
    batch_size: int = 100
) -> None:
    """
    Upload books dataset from CSV file to Qdrant Cloud.
    
    Args:
        csv_path: Path to the CSV file containing book data
        collection_name: Name of the Qdrant collection
        url: Qdrant Cloud URL
        api_key: Qdrant Cloud API key
        batch_size: Number of items to upload in each batch
    """
    try:
        # Read the CSV file
        logger.info(f"Reading book data from {csv_path}")
        book_df = pd.read_csv(csv_path)
        
        # Process the data
        processed_books = process_book_data(book_df)
        
        # Upload to Qdrant
        upload_books_to_qdrant(
            books_data=processed_books,
            collection_name=collection_name,
            url=url,
            api_key=api_key,
            batch_size=batch_size
        )
        
    except Exception as e:
        logger.error(f"Error processing books dataset: {str(e)}")
        raise

# Example usage:
if __name__ == "__main__":
    # Example data structure
    example_movie = {
        "title": "Example Movie",
        "genres": ["Action", "Adventure"],
        "cast": ["Actor 1", "Actor 2"],
        "description": "Movie description",
        "embedding": [0.1] * 384  # Replace with actual embedding
    }
    
    example_book = {
        "title": "Example Book",
        "genres": ["Fiction", "Mystery"],
        "author": "Author Name",
        "description": "Book description",
        "embedding": [0.1] * 384  # Replace with actual embedding
    }
    
    # Replace with your actual Qdrant Cloud credentials
    MOVIES_URL = "your-movies-collection-url"
    MOVIES_API_KEY = "your-movies-api-key"
    BOOKS_URL = "your-books-collection-url"
    BOOKS_API_KEY = "your-books-api-key"
    
    # Example upload calls
    # upload_movies_to_qdrant([example_movie], "movies", MOVIES_URL, MOVIES_API_KEY)
    # upload_books_to_qdrant([example_book], "books", BOOKS_URL, BOOKS_API_KEY)
    
    # Example dataset upload
    # upload_books_dataset(
    #     csv_path="books_dataset/books.csv",
    #     collection_name="books",
    #     url=BOOKS_URL,
    #     api_key=BOOKS_API_KEY
    # ) 