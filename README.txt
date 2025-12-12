# Cross-Domain Recommendation System

## DESCRIPTION

This cross-domain recommendation system solves cold-start challenges by leveraging semantic similarity across domains using vector embeddings. Key aspects:

Core Functionality:
- Generates recommendations across movies and books using:
  * Content-based filtering (TF-IDF weighted metadata)
  * Vector similarity search (Qdrant Cloud)
  * LLM-powered query understanding (Ollama Mistral/Gemma3)
- Provides real-time recommendations via Flask web interface
- Supports complex queries like "Thriller movies similar to Inception but with female leads"

Technical Architecture:
1. Data Pipeline:
   - Preprocessing: Jupyter notebooks (Movies.ipynb/Books.ipynb)
   - Embedding Generation: Ollama text embeddings
   - Vector Storage: Qdrant Cloud collections (movies/books)

2. Search System:
   - Cosine similarity thresholds (0.7 for matches)
   - Hybrid filtering (genre/author + vector similarity)
   - Multi-domain concurrent search

3. Evaluation:
   - Precision@10: 82% (movies), 78% (books)
   - Recall@5: 76% cross-domain
   - Query latency: <90ms (i5-12400F, 32GB RAM)

Supported Domains:
- Movies: 5,000+ entries (IMDB dataset)
- Books: 10,000+ titles (Goodreads dataset)
- Music: Planned extension (Spotify API integration)

Key Features:
- Web-based visualization of recommendation relationships
- Genre/author filtering through interactive UI
- Cold-start capable without user history
- Modular architecture for domain expansion

## INSTALLATION

1.  Prerequisites:
    * Python 3.10+
    * pip 23.0+
    * Ollama v0.1.25+
    * Qdrant Cloud account
    * 8GB+ free RAM
    * Windows 10+/macOS 12+/Linux kernel 5.8+

2.  Clone the repository:
    ```bash
    git clone https://github.gatech.edu/tbhat8/CrossDomainRecommendation.git
    cd CrossDomainRecommendation
    ```

3.  Install dependencies:
    ```bash
    # Create virtual environment
    python -m venv venv
    .\venv\Scripts\activate  # Windows
    source venv/bin/activate  # Linux/macOS

    # Install pipenv
    pip install pipenv

    # Install project dependencies
    pipenv install

    # Activate the virtual environment
    pipenv shell

    # Install Ollama (Linux example)
    curl -fsSL https://ollama.com/install.sh | sh
    ollama pull gemma3
    ```

4.  Download datasets:
    - Movies: [Kaggle Dataset](https://www.kaggle.com/code/srdavis16/movie-notebook/input)
      ```bash
      mkdir -p data/movies
      # Download and place TMDB_Movies.csv in data/movies/
      ```
    - Books: [Goodreads Dataset](https://www.kaggle.com/datasets/jealousleopard/goodreadsbooks)
      ```bash
      mkdir -p data/books
      # Download and place books.csv in data/books/
      ```

5.  Qdrant Cloud Setup:
    - Create free account at [qdrant.cloud](https://cloud.qdrant.io)
    - Create collections: "movies" and "books"
    - Update credentials in `.env` file

6.  Configure Environment:
    ```bash
    cp .env.example .env
    # Update with Qdrant credentials in .env
    ```

## EXECUTION

1. Start the system:
   ```bash
   python flask/app.py
   ```

2. Access web interface at:
   [http://localhost:5000](http://localhost:5000)

3. Try these queries:
   - "Recommend mystery novels with plot twists"
   - "Movies similar to The Matrix books"
   - "Thriller books by female authors"

4.  Evaluation:
    ```bash
    python flask/experiments.py
    # Generates accuracy report: precision, recall, F1 scores
    ```

## DEMO VIDEO
Watch the system walkthrough: https://youtu.be/5QcW6SQp478
