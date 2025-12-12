# Cross-Domain Recommendation System

This project implements a cross-domain recommendation system that uses vector embeddings and large language model to provide recommendations across different domains (movies and books). The system uses Qdrant Cloud for vector storage, FastEmbed for generating embeddings and Ollama (Gemma3) for natural language query.

## End-to-End Setup and Running Guide

### 1. Clone the Repository
```bash
# Clone the repository
git clone https://github.gatech.edu/tbhat8/CrossDomainRecommendation.git
cd CrossDomainRecommendation

# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 2. Install Dependencies
```bash
# Install pipenv
pip install pipenv

# Install project dependencies
pipenv install

# Activate the virtual environment
pipenv shell
```

### 3. Set up Qdrant Cloud
1. Create an account at [Qdrant Cloud](https://cloud.qdrant.io/)
2. Create two collections:
   - One for movies
   - One for books
3. Note down your API keys and collection URLs

### 4. Install Ollama
- **Linux**:
  ```bash
  curl -fsSL https://ollama.com/install.sh | sh
  ```
- **Mac**: Download from [Ollama's website](https://ollama.com/download)
- **Windows**: Follow the installation instructions on [Ollama's website](https://ollama.com/download)

### 5. Pull Required Models
```bash
ollama pull gemma3
ollama run gemma3
```

### 6. Configure Qdrant Cloud Credentials
1. Open `flask/app.py` and update the Qdrant client configurations:
```python
qdrant_movies = QdrantClient("your-movies-collection-url",
                           api_key='your-movies-api-key')
qdrant_books = QdrantClient("your-books-collection-url",
                          api_key='your-books-api-key')
```

### 7. Data Preprocessing and Upload

#### Movie Data
1. Navigate to the preprocessing directory:
```bash
cd preprocessing
```

2. Run the Movies preprocessing notebook:
```bash
jupyter notebook Movies.ipynb
```
- Follow the notebook instructions to:
  - Load and clean the movie dataset
  - Generate embeddings
  - Upload data to Qdrant Cloud

#### Book Data
1. In the same preprocessing directory, run the Books preprocessing notebook:
```bash
jupyter notebook Books.ipynb
```
- Follow the notebook instructions to:
  - Load and clean the book dataset
  - Generate embeddings
  - Upload data to Qdrant Cloud

### 8. Start the Flask Application
```bash
# From the project root directory
cd flask
python app.py
```

The application will be available at `http://localhost:5000`

### 9. Using the Application
1. Open your web browser and navigate to `http://localhost:5000`
2. Enter your query in the search box (e.g., "Recommend me a thriller movie like Inception")
3. The system will:
   - Extract relevant genres and names using LLM
   - Search across movies and books using Qdrant Cloud
   - Provide recommendations with descriptions
   - Show an interactive visualization of related items
   - Allow filtering by genres and authors/cast

## Troubleshooting

### Common Issues and Solutions

1. **Qdrant Connection Issues**
   - Verify your API keys and URLs are correct
   - Check if your collections exist in Qdrant Cloud
   - Ensure your network allows connections to Qdrant Cloud

2. **Ollama Model Issues**
   - Verify Ollama is running: `ollama list`
   - Check if models are downloaded: `ollama list`
   - Restart Ollama if needed: `ollama serve`

3. **Data Upload Issues**
   - Check the CSV file format matches the expected structure
   - Verify embeddings are generated correctly
   - Check the logs for specific error messages

4. **Application Not Starting**
   - Ensure all dependencies are installed
   - Check if port 5000 is available
   - Verify the virtual environment is activated

## Project Structure

- `preprocessing/` - Data preprocessing scripts
  - `Movies.ipynb` - Movie data preprocessing
  - `Books.ipynb` - Book data preprocessing
  - `qdrant_upload.py` - Qdrant data upload utilities
- `flask/` - Web application and API
  - `app.py` - Main Flask application
  - `experiments.py` - Run experiments for different analysis
  - `templates/` - HTML templates
  - `results/` - Results generated csv
  - `lib/` - D3 files
  - `icons/` - Icons file
  - `images/` - Images generated as part of experiments

## Features

- Cross-domain recommendations between movies and books
- Vector-based similarity search using Qdrant Cloud
- Web interface for easy interaction
- Real-time recommendation generation
- Interactive visualization of recommendations
- Genre-based filtering
- Author/Cast-based filtering
- Concurrent processing for faster responses
- Error handling and fallback mechanisms

## Development

To contribute to the project:

1. Create a new branch for your feature
2. Make your changes
3. Submit a pull request
