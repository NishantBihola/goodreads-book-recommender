import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import warnings
warnings.filterwarnings('ignore')

class BookRecommenderSystem:
    def __init__(self, data_path='books.csv'):
        """Initialize the recommender system with the dataset."""
        self.df = None
        self.tfidf_matrix = None
        self.cosine_sim = None
        self.indices = None
        self.load_data(data_path)
        
    def load_data(self, data_path):
        """Load and preprocess the Goodreads books dataset."""
        try:
            print("Loading dataset...")
            self.df = pd.read_csv(data_path)
            print(f"Dataset loaded successfully! Shape: {self.df.shape}")
            
            # Display basic info about the dataset
            print("\nDataset Info:")
            print(f"Columns: {list(self.df.columns)}")
            print(f"Total books: {len(self.df)}")
            
            # Data preprocessing
            self.preprocess_data()
            
        except FileNotFoundError:
            print(f"Error: File '{data_path}' not found.")
            print("Please download the dataset from: https://www.kaggle.com/jealousleopard/goodreadsbooks")
            return None
    
    def preprocess_data(self):
        """Clean and preprocess the data."""
        print("Preprocessing data...")
        
        # Fill missing values
        self.df['title'] = self.df['title'].fillna('')
        self.df['authors'] = self.df['authors'].fillna('')
        self.df['average_rating'] = pd.to_numeric(self.df['average_rating'], errors='coerce').fillna(0)
        self.df['ratings_count'] = pd.to_numeric(self.df['ratings_count'], errors='coerce').fillna(0)
        
        # Remove books with no title or author
        self.df = self.df[(self.df['title'] != '') & (self.df['authors'] != '')]
        
        # Create indices for content-based filtering
        self.indices = pd.Series(self.df.index, index=self.df['title']).drop_duplicates()
        
        print("Data preprocessing completed!")
    
    def calculate_weighted_rating(self, v, R, m, C):
        """Calculate weighted rating using IMDB formula."""
        return (v/(v+m) * R) + (m/(m+v) * C)
    
    def popularity_recommender(self, top_n=10):
        """
        Popularity-based Recommender using weighted rating (IMDB formula).
        
        Parameters:
        top_n (int): Number of recommendations to return
        
        Returns:
        DataFrame: Top N books based on weighted rating
        """
        print(f"Generating top {top_n} popularity-based recommendations...")
        
        # Calculate the minimum number of ratings required (75th percentile)
        m = self.df['ratings_count'].quantile(0.75)
        
        # Calculate the mean rating across all books
        C = self.df['average_rating'].mean()
        
        # Filter books with ratings count >= m
        qualified_books = self.df[self.df['ratings_count'] >= m].copy()
        
        # Calculate weighted rating for each book
        qualified_books['weighted_rating'] = qualified_books.apply(
            lambda x: self.calculate_weighted_rating(
                x['ratings_count'], 
                x['average_rating'], 
                m, 
                C
            ), axis=1
        )
        
        # Sort by weighted rating and get top N
        top_books = qualified_books.sort_values('weighted_rating', ascending=False).head(top_n)
        
        print("\n" + "="*80)
        print("POPULARITY-BASED RECOMMENDATIONS")
        print("="*80)
        
        for i, (idx, book) in enumerate(top_books.iterrows(), 1):
            print(f"{i:2d}. {book['title']}")
            print(f"    Author(s): {book['authors']}")
            print(f"    Average Rating: {book['average_rating']:.2f}")
            print(f"    Ratings Count: {book['ratings_count']:,}")
            print(f"    Weighted Rating: {book['weighted_rating']:.3f}")
            print("-" * 60)
        
        return top_books[['title', 'authors', 'average_rating', 'ratings_count', 'weighted_rating']]
    
    def prepare_content_features(self):
        """Prepare TF-IDF matrix for content-based filtering."""
        if self.tfidf_matrix is None:
            print("Preparing TF-IDF matrix for content-based filtering...")
            
            # Use authors as the content feature
            # Clean author names and handle multiple authors
            self.df['authors_clean'] = self.df['authors'].str.replace(r'[^\w\s]', '', regex=True)
            
            # Create TF-IDF Vectorizer
            tfidf = TfidfVectorizer(
                stop_words='english',
                max_features=5000,
                ngram_range=(1, 2),
                min_df=2
            )
            
            # Fit and transform the authors data
            self.tfidf_matrix = tfidf.fit_transform(self.df['authors_clean'])
            
            # Calculate cosine similarity matrix
            self.cosine_sim = cosine_similarity(self.tfidf_matrix, self.tfidf_matrix)
            
            print("TF-IDF matrix and cosine similarity matrix prepared!")
    
    def content_based_recommender(self, title, top_n=10):
        """
        Content-based Recommender using TF-IDF on authors and cosine similarity.
        
        Parameters:
        title (str): Title of the book to get recommendations for
        top_n (int): Number of recommendations to return
        
        Returns:
        DataFrame: Top N similar books
        """
        # Prepare content features if not already done
        self.prepare_content_features()
        
        # Check if title exists
        if title not in self.indices:
            print(f"Book '{title}' not found in dataset.")
            print("\nSuggested titles (showing first 10 matches):")
            
            # Find similar titles
            similar_titles = self.df[self.df['title'].str.contains(title, case=False, na=False)]['title'].unique()
            for i, similar_title in enumerate(similar_titles[:10], 1):
                print(f"{i:2d}. {similar_title}")
            
            return pd.DataFrame()
        
        print(f"Generating content-based recommendations for '{title}'...")
        
        # Get the index of the book
        idx = self.indices[title]
        
        # Get similarity scores for all books
        sim_scores = list(enumerate(self.cosine_sim[idx]))
        
        # Sort books based on similarity scores
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        
        # Get top N similar books (excluding the input book itself)
        sim_scores = sim_scores[1:top_n+1]
        
        # Get book indices
        book_indices = [i[0] for i in sim_scores]
        
        # Get the recommended books
        recommendations = self.df.iloc[book_indices].copy()
        recommendations['similarity_score'] = [score[1] for score in sim_scores]
        
        print("\n" + "="*80)
        print(f"CONTENT-BASED RECOMMENDATIONS FOR '{title}'")
        print("="*80)
        
        input_book = self.df.iloc[idx]
        print(f"Input Book Author(s): {input_book['authors']}")
        print(f"Input Book Rating: {input_book['average_rating']}")
        print("-" * 80)
        
        for i, (idx, book) in enumerate(recommendations.iterrows(), 1):
            print(f"{i:2d}. {book['title']}")
            print(f"    Author(s): {book['authors']}")
            print(f"    Average Rating: {book['average_rating']:.2f}")
            print(f"    Ratings Count: {book['ratings_count']:,}")
            print(f"    Similarity Score: {book['similarity_score']:.4f}")
            print("-" * 60)
        
        return recommendations[['title', 'authors', 'average_rating', 'ratings_count', 'similarity_score']]
    
    def get_random_books(self, n=5):
        """Get random book titles for testing content-based recommendations."""
        popular_books = self.df[self.df['ratings_count'] > self.df['ratings_count'].quantile(0.8)]
        random_books = popular_books.sample(n=min(n, len(popular_books)))
        
        print(f"\nRandom popular books for testing (you can use these titles):")
        for i, (idx, book) in enumerate(random_books.iterrows(), 1):
            print(f"{i}. {book['title']}")
        
        return random_books['title'].tolist()

def main():
    """Main function to demonstrate both recommendation systems."""
    print("="*80)
    print("GOODREADS BOOK RECOMMENDER SYSTEM")
    print("="*80)
    
    # Initialize the recommender system
    recommender = BookRecommenderSystem('books.csv')
    
    if recommender.df is None:
        return
    
    print(f"\nDataset loaded with {len(recommender.df)} books")
    
    # 1. POPULARITY-BASED RECOMMENDATIONS
    print("\n" + "="*80)
    print("PART 1: POPULARITY-BASED RECOMMENDER")
    print("="*80)
    
    popularity_recommendations = recommender.popularity_recommender(top_n=10)
    
    # 2. CONTENT-BASED RECOMMENDATIONS
    print("\n" + "="*80)
    print("PART 2: CONTENT-BASED RECOMMENDER")
    print("="*80)
    
    # Get some random books for demonstration
    random_titles = recommender.get_random_books(5)
    
    # Try content-based recommendations with the first random book
    if random_titles:
        test_title = random_titles[0]
        content_recommendations = recommender.content_based_recommender(test_title, top_n=10)
    
    # Additional testing with common book titles
    test_books = [
        "The Great Gatsby",
        "To Kill a Mockingbird", 
        "Harry Potter and the Philosopher's Stone",
        "The Catcher in the Rye",
        "1984"
    ]
    
    print("\nTesting content-based recommender with common book titles:")
    for test_book in test_books:
        if test_book in recommender.indices:
            print(f"\n--- Testing with '{test_book}' ---")
            recommender.content_based_recommender(test_book, top_n=5)
            break
    
    print("\n" + "="*80)
    print("BOOK RECOMMENDER SYSTEM DEMONSTRATION COMPLETED!")
    print("="*80)
    
    return recommender

# Run the recommender system
if __name__ == "__main__":
    book_recommender = main()