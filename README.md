# Goodreads Book Recommender System

A comprehensive book recommendation system that provides personalized book suggestions using two different approaches: popularity-based filtering and content-based filtering.

## 🚀 Features

- **Popularity-Based Recommender**: Uses IMDB weighted rating formula to recommend the most popular books
- **Content-Based Recommender**: Uses TF-IDF vectorization on author data with cosine similarity to find similar books
- **Data Preprocessing**: Handles missing values and cleans the dataset
- **Error Handling**: Provides helpful suggestions when books are not found
- **Detailed Output**: Shows ratings, similarity scores, and book metadata

## 📊 Dataset

This project uses the **Goodreads Books Dataset** which contains:
- **50,000+** books from Goodreads
- Book metadata including titles, authors, ratings, and review counts
- Rich feature set for building recommendation algorithms

### Dataset Columns:
- `bookID`: Unique identifier for each book
- `title`: Book title
- `authors`: Book author(s)
- `average_rating`: Average user rating (1-5 scale)
- `isbn` & `isbn13`: Book ISBN numbers
- `language_code`: Book language
- `num_pages`: Number of pages
- `ratings_count`: Total number of ratings
- `text_reviews_count`: Number of text reviews

## 🛠️ Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/goodreads-book-recommender.git
cd goodreads-book-recommender
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Download Dataset
1. Go to [Kaggle Goodreads Books Dataset](https://www.kaggle.com/jealousleopard/goodreadsbooks)
2. Download the dataset (you may need to create a free Kaggle account)
3. Extract the ZIP file
4. Rename the CSV file to `books.csv`
5. Place `books.csv` in the project root directory

### 4. Run the System
```bash
python book_recommender.py
```

## 💻 Usage

### Basic Usage
The system will automatically demonstrate both recommendation approaches:

```python
# Initialize the recommender system
recommender = BookRecommenderSystem('books.csv')

# Get popularity-based recommendations
popular_books = recommender.popularity_recommender(top_n=10)

# Get content-based recommendations for a specific book
similar_books = recommender.content_based_recommender("The Great Gatsby", top_n=10)
```

### Custom Recommendations
```python
# For a specific book you want recommendations for
book_title = "Harry Potter and the Philosopher's Stone"
recommendations = recommender.content_based_recommender(book_title, top_n=5)
```

## 🔧 Algorithm Details

### Popularity-Based Recommender
Uses the **IMDB Weighted Rating Formula**:
```
Weighted Rating = (v/(v+m) * R) + (m/(m+v) * C)
```
Where:
- `v` = number of ratings for the book
- `R` = average rating of the book
- `m` = minimum ratings required (75th percentile)
- `C` = mean rating across all books

### Content-Based Recommender
1. **TF-IDF Vectorization** on author names
2. **Cosine Similarity** calculation between all books
3. Returns books with highest similarity scores to the input book

## 📈 Sample Output

### Popularity-Based Recommendations
```
1. The Book Thief
   Author(s): Markus Zusak
   Average Rating: 4.37
   Ratings Count: 1,963,375
   Weighted Rating: 4.369

2. The Fault in Our Stars
   Author(s): John Green
   Average Rating: 4.19
   Ratings Count: 2,346,404
   Weighted Rating: 4.189
```

### Content-Based Recommendations
```
CONTENT-BASED RECOMMENDATIONS FOR 'The Great Gatsby'

1. This Side of Paradise
   Author(s): F. Scott Fitzgerald
   Average Rating: 3.64
   Similarity Score: 1.0000

2. The Beautiful and Damned
   Author(s): F. Scott Fitzgerald
   Average Rating: 3.72
   Similarity Score: 1.0000
```

## 🎯 Project Requirements Met

✅ **Popularity-based Recommender**: Implemented using weighted ranking similar to IMDB  
✅ **Content-based Recommender**: Uses TF-IDF Vectorizer on author data  
✅ **Distance Matrix**: Cosine similarity for pairwise distance comparison  
✅ **Pandas DataFrame**: Dataset loaded and processed with Pandas  
✅ **Error Handling**: Robust error handling and user feedback  

## 🔍 Troubleshooting

### Common Issues:

1. **"File not found" error**:
   - Make sure `books.csv` is in the same directory as the Python script
   - Check that the file is named exactly `books.csv`

2. **"Book not found" error**:
   - The system will suggest similar book titles
   - Try using the exact title as it appears in the dataset

3. **Memory issues**:
   - The dataset is large (~50K books)
   - Make sure you have sufficient RAM (4GB+ recommended)

## 📝 Notes

- The dataset file (`books.csv`) is not included in this repository due to its large size (6MB+)
- Download it separately from the Kaggle link provided
- The system includes debug output to help understand the data and recommendations

## 🤝 Contributing

Feel free to fork this repository and submit pull requests for improvements!

## 📄 License

This project is for educational purposes. Dataset is provided by Kaggle under their terms of service.

---

**Built for the Recommender System Mini Project**  
*Demonstrating both popularity-based and content-based filtering techniques*