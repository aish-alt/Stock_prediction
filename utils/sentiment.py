from newsapi import NewsApiClient
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

newsapi = NewsApiClient(api_key="YOUR_API_KEY")
analyzer = SentimentIntensityAnalyzer()

def get_news_sentiment(query="stock market"):
    articles = newsapi.get_everything(q=query, language='en', page_size=10)
    
    scores = []
    for article in articles['articles']:
        text = article['title']
        score = analyzer.polarity_scores(text)['compound']
        scores.append(score)

    return sum(scores)/len(scores) if scores else 0