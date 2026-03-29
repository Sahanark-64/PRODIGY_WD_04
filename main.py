import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from wordcloud import WordCloud

# Load dataset
df = pd.read_csv("data.csv")  # Change to your file name

# Check data
print(df.head())

# Initialize sentiment analyzer
analyzer = SentimentIntensityAnalyzer()

# Function to classify sentiment
def get_sentiment(text):
    score = analyzer.polarity_scores(str(text))['compound']
    if score >= 0.05:
        return "Positive"
    elif score <= -0.05:
        return "Negative"
    else:
        return "Neutral"

# Apply sentiment analysis
df['Sentiment'] = df['text'].apply(get_sentiment)

# -------------------------------
# 📊 1. Bar Chart (Sentiment Count)
# -------------------------------
plt.figure()
sns.countplot(data=df, x='Sentiment')
plt.title("Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Count")
plt.show()

# -------------------------------
# 📈 2. Line Chart (If timestamp exists)
# -------------------------------
if 'date' in df.columns:
    df['date'] = pd.to_datetime(df['date'])
    trend = df.groupby([df['date'].dt.date, 'Sentiment']).size().unstack()

    trend.plot()
    plt.title("Sentiment Trend Over Time")
    plt.xlabel("Date")
    plt.ylabel("Count")
    plt.show()

# -------------------------------
# 🧁 3. Pie Chart
# -------------------------------
sentiment_counts = df['Sentiment'].value_counts()

plt.figure()
plt.pie(sentiment_counts, labels=sentiment_counts.index, autopct='%1.1f%%')
plt.title("Sentiment Share")
plt.show()

# -------------------------------
# ☁️ 4. Word Cloud (Positive Only)
# -------------------------------
positive_text = " ".join(df[df['Sentiment'] == "Positive"]['text'])

wordcloud = WordCloud(width=800, height=400).generate(positive_text)

plt.figure()
plt.imshow(wordcloud)
plt.axis('off')
plt.title("Positive Sentiment Word Cloud")
plt.show()

# Save results
df.to_csv("output_with_sentiment.csv", index=False)

print("✅ Analysis complete! File saved as output_with_sentiment.csv")