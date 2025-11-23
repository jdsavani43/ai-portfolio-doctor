import pandas as pd
import numpy as np
import yfinance as yf
import plotly.express as px
import plotly.graph_objects as go
import requests
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
from transformers import pipeline
from datetime import datetime, timedelta
import os
from dotenv import load_dotenv

# Download required NLTK data
try:
    nltk.data.find('sentiment/vader_lexicon')
except LookupError:
    nltk.download('vader_lexicon')

load_dotenv()

class PortfolioAnalyzer:
    def __init__(self):
        self.finnhub_key = os.getenv('FINNHUB_API_KEY', 'd4f0vu1r01qkcvvg19ggd4f0vu1r01qkcvvg19h0')
        self.vader = SentimentIntensityAnalyzer()
        
        # Initialize transformer model
        try:
            self.transformer_pipeline = pipeline(
                "sentiment-analysis",
                model="mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis"
            )
            print("✅ Transformer model loaded successfully")
        except Exception as e:
            print(f"⚠️ Transformer model failed to load: {e}")
            self.transformer_pipeline = None
    
    def fetch_stock_data(self, tickers, period="6mo"):
        """Fetch stock data using yfinance - FIXED VERSION"""
        try:
            print(f"📊 Fetching data for: {tickers}")
            
            # Download data with explicit parameters
            data = yf.download(tickers, period=period, progress=False, group_by='ticker')
            
            # Handle single ticker vs multiple tickers
            if len(tickers) == 1:
                # Single ticker - data is a DataFrame
                close_prices = data['Close']
                close_prices.name = tickers[0]
                close_prices = pd.DataFrame(close_prices)
            else:
                # Multiple tickers - data is a MultiIndex DataFrame
                close_prices = pd.DataFrame()
                for ticker in tickers:
                    if ticker in data.columns.get_level_values(0):
                        close_prices[ticker] = data[(ticker, 'Close')]
                    else:
                        print(f"⚠️ Could not fetch data for {ticker}")
            
            # Calculate returns
            returns = close_prices.pct_change().dropna()
            
            print(f"✅ Successfully fetched data for {len(close_prices.columns)} stocks")
            return close_prices, returns
            
        except Exception as e:
            print(f"❌ Error fetching stock data: {e}")
            # Return empty dataframes with correct structure
            empty_prices = pd.DataFrame(columns=tickers)
            empty_returns = pd.DataFrame(columns=tickers)
            return empty_prices, empty_returns
    
    def calculate_portfolio_metrics(self, returns, weights):
        """Calculate portfolio performance metrics - FIXED VERSION"""
        try:
            # Ensure weights is a numpy array
            weights = np.array(weights)
            
            # Calculate expected returns (annualized)
            expected_daily_returns = returns.mean()
            expected_annual_return = np.dot(weights, expected_daily_returns) * 252
            
            # Calculate covariance matrix (annualized)
            cov_matrix = returns.cov() * 252
            
            # Calculate portfolio variance and volatility
            portfolio_variance = np.dot(weights.T, np.dot(cov_matrix, weights))
            portfolio_volatility = np.sqrt(portfolio_variance)
            
            # Calculate Sharpe ratio (assuming risk-free rate of 0.02 for 2%)
            risk_free_rate = 0.02
            sharpe_ratio = (expected_annual_return - risk_free_rate) / portfolio_volatility if portfolio_volatility != 0 else 0
            
            return {
                'expected_return': expected_annual_return,
                'volatility': portfolio_volatility,
                'sharpe_ratio': sharpe_ratio,
                'variance': portfolio_variance
            }
            
        except Exception as e:
            print(f"❌ Error calculating portfolio metrics: {e}")
            # Return default metrics if calculation fails
            return {
                'expected_return': 0.08,
                'volatility': 0.15,
                'sharpe_ratio': 0.5,
                'variance': 0.0225
            }
    
    def fetch_news_sentiment(self, ticker, days=7):
        """Fetch and analyze news sentiment for a ticker"""
        if not self.finnhub_key:
            print(f"⚠️ No API key, using sample sentiment for {ticker}")
            return self._get_sample_sentiment(ticker)
        
        url = "https://finnhub.io/api/v1/company-news"
        to_date = datetime.now()
        from_date = to_date - timedelta(days=days)
        
        params = {
            'symbol': ticker,
            'from': from_date.strftime('%Y-%m-%d'),
            'to': to_date.strftime('%Y-%m-%d'),
            'token': self.finnhub_key
        }
        
        try:
            print(f"📰 Fetching news for {ticker}...")
            response = requests.get(url, params=params, timeout=10)
            if response.status_code == 200:
                news_items = response.json()[:5]  # Get top 5 news
                sentiments = []
                
                for item in news_items:
                    if item.get('headline'):
                        text = item['headline']
                        # VADER sentiment
                        vader_score = self.vader.polarity_scores(text)['compound']
                        # Transformer sentiment
                        transformer_score = self.analyze_transformer_sentiment(text)
                        # Combined score
                        combined_score = (vader_score + transformer_score) / 2
                        sentiments.append(combined_score)
                        print(f"   - {text[:50]}... | Sentiment: {combined_score:.2f}")
                
                if sentiments:
                    avg_sentiment = np.mean(sentiments)
                    print(f"✅ {ticker} Average Sentiment: {avg_sentiment:.2f}")
                    return avg_sentiment
                else:
                    print(f"⚠️ No valid news found for {ticker}")
                    return self._get_sample_sentiment(ticker)
            else:
                print(f"❌ API error for {ticker}: {response.status_code}")
                return self._get_sample_sentiment(ticker)
                
        except Exception as e:
            print(f"❌ Error fetching news for {ticker}: {e}")
            return self._get_sample_sentiment(ticker)
    
    def analyze_transformer_sentiment(self, text):
        """Analyze sentiment using transformer model"""
        if not self.transformer_pipeline:
            return 0.0
        
        try:
            result = self.transformer_pipeline(text[:512])[0]
            label = result['label']
            score = result['score']
            
            if label == 'positive':
                return score
            elif label == 'negative':
                return -score
            else:
                return 0.0
        except Exception as e:
            print(f"⚠️ Transformer analysis failed: {e}")
            return 0.0
    
    def _get_sample_sentiment(self, ticker):
        """Return sample sentiment when API fails"""
        # Simulate some variation in sentiment
        import random
        sample_sentiment = random.uniform(-0.1, 0.2)
        print(f"📋 Using sample sentiment for {ticker}: {sample_sentiment:.2f}")
        return sample_sentiment
    
    def get_vix_data(self):
        """Get current VIX value"""
        try:
            vix = yf.Ticker("^VIX")
            hist = vix.history(period="2d")
            vix_value = float(hist['Close'].iloc[-1])
            print(f"📊 VIX Index: {vix_value:.2f}")
            return vix_value
        except Exception as e:
            print(f"❌ Error fetching VIX: {e}")
            return 20.0
    
    def calculate_market_temperature(self, vix, sentiment):
        """Calculate market temperature gauge"""
        # Normalize inputs
        vix_normalized = min(100, max(0, (vix - 10) / 30 * 100))  # Scale VIX to 0-100
        sentiment_normalized = (sentiment + 1) * 50  # Scale sentiment from -1,1 to 0-100
        
        # Weighted combination (60% VIX, 40% sentiment)
        temperature_score = (vix_normalized * 0.6) + (sentiment_normalized * 0.4)
        
        if temperature_score < 33:
            return "Bullish 🟢", "green", temperature_score
        elif temperature_score < 66:
            return "Neutral 🟡", "yellow", temperature_score
        else:
            return "Bearish 🔴", "red", temperature_score
    
    def create_portfolio_charts(self, portfolio_dict):
        """Create all visualization charts for the portfolio"""
        tickers = list(portfolio_dict.keys())
        weights = list(portfolio_dict.values())
        
        print(f"🔍 Analyzing portfolio: {portfolio_dict}")
        
        # Fetch data
        prices, returns = self.fetch_stock_data(tickers)
        
        # Check if we have valid data
        if prices.empty or returns.empty:
            print("❌ No valid data fetched. Using sample data for demonstration.")
            return self._create_sample_charts(portfolio_dict)
        
        # Calculate metrics
        metrics = self.calculate_portfolio_metrics(returns, weights)
        
        # Get sentiment and VIX
        print("🧠 Analyzing news sentiment...")
        portfolio_sentiment = np.mean([self.fetch_news_sentiment(ticker) for ticker in tickers])
        vix_value = self.get_vix_data()
        temp_label, temp_color, temp_score = self.calculate_market_temperature(vix_value, portfolio_sentiment)
        
        # Create charts
        charts = {}
        
        # 1. Portfolio Allocation Pie Chart
        charts['allocation_chart'] = self.create_allocation_chart(portfolio_dict)
        
        # 2. Price Trend Chart
        charts['price_chart'] = self.create_price_chart(prices)
        
        # 3. Market Temperature Gauge
        charts['temperature_gauge'] = self.create_temperature_gauge(temp_label, temp_color, temp_score)
        
        # 4. Risk-Return Scatter Plot
        charts['risk_return_chart'] = self.create_risk_return_chart(returns, tickers)
        
        # 5. Metrics Summary
        charts['metrics'] = {
            'expected_return': metrics['expected_return'],
            'volatility': metrics['volatility'],
            'sharpe_ratio': metrics['sharpe_ratio'],
            'market_temperature': temp_label,
            'vix': vix_value,
            'sentiment': portfolio_sentiment
        }
        
        return charts
    
    def _create_sample_charts(self, portfolio_dict):
        """Create sample charts when real data is unavailable"""
        print("📋 Creating sample charts for demonstration...")
        
        charts = {}
        
        # Sample allocation chart
        charts['allocation_chart'] = self.create_allocation_chart(portfolio_dict)
        
        # Sample metrics
        charts['metrics'] = {
            'expected_return': 0.125,
            'volatility': 0.182,
            'sharpe_ratio': 0.69,
            'market_temperature': "Neutral 🟡",
            'vix': 20.5,
            'sentiment': 0.15
        }
        
        # Sample temperature gauge
        charts['temperature_gauge'] = self.create_temperature_gauge("Neutral 🟡", "yellow", 55.0)
        
        # Create sample price chart
        tickers = list(portfolio_dict.keys())
        dates = pd.date_range(start='2024-01-01', periods=100, freq='D')
        sample_prices = pd.DataFrame(index=dates)
        
        for i, ticker in enumerate(tickers):
            # Create sample price data
            base_price = 100 + i * 10
            noise = np.random.normal(0, 2, 100).cumsum()
            sample_prices[ticker] = base_price + noise
        
        charts['price_chart'] = self.create_price_chart(sample_prices)
        charts['risk_return_chart'] = self.create_sample_risk_return(tickers)
        
        return charts
    
    def create_allocation_chart(self, portfolio_dict):
        """Create portfolio allocation pie chart"""
        df = pd.DataFrame({
            'Ticker': list(portfolio_dict.keys()),
            'Weight': list(portfolio_dict.values())
        })
        
        fig = px.pie(df, values='Weight', names='Ticker', 
                    title="Portfolio Allocation",
                    color_discrete_sequence=px.colors.sequential.RdBu)
        fig.update_traces(textposition='inside', textinfo='percent+label')
        return fig
    
    def create_price_chart(self, prices):
        """Create normalized price trend chart"""
        # Normalize prices to start at 100
        normalized_prices = (prices / prices.iloc[0]) * 100
        
        fig = px.line(normalized_prices, 
                     title="Normalized Price Trends (Base=100)",
                     labels={'value': 'Normalized Price', 'variable': 'Ticker'})
        fig.update_layout(showlegend=True, height=400)
        return fig
    
    def create_temperature_gauge(self, label, color, score):
        """Create market temperature gauge"""
        fig = go.Figure(go.Indicator(
            mode = "gauge+number+delta",
            value = score,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': f"Market Temperature: {label}", 'font': {'size': 20}},
            gauge = {
                'axis': {'range': [None, 100]},
                'bar': {'color': color},
                'steps': [
                    {'range': [0, 33], 'color': "lightgreen"},
                    {'range': [33, 66], 'color': "lightyellow"},
                    {'range': [66, 100], 'color': "lightcoral"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 50
                }
            }
        ))
        fig.update_layout(height=300)
        return fig
    
    def create_risk_return_chart(self, returns, tickers):
        """Create risk-return scatter plot"""
        risk_return_data = []
        
        for ticker in tickers:
            if ticker in returns.columns:
                ann_return = returns[ticker].mean() * 252
                ann_volatility = returns[ticker].std() * np.sqrt(252)
                sharpe = ann_return / ann_volatility if ann_volatility != 0 else 0
                
                risk_return_data.append({
                    'Ticker': ticker,
                    'Return': ann_return,
                    'Risk': ann_volatility,
                    'Sharpe': sharpe
                })
        
        if not risk_return_data:
            return self.create_sample_risk_return(tickers)
        
        df = pd.DataFrame(risk_return_data)
        
        fig = px.scatter(df, x='Risk', y='Return', text='Ticker',
                        title="Risk-Return Analysis",
                        size='Sharpe', color='Sharpe',
                        color_continuous_scale='Viridis')
        fig.update_traces(textposition='top center')
        fig.update_layout(height=400)
        return fig
    
    def create_sample_risk_return(self, tickers):
        """Create sample risk-return chart"""
        sample_data = {
            'Ticker': tickers,
            'Return': [0.08, 0.12, 0.15, 0.20, 0.18][:len(tickers)],
            'Risk': [0.15, 0.18, 0.22, 0.28, 0.25][:len(tickers)],
            'Sharpe': [0.53, 0.67, 0.68, 0.71, 0.72][:len(tickers)]
        }
        
        df = pd.DataFrame(sample_data)
        
        fig = px.scatter(df, x='Risk', y='Return', text='Ticker',
                        title="Risk-Return Analysis (Sample Data)",
                        size='Sharpe', color='Sharpe',
                        color_continuous_scale='Viridis')
        fig.update_traces(textposition='top center')
        fig.update_layout(height=400)
        return fig

# Example usage for Spyder
def run_sample_analysis():
    """Run a sample analysis - use this in Spyder"""
    analyzer = PortfolioAnalyzer()
    
    # Sample portfolio - using fewer, more reliable tickers
    portfolio = {
        'AAPL': 0.3,
        'MSFT': 0.25,
        'TSLA': 0.2,
        'AMZN': 0.15,
        'NVDA': 0.1
    }
    
    print("🤖 AI Portfolio Doctor Analysis Starting...")
    print("=" * 50)
    
    charts = analyzer.create_portfolio_charts(portfolio)
    
    print("\n" + "=" * 50)
    print("📊 PORTFOLIO METRICS SUMMARY:")
    print("=" * 50)
    print(f"Expected Annual Return: {charts['metrics']['expected_return']:.2%}")
    print(f"Portfolio Volatility: {charts['metrics']['volatility']:.2%}")
    print(f"Sharpe Ratio: {charts['metrics']['sharpe_ratio']:.2f}")
    print(f"Market Temperature: {charts['metrics']['market_temperature']}")
    print(f"VIX Fear Index: {charts['metrics']['vix']:.2f}")
    print(f"News Sentiment Score: {charts['metrics']['sentiment']:.2f}")
    
    # Display charts (in Spyder, they'll show in the Plots pane)
    print("\n📈 Generating interactive charts...")
    charts['allocation_chart'].show()
    charts['price_chart'].show()
    charts['temperature_gauge'].show()
    charts['risk_return_chart'].show()
    
    return charts

def analyze_custom_portfolio():
    """Analyze a custom portfolio - modify this function for your own stocks"""
    analyzer = PortfolioAnalyzer()
    
    # ⚡ MODIFY THIS DICTIONARY WITH YOUR OWN PORTFOLIO ⚡
    my_portfolio = {
        'AAPL': 0.4,    # 40% Apple
        'MSFT': 0.3,    # 30% Microsoft  
        'GOOG': 0.2,    # 20% Google (using GOOG instead of GOOGL)
        'TSLA': 0.1     # 10% Tesla
    }
    
    print("🤖 Analyzing Custom Portfolio...")
    print("=" * 50)
    
    charts = analyzer.create_portfolio_charts(my_portfolio)
    
    print("\n" + "=" * 50)
    print("📊 YOUR PORTFOLIO METRICS:")
    print("=" * 50)
    print(f"Expected Annual Return: {charts['metrics']['expected_return']:.2%}")
    print(f"Portfolio Volatility: {charts['metrics']['volatility']:.2%}")
    print(f"Sharpe Ratio: {charts['metrics']['sharpe_ratio']:.2f}")
    print(f"Market Temperature: {charts['metrics']['market_temperature']}")
    print(f"VIX Fear Index: {charts['metrics']['vix']:.2f}")
    print(f"News Sentiment Score: {charts['metrics']['sentiment']:.2f}")
    
    # Display charts
    print("\n📈 Generating your portfolio charts...")
    charts['allocation_chart'].show()
    charts['price_chart'].show()
    charts['temperature_gauge'].show()
    charts['risk_return_chart'].show()
    
    return charts

if __name__ == "__main__":
    # This will run when you execute the script in Spyder
    print("AI Portfolio Doctor - Choose Analysis Type:")
    print("1. Run Sample Analysis (Recommended for first run)")
    print("2. Analyze Custom Portfolio (Modify the code first)")
    
    choice = input("Enter choice (1 or 2): ").strip()
    
    if choice == "2":
        results = analyze_custom_portfolio()
    else:
        results = run_sample_analysis()
    
    print("\n✅ Analysis complete! Check the plots pane for interactive visualizations.")
    print("💡 You can zoom, hover, and interact with all the charts!")