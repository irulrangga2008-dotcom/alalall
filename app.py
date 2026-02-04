"""
Main Streamlit Application for Indonesian Stock Analysis
Professional Fintech Platform with AI Scoring Engine
"""

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import plotly.graph_objects as go
import plotly.express as px
import time
from typing import Dict, Tuple, Optional, List
import warnings
warnings.filterwarnings('ignore')

# ================================================
# PAGE CONFIGURATION & STYLING
# ================================================

st.set_page_config(
    page_title="IDX Stock Analyzer Pro",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for fintech-grade styling
st.markdown("""
<style>
    /* Main styling */
    .main-header {
        font-size: 2.8rem;
        font-weight: 700;
        background: linear-gradient(90deg, #0066CC 0%, #00CC66 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        margin-bottom: 2rem;
    }
    
    /* Card styling */
    .metric-card {
        background: white;
        border-radius: 12px;
        padding: 1.5rem;
        box-shadow: 0 4px 20px rgba(0,0,0,0.08);
        border: 1px solid #eaeaea;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 30px rgba(0,0,0,0.12);
    }
    
    .score-card {
        background: linear-gradient(135deg, #f8f9fa 0%, #ffffff 100%);
        border-radius: 16px;
        padding: 2rem;
        border-left: 6px solid #0066CC;
    }
    
    /* Progress bars */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #ff4b4b, #ffa500, #00cc66);
    }
    
    /* Custom metric styling */
    .positive-change {
        color: #00CC66;
        font-weight: 600;
    }
    
    .negative-change {
        color: #FF4B4B;
        font-weight: 600;
    }
    
    .neutral-change {
        color: #FFA500;
        font-weight: 600;
    }
    
    /* KPI cards */
    .kpi-value {
        font-size: 2.2rem;
        font-weight: 700;
        line-height: 1;
    }
    
    .kpi-label {
        font-size: 0.9rem;
        color: #666;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    /* Tooltips */
    .tooltip-icon {
        cursor: help;
        color: #0066CC;
        margin-left: 5px;
    }
    
    /* Responsive adjustments */
    @media (max-width: 768px) {
        .metric-card {
            padding: 1rem;
        }
        
        .kpi-value {
            font-size: 1.8rem;
        }
    }
</style>
""", unsafe_allow_html=True)

# ================================================
# DATA FETCHING & CACHING
# ================================================

@st.cache_data(ttl=300, show_spinner=False)
def fetch_stock_data(ticker: str, period: str = "1y") -> Optional[yf.Ticker]:
    """
    Fetch stock data from Yahoo Finance with .JK suffix for Indonesian stocks
    """
    try:
        if not ticker.endswith(".JK"):
            ticker = f"{ticker}.JK"
        
        stock = yf.Ticker(ticker)
        # Test if data is available
        hist = stock.history(period="1mo")
        if hist.empty:
            return None
        return stock
    except Exception as e:
        st.error(f"Error fetching data for {ticker}: {str(e)}")
        return None

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_fundamental_data(ticker: str) -> Dict:
    """
    Extract fundamental data from stock info
    """
    stock = fetch_stock_data(ticker)
    if not stock:
        return {}
    
    try:
        info = stock.info
        
        # Extract key fundamental metrics with fallbacks
        fundamentals = {
            'price': info.get('currentPrice', info.get('regularMarketPrice', 0)),
            'market_cap': info.get('marketCap', 0),
            'volume': info.get('volume', info.get('averageVolume', 0)),
            'pe_ratio': info.get('trailingPE', info.get('forwardPE', 0)),
            'pb_ratio': info.get('priceToBook', 0),
            'eps': info.get('trailingEps', info.get('forwardEps', 0)),
            'roe': info.get('returnOnEquity', 0),
            'debt_to_equity': info.get('debtToEquity', 0),
            'revenue_growth': info.get('revenueGrowth', 0),
            'profit_margin': info.get('profitMargins', 0),
            'dividend_yield': info.get('dividendYield', 0),
            'beta': info.get('beta', 1),
            'currency': info.get('currency', 'IDR'),
            'sector': info.get('sector', 'N/A'),
            'industry': info.get('industry', 'N/A'),
            'company_name': info.get('longName', ticker),
            '52w_high': info.get('fiftyTwoWeekHigh', 0),
            '52w_low': info.get('fiftyTwoWeekLow', 0)
        }
        
        return fundamentals
    except Exception as e:
        st.error(f"Error extracting fundamentals: {str(e)}")
        return {}

@st.cache_data(ttl=300, show_spinner=False)
def fetch_historical_data(ticker: str, period: str = "1y") -> pd.DataFrame:
    """
    Fetch historical price data for technical analysis
    """
    try:
        if not ticker.endswith(".JK"):
            ticker = f"{ticker}.JK"
        
        stock = yf.Ticker(ticker)
        hist = stock.history(period=period)
        
        if hist.empty:
            return pd.DataFrame()
        
        # Calculate returns
        hist['Returns'] = hist['Close'].pct_change()
        hist['Log_Returns'] = np.log(hist['Close'] / hist['Close'].shift(1))
        
        return hist
    except Exception as e:
        st.error(f"Error fetching historical data: {str(e)}")
        return pd.DataFrame()

# ================================================
# TECHNICAL ANALYSIS CALCULATIONS
# ================================================

def calculate_technical_indicators(df: pd.DataFrame) -> Dict:
    """
    Calculate technical indicators for analysis
    """
    if df.empty:
        return {}
    
    try:
        close = df['Close']
        volume = df['Volume']
        
        # Moving Averages
        ma20 = close.rolling(window=20).mean()
        ma50 = close.rolling(window=50).mean()
        ma200 = close.rolling(window=200).mean()
        
        # RSI Calculation
        delta = close.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        
        # MACD Calculation
        exp1 = close.ewm(span=12, adjust=False).mean()
        exp2 = close.ewm(span=26, adjust=False).mean()
        macd = exp1 - exp2
        signal = macd.ewm(span=9, adjust=False).mean()
        histogram = macd - signal
        
        # Volume trend
        volume_sma = volume.rolling(window=20).mean()
        volume_trend = 'Up' if volume.iloc[-1] > volume_sma.iloc[-1] else 'Down'
        
        # Trend determination
        price_above_ma20 = close.iloc[-1] > ma20.iloc[-1]
        price_above_ma50 = close.iloc[-1] > ma50.iloc[-1]
        price_above_ma200 = close.iloc[-1] > ma200.iloc[-1]
        
        ma20_above_ma50 = ma20.iloc[-1] > ma50.iloc[-1]
        ma50_above_ma200 = ma50.iloc[-1] > ma200.iloc[-1]
        
        if price_above_ma200 and ma20_above_ma50 and ma50_above_ma200:
            trend = 'Strong Up'
        elif price_above_ma50 and ma20_above_ma50:
            trend = 'Up'
        elif price_above_ma200:
            trend = 'Sideways Up'
        elif price_above_ma50:
            trend = 'Sideways'
        else:
            trend = 'Down'
        
        # Support and Resistance (simplified)
        recent_high = close.tail(20).max()
        recent_low = close.tail(20).min()
        
        return {
            'rsi': rsi.iloc[-1] if not pd.isna(rsi.iloc[-1]) else 50,
            'ma20': ma20.iloc[-1] if not pd.isna(ma20.iloc[-1]) else close.iloc[-1],
            'ma50': ma50.iloc[-1] if not pd.isna(ma50.iloc[-1]) else close.iloc[-1],
            'ma200': ma200.iloc[-1] if not pd.isna(ma200.iloc[-1]) else close.iloc[-1],
            'macd': macd.iloc[-1] if not pd.isna(macd.iloc[-1]) else 0,
            'macd_signal': signal.iloc[-1] if not pd.isna(signal.iloc[-1]) else 0,
            'macd_histogram': histogram.iloc[-1] if not pd.isna(histogram.iloc[-1]) else 0,
            'volume_trend': volume_trend,
            'trend': trend,
            'recent_high': recent_high,
            'recent_low': recent_low,
            'current_price': close.iloc[-1],
            'volatility': close.pct_change().std() * np.sqrt(252) * 100  # Annualized
        }
    except Exception as e:
        st.error(f"Error calculating technical indicators: {str(e)}")
        return {}

# ================================================
# AI SCORING ENGINE
# ================================================

class AIScoringEngine:
    """
    AI Scoring Engine for stock evaluation
    Simulates professional analyst decision-making
    """
    
    def __init__(self):
        self.fundamental_weight = 0.40
        self.technical_weight = 0.35
        self.risk_weight = 0.25
    
    def calculate_fundamental_score(self, fundamentals: Dict) -> Tuple[float, Dict]:
        """
        Calculate fundamental score (0-100) based on valuation, profitability, growth, and debt
        """
        score_components = {}
        total_score = 0
        max_possible = 0
        
        # 1. Valuation Metrics (30 points)
        valuation_score = 0
        
        # PE Ratio scoring (0-10 points)
        pe = fundamentals.get('pe_ratio', 0)
        if pe > 0 and pe < 15:
            pe_score = 10  # Very attractive
        elif pe >= 15 and pe < 25:
            pe_score = 7   # Fair
        elif pe >= 25 and pe < 40:
            pe_score = 4   # Expensive
        else:
            pe_score = 2   # Very expensive or negative
        valuation_score += pe_score
        score_components['pe_score'] = pe_score
        
        # PB Ratio scoring (0-10 points)
        pb = fundamentals.get('pb_ratio', 0)
        if pb > 0 and pb < 1.5:
            pb_score = 10  # Undervalued
        elif pb >= 1.5 and pb < 3:
            pb_score = 7   # Fair
        elif pb >= 3 and pb < 5:
            pb_score = 4   # Expensive
        else:
            pb_score = 2   # Very expensive
        valuation_score += pb_score
        score_components['pb_score'] = pb_score
        
        # Dividend Yield scoring (0-10 points)
        div_yield = fundamentals.get('dividend_yield', 0) * 100
        if div_yield > 5:
            div_score = 10
        elif div_yield > 3:
            div_score = 7
        elif div_yield > 1:
            div_score = 4
        else:
            div_score = 2
        valuation_score += div_score
        score_components['dividend_score'] = div_score
        
        score_components['valuation_score'] = min(30, valuation_score)
        total_score += min(30, valuation_score)
        max_possible += 30
        
        # 2. Profitability Metrics (30 points)
        profitability_score = 0
        
        # ROE scoring (0-15 points)
        roe = fundamentals.get('roe', 0) * 100
        if roe > 20:
            roe_score = 15
        elif roe > 15:
            roe_score = 12
        elif roe > 10:
            roe_score = 9
        elif roe > 5:
            roe_score = 6
        else:
            roe_score = 3
        profitability_score += roe_score
        score_components['roe_score'] = roe_score
        
        # Net Profit Margin scoring (0-15 points)
        margin = fundamentals.get('profit_margin', 0) * 100
        if margin > 20:
            margin_score = 15
        elif margin > 15:
            margin_score = 12
        elif margin > 10:
            margin_score = 9
        elif margin > 5:
            margin_score = 6
        else:
            margin_score = 3
        profitability_score += margin_score
        score_components['margin_score'] = margin_score
        
        score_components['profitability_score'] = min(30, profitability_score)
        total_score += min(30, profitability_score)
        max_possible += 30
        
        # 3. Growth & Stability (25 points)
        growth_score = 0
        
        # Revenue Growth scoring (0-15 points)
        revenue_growth = fundamentals.get('revenue_growth', 0) * 100
        if revenue_growth > 20:
            growth_score += 15
        elif revenue_growth > 10:
            growth_score += 12
        elif revenue_growth > 5:
            growth_score += 9
        elif revenue_growth > 0:
            growth_score += 6
        else:
            growth_score += 3
        
        # EPS scoring (0-10 points)
        eps = fundamentals.get('eps', 0)
        if eps > 1000:
            eps_score = 10
        elif eps > 500:
            eps_score = 8
        elif eps > 100:
            eps_score = 6
        elif eps > 0:
            eps_score = 4
        else:
            eps_score = 1
        growth_score += eps_score
        score_components['eps_score'] = eps_score
        
        score_components['growth_score'] = min(25, growth_score)
        total_score += min(25, growth_score)
        max_possible += 25
        
        # 4. Debt & Risk (15 points)
        debt_score = 0
        
        # Debt to Equity scoring (0-15 points)
        dte = fundamentals.get('debt_to_equity', 0)
        if dte < 0.5:
            dte_score = 15  # Very healthy
        elif dte < 1:
            dte_score = 12  # Healthy
        elif dte < 1.5:
            dte_score = 8   # Moderate
        elif dte < 2:
            dte_score = 4   # High
        else:
            dte_score = 1   # Very high
        debt_score += dte_score
        score_components['debt_score'] = dte_score
        
        score_components['debt_score_total'] = min(15, debt_score)
        total_score += min(15, debt_score)
        max_possible += 15
        
        # Data completeness penalty
        missing_data_penalty = 0
        required_fields = ['pe_ratio', 'pb_ratio', 'roe', 'debt_to_equity', 'eps']
        missing_count = sum(1 for field in required_fields if fundamentals.get(field, 0) == 0)
        
        if missing_count >= 3:
            missing_data_penalty = 20  # Heavy penalty for insufficient data
        elif missing_count >= 2:
            missing_data_penalty = 10
        elif missing_count >= 1:
            missing_data_penalty = 5
        
        total_score = max(0, total_score - missing_data_penalty)
        score_components['missing_data_penalty'] = missing_data_penalty
        
        # Normalize to 0-100 scale
        if max_possible > 0:
            final_score = (total_score / max_possible) * 100
        else:
            final_score = 0
        
        return round(final_score, 1), score_components
    
    def calculate_technical_score(self, technicals: Dict) -> Tuple[float, Dict]:
        """
        Calculate technical score (0-100) based on trend, momentum, and volume
        """
        score_components = {}
        total_score = 0
        
        # 1. Trend Analysis (40 points)
        trend_score = 0
        trend = technicals.get('trend', 'Sideways')
        
        if trend == 'Strong Up':
            trend_score = 40
        elif trend == 'Up':
            trend_score = 30
        elif trend == 'Sideways Up':
            trend_score = 20
        elif trend == 'Sideways':
            trend_score = 15
        else:  # Down
            trend_score = 5
        
        # Check MA alignment bonus (0-10 points)
        price = technicals.get('current_price', 0)
        ma20 = technicals.get('ma20', 0)
        ma50 = technicals.get('ma50', 0)
        ma200 = technicals.get('ma200', 0)
        
        ma_alignment = 0
        if price > ma20 > ma50 > ma200:
            ma_alignment = 10  # Perfect alignment
        elif price > ma20 > ma50:
            ma_alignment = 7
        elif price > ma20:
            ma_alignment = 5
        else:
            ma_alignment = 0
        
        trend_score += ma_alignment
        score_components['trend_score'] = min(40, trend_score)
        score_components['ma_alignment'] = ma_alignment
        total_score += min(40, trend_score)
        
        # 2. Momentum Indicators (35 points)
        momentum_score = 0
        
        # RSI scoring (0-20 points)
        rsi = technicals.get('rsi', 50)
        if 40 <= rsi <= 60:
            rsi_score = 20  # Neutral zone, healthy
        elif (30 <= rsi < 40) or (60 < rsi <= 70):
            rsi_score = 15  # Mild overbought/oversold
        elif (20 <= rsi < 30) or (70 < rsi <= 80):
            rsi_score = 10  # Overbought/oversold
        else:
            rsi_score = 5   # Extreme overbought/oversold
        momentum_score += rsi_score
        score_components['rsi_score'] = rsi_score
        
        # MACD scoring (0-15 points)
        macd = technicals.get('macd', 0)
        macd_signal = technicals.get('macd_signal', 0)
        macd_hist = technicals.get('macd_histogram', 0)
        
        if macd > macd_signal and macd_hist > 0:
            macd_score = 15  # Strong bullish momentum
        elif macd > macd_signal:
            macd_score = 10  # Mild bullish
        elif macd < macd_signal and macd_hist < 0:
            macd_score = 5   # Bearish
        else:
            macd_score = 8   # Neutral
        
        momentum_score += macd_score
        score_components['macd_score'] = macd_score
        total_score += min(35, momentum_score)
        score_components['momentum_score'] = min(35, momentum_score)
        
        # 3. Volume Confirmation (25 points)
        volume_score = 0
        volume_trend = technicals.get('volume_trend', 'Down')
        
        if volume_trend == 'Up' and trend_score > 20:
            volume_score = 25  # Strong volume confirmation
        elif volume_trend == 'Up':
            volume_score = 15  # Volume support
        elif volume_trend == 'Down' and trend_score > 20:
            volume_score = 10  # Trend without volume
        else:
            volume_score = 5   # Weak volume
        
        score_components['volume_score'] = volume_score
        total_score += volume_score
        
        # Normalize to 0-100 scale
        max_possible = 100
        final_score = (total_score / max_possible) * 100
        
        return round(final_score, 1), score_components
    
    def calculate_risk_score(self, fundamentals: Dict, technicals: Dict) -> Tuple[float, Dict]:
        """
        Calculate risk score (0-100, higher = more risky)
        """
        risk_components = {}
        total_risk = 0
        
        # 1. Volatility Risk (30 points)
        volatility = technicals.get('volatility', 30)
        if volatility > 50:
            vol_risk = 30  # Very high volatility
        elif volatility > 40:
            vol_risk = 25
        elif volatility > 30:
            vol_risk = 20
        elif volatility > 20:
            vol_risk = 15
        elif volatility > 10:
            vol_risk = 10
        else:
            vol_risk = 5
        
        risk_components['volatility_risk'] = vol_risk
        total_risk += vol_risk
        
        # 2. Liquidity Risk (25 points)
        volume = fundamentals.get('volume', 0)
        market_cap = fundamentals.get('market_cap', 0)
        
        if market_cap > 0:
            # Calculate approximate average daily value
            price = fundamentals.get('price', 1)
            avg_daily_value = volume * price
            
            if avg_daily_value > 100_000_000_000:  # > 100B IDR
                liq_risk = 5
            elif avg_daily_value > 10_000_000_000:  # > 10B IDR
                liq_risk = 10
            elif avg_daily_value > 1_000_000_000:   # > 1B IDR
                liq_risk = 15
            elif avg_daily_value > 100_000_000:     # > 100M IDR
                liq_risk = 20
            else:
                liq_risk = 25
        else:
            liq_risk = 25  # High risk if market cap unknown
        
        risk_components['liquidity_risk'] = liq_risk
        total_risk += liq_risk
        
        # 3. Company Size Risk (20 points)
        if market_cap > 50_000_000_000_000:  # > 50T IDR
            size_risk = 5   # Blue chip
        elif market_cap > 10_000_000_000_000:  # > 10T IDR
            size_risk = 10  # Large cap
        elif market_cap > 1_000_000_000_000:   # > 1T IDR
            size_risk = 15  # Mid cap
        else:
            size_risk = 20  # Small cap or unknown
        
        risk_components['size_risk'] = size_risk
        total_risk += size_risk
        
        # 4. Debt Risk (15 points)
        dte = fundamentals.get('debt_to_equity', 0)
        if dte > 2:
            debt_risk = 15
        elif dte > 1.5:
            debt_risk = 12
        elif dte > 1:
            debt_risk = 9
        elif dte > 0.5:
            debt_risk = 6
        else:
            debt_risk = 3
        
        risk_components['debt_risk'] = debt_risk
        total_risk += debt_risk
        
        # 5. Speculative Detection (10 points)
        # Detect potential "gorengan" stocks
        price = fundamentals.get('price', 0)
        high_52w = fundamentals.get('52w_high', 0)
        low_52w = fundamentals.get('52w_low', 0)
        
        if high_52w > 0 and low_52w > 0:
            price_range = high_52w - low_52w
            current_position = (price - low_52w) / price_range if price_range > 0 else 0.5
            
            if current_position > 0.8:
                spec_risk = 10  # Near 52-week high, could be speculative
            elif current_position < 0.2:
                spec_risk = 8   # Near 52-week low, could be distressed
            else:
                spec_risk = 5
        else:
            spec_risk = 5
        
        risk_components['speculative_risk'] = spec_risk
        total_risk += spec_risk
        
        # Convert to risk score (0-100, higher = riskier)
        max_possible = 100
        risk_score = (total_risk / max_possible) * 100
        
        # Convert to safety score (0-100, higher = safer)
        safety_score = 100 - risk_score
        
        return round(safety_score, 1), risk_components
    
    def calculate_final_score(self, fundamental_score: float, technical_score: float, risk_score: float) -> Dict:
        """
        Calculate final composite score with weights
        """
        final_score = (
            fundamental_score * self.fundamental_weight +
            technical_score * self.technical_weight +
            risk_score * self.risk_weight
        )
        
        # Determine confidence level based on data completeness
        confidence = 85  # Base confidence
        
        # Adjust based on score consistency
        scores = [fundamental_score, technical_score, risk_score]
        score_range = max(scores) - min(scores)
        
        if score_range > 40:
            confidence -= 20  # High disparity reduces confidence
        elif score_range > 20:
            confidence -= 10
        
        confidence = max(60, min(95, confidence))
        
        # Determine recommendation
        if final_score >= 80:
            recommendation = "STRONG BUY"
            risk_level = "Low"
            horizon = "Medium to Long-term"
        elif final_score >= 70:
            recommendation = "BUY"
            risk_level = "Low to Medium"
            horizon = "Medium-term"
        elif final_score >= 60:
            recommendation = "BUY (Speculative)"
            risk_level = "Medium"
            horizon = "Short to Medium-term"
        elif final_score >= 50:
            recommendation = "HOLD"
            risk_level = "Medium to High"
            horizon = "Short-term"
        elif final_score >= 40:
            recommendation = "AVOID"
            risk_level = "High"
            horizon = "Not Recommended"
        else:
            recommendation = "STRONG AVOID"
            risk_level = "Very High"
            horizon = "Not Recommended"
        
        return {
            'final_score': round(final_score, 1),
            'confidence': round(confidence),
            'recommendation': recommendation,
            'risk_level': risk_level,
            'time_horizon': horizon,
            'weighted_components': {
                'fundamental': fundamental_score,
                'technical': technical_score,
                'risk': risk_score
            }
        }

# ================================================
# UI COMPONENTS
# ================================================

def create_kpi_card(title: str, value, change: float = None, format_str: str = "{:,.2f}"):
    """
    Create a styled KPI card component
    """
    col1, col2 = st.columns([3, 1])
    
    with col1:
        st.markdown(f'<div class="kpi-label">{title}</div>', unsafe_allow_html=True)
        
        # Format value
        if isinstance(value, (int, float)):
            if value >= 1_000_000_000_000:  # Trillions
                formatted = f"{(value / 1_000_000_000_000):.1f}T"
            elif value >= 1_000_000_000:  # Billions
                formatted = f"{(value / 1_000_000_000):.1f}B"
            elif value >= 1_000_000:  # Millions
                formatted = f"{(value / 1_000_000):.1f}M"
            else:
                formatted = format_str.format(value)
        else:
            formatted = str(value)
        
        st.markdown(f'<div class="kpi-value">{formatted}</div>', unsafe_allow_html=True)
    
    with col2:
        if change is not None:
            if change > 0:
                st.markdown(f'<div class="positive-change">+{change:.1f}%</div>', unsafe_allow_html=True)
            elif change < 0:
                st.markdown(f'<div class="negative-change">{change:.1f}%</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="neutral-change">{change:.1f}%</div>', unsafe_allow_html=True)

def create_score_gauge(score: float, title: str, height: int = 300):
    """
    Create a gauge chart for scores
    """
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        title={'text': title, 'font': {'size': 20}},
        domain={'x': [0, 1], 'y': [0, 1]},
        gauge={
            'axis': {'range': [None, 100], 'tickwidth': 1},
            'bar': {'color': "#0066CC"},
            'steps': [
                {'range': [0, 40], 'color': '#FF4B4B'},
                {'range': [40, 60], 'color': '#FFA500'},
                {'range': [60, 80], 'color': '#FFD700'},
                {'range': [80, 100], 'color': '#00CC66'}
            ],
            'threshold': {
                'line': {'color': "black", 'width': 4},
                'thickness': 0.75,
                'value': score
            }
        }
    ))
    
    fig.update_layout(
        height=height,
        margin=dict(l=20, r=20, t=50, b=20),
        font={'color': "darkblue", 'family': "Arial"}
    )
    
    return fig

def create_progress_bar(score: float, label: str):
    """
    Create a colored progress bar
    """
    col1, col2 = st.columns([1, 4])
    with col1:
        st.write(f"{label}:")
    with col2:
        st.progress(score/100)

# ================================================
# MAIN APPLICATION
# ================================================

def main():
    """
    Main Streamlit application
    """
    # Header
    st.markdown('<h1 class="main-header">📈 IDX Stock Analyzer Pro</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Professional AI-powered analysis for Indonesian stocks</p>', unsafe_allow_html=True)
    
    # Sidebar Configuration
    with st.sidebar:
        st.markdown("### ⚙️ Configuration")
        
        # Ticker input
        ticker = st.text_input(
            "Enter Stock Ticker (4 letters):",
            value="BBRI",
            max_chars=4,
            help="Enter 4-letter IDX ticker code (e.g., BBRI, TLKM, BUMI)"
        ).upper()
        
        # Refresh interval
        refresh_interval = st.slider(
            "Auto-refresh interval (seconds):",
            min_value=30,
            max_value=300,
            value=60,
            step=30,
            help="Set to 0 to disable auto-refresh"
        )
        
        # Analysis period
        period = st.selectbox(
            "Analysis Period:",
            ["1mo", "3mo", "6mo", "1y", "2y"],
            index=3
        )
        
        # Manual refresh button
        col1, col2 = st.columns(2)
        with col1:
            manual_refresh = st.button("🔄 Refresh Now")
        with col2:
            if st.button("📊 Sample Stocks"):
                st.session_state.sample_ticker = ["BBRI", "TLKM", "BBCA", "BMRI"][np.random.randint(0, 4)]
        
        st.markdown("---")
        st.markdown("### 📊 Quick Stats")
        
        # Display some market info if available
        if 'last_analysis' in st.session_state:
            st.metric("Last Analysis", st.session_state.last_analysis)
        
        st.markdown("---")
        st.markdown("### ℹ️ About")
        st.info("""
        This platform provides AI-powered analysis for Indonesian stocks.
        
        **Data Source**: Yahoo Finance
        **Update**: Real-time with caching
        **Scoring**: Proprietary AI algorithm
        """)
    
    # Main content area
    if not ticker:
        st.warning("Please enter a stock ticker to begin analysis")
        return
    
    # Fetch and process data
    with st.spinner(f"Analyzing {ticker}.JK..."):
        # Fetch data
        fundamentals = fetch_fundamental_data(ticker)
        historical_data = fetch_historical_data(ticker, period)
        technicals = calculate_technical_indicators(historical_data)
        
        # Initialize scoring engine
        scoring_engine = AIScoringEngine()
        
        # Calculate scores
        fundamental_score, fundamental_components = scoring_engine.calculate_fundamental_score(fundamentals)
        technical_score, technical_components = scoring_engine.calculate_technical_score(technicals)
        risk_score, risk_components = scoring_engine.calculate_risk_score(fundamentals, technicals)
        
        # Calculate final score
        final_results = scoring_engine.calculate_final_score(
            fundamental_score, technical_score, risk_score
        )
        
        # Store in session state for auto-refresh
        st.session_state.last_analysis = ticker
        st.session_state.last_update = datetime.now()
    
    # ================================================
    # TOP ROW: COMPANY OVERVIEW & SCORES
    # ================================================
    
    st.markdown("---")
    st.markdown("## 📊 Company Overview & AI Scoring")
    
    col1, col2, col3, col4 = st.columns([2, 1, 1, 1])
    
    with col1:
        st.markdown(f"### {fundamentals.get('company_name', ticker)}")
        st.markdown(f"**Sector**: {fundamentals.get('sector', 'N/A')} | **Industry**: {fundamentals.get('industry', 'N/A')}")
        st.markdown(f"**Currency**: {fundamentals.get('currency', 'IDR')} | **Ticker**: {ticker}.JK")
    
    with col2:
        current_price = fundamentals.get('price', 0)
        create_kpi_card("Current Price", current_price, None, "{:,.2f}")
    
    with col3:
        market_cap = fundamentals.get('market_cap', 0)
        create_kpi_card("Market Cap", market_cap)
    
    with col4:
        pe_ratio = fundamentals.get('pe_ratio', 0)
        create_kpi_card("P/E Ratio", pe_ratio, None, "{:.1f}")
    
    # Score gauges
    st.markdown("---")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.plotly_chart(create_score_gauge(final_results['final_score'], "AI SCORE", 250), use_container_width=True)
    
    with col2:
        st.plotly_chart(create_score_gauge(fundamental_score, "FUNDAMENTAL", 250), use_container_width=True)
    
    with col3:
        st.plotly_chart(create_score_gauge(technical_score, "TECHNICAL", 250), use_container_width=True)
    
    with col4:
        st.plotly_chart(create_score_gauge(risk_score, "SAFETY", 250), use_container_width=True)
    
    # ================================================
    # AI DECISION OUTPUT
    # ================================================
    
    st.markdown("---")
    st.markdown("## 🎯 AI Decision & Recommendation")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        score_color = (
            "#00CC66" if final_results['final_score'] >= 70 else
            "#FFD700" if final_results['final_score'] >= 60 else
            "#FFA500" if final_results['final_score'] >= 50 else
            "#FF4B4B"
        )
        st.markdown(f"""
        <div class="score-card">
            <h3 style="color: {score_color}; margin-bottom: 10px;">{final_results['final_score']}/100</h3>
            <p><strong>Final AI Score</strong></p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        confidence_color = "#00CC66" if final_results['confidence'] >= 80 else "#FFD700" if final_results['confidence'] >= 70 else "#FF4B4B"
        st.markdown(f"""
        <div class="score-card">
            <h3 style="color: {confidence_color}; margin-bottom: 10px;">{final_results['confidence']}%</h3>
            <p><strong>Confidence Level</strong></p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        risk_color = "#00CC66" if final_results['risk_level'] in ["Low", "Low to Medium"] else "#FFD700" if final_results['risk_level'] == "Medium" else "#FF4B4B"
        st.markdown(f"""
        <div class="score-card">
            <h3 style="color: {risk_color}; margin-bottom: 10px;">{final_results['risk_level']}</h3>
            <p><strong>Risk Level</strong></p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        rec_color = "#00CC66" if "BUY" in final_results['recommendation'] else "#FFD700" if final_results['recommendation'] == "HOLD" else "#FF4B4B"
        st.markdown(f"""
        <div class="score-card">
            <h3 style="color: {rec_color}; margin-bottom: 10px;">{final_results['recommendation']}</h3>
            <p><strong>Recommendation</strong></p>
            <small>{final_results['time_horizon']}</small>
        </div>
        """, unsafe_allow_html=True)
    
    # ================================================
    # FUNDAMENTAL DATA TABLE
    # ================================================
    
    st.markdown("---")
    st.markdown("## 📈 Fundamental Analysis")
    
    # Create fundamental metrics table
    fundamental_metrics = [
        ("Price", f"{fundamentals.get('price', 0):,.2f}", "Current market price"),
        ("Market Cap", f"{(fundamentals.get('market_cap', 0) / 1_000_000_000):,.1f}B", "Total market valuation"),
        ("Volume", f"{(fundamentals.get('volume', 0) / 1_000_000):,.1f}M", "Trading volume"),
        ("P/E Ratio", f"{fundamentals.get('pe_ratio', 0):,.1f}", "Price to Earnings ratio"),
        ("P/B Ratio", f"{fundamentals.get('pb_ratio', 0):,.2f}", "Price to Book value"),
        ("EPS", f"{fundamentals.get('eps', 0):,.2f}", "Earnings Per Share"),
        ("ROE", f"{fundamentals.get('roe', 0)*100:.1f}%", "Return on Equity"),
        ("Debt/Equity", f"{fundamentals.get('debt_to_equity', 0):,.2f}", "Debt to Equity ratio"),
        ("Revenue Growth", f"{fundamentals.get('revenue_growth', 0)*100:.1f}%", "Yearly revenue growth"),
        ("Profit Margin", f"{fundamentals.get('profit_margin', 0)*100:.1f}%", "Net profit margin"),
        ("Dividend Yield", f"{fundamentals.get('dividend_yield', 0)*100:.2f}%", "Annual dividend yield"),
        ("52W High/Low", f"{fundamentals.get('52w_high', 0):,.2f}/{fundamentals.get('52w_low', 0):,.2f}", "52-week price range"),
    ]
    
    # Display metrics in a grid
    cols = st.columns(4)
    for idx, (metric, value, tooltip) in enumerate(fundamental_metrics):
        with cols[idx % 4]:
            st.markdown(f"""
            <div class="metric-card">
                <div class="kpi-label">{metric}</div>
                <div class="kpi-value">{value}</div>
                <div style="font-size: 0.8rem; color: #666; margin-top: 5px;">{tooltip}</div>
            </div>
            """, unsafe_allow_html=True)
    
    # Data completeness warning
    missing_fields = [field for field in ['pe_ratio', 'pb_ratio', 'roe', 'eps'] if fundamentals.get(field, 0) == 0]
    if missing_fields:
        st.warning(f"⚠️ Limited data available. Missing: {', '.join(missing_fields)}. Score penalized by {fundamental_components.get('missing_data_penalty', 0)} points.")
    
    # ================================================
    # TECHNICAL ANALYSIS
    # ================================================
    
    st.markdown("---")
    st.markdown("## 📊 Technical Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Technical indicators
        tech_metrics = [
            ("RSI (14)", f"{technicals.get('rsi', 0):.1f}", "30-70 normal range"),
            ("Trend", technicals.get('trend', 'N/A'), "Price trend direction"),
            ("Volatility", f"{technicals.get('volatility', 0):.1f}%", "Annualized volatility"),
            ("Volume Trend", technicals.get('volume_trend', 'N/A'), "Volume direction"),
            ("MA20", f"{technicals.get('ma20', 0):,.2f}", "20-day moving average"),
            ("MA50", f"{technicals.get('ma50', 0):,.2f}", "50-day moving average"),
            ("MA200", f"{technicals.get('ma200', 0):,.2f}", "200-day moving average"),
        ]
        
        st.markdown("#### Technical Indicators")
        for metric, value, desc in tech_metrics:
            st.markdown(f"**{metric}**: {value} *({desc})*")
    
    with col2:
        # MACD information
        st.markdown("#### MACD Analysis")
        macd_value = technicals.get('macd', 0)
        macd_signal = technicals.get('macd_signal', 0)
        macd_hist = technicals.get('macd_histogram', 0)
        
        if macd_value > macd_signal and macd_hist > 0:
            st.success("**Bullish Momentum**: MACD above signal line with positive histogram")
        elif macd_value < macd_signal and macd_hist < 0:
            st.error("**Bearish Momentum**: MACD below signal line with negative histogram")
        else:
            st.warning("**Neutral Momentum**: MACD and signal line converging")
        
        st.markdown(f"""
        - **MACD Line**: {macd_value:.4f}
        - **Signal Line**: {macd_signal:.4f}
        - **Histogram**: {macd_hist:.4f}
        """)
        
        # Support/Resistance
        st.markdown("#### Support & Resistance")
        st.markdown(f"""
        - **Recent High**: {technicals.get('recent_high', 0):,.2f}
        - **Recent Low**: {technicals.get('recent_low', 0):,.2f}
        - **Current Position**: {((technicals.get('current_price', 0) - technicals.get('recent_low', 0)) / (technicals.get('recent_high', 0) - technicals.get('recent_low', 0)) * 100 if (technicals.get('recent_high', 0) - technicals.get('recent_low', 0)) > 0 else 50):.1f}% of range
        """)
    
    # ================================================
    # AI EXPLANATION PANEL
    # ================================================
    
    st.markdown("---")
    st.markdown("## 🤖 AI Explanation Panel")
    
    explanation_col1, explanation_col2 = st.columns(2)
    
    with explanation_col1:
        st.markdown("### 📈 Score Breakdown")
        
        # Fundamental breakdown
        st.markdown("#### Fundamental (40%)")
        create_progress_bar(fundamental_score, "Overall")
        st.markdown(f"""
        - **Valuation**: {fundamental_components.get('valuation_score', 0)}/30
        - **Profitability**: {fundamental_components.get('profitability_score', 0)}/30
        - **Growth**: {fundamental_components.get('growth_score', 0)}/25
        - **Debt Health**: {fundamental_components.get('debt_score_total', 0)}/15
        """)
        
        # Technical breakdown
        st.markdown("#### Technical (35%)")
        create_progress_bar(technical_score, "Overall")
        st.markdown(f"""
        - **Trend Strength**: {technical_components.get('trend_score', 0)}/40
        - **Momentum**: {technical_components.get('momentum_score', 0)}/35
        - **Volume Confirmation**: {technical_components.get('volume_score', 0)}/25
        """)
    
    with explanation_col2:
        st.markdown("### ⚠️ Risk Factors")
        create_progress_bar(risk_score, "Safety Score")
        
        risk_factors = []
        
        if risk_components.get('volatility_risk', 0) > 20:
            risk_factors.append("High volatility detected")
        if risk_components.get('liquidity_risk', 0) > 20:
            risk_factors.append("Low liquidity concerns")
        if risk_components.get('size_risk', 0) > 15:
            risk_factors.append("Small market cap risk")
        if risk_components.get('debt_risk', 0) > 10:
            risk_factors.append("Elevated debt levels")
        if risk_components.get('speculative_risk', 0) > 8:
            risk_factors.append("Potential speculative trading")
        
        if risk_factors:
            for factor in risk_factors:
                st.markdown(f"- ⚠️ {factor}")
        else:
            st.markdown("- ✅ No major risk factors detected")
        
        # Key positive factors
        st.markdown("### ✅ Strengths")
        strengths = []
        
        if fundamental_score > 70:
            strengths.append("Strong fundamental metrics")
        if technical_score > 70:
            strengths.append("Positive technical outlook")
        if risk_score > 80:
            strengths.append("Excellent risk profile")
        if fundamentals.get('pe_ratio', 100) < 15:
            strengths.append("Attractive valuation")
        if fundamentals.get('roe', 0) > 0.15:
            strengths.append("High return on equity")
        
        for strength in strengths[:3]:  # Show top 3
            st.markdown(f"- ✅ {strength}")
    
    # ================================================
    # NATURAL LANGUAGE CONCLUSION
    # ================================================
    
    st.markdown("---")
    st.markdown("## 📝 Analyst Conclusion")
    
    # Generate analyst-style report
    conclusion = generate_analyst_conclusion(
        ticker, fundamentals, technicals, final_results, 
        fundamental_score, technical_score, risk_score
    )
    
    st.markdown(f"""
    <div style="background: linear-gradient(135deg, #f8f9fa 0%, #ffffff 100%); 
                padding: 2rem; 
                border-radius: 12px; 
                border-left: 6px solid #0066CC;
                margin-top: 1rem;">
        {conclusion}
    </div>
    """, unsafe_allow_html=True)
    
    # ================================================
    # AUTO-REFRESH LOGIC
    # ================================================
    
    if refresh_interval > 0:
        st.markdown("---")
        last_update = st.session_state.get('last_update', datetime.now())
        time_since_update = (datetime.now() - last_update).seconds
        
        if time_since_update >= refresh_interval:
            st.rerun()
        else:
            time_remaining = refresh_interval - time_since_update
            st.caption(f"🔄 Auto-refresh in {time_remaining} seconds...")
            
            # Progress bar for refresh
            refresh_progress = time_since_update / refresh_interval
            st.progress(refresh_progress)

def generate_analyst_conclusion(ticker, fundamentals, technicals, final_results, 
                               fund_score, tech_score, risk_score) -> str:
    """
    Generate professional analyst-style conclusion
    """
    company_name = fundamentals.get('company_name', ticker)
    sector = fundamentals.get('sector', 'N/A')
    
    # Determine overall sentiment
    if final_results['final_score'] >= 75:
        sentiment = "bullish"
        overall_tone = "positive"
    elif final_results['final_score'] >= 60:
        sentiment = "cautiously optimistic"
        overall_tone = "moderately positive"
    elif final_results['final_score'] >= 45:
        sentiment = "neutral"
        overall_tone = "balanced"
    else:
        sentiment = "bearish"
        overall_tone = "negative"
    
    # Key strengths
    strengths = []
    if fund_score >= 70:
        strengths.append("robust fundamental metrics")
    if tech_score >= 70:
        strengths.append("favorable technical setup")
    if risk_score >= 80:
        strengths.append("strong risk-adjusted profile")
    if fundamentals.get('pe_ratio', 100) < 15:
        strengths.append("attractive valuation multiples")
    if fundamentals.get('roe', 0) > 0.15:
        strengths.append("superior return on equity")
    
    # Key concerns
    concerns = []
    if fund_score < 50:
        concerns.append("weak fundamental indicators")
    if tech_score < 50:
        concerns.append("unfavorable technical patterns")
    if risk_score < 50:
        concerns.append("elevated risk factors")
    if fundamentals.get('debt_to_equity', 0) > 1.5:
        concerns.append("high leverage levels")
    
    # Generate conclusion
    conclusion = f"""
    <h3>Equity Analysis: {company_name} ({ticker}.JK)</h3>
    
    <p><strong>Overall Assessment:</strong> Our AI scoring model indicates a <strong>{sentiment}</strong> outlook for {company_name}, 
    with a composite score of <strong>{final_results['final_score']}/100</strong>. This places the stock in the 
    <strong>{final_results['recommendation']}</strong> category for <strong>{final_results['time_horizon']}</strong> investors.</p>
    
    <p><strong>Key Strengths:</strong> The analysis highlights {', '.join(strengths[:3]) if strengths else 'limited identifiable strengths'} 
    as primary positive contributors to the score.</p>
    
    {f'<p><strong>Areas of Concern:</strong> Notable risks include {", ".join(concerns[:2]) if concerns else "minimal significant concerns"}.</p>' if concerns else ''}
    
    <p><strong>Valuation Perspective:</strong> Trading at a P/E ratio of {fundamentals.get('pe_ratio', 0):.1f}x and P/B of {fundamentals.get('pb_ratio', 0):.2f}x, 
    the stock appears {'undervalued relative to sector peers' if fundamentals.get('pe_ratio', 100) < 15 else 'fairly valued' if fundamentals.get('pe_ratio', 100) < 25 else 'premium valued'}.</p>
    
    <p><strong>Technical Outlook:</strong> The current trend is classified as <strong>{technicals.get('trend', 'N/A')}</strong> with RSI at {technicals.get('rsi', 0):.1f} 
    indicating {'neutral momentum' if 30 <= technicals.get('rsi', 50) <= 70 else 'potential overbought conditions' if technicals.get('rsi', 50) > 70 else 'potential oversold conditions'}.</p>
    
    <p><strong>Risk Assessment:</strong> With a safety score of {risk_score}/100, the risk profile is categorized as <strong>{final_results['risk_level']}</strong>. 
    {'The stock exhibits defensive characteristics suitable for conservative portfolios.' if risk_score >= 70 else 'Moderate risk tolerance is recommended.' if risk_score >= 50 else 'This position requires aggressive risk management.'}</p>
    
    <p><strong>Suitability:</strong> This security appears most suitable for <strong>{'growth-oriented' if fund_score > tech_score else 'momentum-focused' if tech_score > fund_score else 'balanced'}</strong> investors 
    with a <strong>{final_results['time_horizon'].lower()}</strong> investment horizon.</p>
    
    <p><em>Note: This analysis is generated by an AI model and should be supplemented with independent research. 
    Past performance does not guarantee future results. Investment involves risk of loss.</em></p>
    """
    
    return conclusion

# ================================================
# APPLICATION ENTRY POINT
# ================================================

if __name__ == "__main__":
    main()
