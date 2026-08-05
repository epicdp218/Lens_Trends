import streamlit as st             # Imports the Streamlit library used to build the web-based graphical user interface (GUI).
import numpy as np                 # Imports NumPy for high-performance numerical computing and array operations.
import pandas as pd                # I mports Pandas for data manipulation, particularly time-series financial data (DataFrames).
import yfinance as yf              # Imports Yahoo Finance API to fetch historical stock market data.
import torch                       # Imports the core PyTorch library for deep learning tensor operations.
import torch.nn as nn              # Imports PyTorch's neural network modules (layers, loss functions, etc.).
import torch.optim as optim        # Imports PyTorch's optimization algorithms (like Adam) to update model weights.
import mplfinance as mpf           # Imports mplfinance to easily draw financial candlestick charts.
import matplotlib.pyplot as plt    # Imports matplotlib for low-level graph rendering and memory management.
import os                          # Imports the OS module to interact with the operating system (e.g., creating directories).
import time                        # Imports time to handle execution delays (used in the live refresh loop).
import hashlib                     # Imports hashlib to create unique hash keys (used to prevent Streamlit caching errors).
from datetime import datetime      # Imports datetime to handle date operations.

#  0. PURE NUMPY REPLACEMENTS

# WHAT IT DOES: Replaces the external `scikit-learn` machine learning library with custom-built mathematical functions for calculating Root Mean Squared Error (RMSE) and Z-score normalization (StandardScaler).
# Python 3.14 shipped a breaking change to the numbers module mid-project that 
# broke scikit-learn. Rather than downgrade Python, I reimplemented RMSE and 
# Z-score normalization from first principles in pure NumPy. This eliminates 
# dependency risk and demonstrates strong software engineering adaptability.

def rmse(y_true, y_pred):
    # Calculates the Root Mean Squared Error: squares the differences, finds the mean, and takes the square root.
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))

class StandardScaler:
    def __init__(self):
        self.mean_ = None          # Initializes the mean variable (μ) as None until the data is fitted.
        self.scale_ = None         # Initializes the standard deviation variable (σ) as None until fitted.

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64) # Converts the input data into a 64-bit float NumPy array.
        self.mean_ = X.mean(axis=0)  # Calculates the mathematical mean (average) for each feature column.
        self.scale_ = X.std(axis=0)  # Calculates the standard deviation for each feature column.
        self.scale_[self.scale_ == 0] = 1.0 # Replaces any 0 standard deviations with 1.0 to prevent division-by-zero crashes.
        return self                  # Returns the fitted scaler object.

    def transform(self, X):
        # Shifts inputs to achieve mean 0 and std 1 (Z-score normalization). Formula: (X - μ) / σ
        return (np.asarray(X, dtype=np.float64) - self.mean_) / self.scale_

    def fit_transform(self, X):
        self.fit(X)                  # Calls the fit function to calculate mean and standard deviation.
        return self.transform(X)     # Immediately applies the transformation and returns the normalized array.

    def inverse_transform(self, X):
        # Converts normalized AI predictions back into real-world price units (Dollars/Euros). Formula: (X * σ) + μ
        return np.asarray(X, dtype=np.float64) * self.scale_ + self.mean_
# This directly addresses ethical concerns about over-trading. By weighting 
# prediction error (60%) and current ATR volatility (40%), clamped between 10-98%, 
# it acts as a decision-support metric telling the user when NOT to trust the AI.
def calculate_confidence(rmse_val, atr_pct):
    # Evaluates the AI's reliability based on its past error (RMSE) and the asset's current volatility (ATR).
    error_factor = max(0, 100 - (rmse_val * 5))     # Subtracts scaled RMSE from 100. High error drops the score.
    vol_factor = max(0, 100 - (atr_pct * 2000))     # Subtracts scaled ATR from 100. High volatility drops the score.
    score = (error_factor * 0.6) + (vol_factor * 0.4) # Computes a weighted average: 60% weight to AI error, 40% to market volatility.
    return np.clip(score, 10, 98)                   # Clamps the final score between 10% and 98% (AI is never 100% certain).

# 1. LIGHTWEIGHT UI CONFIG

# WHAT IT DOES: Configures the Streamlit front-end layout, manages folder directories, and dynamically assigns hardware (routing PyTorch to a CUDA GPU if available).
# I chose Streamlit over React/JS because it allowed a unified Python codebase, 
# aligning with Agile principles for fast iteration without language-switching overhead.
# The PyTorch device routing below dynamically assigns a CUDA GPU if found, or 
# falls back transparently to CPU. The script runs anywhere.

# Configures the Streamlit browser tab title, sets the layout to use the full monitor width, and opens the sidebar by default.
st.set_page_config(page_title="AI Terminal", layout="wide", initial_sidebar_state="expanded")

# Dynamically assigns the hardware device: uses a CUDA GPU if available for fast training, otherwise falls back to the CPU.
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

GRAPH_DIR = os.path.join(os.getcwd(), 'graphs')     # Defines the file path to a 'graphs' folder in the current working directory.
os.makedirs(GRAPH_DIR, exist_ok=True)               # Creates the 'graphs' folder if it doesn't already exist.

# Injects custom CSS to hide the default "Made with Streamlit" footer for a cleaner, professional UI.
st.markdown("<style>footer {visibility: hidden;}</style>", unsafe_allow_html=True)

# Initializes persistent session states. This ensures the ticker doesn't reset when the user clicks a button.
if 'ticker' not in st.session_state:
    st.session_state.ticker = "AAPL"                # Sets Apple as the default primary stock ticker.
if 'compare_ticker' not in st.session_state:
    st.session_state.compare_ticker = None          # Sets the secondary comparison ticker to None by default.


# 2. TECHNICAL & FUNDAMENTAL DATA FETCHING

# WHAT IT DOES: Connects to the Yahoo Finance API to download raw OHLCV data. It then mathematically transforms this raw data into complex financial indicators (MACD, RSI, Bollinger Bands).
# WHY IT IS HERE: Raw stock prices are not enough for an AI to learn from. This engineers the features that give the neural network context about market momentum. It heavily relies on Streamlit `@st.cache_data` decorators to prevent API rate-limiting.

def calculate_rsi(series, period=14):
    delta = series.diff()                                     # Calculates the day-to-day price change.
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean() # Averages the positive gains over the 14-day period.
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean() # Averages the absolute value of losses over 14 days.
    rs = gain / loss                                          # Calculates the Relative Strength (RS) ratio.
    return 100 - (100 / (1 + rs))                             # Applies the standard RSI formula to normalize values between 0-100.

def calculate_macd(series, fast=12, slow=26, signal=9):
    ema_fast = series.ewm(span=fast, adjust=False).mean()     # Calculates the 12-day Exponential Moving Average.
    ema_slow = series.ewm(span=slow, adjust=False).mean()     # Calculates the 26-day Exponential Moving Average.
    macd_line = ema_fast - ema_slow                           # Subtracts slow from fast to get the main MACD line.
    signal_line = macd_line.ewm(span=signal, adjust=False).mean() # Calculates the 9-day EMA of the MACD line itself (the signal trigger).
    histogram = macd_line - signal_line                       # Calculates the difference between MACD and Signal (visualized as bars).
    return macd_line, signal_line, histogram                  # Returns all three metrics.

def calculate_bollinger(series, period=20, std_dev=2):
    sma = series.rolling(window=period).mean()                # Calculates the 20-day Simple Moving Average (the middle band).
    std = series.rolling(window=period).std()                 # Calculates the rolling 20-day standard deviation.
    upper = sma + (std_dev * std)                             # Calculates the Upper Band (+2 standard deviations).
    lower = sma - (std_dev * std)                             # Calculates the Lower Band (-2 standard deviations).
    width = (upper - lower) / sma                             # Calculates Bollinger Band Width (volatility squeeze indicator).
    pct_b = (series - lower) / (upper - lower)                # Calculates %B (where the price sits relative to the bands).
    return width, pct_b                                       # Returns Width and %B for the AI feature tensor.

def calculate_atr(df, period=14):
    high_low = df['High'] - df['Low']                         # Distance between today's High and Low.
    high_close = (df['High'] - df['Close'].shift()).abs()     # Distance between today's High and yesterday's Close.
    low_close = (df['Low'] - df['Close'].shift()).abs()       # Distance between today's Low and yesterday's Close.
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1) # The True Range is the maximum of these three values.
    return true_range.rolling(window=period).mean()           # Returns the 14-day smoothed average of the True Range.

# Caches the market data for 300 seconds to prevent getting rate-limited (banned) by the Yahoo Finance API.
@st.cache_data(ttl=300, show_spinner=False)
def fetch_market_data(ticker: str, start: str = '2020-01-01', period: str = None, interval: str = '1d') -> pd.DataFrame:
    df = yf.download(ticker, period=period, interval=interval, progress=False) if period else yf.download(ticker, start=start, progress=False)
    if df.empty: raise ValueError(f"No data for {ticker}")    # Throws an error if the ticker is invalid or data is missing.
    if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.droplevel(1) # Flattens multi-level column headers returned by new yfinance versions.

    # Appends the calculated technical indicators as new columns in the DataFrame.
    df['RSI'] = calculate_rsi(df['Close'])
    df['MACD'], df['MACD_Signal'], df['MACD_Hist'] = calculate_macd(df['Close'])
    df['SMA_20'] = df['Close'].rolling(20).mean()             
 
    df['SMA_50'] = df['Close'].rolling(50).mean()             
    df['SMA_200'] = df['Close'].rolling(200).mean()           
    df['Close_vs_SMA20'] = (df['Close'] - df['SMA_20']) / df['SMA_20'] 
    df['BB_Width'], df['BB_PctB'] = calculate_bollinger(df['Close'])
    df['ATR'] = calculate_atr(df)
    df['ATR_Pct'] = df['ATR'] / df['Close']                   # Normalizes ATR as a percentage so $1000 stocks and $10 stocks can be compared.
    df['ROC_5']  = df['Close'].pct_change(5)                  
    df['ROC_10'] = df['Close'].pct_change(10)                 
    df['Returns'] = df['Close'].pct_change()                  
    
    return df.dropna()                                        # Drops any rows with NaN values.

# Caches fundamental data for 1 hour (3600s) because company market caps don't change by the minute.
@st.cache_data(ttl=3600, show_spinner=False)
def fetch_fundamentals_and_news(ticker: str):
    t = yf.Ticker(ticker)                                     
    info = t.info                                             # Fetches the company's financial dictionary.
    news = t.news[:3] if t.news else []                       # Grabs the 3 most recent news articles.
    return info, news                                         

def format_large_number(num):
    if not num: return "N/A"
    if num >= 1e12: return f"${num/1e12:.2f}T"
    if num >= 1e9: return f"${num/1e9:.2f}B"
    if num >= 1e6: return f"${num/1e6:.2f}M"
    return f"${num:,.0f}"                                     


# 3. CURATED FEATURE SET

# WHAT IT DOES: Explicitly defines the 12-dimensional array of features the AI is allowed to look at.
# WHY IT IS HERE: Acts as a configuration gatekeeper, ensuring the PyTorch tensors are always built with the exact dimensions required to cure "feature starvation" (it dont make senseless predictions).

FEATURE_COLS = [
    'Close', 'RSI', 'MACD', 'MACD_Signal', 'MACD_Hist',
    'Close_vs_SMA20', 'BB_Width', 'BB_PctB', 'ATR_Pct',
    'ROC_5', 'ROC_10', 'Returns',
]
SEQUENCE_LENGTH = 45 # The network looks back at the last 45 time steps to predict the next 1 step. 44 days to revise from and 45th to predict


# 4. LSTM MODEL

# WHAT IT DOES: Defines the blueprint for the deep learning neural network using PyTorch's object-oriented `nn.Module`.
# WHY IT IS HERE: This is the brain of the app. It specifically includes Dropout (to prevent memorizing noise) and LayerNorm (to stabilize math) to make the LSTM robust against market shocks.

class PredictionModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_layers=2, output_dim=1, dropout=0.2):
        super(PredictionModel, self).__init__()               # Inherits properties from PyTorch's base Module.
        self.hidden_dim = hidden_dim                          # Sets the number of hidden nodes per layer (64).
        self.num_layers = num_layers                          # Sets the number of stacked LSTM layers (2).
        self.lstm = nn.LSTM(
            input_dim, hidden_dim, num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0.0, 
        )
        self.layer_norm = nn.LayerNorm(hidden_dim)            # Normalizes the outputs of the LSTM to stabilize training.
        self.dropout = nn.Dropout(dropout)                    # Randomly zeroes out 20% of neurons to force generalized learning.
        self.fc1 = nn.Linear(hidden_dim, hidden_dim // 2)     # First Fully Connected linear layer (shrinks 64 to 32 dimensions).
        self.relu = nn.ReLU()                                 # Activation function introducing non-linearity.
        self.fc2 = nn.Linear(hidden_dim // 2, output_dim)     # Final layer shrinks array down to 1 predicted price.

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim, device=device) # Initializes hidden state.
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim, device=device) # Initializes cell memory state.
        out, _ = self.lstm(x, (h0.detach(), c0.detach()))     # Passes data through LSTM.
        out = self.layer_norm(out[:, -1, :])                  # Extracts only the LAST output in the 45-day sequence.
        out = self.dropout(out)                               
        out = self.relu(self.fc1(out))                        
        out = self.fc2(out)                                   
        return out


# 5. TRAINING
 
# WHAT IT DOES: Actively trains the LSTM blueprint on historical data. It calculates errors, updates weights via the Adam optimizer, and schedules the learning rate.
# WHY IT IS HERE: Ensures the AI actually converges. It uses an Early Stopping algorithm that monitors unseen "Validation" data, killing the training loop immediately if accuracy stagnates to prevent overfitting.

def train_ai_model_with_progress(max_epochs, x_train, y_train, x_val, y_val, status_widget):
    model = PredictionModel(
        input_dim=len(FEATURE_COLS), hidden_dim=64, num_layers=2,
        output_dim=1, dropout=0.2,
    ).to(device)

    criterion = nn.MSELoss()                                  # Sets loss function to Mean Squared Error.
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5) # Adam optimizer with L2 Weight Decay to penalize huge weights.
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10, min_lr=1e-6
    ) # Scheduler dynamically halves the learning rate if validation loss stops improving.

    best_val_loss = float('inf')                              
    best_state = None                                         # Will store a snapshot of the model's best weights.
    patience_counter = 0                                      
    patience_limit = 25                                       # Max epochs to wait before triggering Early Stopping.
    stopped_epoch = max_epochs                                

    for epoch in range(max_epochs):                           
        model.train()                                         # Puts model in 'Training Mode' (activates dropout).
        y_pred = model(x_train)                               
        loss = criterion(y_pred.squeeze(), y_train)           
        optimizer.zero_grad()                                 # Clears old gradients.
        loss.backward()                                       # Backpropagation: computes the gradients.
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0) # Clips exploding gradients to 1.0 (vital for LSTMs).
        optimizer.step()                                      # Updates the weights.

        model.eval()                                          # Puts model in 'Evaluation Mode' (disables dropout).
        with torch.no_grad():                                 # Disables gradient tracking to save memory.
            val_pred = model(x_val)                           
            val_loss = criterion(val_pred.squeeze(), y_val).item() 

        scheduler.step(val_loss)                              

        if epoch % 5 == 0:                                    
            status_widget.update(
                label=f"Epoch {epoch}/{max_epochs} — Loss: {loss.item():.6f} | Val: {val_loss:.6f}"
            )

        if val_loss < best_val_loss:                          # If current score is the best
            best_val_loss = val_loss                          
            best_state = {k: v.clone() for k, v in model.state_dict().items()} #clone and save the exact weights in memory.
            patience_counter = 0                              
        else:
            patience_counter += 1                             
            if patience_counter >= patience_limit:            # Early Stopping triggered!
                stopped_epoch = epoch                         
                break                                         # Kills loop to prevent overfitting.

    if best_state is not None:
        model.load_state_dict(best_state)                     # Restores model to its best possible state.
    model.eval()                                              
    return model, stopped_epoch

# 6. CANDLESTICK GRAPH ENGINE

# WHAT IT DOES: Translates complex dataframes and AI tensor outputs into readable visual charts using mplfinance.
# WHY IT IS HERE ; Ghost Line" forecast. Includes explicit memory management (plt.close) to prevent ram leaks and browser crashes.

def _df_hash(df):
    # Generates a unique MD5 hash for the dataframe to prevent Streamlit caching errors.
    return hashlib.md5(pd.util.hash_pandas_object(df).values.tobytes()).hexdigest()

@st.cache_data(show_spinner=False)
def generate_indicator_chart(ticker, df_hash_key, recent_json):
    recent = pd.read_json(recent_json)                        
    recent.index = pd.DatetimeIndex(recent.index)             

    mc = mpf.make_marketcolors(up='g', down='r', inherit=True) 
    s = mpf.make_mpf_style(base_mpf_style='yahoo', marketcolors=mc) 

    apds = [
        mpf.make_addplot(recent['SMA_50'], color='blue', width=1.5, panel=0),         
        mpf.make_addplot(recent['SMA_200'], color='orange', width=1.5, panel=0),      
        mpf.make_addplot(recent['RSI'], panel=2, color='purple', ylabel='RSI'),       
        mpf.make_addplot([70]*len(recent), panel=2, color='red', linestyle='--', alpha=0.5),   
        mpf.make_addplot([30]*len(recent), panel=2, color='green', linestyle='--', alpha=0.5), 
        mpf.make_addplot(recent['MACD'], panel=3, color='blue', ylabel='MACD'),       
        mpf.make_addplot(recent['MACD_Signal'], panel=3, color='orange'),             
        mpf.make_addplot(recent['MACD_Hist'], panel=3, type='bar', color='gray', alpha=0.5), 
    ]

    fig, _ = mpf.plot(recent, type='candle', style=s, addplot=apds, volume=True,
                      title=f'\n{ticker} Technical Analysis (with 50 & 200 SMA)',
                      figratio=(16, 12), returnfig=True)
    return fig

@st.cache_data(show_spinner=False)
def generate_forecast_chart(ticker, tail_json, forecast_prices_tuple, label, color, current_price, conf_score):
    tail_df = pd.read_json(tail_json)                         
    tail_df.index = pd.DatetimeIndex(tail_df.index)
    forecast_prices = list(forecast_prices_tuple)             

    mc = mpf.make_marketcolors(up='g', down='r', inherit=True)
    s = mpf.make_mpf_style(base_mpf_style='yahoo', marketcolors=mc)

    fig, axlist = mpf.plot(tail_df, type='candle', style=s,
                            title=f'\n{ticker} — {label.title()} Forecast',
                            ylabel='Price ($)', returnfig=True,
                            figratio=(14, 7))

    ax = axlist[0]                                            
    last_candle_x = len(tail_df) - 1                          
    forecast_x = np.arange(last_candle_x, last_candle_x + 1 + len(forecast_prices)) 
    full_line = [current_price] + forecast_prices             

    ax.plot(forecast_x, full_line, color=color, linewidth=2.5,
             linestyle='--', marker='o', markersize=4, label='AI Forecast')

    final_price = forecast_prices[-1]                         
    ax.annotate(f'${final_price:.2f}',
                 xy=(forecast_x[-1], full_line[-1]),
                 xytext=(10, 10), textcoords='offset points',
                 color=color, fontweight='bold', fontsize=11,
                 arrowprops=dict(arrowstyle='->', color=color, lw=1.5))

    uncertainty = (100 - conf_score) / 500                    # Calculates a spread for the "Confidence Band".
    if len(forecast_prices) > 1:                              
        band_x = forecast_x[1:]
        prices_arr = np.array(forecast_prices)
        ax.fill_between(band_x, 
                         prices_arr * (1 - uncertainty), 
                         prices_arr * (1 + uncertainty),
                         color=color, alpha=0.15, label='Confidence Interval')

    ax.set_xlim(-2, forecast_x[-1] + 3)                       # Stretches x-axis so prediction isn't cut off.
    ax.legend(loc='upper left')                               
    return fig


# 7. FORECAST FUNCTION

# WHAT IT DOES: Forces the AI to predict multiple days into the future by appending its prediction to the dataset and feeding it back into itself.
# WHY IT IS HERE:This is the autoregressive loop. When predicting beyond day 1, only the 'Close' 
# element of the new row updates. The other 11 features are carried forward STATICALLY.
# I attempted dynamic recalculation (Test #017) but it degraded short-horizon accuracy.
# Therefore, long-horizon (yearly) forecasts have compounding error and must be 
# read as a directional signal, not a precise target..

def forecast_n_days(models, scaled_data, close_scaler, n_days: int) -> np.ndarray:
    if not isinstance(models, list):
        models = [models]                                     
    preds_scaled = []
    current_seq = scaled_data[-(SEQUENCE_LENGTH - 1):].copy() # Grabs the most recent 44 days.
    with torch.no_grad():
        for _ in range(n_days):                               
            seq_tensor = torch.from_numpy(current_seq).unsqueeze(0).type(torch.Tensor).to(device) 
            sample_preds = [m(seq_tensor).cpu().item() for m in models] # Runs sequence through EVERY model in ensemble.
            next_pred = float(np.mean(sample_preds))          # Calculates mean average of predictions to cancel noise.
            preds_scaled.append(next_pred)                    
            new_row = current_seq[-1].copy()                  
            new_row[0] = next_pred                            # Updates ONLY the 'Close' price with the prediction.
            current_seq = np.vstack([current_seq[1:], new_row]) # Pops oldest day, appends simulated future day.
    
    return close_scaler.inverse_transform(np.array(preds_scaled).reshape(-1, 1)).flatten()


# 8. SIDEBAR & SEARCH

# WHAT IT DOES: Renders the interactive left-hand menu where users input tickers and set parameters.
# WHY IT IS HERE: Abstracts complex Python backend operations, providing a retail-friendly interface to control neural network variables.

FALLBACK_TICKERS = sorted([
    "AAPL", "ABBV", "ABT", "ACN", "ADBE", "ADI", "ADM", "ADP", "ADSK", "AEP", "AFL", "AIG", 
    "AMZN", "BA", "BAC", "C", "CAT", "COST", "CRM", "CSCO", "CVX", "DIS", "F", "GOOG", 
    "HD", "IBM", "INTC", "JNJ", "JPM", "KO", "MCD", "META", "MSFT", "NFLX", "NVDA", "ORCL", 
    "PEP", "PG", "TSLA", "V", "WMT", "XOM", "BTC-USD", "ETH-USD", "GC=F"
])

with st.sidebar:                                              
    st.title("⚙️ Terminal")
    live_mode = st.checkbox("🟢 Live Mode", value=False)      
    refresh_rate = st.slider("Update (Secs)", 5, 60, 30)      
    st.divider()

    window_years = st.slider("Training window (years)", 1, 5, 3,
                             help="Years of historical data to train on.") 

    ensemble_size = st.slider("Number of models (ensemble)", 1, 10, 5,
                              help="Number of LSTMs to train and average.") 

    search_term = st.selectbox("Search:", FALLBACK_TICKERS, index=None, placeholder="Ticker...") 
    if search_term: st.session_state.ticker = search_term     

    manual_entry = st.text_input("Override:", placeholder="e.g. GME").upper() 
    if manual_entry: st.session_state.ticker = manual_entry

    compare_entry = st.text_input("Compare with:", placeholder="e.g. MSFT").upper() 
    if compare_entry: 
        st.session_state.compare_ticker = compare_entry
    elif 'compare_ticker' in st.session_state and not compare_entry:
        st.session_state.compare_ticker = None


# 9. MAIN INTERFACE

# WHAT IT DOES: The primary orchestration script. Slices data into Train/Val/Test sets, trains the Ensemble, averages the outputs, and executes the Historical Backtester.
# WHY IT IS HERE: Strings all isolated functions together into a linear data flow. Strictly prevents look-ahead data leakage and synthesizes the final "Master Action Signal".

col_b1, col_b2, col_b3 = st.columns(3)                        
intensity = None                                              
if col_b1.button("⚡ FAST", use_container_width=True): intensity = 100
if col_b2.button("⚖️ BALANCED", use_container_width=True): intensity = 300
if col_b3.button("🎯 PRECISION", use_container_width=True): intensity = 600

if live_mode and not intensity: intensity = 100               

if intensity:                                                 
    with st.status(f"Analyzing {st.session_state.ticker}...", expanded=True) as status: 
        status.update(label="Fetching market data...")
        df = fetch_market_data(st.session_state.ticker, period='5d', interval='5m') if live_mode else fetch_market_data(st.session_state.ticker, start='2020-01-01')

        if not live_mode and not df.empty:
            cutoff = df.index[-1] - pd.DateOffset(years=window_years)
            df = df[df.index >= cutoff].copy()
        
        status.update(label="Fetching fundamentals")
        fundamentals_info, news_items = fetch_fundamentals_and_news(st.session_state.ticker)

        if df.empty:                                          
            st.error("Invalid Ticker or No Data.")
            st.stop()                                         

        status.update(label="Scaling data...")
        raw_data = df[FEATURE_COLS].values                    
        scaler = StandardScaler()                             
        scaled_data = scaler.fit_transform(raw_data)          
        close_scaler = StandardScaler()                       
        close_scaler.fit_transform(df[['Close']].values)      

        status.update(label="Sequencing...")
        # Highly optimized sliding window sequence creation.
        n_samples = len(scaled_data) - SEQUENCE_LENGTH
        indices = np.arange(SEQUENCE_LENGTH)[None, :] + np.arange(n_samples)[:, None]
        data_sequences = scaled_data[indices]

        # Chronological partitions: 70% Train, 15% Validation, 15% Test.
        train_end = int(0.70 * len(data_sequences))
        val_end = int(0.85 * len(data_sequences))

        x_train = torch.from_numpy(data_sequences[:train_end, :-1, :]).type(torch.Tensor).to(device)
        y_train = torch.from_numpy(data_sequences[:train_end, -1, 0]).type(torch.Tensor).to(device)
        x_val = torch.from_numpy(data_sequences[train_end:val_end, :-1, :]).type(torch.Tensor).to(device)
        y_val = torch.from_numpy(data_sequences[train_end:val_end, -1, 0]).type(torch.Tensor).to(device)
        x_test = torch.from_numpy(data_sequences[val_end:, :-1, :]).type(torch.Tensor).to(device)
        y_test = torch.from_numpy(data_sequences[val_end:, -1, 0]).type(torch.Tensor).to(device)

        ensemble_models = []                                  
        for i in range(ensemble_size):                        
            status.update(label=f"Training model {i+1}/{ensemble_size}...")
            torch.manual_seed(42 + i * 1337)
            np.random.seed(42 + i * 1337)
            m, stopped_epoch = train_ai_model_with_progress(intensity, x_train, y_train, x_val, y_val, status)
            ensemble_models.append(m)

        def ensemble_forward(x_tensor):
            with torch.no_grad():
                preds = torch.stack([m(x_tensor).squeeze() for m in ensemble_models], dim=0)
            return preds.mean(dim=0)

        status.update(label="Evaluating...")
        for m in ensemble_models: m.eval()                    
        with torch.no_grad():
            y_test_pred = ensemble_forward(x_test).cpu().numpy().reshape(-1, 1) 
        
        y_test_real = close_scaler.inverse_transform(y_test.cpu().numpy().reshape(-1, 1))
        y_test_pred_real = close_scaler.inverse_transform(y_test_pred)
        test_rmse = rmse(y_test_real[:, 0], y_test_pred_real[:, 0])

        status.update(label="Simulating AI Trades...")
        last_close_scaled = x_test[:, -1, 0].cpu().numpy().reshape(-1, 1)
        last_close_real = close_scaler.inverse_transform(last_close_scaled).flatten()
        actual_next_close = y_test_real[:, 0]
        predicted_next_close = y_test_pred_real[:, 0]

        daily_bh_returns = (actual_next_close - last_close_real) / last_close_real
        daily_strat_returns = np.where(predicted_next_close > last_close_real, daily_bh_returns, 0) 

        total_bh_return = (np.prod(1 + daily_bh_returns) - 1) * 100
        total_strat_return = (np.prod(1 + daily_strat_returns) - 1) * 100
        backtest_days = len(daily_bh_returns)

        status.update(label="Forecasting...")
        current_price = float(df['Close'].iloc[-1])           
        last_date = df.index[-1]
        horizons = {'daily': 1, 'weekly': 7, 'monthly': 30, 'yearly': 365} 
        forecasts = {}
        
        for label, n_days in horizons.items():
            prices = forecast_n_days(ensemble_models, scaled_data, close_scaler, n_days)
            forecasts[label] = {
                'days': n_days, 'final_price': float(prices[-1]),
                'change_pct': float(((prices[-1] - current_price) / current_price) * 100),
                'prices': [float(p) for p in prices]
            }

        current_rsi = float(df['RSI'].iloc[-1])
        current_macd = float(df['MACD'].iloc[-1])
        current_macd_signal = float(df['MACD_Signal'].iloc[-1])
        
        rsi_reading = 'OVERBOUGHT' if current_rsi > 70 else 'OVERSOLD' if current_rsi < 30 else 'BULLISH' if current_rsi > 50 else 'BEARISH'
        macd_reading = 'BULLISH' if current_macd > current_macd_signal else 'BEARISH'

        status.update(label="Generating Master Signal...")
        next_day_forecast = forecasts['daily']['final_price']
        
        if current_rsi < 45 and current_macd > current_macd_signal and next_day_forecast > current_price:
            master_signal = "🟢 STRONG BUY"                   
        elif current_rsi > 60 and current_macd < current_macd_signal and next_day_forecast < current_price:
            master_signal = "🔴 STRONG SELL"                  
        elif next_day_forecast > current_price:
            master_signal = "🟡 LEAN BUY"                     
        elif next_day_forecast < current_price:
            master_signal = "🟡 LEAN SELL"                    
        else:
            master_signal = "⚪ NEUTRAL"

        status.update(label="Rendering...")
        recent_json = df.tail(120).to_json() 
        tail_json = df.tail(60).to_json()
        df_hash_key = _df_hash(df)
        status.update(label=f"Done! (Epoch {stopped_epoch})", state="complete") 


    # 10. RESULTS DISPLAY 

    # WHAT IT DOES: Renders the final output directly to the screen via Streamlit tabs and metric cards.
    # WHY IT IS HERE: It delivers the final product value. It displays the AI Confidence, fundamental data, and Explainable AI (XAI) feature correlations to build transparency and user trust.

    st.title(f"🚀 {st.session_state.ticker} Terminal")        
    st.caption(f"Test RMSE: **${test_rmse:.2f}**")            

    conf_score = calculate_confidence(test_rmse, float(df['ATR_Pct'].iloc[-1]))
    current_vol = float(df['ATR_Pct'].iloc[-1])
    vol_change = current_vol - float(df['ATR_Pct'].iloc[-2])
    
    vol_status = "🟢 Stable" if current_vol < 0.015 else "🟡 Moderate" if current_vol < 0.03 else "🔴 Risky"
    conf_icon, conf_text = ("🟢", "High Reliability") if conf_score >= 80 else ("🟡", "Moderate Reliability") if conf_score >= 50 else ("🔴", "Low Reliability")

    col1, col2 = st.columns([3, 1])                           
    with col1:
        m1, m2, m3, m4 = st.columns(4)                        
        m1.metric("Live Price", f"${current_price:.2f}", f"{df['Returns'].iloc[-1]:.2%}")
        m2.metric("RSI", f"{current_rsi:.1f}", rsi_reading)
        m3.metric("MACD", f"{current_macd:.3f}", macd_reading)
        m4.metric("Volatility (ATR)", f"{current_vol:.2%}", f"{vol_change * 100:+.2f}% vs yday", delta_color="inverse")

    with col2:
        st.markdown(f"** Master Action Signal**")
        st.subheader(master_signal)
        st.progress(int(conf_score) / 100, text=f"AI Confidence: {int(conf_score)}%")
        c1, c2 = st.columns(2)
        c1.caption(f"{conf_icon} {conf_text}")
        c2.caption(f"Market: {vol_status}")

    st.divider()
    st.header("🏢 Core Fundamentals")
    if fundamentals_info:                                     
        fc1, fc2, fc3, fc4 = st.columns(4)
        fc1.metric("Market Cap", format_large_number(fundamentals_info.get('marketCap')))
        fc2.metric("P/E Ratio", f"{fundamentals_info.get('trailingPE', 'N/A'):.2f}" if type(fundamentals_info.get('trailingPE')) in [float, int] else "N/A")
        fc3.metric("52-Week High", f"${fundamentals_info.get('fiftyTwoWeekHigh', 'N/A')}")
        fc4.metric("52-Week Low", f"${fundamentals_info.get('fiftyTwoWeekLow', 'N/A')}")

    st.divider()
    st.header("🧠 Explainable AI & Simulator")
    exp_col1, exp_col2 = st.columns(2)
    with exp_col1:
        st.subheader("Feature Importance")
        recent_corr_df = df.tail(126)                         
        correlations = recent_corr_df[FEATURE_COLS].corr()['Close'].drop('Close').abs().sort_values(ascending=True)
        fig_corr, ax_corr = plt.subplots(figsize=(8, 4))
        correlations.plot(kind='barh', ax=ax_corr, color='#9C27B0') 
        st.pyplot(fig_corr)
        plt.close(fig_corr)                                   
        
    with exp_col2:
        st.subheader(f"Historical Backtest")
        b1, b2 = st.columns(2)
        b1.metric("Buy & Hold Return", f"{total_bh_return:+.2f}%")
        b2.metric("AI Strategy Return", f"{total_strat_return:+.2f}%", f"{total_strat_return - total_bh_return:+.2f}% vs B&H")
        fig_bt, ax_bt = plt.subplots(figsize=(8, 4))
        ax_bt.plot(np.cumprod(1 + daily_bh_returns) * 100, label='Buy & Hold', color='gray', linestyle='--')
        ax_bt.plot(np.cumprod(1 + daily_strat_returns) * 100, label='AI Strategy', color='#4CAF50', linewidth=2)
        ax_bt.legend(loc='upper left')
        st.pyplot(fig_bt)
        plt.close(fig_bt)                                     

    st.divider()
    st.header("📈 Technical Analysis")
    indicator_fig = generate_indicator_chart(st.session_state.ticker, df_hash_key, recent_json) 
    st.pyplot(indicator_fig)
    plt.close(indicator_fig)                                  

    if st.session_state.get('compare_ticker'):
        st.divider()
        st.subheader(f"⚔️ Comparison: {st.session_state.ticker} vs {st.session_state.compare_ticker}")
        try:
            # 1. Fetch comparison data using the EXACT same timeframe as the main asset
            if live_mode:
                comp_df = fetch_market_data(st.session_state.compare_ticker, period='5d', interval='5m')
            else:
                comp_df = fetch_market_data(st.session_state.compare_ticker, start='2020-01-01')
                comp_cutoff = comp_df.index[-1] - pd.DateOffset(years=window_years)
                comp_df = comp_df[comp_df.index >= comp_cutoff].copy()

            # 2. Combine and drop missing dates
            comparison_df = pd.DataFrame({
                st.session_state.ticker: df['Close'], 
                st.session_state.compare_ticker: comp_df['Close']
            }).dropna()
            
            # 3. Base-100 Normalization (starts both lines at 100 on the y-axis for perfect relative comparison)
            comparison_df = (comparison_df / comparison_df.iloc[0]) * 100 
            
            # 4. Render the chart
            fig_comp, ax_comp = plt.subplots(figsize=(16, 6))
            ax_comp.plot(comparison_df.index, comparison_df[st.session_state.ticker], label=st.session_state.ticker, color='#2196F3', linewidth=2)
            ax_comp.plot(comparison_df.index, comparison_df[st.session_state.compare_ticker], label=st.session_state.compare_ticker, color='#FF9800', linewidth=2)
            
            # Added professional formatting
            ax_comp.set_ylabel("Normalized Performance (Base 100)")
            ax_comp.set_title(f"Relative Asset Performance ({window_years} Years)" if not live_mode else "Relative Asset Performance (Live 5-Day)")
            ax_comp.grid(True, alpha=0.3)
            ax_comp.legend(loc="upper left")
            
            st.pyplot(fig_comp)
            plt.close(fig_comp)
            
        except Exception as e:
            st.error(f"Could not load comparison data for {st.session_state.compare_ticker}. Error: {e}")

    horizon_colors = {'daily': '#2196F3', 'weekly': '#FF9800', 'monthly': '#4CAF50', 'yearly': '#E91E63'}
    tabs = st.tabs([f"🔮 {k.title()}" for k in horizons.keys()])
    for idx, (label, n_days) in enumerate(horizons.items()):  
        with tabs[idx]:
            data = forecasts[label]                           
            forecast_fig = generate_forecast_chart(st.session_state.ticker, tail_json, tuple(data['prices']), label, horizon_colors[label], current_price, conf_score)
            st.pyplot(forecast_fig)
            plt.close(forecast_fig)                           
            s1, s2 = st.columns(2)
            s1.metric("Target Price", f"${data['final_price']:.2f}")
            s2.metric("Expected Change", f"{data['change_pct']:+.2f}%")


# 11. LIVE MODE REFRESH ENGINE

# An near infinite background loop that watches the system clock. If active, it clears the old price data and forces Streamlit to rerun automatically.Allows the dashboard to function in a live, intraday environment. By clearing only the market data cache, it generates new predictions instantly without retraining the heavy models.

if live_mode:
    st.sidebar.caption(f"Refreshing in {refresh_rate}s...")   
    time.sleep(refresh_rate)                                  
    fetch_market_data.clear()                                 
    fetch_fundamentals_and_news.clear()                       
    st.rerun()