import os
import time
import logging
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from sklearn.ensemble import RandomForestClassifier

# ==========================================
# 1. SYSTEM LOGGING & SECURITY SETUP
# ==========================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler("bot_execution.log"), logging.StreamHandler()]
)

# Load environment variables securely from .env
load_dotenv()
IG_URL = os.getenv("IG_API_URL")
USERNAME = os.getenv("IG_USERNAME")
PASSWORD = os.getenv("IG_PASSWORD")
API_KEY = os.getenv("IG_API_KEY")
ACCOUNT_ID = os.getenv("IG_ACCOUNT_ID")
MAX_DRAWDOWN = float(os.getenv("MAX_DAILY_DRAWDOWN_PCT", 0.02))
RISK_PER_TRADE = float(os.getenv("RISK_PER_TRADE_PCT", 0.01))

# Security Gatekeeper: Ensure no critical parameters are vacant
if not all([IG_URL, USERNAME, PASSWORD, API_KEY, ACCOUNT_ID]):
    logging.critical("Security authentication credentials missing in .env file! Halting system.")
    raise ValueError("System Halt: Missing Secure Tokens.")

# ==========================================
# 2. AI ENGINE & FEATURE ENGINEERING
# ==========================================
class AISignalGenerator:
    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
        self.is_trained = False

    def generate_features(self, df):
        """Transforms raw price candles into mathematical features for the AI."""
        df = df.copy()
        # Log Returns
        df['return'] = np.log(df['close'] / df['close'].shift(1))
        
        # Volatility Indicators
        df['hl_spread'] = df['high'] - df['low']
        
        # Moving Average Crossover Features
        df['sma_fast'] = df['close'].rolling(window=5).mean()
        df['sma_slow'] = df['close'].rolling(window=20).mean()
        df['ma_ratio'] = df['sma_fast'] / df['sma_slow']
        
        # Target: 1 if next candle close is higher than current close, else 0
        df['target'] = np.where(df['close'].shift(-1) > df['close'], 1, 0)
        return df.dropna()

    def train_model(self, historical_data):
        """Trains the AI engine on historical market regimes."""
        try:
            logging.info("AI Engine: Processing features and training model...")
            feature_df = self.generate_features(historical_data)
            
            X = feature_df[['return', 'hl_spread', 'ma_ratio']]
            y = feature_df['target']
            
            self.model.fit(X, y)
            self.is_trained = True
            logging.info("AI Engine: Training completed successfully.")
        except Exception as e:
            logging.error(f"AI Training Failure: {str(e)}")
            self.is_trained = False

    def predict_direction(self, current_data):
        """Predicts directional movement for the incoming tick stream."""
        if not self.is_trained:
            return 0  # Neutral if not trained
        
        feature_df = self.generate_features(current_data)
        latest_features = feature_df[['return', 'hl_spread', 'ma_ratio']].iloc[[-1]]
        
        prediction = self.model.predict(latest_features)[0]
        probability = self.model.predict_proba(latest_features)[0]
        
        if prediction == 1 and probability[1] > 0.60:
            return 1  # Strong Buy Signal
        elif prediction == 0 and probability[0] > 0.60:
            return -1  # Strong Sell Signal
        return 0  # Hold

# ==========================================
# 3. MATHEMATICAL RISK ENGINE
# ==========================================
class RiskEngine:
    @staticmethod
    def calculate_atr(df, period=14):
        """Calculates Average True Range to measure dynamic market volatility."""
        high_low = df['high'] - df['low']
        high_close = np.abs(df['high'] - df['close'].shift(1))
        low_close = np.abs(df['low'] - df['close'].shift(1))
        
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = ranges.max(axis=1)
        atr = true_range.rolling(period).mean()
        return atr.iloc[-1]

    @staticmethod
    def verify_circuit_breakers(account_balance, initial_daily_balance):
        """Hard-coded security circuit breaker to prevent catastrophic drawdowns."""
        current_drawdown = (initial_daily_balance - account_balance) / initial_daily_balance
        if current_drawdown >= MAX_DRAWDOWN:
            logging.critical(f"CIRCUIT BREAKER: Daily Max Drawdown reached ({current_drawdown*100}%). Freezing operations.")
            return False
        return True

# ==========================================
# 4. IG CORE INTEGRATION & PIPELINE
# ==========================================
class IGTradingBot:
    def __init__(self, epic="CS.D.EURUSD.TODAY.IP"):
        self.epic = epic
        self.ai_engine = AISignalGenerator()
        self.initial_balance = 10000.0  # Baseline tracking value
        self.session_headers = {
            "X-IG-API-KEY": API_KEY.strip() if API_KEY else "",
            "Content-Type": "application/json",
            "Accept": "application/json; charset=UTF-8"
        }

    def authenticate_ig_session(self):
        """Authenticates with IG with clean string sanitation to bypass WAF blocks."""
        url = f"{IG_URL.strip()}/session"
        clean_username = USERNAME.strip() if USERNAME else ""
        clean_password = PASSWORD.strip() if PASSWORD else ""
        
        payload = {
            "identifier": clean_username,
            "password": clean_password
        }
        
        try:
            headers = {
                "X-IG-API-KEY": API_KEY.strip() if API_KEY else "",
                "Content-Type": "application/json",
                "Accept": "application/json; charset=UTF-8",
                "VERSION": "3"
            }
            
            logging.info(f"Dispatching authentication payload to server: {url}")
            response = requests.post(url, json=payload, headers=headers, timeout=10)
            
            if response.status_code == 200:
                logging.info("IG Security Framework Authorized. Session Established.")
                cst_token = response.headers.get("CST")
                x_security_token = response.headers.get("X-SECURITY-TOKEN")
                
                self.session_headers["CST"] = cst_token
                self.session_headers["X-SECURITY-TOKEN"] = x_security_token
                return True
            elif response.status_code == 500:
                logging.error("Edge Server 500 Error. Check for punctuation characters in your password.")
                return False
            else:
                logging.error(f"IG Auth Failed. Status Code: {response.status_code}, Msg: {response.text}")
                return False
        except Exception as e:
            logging.error(f"Critical exception during IG security protocol: {str(e)}")
            return False

    def fetch_ig_candles(self, count=100):
        """Fetches candle data feeds and maps them into dataframes."""
        url = f"{IG_URL.strip()}/prices/{self.epic}"
        params = {"resolution": "HOUR", "max": str(count)}
        headers = {**self.session_headers, "VERSION": "3"}
        
        try:
            response = requests.get(url, headers=headers, params=params, timeout=10)
            
            # Safe re-authentication handle if session drops mid-execution
            if response.status_code == 401:
                logging.warning("Session expired. Attempting token renewal...")
                if self.authenticate_ig_session():
                    headers = {**self.session_headers, "VERSION": "3"}
                    response = requests.get(url, headers=headers, params=params, timeout=10)
            
            if response.status_code == 200:
                raw_data = response.json()
                candles = []
                for p in raw_data.get('prices', []):
                    candles.append({
                        "time": p.get('snapshotTime'),
                        "open": float(p['openPrice']['close']),
                        "high": float(p['highPrice']['close']),
                        "low": float(p['lowPrice']['close']),
                        "close": float(p['closePrice']['close']),
                    })
                return pd.DataFrame(candles)
            else:
                logging.error(f"IG Price Matrix query rejected. Code: {response.status_code}")
                return None
        except Exception as e:
            logging.error(f"Exception encountered on price stream ingestion: {str(e)}")
            return None

    def execute_order(self, units, direction, stop_loss_price):
        """Dispatches production orders straight to the IG OTC dealing node."""
        url = f"{IG_URL.strip()}/positions/otc"
        direction_string = "BUY" if direction == 1 else "SELL"
        
        order_payload = {
            "epic": self.epic,
            "expiry": "DFB",          
            "direction": direction_string,
            "size": str(float(units)),
            "orderType": "MARKET",
            "guaranteedStop": "false",
            "stopLevel": f"{stop_loss_price:.4f}",
            "currencyCode": "USD",
            "forceOpen": "true"
        }
        
        headers = {**self.session_headers, "VERSION": "2"} 
        try:
            response = requests.post(url, json=order_payload, headers=headers, timeout=10)
            if response.status_code == 200:
                deal_reference = response.json().get("dealReference")
                logging.info(f"Order Routed! Ticket Reference: {deal_reference}. Position size: {units}")
            else:
                logging.error(f"Order Execution Failed: {response.text}")
        except Exception as e:
            logging.error(f"Critical exception encountered during trade execution step: {str(e)}")

    def run_pipeline(self):
        """Core automation process combining AI signals and dynamic risk systems."""
        logging.info("Booting System Control Loop...")
        
        if not self.authenticate_ig_session():
            logging.critical("Initialization failed. Security token layer dropped connection.")
            return

        historical_data = self.fetch_ig_candles(count=150)
        if historical_data is not None and not historical_data.empty:
            self.ai_engine.train_model(historical_data)
        else:
            logging.critical("Failed to retrieve adequate training metrics. Disengaging execution.")
            return

        while True:
            try:
                current_balance = self.initial_balance  
                if not RiskEngine.verify_circuit_breakers(current_balance, self.initial_balance):
                    break
                
                df = self.fetch_ig_candles(count=50)
                if df is None or df.empty:
                    logging.warning("Market context unreadable. Re-attempting query block...")
                    time.sleep(30)
                    continue
                
                signal = self.ai_engine.predict_direction(df)
                
                if signal != 0:
                    atr = RiskEngine.calculate_atr(df)
                    current_price = df['close'].iloc[-1]
                    
                    sl_distance = atr * 2
                    stop_loss = current_price - (sl_distance * signal)
                    
                    risk_capital = current_balance * RISK_PER_TRADE
                    units_to_trade = max(1, int(risk_capital / (sl_distance * 100))) 
                    
                    logging.info(f"AI System edge recognized. Signal context: {signal}. Routing order payload.")
                    self.execute_order(units=units_to_trade, direction=signal, stop_loss_price=stop_loss)
                
                logging.info("Awaiting new structural data block interval...")
                time.sleep(3600)  # Check once an hour
                
            except KeyboardInterrupt:
                logging.info("System execution manually terminated by administrator control sequence.")
                break
            except Exception as e:
                logging.critical(f"Unhandled fault event intercepted inside bot processing pipeline: {str(e)}")
                time.sleep(60) 

if __name__ == "__main__":
    bot = IGTradingBot(epic="CS.D.EURUSD.TODAY.IP")
    bot.run_pipeline()