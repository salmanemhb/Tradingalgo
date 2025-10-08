"""
Advanced Trading Strategy Implementation
Supports multiple strategies including Moving Average Crossover, RSI Mean Reversion, and MACD Momentum
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from enum import Enum
from dataclasses import dataclass
from datetime import datetime
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SignalType(Enum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"

class StrategyType(Enum):
    ADVANCED_ML_STRATEGY = "advanced_ml_strategy"
    ML_ENHANCED_RSI = "ml_enhanced_rsi"  # Keep for backward compatibility

@dataclass
class TradingSignal:
    timestamp: datetime
    symbol: str
    signal: SignalType
    price: float
    confidence: float
    strategy: str
    reason: str
    position_size: float = 0.0
    metadata: dict = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}

@dataclass
class RiskParameters:
    max_position_size: float = 0.8   # 80% of portfolio per position (with 4x leverage)
    stop_loss_pct: float = 0.015     # 1.5% stop loss (tighter for higher leverage)
    take_profit_pct: float = 0.35    # 35% take profit (extended)
    max_drawdown_pct: float = 0.25   # 25% max portfolio drawdown (tighter control)
    position_timeout_days: int = 30   # Auto-close positions after 30 days
    leverage: float = 4.0             # IBKR 4:1 leverage
    dynamic_take_profit: bool = True  # Use key level targeting
    key_level_targets: list = None    # Will be set to [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
    
    def __post_init__(self):
        if self.key_level_targets is None:
            self.key_level_targets = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]

class TradingStrategy:
    """
    Advanced trading strategy class with multiple signal generation methods
    """
    
    def __init__(self, 
                 strategy_type: StrategyType = StrategyType.ADVANCED_ML_STRATEGY,
                 risk_params: Optional[RiskParameters] = None):
        self.strategy_type = strategy_type
        self.risk_params = risk_params or RiskParameters()
        self.active_positions = {}
        self.trade_history = []
        
    def generate_signals(self, data: pd.DataFrame, symbol: str) -> List[TradingSignal]:
        """
        Generate trading signals based on selected strategy
        
        Args:
            data: OHLCV DataFrame with columns [Open, High, Low, Close, Volume]
            symbol: Trading symbol
            
        Returns:
            List of TradingSignal objects
        """
        if self.strategy_type == StrategyType.ML_ENHANCED_RSI:
            return self._ml_enhanced_rsi_strategy(data, symbol)
        elif self.strategy_type == StrategyType.ADVANCED_ML_STRATEGY:
            return self._advanced_ml_strategy(data, symbol)
        else:
            raise ValueError(f"Unsupported strategy type: {self.strategy_type}")
    
    def _ma_crossover_strategy(self, data: pd.DataFrame, symbol: str) -> List[TradingSignal]:
        """Moving Average Crossover Strategy"""
        signals = []
        
        # Calculate moving averages
        data = data.copy()  # Prevent SettingWithCopyWarning
        data['SMA_20'] = data['Close'].rolling(window=20).mean()
        data['SMA_50'] = data['Close'].rolling(window=50).mean()
        
        # Generate signals
        for i in range(1, len(data)):
            current_row = data.iloc[i]
            prev_row = data.iloc[i-1]
            
            # Golden Cross (bullish signal)
            if (current_row['SMA_20'] > current_row['SMA_50'] and 
                prev_row['SMA_20'] <= prev_row['SMA_50']):
                signals.append(TradingSignal(
                    timestamp=current_row.name,
                    symbol=symbol,
                    signal=SignalType.BUY,
                    price=current_row['Close'],
                    confidence=0.7,
                    strategy="MA_Crossover",
                    reason="Golden Cross - SMA20 crossed above SMA50"
                ))
            
            # Death Cross (bearish signal)
            elif (current_row['SMA_20'] < current_row['SMA_50'] and 
                  prev_row['SMA_20'] >= prev_row['SMA_50']):
                signals.append(TradingSignal(
                    timestamp=current_row.name,
                    symbol=symbol,
                    signal=SignalType.SELL,
                    price=current_row['Close'],
                    confidence=0.7,
                    strategy="MA_Crossover",
                    reason="Death Cross - SMA20 crossed below SMA50"
                ))
        
        return signals
    
    def _rsi_mean_reversion_strategy(self, data: pd.DataFrame, symbol: str) -> List[TradingSignal]:
        """RSI Mean Reversion Strategy"""
        signals = []
        
        # Calculate RSI
        data = data.copy()  # Prevent SettingWithCopyWarning
        data['RSI'] = self._calculate_rsi(data['Close'])
        
        # Generate signals
        for i in range(1, len(data)):
            current_row = data.iloc[i]
            prev_row = data.iloc[i-1]
            
            # Oversold condition (bullish signal)
            if current_row['RSI'] < 30 and prev_row['RSI'] >= 30:
                signals.append(TradingSignal(
                    timestamp=current_row.name,
                    symbol=symbol,
                    signal=SignalType.BUY,
                    price=current_row['Close'],
                    confidence=0.8,
                    strategy="RSI_Mean_Reversion",
                    reason=f"RSI oversold at {current_row['RSI']:.2f}"
                ))
            
            # Overbought condition (bearish signal)
            elif current_row['RSI'] > 70 and prev_row['RSI'] <= 70:
                signals.append(TradingSignal(
                    timestamp=current_row.name,
                    symbol=symbol,
                    signal=SignalType.SELL,
                    price=current_row['Close'],
                    confidence=0.8,
                    strategy="RSI_Mean_Reversion",
                    reason=f"RSI overbought at {current_row['RSI']:.2f}"
                ))
        
        return signals
    
    def _macd_momentum_strategy(self, data: pd.DataFrame, symbol: str) -> List[TradingSignal]:
        """MACD Momentum Strategy"""
        signals = []
        
        # Calculate MACD
        data = data.copy()  # Prevent SettingWithCopyWarning
        macd_data = self._calculate_macd(data['Close'])
        data['MACD'] = macd_data['MACD']
        data['MACD_Signal'] = macd_data['Signal']
        data['MACD_Histogram'] = macd_data['Histogram']
        
        # Generate signals
        for i in range(1, len(data)):
            current_row = data.iloc[i]
            prev_row = data.iloc[i-1]
            
            # MACD bullish crossover
            if (current_row['MACD'] > current_row['MACD_Signal'] and 
                prev_row['MACD'] <= prev_row['MACD_Signal']):
                signals.append(TradingSignal(
                    timestamp=current_row.name,
                    symbol=symbol,
                    signal=SignalType.BUY,
                    price=current_row['Close'],
                    confidence=0.75,
                    strategy="MACD_Momentum",
                    reason="MACD bullish crossover"
                ))
            
            # MACD bearish crossover
            elif (current_row['MACD'] < current_row['MACD_Signal'] and 
                  prev_row['MACD'] >= prev_row['MACD_Signal']):
                signals.append(TradingSignal(
                    timestamp=current_row.name,
                    symbol=symbol,
                    signal=SignalType.SELL,
                    price=current_row['Close'],
                    confidence=0.75,
                    strategy="MACD_Momentum",
                    reason="MACD bearish crossover"
                ))
        
        return signals
    
    def _bollinger_bands_strategy(self, data: pd.DataFrame, symbol: str) -> List[TradingSignal]:
        """Bollinger Bands Strategy"""
        signals = []
        
        # Calculate Bollinger Bands
        window = 20
        data['BB_Middle'] = data['Close'].rolling(window=window).mean()
        bb_std = data['Close'].rolling(window=window).std()
        data['BB_Upper'] = data['BB_Middle'] + (bb_std * 2)
        data['BB_Lower'] = data['BB_Middle'] - (bb_std * 2)
        
        # Generate signals
        for i in range(1, len(data)):
            current_row = data.iloc[i]
            prev_row = data.iloc[i-1]
            
            # Price touches lower band (bullish signal)
            if (current_row['Close'] <= current_row['BB_Lower'] and 
                prev_row['Close'] > prev_row['BB_Lower']):
                signals.append(TradingSignal(
                    timestamp=current_row.name,
                    symbol=symbol,
                    signal=SignalType.BUY,
                    price=current_row['Close'],
                    confidence=0.6,
                    strategy="Bollinger_Bands",
                    reason="Price touched lower Bollinger Band"
                ))
            
            # Price touches upper band (bearish signal)
            elif (current_row['Close'] >= current_row['BB_Upper'] and 
                  prev_row['Close'] < prev_row['BB_Upper']):
                signals.append(TradingSignal(
                    timestamp=current_row.name,
                    symbol=symbol,
                    signal=SignalType.SELL,
                    price=current_row['Close'],
                    confidence=0.6,
                    strategy="Bollinger_Bands",
                    reason="Price touched upper Bollinger Band"
                ))
        
        return signals
    
    def _ml_enhanced_rsi_strategy(self, data: pd.DataFrame, symbol: str) -> List[TradingSignal]:
        """ML Enhanced RSI Strategy"""
        try:
            from ml_enhanced_rsi import MLEnhancedRSI, MLRSIConfig
            
            # Initialize ML Enhanced RSI with configuration
            config = MLRSIConfig(
                rsi_period=14,
                rsi_oversold=30.0,
                rsi_overbought=70.0,
                min_confidence=0.6,
                volatility_adjustment=True
            )
            
            ml_rsi = MLEnhancedRSI(config)
            signals = ml_rsi.generate_signals(data, symbol)
            
            return signals
            
        except ImportError as e:
            logger.warning(f"ML Enhanced RSI not available: {e}. Falling back to regular RSI.")
            return self._rsi_mean_reversion_strategy(data, symbol)
        except Exception as e:
            logger.error(f"Error in ML Enhanced RSI strategy: {e}")
            return []
    
    def _advanced_ml_strategy(self, data: pd.DataFrame, symbol: str) -> List[TradingSignal]:
        """Advanced ML Strategy with Z-Score, Regime Detection, and Volatility Sizing"""
        try:
            from advanced_ml_strategy import AdvancedMLStrategy, AdvancedStrategyConfig
            
            # Initialize advanced strategy with optimized configuration
            config = AdvancedStrategyConfig(
                rsi_period=14,
                zscore_window=20,
                zscore_entry_threshold=2.0,
                min_confidence=0.7,
                volatility_adjustment=True,
                max_signals_per_day=2
            )
            
            strategy = AdvancedMLStrategy(config)
            signals = strategy.generate_signals(data, symbol)
            
            return signals
            
        except ImportError as e:
            logger.warning(f"Advanced ML Strategy not available: {e}. Falling back to ML Enhanced RSI.")
            return self._ml_enhanced_rsi_strategy(data, symbol)
        except Exception as e:
            logger.error(f"Error in Advanced ML Strategy: {e}")
            return []
    
    def _calculate_rsi(self, prices: pd.Series, window: int = 14) -> pd.Series:
        """Calculate Relative Strength Index (RSI)"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def _calculate_macd(self, prices: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> Dict[str, pd.Series]:
        """Calculate MACD (Moving Average Convergence Divergence)"""
        ema_fast = prices.ewm(span=fast).mean()
        ema_slow = prices.ewm(span=slow).mean()
        macd = ema_fast - ema_slow
        signal_line = macd.ewm(span=signal).mean()
        histogram = macd - signal_line
        
        return {
            'MACD': macd,
            'Signal': signal_line,
            'Histogram': histogram
        }
    
    def apply_risk_management(self, signal: TradingSignal, current_portfolio_value: float) -> Tuple[bool, float]:
        """
        Apply risk management rules to trading signals
        
        Args:
            signal: Trading signal to evaluate
            current_portfolio_value: Current portfolio value
            
        Returns:
            Tuple of (execute_signal: bool, position_size: float)
        """
        # Check if we should execute the signal
        if signal.confidence < 0.5:
            logger.info(f"Signal rejected: Low confidence ({signal.confidence})")
            return False, 0.0
        
        # Calculate position size based on risk parameters
        max_position_value = current_portfolio_value * self.risk_params.max_position_size
        position_size = max_position_value / signal.price
        
        # Additional risk checks can be added here
        # - Check maximum number of open positions
        # - Check sector/asset concentration
        # - Check correlation with existing positions
        
        return True, position_size
    
    def backtest_strategy(self, data: pd.DataFrame, symbol: str, initial_capital: float = 10000) -> Dict:
        """
        Backtest the trading strategy on historical data
        
        Args:
            data: Historical OHLCV data
            symbol: Trading symbol
            initial_capital: Starting capital
            
        Returns:
            Dictionary with backtest results
        """
        signals = self.generate_signals(data, symbol)
        portfolio_value = initial_capital
        cash = initial_capital
        positions = {}
        trades = []
        
        for signal in signals:
            execute, position_size = self.apply_risk_management(signal, portfolio_value)
            
            if execute:
                if signal.signal == SignalType.BUY and cash > signal.price * position_size:
                    # Buy signal
                    cost = signal.price * position_size
                    cash -= cost
                    positions[symbol] = positions.get(symbol, 0) + position_size
                    trades.append({
                        'timestamp': signal.timestamp,
                        'action': 'BUY',
                        'symbol': symbol,
                        'price': signal.price,
                        'quantity': position_size,
                        'value': cost
                    })
                    
                elif signal.signal == SignalType.SELL and positions.get(symbol, 0) > 0:
                    # Sell signal
                    sell_quantity = min(position_size, positions[symbol])
                    revenue = signal.price * sell_quantity
                    cash += revenue
                    positions[symbol] -= sell_quantity
                    trades.append({
                        'timestamp': signal.timestamp,
                        'action': 'SELL',
                        'symbol': symbol,
                        'price': signal.price,
                        'quantity': sell_quantity,
                        'value': revenue
                    })
        
        # Calculate final portfolio value
        final_position_value = positions.get(symbol, 0) * data['Close'].iloc[-1]
        final_portfolio_value = cash + final_position_value
        
        # Calculate metrics
        total_return = (final_portfolio_value - initial_capital) / initial_capital * 100
        num_trades = len(trades)
        
        return {
            'initial_capital': initial_capital,
            'final_portfolio_value': final_portfolio_value,
            'total_return_pct': total_return,
            'number_of_trades': num_trades,
            'trades': trades,
            'final_cash': cash,
            'final_positions': positions
        }

if __name__ == "__main__":
    # Example usage
    print("Trading Strategy Module Loaded Successfully!")
    print("Available strategies:")
    for strategy in StrategyType:
        print(f"  - {strategy.value}") 