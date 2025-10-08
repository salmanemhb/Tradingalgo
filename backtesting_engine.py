"""
Backtesting Engine for Trading Algorithm
Comprehensive backtesting framework with performance analytics and visualization support
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Callable, Any
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
import logging
import json
import warnings

# Import our modules
from trading_strategy import TradingStrategy, SignalType, StrategyType, TradingSignal, RiskParameters
from portfolio_manager import PortfolioManager, OrderType
from data_handler import DataHandler
from exit_strategy import ExitStrategy, ExitConfig

logger = logging.getLogger(__name__)

class BacktestStatus(Enum):
    NOT_STARTED = "NOT_STARTED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"

@dataclass
class BacktestConfig:
    """Configuration for backtesting"""
    initial_capital: float = 10000.0
    start_date: str = "2022-01-01"   
    end_date: str = "2023-12-31"
    commission_rate: float = 0.001  # 0.1%
    slippage: float = 0.0005       # 0.05%
    data_frequency: str = "1d"      # Daily data
    benchmark_symbol: str = "SPY"   # S&P 500 ETF as benchmark
    
    # Risk management
    max_positions: int = 10
    max_position_size: float = 0.2  # 20% per position
    rebalance_frequency: Optional[str] = None  # 'monthly', 'weekly', etc.
    
    # Short selling configuration
    short_selling_enabled: bool = True
    short_margin_requirement: float = 1.5  # 150% margin requirement
    short_interest_rate: float = 0.02      # 2% annual interest on shorts
    
    # Strategy parameters
    strategy_type: StrategyType = StrategyType.ADVANCED_ML_STRATEGY
    strategy_params: Dict = None
    
    def __post_init__(self):
        if self.strategy_params is None:
            self.strategy_params = {}

@dataclass
class BacktestResults:
    """Container for backtest results"""
    config: BacktestConfig
    status: BacktestStatus
    
    # Performance metrics
    total_return: float = 0.0
    annual_return: float = 0.0
    volatility: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    max_drawdown: float = 0.0
    calmar_ratio: float = 0.0
    
    # Benchmark comparison
    benchmark_return: float = 0.0
    alpha: float = 0.0
    beta: float = 0.0
    information_ratio: float = 0.0
    
    # Trading statistics
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    win_rate: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    profit_factor: float = 0.0
    avg_trade_duration: float = 0.0
    
    # Portfolio data
    portfolio_history: pd.DataFrame = None
    trade_history: pd.DataFrame = None
    positions_history: pd.DataFrame = None
    
    # Additional metrics
    var_95: float = 0.0  # Value at Risk 95%
    cvar_95: float = 0.0  # Conditional VaR 95%
    
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    duration: Optional[float] = None
    
    error_message: Optional[str] = None

class BacktestingEngine:
    """
    Advanced backtesting engine with comprehensive analytics
    """
    
    def __init__(self, data_handler: Optional[DataHandler] = None):
        self.data_handler = data_handler or DataHandler()
        self.results_history = []
        # Initialize exit strategy with conservative settings
        exit_config = ExitConfig(
            profit_target=0.05,  # 5% profit target
            stop_loss=0.03,      # 3% stop loss  
            max_hold_days=7      # Maximum 1 week hold
        )
        self.exit_strategy = ExitStrategy(exit_config)
        
    def run_backtest(self, 
                    symbols: List[str],
                    config: BacktestConfig,
                    progress_callback: Optional[Callable] = None) -> BacktestResults:
        """
        Run comprehensive backtest
        
        Args:
            symbols: List of trading symbols
            config: Backtest configuration
            progress_callback: Optional callback for progress updates
            
        Returns:
            BacktestResults object with all metrics
        """
        results = BacktestResults(config=config, status=BacktestStatus.NOT_STARTED)
        results.start_time = datetime.now()
        
        try:
            results.status = BacktestStatus.RUNNING
            logger.info(f"Starting backtest for {symbols} from {config.start_date} to {config.end_date}")
            
            # Step 1: Load data
            if progress_callback:
                progress_callback(10, "Loading market data...")
            
            market_data = self._load_market_data(symbols, config)
            if not market_data:
                raise ValueError("Failed to load market data")
            
            # Step 2: Initialize components
            if progress_callback:
                progress_callback(20, "Initializing portfolio and strategy...")
            
            portfolio = PortfolioManager(
                initial_capital=config.initial_capital,
                commission_rate=config.commission_rate,
                max_positions=config.max_positions,
                max_position_size=config.max_position_size,
                short_selling_enabled=getattr(config, 'short_selling_enabled', True),
                short_margin_requirement=getattr(config, 'short_margin_requirement', 1.5)
            )
            
            strategy = TradingStrategy(
                strategy_type=config.strategy_type,
                risk_params=self._create_risk_parameters(config)
            )
            
            # Step 3: Run simulation
            if progress_callback:
                progress_callback(30, "Running simulation...")
            
            simulation_data = self._run_simulation(
                market_data, portfolio, strategy, config, progress_callback
            )
            
            # Step 4: Calculate performance metrics
            if progress_callback:
                progress_callback(80, "Calculating performance metrics...")
            
            self._calculate_performance_metrics(results, simulation_data, config)
            
            # Step 5: Load and compare with benchmark
            if progress_callback:
                progress_callback(90, "Comparing with benchmark...")
            
            self._calculate_benchmark_metrics(results, config)
            
            results.status = BacktestStatus.COMPLETED
            logger.info(f"Backtest completed successfully. Total return: {results.total_return:.2%}")
            
        except Exception as e:
            results.status = BacktestStatus.FAILED
            results.error_message = str(e)
            logger.error(f"Backtest failed: {e}")
        
        finally:
            results.end_time = datetime.now()
            if results.start_time:
                results.duration = (results.end_time - results.start_time).total_seconds()
            
            if progress_callback:
                progress_callback(100, "Backtest completed")
        
        self.results_history.append(results)
        return results
    
    def _load_market_data(self, symbols: List[str], config: BacktestConfig) -> Dict[str, pd.DataFrame]:
        """Load market data for all symbols"""
        market_data = {}
        
        for symbol in symbols:
            try:
                data = self.data_handler.fetch_data(
                    symbol=symbol,
                    start_date=config.start_date,
                    end_date=config.end_date,
                    interval=config.data_frequency
                )
                
                if data is not None and not data.empty:
                    market_data[symbol] = data
                    logger.info(f"Loaded {len(data)} rows for {symbol}")
                else:
                    logger.warning(f"No data loaded for {symbol}")
                    
            except Exception as e:
                logger.error(f"Failed to load data for {symbol}: {e}")
        
        return market_data
    
    def _create_risk_parameters(self, config: BacktestConfig) -> RiskParameters:
        """Create risk parameters from config"""
        return RiskParameters(
            max_position_size=config.max_position_size,
            stop_loss_pct=config.strategy_params.get('stop_loss_pct', 0.05),
            take_profit_pct=config.strategy_params.get('take_profit_pct', 0.15),
            max_drawdown_pct=config.strategy_params.get('max_drawdown_pct', 0.20),
            position_timeout_days=config.strategy_params.get('position_timeout_days', 30)
        )
    
    def _run_simulation(self, 
                       market_data: Dict[str, pd.DataFrame],
                       portfolio: PortfolioManager,
                       strategy: TradingStrategy,
                       config: BacktestConfig,
                       progress_callback: Optional[Callable] = None) -> Dict:
        """Run the main simulation loop"""
        
        # Combine all dates from all symbols
        all_dates = set()
        for data in market_data.values():
            all_dates.update(data.index.tolist())
        
        trading_dates = sorted(list(all_dates))
        total_dates = len(trading_dates)
        
        # Track simulation state
        portfolio_values = []
        trade_records = []
        signals_generated = []
        
        # Process each trading day
        for i, current_date in enumerate(trading_dates):
            try:
                # Update progress
                if progress_callback and i % 10 == 0:
                    progress = 30 + (i / total_dates) * 50  # 30-80% progress range
                    progress_callback(progress, f"Processing {current_date.strftime('%Y-%m-%d')}")
                
                # Get current prices for all symbols
                current_prices = {}
                for symbol, data in market_data.items():
                    if current_date in data.index:
                        current_prices[symbol] = data.loc[current_date, 'Close']
                
                if not current_prices:
                    continue
                
                # Apply risk management (stop losses, take profits)
                portfolio.check_risk_management(current_prices)
                
                # Generate exit signals first (higher priority than entry signals)
                for symbol, data in market_data.items():
                    if current_date not in data.index:
                        continue
                    
                    # Get current data for exit signal generation
                    current_data = data[data.index <= current_date].tail(1)
                    if len(current_data) > 0:
                        exit_signals = self.exit_strategy.generate_exit_signals(current_data, symbol)
                        
                        # Process exit signals immediately
                        for exit_signal in exit_signals:
                            signals_generated.append(exit_signal)
                            
                            # Execute exit trades immediately (no risk management needed for exits)
                            try:
                                order_side = "BUY" if exit_signal.signal == SignalType.BUY else "SELL"
                                
                                # Apply minimal slippage for exit trades
                                slippage_factor = 1 + (config.slippage * 0.5) if order_side == "BUY" else 1 - (config.slippage * 0.5)
                                execution_price = exit_signal.price * slippage_factor
                                
                                order_id = portfolio.place_order(
                                    symbol=symbol,
                                    order_type=OrderType.MARKET,
                                    side=order_side,
                                    quantity=exit_signal.position_size,
                                    price=execution_price
                                )
                                
                                trade_records.append({
                                    'date': current_date,
                                    'symbol': symbol,
                                    'signal': exit_signal.signal.value,
                                    'price': execution_price,
                                    'quantity': exit_signal.position_size,
                                    'confidence': exit_signal.confidence,
                                    'strategy': 'exit_strategy',
                                    'reason': exit_signal.metadata.get('exit_reason', 'exit'),
                                    'order_id': order_id,
                                    'is_exit': True
                                })
                                
                                logger.info(f"✅ EXIT EXECUTED: {order_side} {exit_signal.position_size} {symbol} @ ${execution_price:.2f} ({exit_signal.metadata.get('exit_reason', 'exit')})")
                                
                            except Exception as e:
                                logger.warning(f"Failed to execute exit trade: {e}")
                
                # Generate entry signals for each symbol
                for symbol, data in market_data.items():
                    if current_date not in data.index:
                        continue
                    
                    # Get data up to current date for signal generation
                    historical_data = data[data.index <= current_date]
                    if len(historical_data) < 8:  # Ultra-low minimum for maximum trading frequency
                        continue
                    
                    # Generate signals
                    signals = strategy.generate_signals(historical_data, symbol)
                    
                    # Process signals for current date
                    for signal in signals:
                        if signal.timestamp.date() == current_date.date():
                            signals_generated.append(signal)
                            
                            # Apply risk management
                            current_portfolio_value = portfolio.get_portfolio_value(current_prices)
                            execute, position_size = strategy.apply_risk_management(
                                signal, current_portfolio_value
                            )
                            
                            if execute and position_size > 0:
                                try:
                                    # Place order
                                    order_side = "BUY" if signal.signal == SignalType.BUY else "SELL"
                                    
                                    # Apply slippage
                                    slippage_factor = 1 + config.slippage if order_side == "BUY" else 1 - config.slippage
                                    execution_price = signal.price * slippage_factor
                                    
                                    order_id = portfolio.place_order(
                                        symbol=symbol,
                                        order_type=OrderType.MARKET,
                                        side=order_side,
                                        quantity=position_size,
                                        price=execution_price
                                    )
                                    
                                    trade_records.append({
                                        'date': current_date,
                                        'symbol': symbol,
                                        'signal': signal.signal.value,
                                        'price': execution_price,
                                        'quantity': position_size,
                                        'confidence': signal.confidence,
                                        'strategy': signal.strategy,
                                        'reason': signal.reason,
                                        'order_id': order_id
                                    })
                                    
                                    # Track position for exit strategy (only if not an exit signal)
                                    metadata = getattr(signal, 'metadata', {}) or {}
                                    if not metadata.get('is_exit_signal', False):
                                        # For short sales, quantity is negative in portfolio but we track absolute size
                                        actual_quantity = position_size if order_side == "BUY" else -position_size
                                        self.exit_strategy.track_position(
                                            symbol=symbol,
                                            entry_date=current_date,
                                            entry_price=execution_price,
                                            quantity=actual_quantity,
                                            signal_type=signal.signal
                                        )
                                    else:
                                        # Close position tracking for exit signals
                                        self.exit_strategy.close_position(symbol)
                                    
                                except Exception as e:
                                    logger.warning(f"Failed to execute trade: {e}")
                
                # Record portfolio state
                portfolio_value = portfolio.get_portfolio_value(current_prices)
                metrics = portfolio.calculate_performance_metrics(current_prices)
                
                # Log balance changes on significant dates or when trades occur
                if i == 0 or len(trade_records) > len(getattr(self, '_prev_trades', [])) or i % 10 == 0:
                    positions_summary = []
                    for symbol, pos in portfolio.positions.items():
                        if abs(pos.quantity) > 0.01:
                            position_type = "SHORT" if pos.quantity < 0 else "LONG"
                            # Update position with current price first
                            pos.update_current_price(current_prices.get(symbol, pos.avg_price))
                            positions_summary.append(f"{position_type} {abs(pos.quantity):.1f} {symbol} @ ${pos.avg_price:.2f} (P&L: ${pos.unrealized_pnl:.2f})")
                    
                    positions_str = " | ".join(positions_summary) if positions_summary else "No positions"
                    logger.info(f"📊 {current_date.strftime('%Y-%m-%d')}: Cash=${portfolio.cash:,.2f} | Portfolio=${portfolio_value:,.2f} | Return={(portfolio_value/config.initial_capital-1)*100:+.2f}% | {positions_str}")
                
                self._prev_trades = trade_records.copy()
                
                portfolio_values.append({
                    'date': current_date,
                    'portfolio_value': portfolio_value,
                    'cash': portfolio.cash,
                    'positions_value': portfolio_value - portfolio.cash,
                    'total_return': metrics['total_return_pct'],
                    'drawdown': metrics['current_drawdown_pct'],
                    'num_positions': metrics['number_of_positions']
                })
                
            except Exception as e:
                logger.error(f"Error processing date {current_date}: {e}")
                continue
        
        return {
            'portfolio_history': pd.DataFrame(portfolio_values),
            'trade_history': pd.DataFrame(trade_records),
            'signals_history': signals_generated,
            'final_portfolio': portfolio
        }
    
    def _calculate_performance_metrics(self, 
                                     results: BacktestResults,
                                     simulation_data: Dict,
                                     config: BacktestConfig):
        """Calculate comprehensive performance metrics"""
        
        portfolio_history = simulation_data['portfolio_history']
        trade_history = simulation_data['trade_history']
        final_portfolio = simulation_data['final_portfolio']
        
        if portfolio_history.empty:
            logger.warning("No portfolio history available for metrics calculation")
            return
        
        # Set portfolio data in results
        results.portfolio_history = portfolio_history
        results.trade_history = trade_history
        
        # Basic returns
        initial_value = config.initial_capital
        final_value = portfolio_history['portfolio_value'].iloc[-1]
        
        results.total_return = (final_value - initial_value) / initial_value
        
        # Calculate daily returns
        portfolio_history['daily_return'] = portfolio_history['portfolio_value'].pct_change()
        daily_returns = portfolio_history['daily_return'].dropna()
        
        # Time-based metrics
        trading_days = len(portfolio_history)
        years = trading_days / 252  # Assuming 252 trading days per year
        
        if years > 0:
            results.annual_return = (1 + results.total_return) ** (1/years) - 1
        
        # Risk metrics
        if len(daily_returns) > 1:
            results.volatility = daily_returns.std() * np.sqrt(252)  # Annualized volatility
            
            # Sharpe Ratio (assuming 0% risk-free rate)
            if results.volatility > 0:
                results.sharpe_ratio = results.annual_return / results.volatility
            
            # Sortino Ratio (using downside deviation)
            downside_returns = daily_returns[daily_returns < 0]
            if len(downside_returns) > 0:
                downside_deviation = downside_returns.std() * np.sqrt(252)
                if downside_deviation > 0:
                    results.sortino_ratio = results.annual_return / downside_deviation
        
        # Drawdown analysis
        portfolio_history['running_max'] = portfolio_history['portfolio_value'].cummax()
        portfolio_history['drawdown'] = (portfolio_history['portfolio_value'] - 
                                       portfolio_history['running_max']) / portfolio_history['running_max']
        
        results.max_drawdown = portfolio_history['drawdown'].min()
        
        # Calmar Ratio
        if abs(results.max_drawdown) > 0:
            results.calmar_ratio = results.annual_return / abs(results.max_drawdown)
        
        # Trading statistics
        if not trade_history.empty:
            results.total_trades = len(trade_history)
            
            # Calculate P&L for each trade (simplified)
            buy_trades = trade_history[trade_history['signal'] == 'BUY']
            sell_trades = trade_history[trade_history['signal'] == 'SELL']
            
            # For detailed P&L analysis, we'd need to match buy/sell pairs
            # This is a simplified version
            
            # Get closed positions for win/loss analysis
            closed_positions = [pos for pos in final_portfolio.positions.values() 
                              if hasattr(pos, 'realized_pnl') and pos.realized_pnl != 0]
            
            if closed_positions:
                winning_positions = [pos for pos in closed_positions if pos.realized_pnl > 0]
                losing_positions = [pos for pos in closed_positions if pos.realized_pnl <= 0]
                
                results.winning_trades = len(winning_positions)
                results.losing_trades = len(losing_positions)
                results.win_rate = results.winning_trades / len(closed_positions) if closed_positions else 0
                
                if winning_positions:
                    results.avg_win = np.mean([pos.realized_pnl for pos in winning_positions])
                
                if losing_positions:
                    results.avg_loss = np.mean([pos.realized_pnl for pos in losing_positions])
                
                # Profit factor
                total_wins = sum(pos.realized_pnl for pos in winning_positions)
                total_losses = abs(sum(pos.realized_pnl for pos in losing_positions))
                
                if total_losses > 0:
                    results.profit_factor = total_wins / total_losses
        
        # Risk metrics (VaR, CVaR)
        if len(daily_returns) > 20:
            results.var_95 = daily_returns.quantile(0.05)
            results.cvar_95 = daily_returns[daily_returns <= results.var_95].mean()
    
    def _calculate_benchmark_metrics(self, results: BacktestResults, config: BacktestConfig):
        """Calculate benchmark comparison metrics"""
        try:
            # Load benchmark data
            benchmark_data = self.data_handler.fetch_data(
                symbol=config.benchmark_symbol,
                start_date=config.start_date,
                end_date=config.end_date,
                interval=config.data_frequency
            )
            
            if benchmark_data is None or benchmark_data.empty:
                logger.warning(f"Could not load benchmark data for {config.benchmark_symbol}")
                return
            
            # Calculate benchmark return
            benchmark_initial = benchmark_data['Close'].iloc[0]
            benchmark_final = benchmark_data['Close'].iloc[-1]
            results.benchmark_return = (benchmark_final - benchmark_initial) / benchmark_initial
            
            # Calculate alpha and beta if we have portfolio history
            if results.portfolio_history is not None and not results.portfolio_history.empty:
                
                # Align dates
                portfolio_history = results.portfolio_history.set_index('date')
                benchmark_returns = benchmark_data['Close'].pct_change().dropna()
                
                # Calculate portfolio returns
                portfolio_values = portfolio_history['portfolio_value']
                portfolio_returns = portfolio_values.pct_change().dropna()
                
                # Find common dates
                common_dates = portfolio_returns.index.intersection(benchmark_returns.index)
                
                if len(common_dates) > 10:
                    port_ret_aligned = portfolio_returns.reindex(common_dates)
                    bench_ret_aligned = benchmark_returns.reindex(common_dates)
                    
                    # Remove any remaining NaN values
                    valid_data = pd.DataFrame({
                        'portfolio': port_ret_aligned,
                        'benchmark': bench_ret_aligned
                    }).dropna()
                    
                    if len(valid_data) > 10:
                        # Calculate beta using covariance and variance
                        covariance = valid_data['portfolio'].cov(valid_data['benchmark'])
                        benchmark_variance = valid_data['benchmark'].var()
                        
                        if benchmark_variance > 0:
                            results.beta = covariance / benchmark_variance
                            
                            # Calculate alpha (annualized)
                            portfolio_mean_return = valid_data['portfolio'].mean() * 252
                            benchmark_mean_return = valid_data['benchmark'].mean() * 252
                            results.alpha = portfolio_mean_return - (results.beta * benchmark_mean_return)
                            
                            # Information Ratio
                            active_returns = valid_data['portfolio'] - valid_data['benchmark']
                            tracking_error = active_returns.std() * np.sqrt(252)
                            
                            if tracking_error > 0:
                                results.information_ratio = results.alpha / tracking_error
        
        except Exception as e:
            logger.error(f"Error calculating benchmark metrics: {e}")
    
    def compare_strategies(self, 
                         symbols: List[str],
                         strategies: List[StrategyType],
                         base_config: BacktestConfig) -> pd.DataFrame:
        """Compare multiple strategies"""
        
        comparison_results = []
        
        for strategy_type in strategies:
            config = BacktestConfig(**base_config.__dict__)
            config.strategy_type = strategy_type
            
            logger.info(f"Running backtest for {strategy_type.value}")
            results = self.run_backtest(symbols, config)
            
            comparison_results.append({
                'Strategy': strategy_type.value,
                'Total Return': f"{results.total_return:.2%}",
                'Annual Return': f"{results.annual_return:.2%}",
                'Volatility': f"{results.volatility:.2%}",
                'Sharpe Ratio': f"{results.sharpe_ratio:.3f}",
                'Max Drawdown': f"{results.max_drawdown:.2%}",
                'Win Rate': f"{results.win_rate:.1%}",
                'Total Trades': results.total_trades,
                'Profit Factor': f"{results.profit_factor:.2f}"
            })
        
        return pd.DataFrame(comparison_results)
    
    def save_results(self, results: BacktestResults, file_path: str):
        """Save backtest results to file"""
        try:
            # Prepare serializable data
            results_dict = {
                'config': {
                    'initial_capital': results.config.initial_capital,
                    'start_date': results.config.start_date,
                    'end_date': results.config.end_date,
                    'strategy_type': results.config.strategy_type.value,
                    'commission_rate': results.config.commission_rate,
                    'slippage': results.config.slippage
                },
                'performance_metrics': {
                    'total_return': results.total_return,
                    'annual_return': results.annual_return,
                    'volatility': results.volatility,
                    'sharpe_ratio': results.sharpe_ratio,
                    'max_drawdown': results.max_drawdown,
                    'win_rate': results.win_rate,
                    'total_trades': results.total_trades,
                    'profit_factor': results.profit_factor
                },
                'status': results.status.value,
                'duration': results.duration
            }
            
            with open(file_path, 'w') as f:
                json.dump(results_dict, f, indent=2, default=str)
            
            logger.info(f"Results saved to {file_path}")
            
            # Save DataFrames separately if they exist
            if results.portfolio_history is not None:
                portfolio_file = file_path.replace('.json', '_portfolio.csv')
                results.portfolio_history.to_csv(portfolio_file)
                
            if results.trade_history is not None:
                trades_file = file_path.replace('.json', '_trades.csv')
                results.trade_history.to_csv(trades_file, index=False)
            
        except Exception as e:
            logger.error(f"Error saving results: {e}")

if __name__ == "__main__":
    # Example usage
    print("Backtesting Engine Module Loaded Successfully!")
    
    # Create backtesting engine
    engine = BacktestingEngine()
    
    # Example configuration
    config = BacktestConfig(
        initial_capital=10000,
        start_date="2023-01-01",
        end_date="2023-12-31",
        strategy_type=StrategyType.ADVANCED_ML_STRATEGY,
        commission_rate=0.001
    )
    
    print(f"Example config created:")
    print(f"  Initial Capital: ${config.initial_capital:,}")
    print(f"  Date Range: {config.start_date} to {config.end_date}")
    print(f"  Strategy: {config.strategy_type.value}")
    print(f"  Commission Rate: {config.commission_rate:.1%}")
    
    # Note: Actual backtest would require market data
    print(f"\nTo run a backtest, use:")
    print(f"results = engine.run_backtest(['AAPL', 'GOOGL'], config)")