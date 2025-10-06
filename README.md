# NIFTY 50 Stock Price Prediction using Artificial Neural Networks

## Project Overview

This project implements a stock price prediction system for NIFTY 50 using a Multi-Layer Perceptron (MLP) artificial neural network. The model analyzes historical stock market data from July 2023 to July 2025 to predict future closing prices of the NIFTY 50 index.

## Dataset

The project utilizes NIFTY 50 historical data spanning from July 22, 2023, to July 22, 2025, containing the following features:
- **Open Price**: Opening price of the trading day
- **High Price**: Highest price during the trading day
- **Low Price**: Lowest price during the trading day
- **Close Price**: Closing price of the trading day (target variable)
- **Volume**: Number of shares traded
- **Turnover**: Total value of shares traded (in ₹ Crores)

The dataset consists of 496 data points after cleaning and preprocessing, with 1 null value removed from Volume and Turnover columns.

## Artificial Neural Network Architecture

### Why MLP is Suitable for Stock Price Prediction

The Multi-Layer Perceptron (MLP) neural network is particularly well-suited for stock price prediction due to several key advantages:

1. **Non-linear Pattern Recognition**: Stock markets exhibit complex, non-linear relationships between various market indicators. MLPs excel at capturing these intricate patterns through their multiple hidden layers with non-linear activation functions.

2. **Feature Integration**: MLPs can effectively combine multiple input features (Open, High, Low, Volume, Turnover) to make predictions, allowing the model to consider various market factors simultaneously.

3. **Temporal Dependencies**: By using a sequence length of 60 days, the model captures short to medium-term temporal patterns in stock price movements, which are crucial for accurate predictions.

4. **Robustness to Noise**: Financial data contains significant noise and volatility. The MLP's ability to learn complex mappings helps it filter out irrelevant noise while focusing on meaningful patterns.

5. **Scalability**: MLPs can easily accommodate additional features or longer sequence lengths as more data becomes available.

### Model Architecture

The implemented MLP consists of the following layers:

```
Input Layer: Flatten layer (360 neurons) - converts 60-day sequences into flat vectors
Hidden Layer 1: Dense layer (256 neurons) + BatchNormalization + Dropout (0.3)
Hidden Layer 2: Dense layer (128 neurons) + BatchNormalization + Dropout (0.3)  
Hidden Layer 3: Dense layer (64 neurons) + BatchNormalization + Dropout (0.3)
Output Layer: Dense layer (1 neuron) - predicts closing price
```

**Key Features:**
- **Activation Function**: ReLU for hidden layers (addresses vanishing gradient problem)
- **Regularization**: Dropout (30%) and BatchNormalization prevent overfitting
- **Optimizer**: Adam optimizer for adaptive learning rate
- **Loss Function**: Mean Squared Error for regression task
- **Sequence Length**: 60 days of historical data to predict next day's close price

## Model Performance and Results

### Training Configuration
- **Training Data**: 348 samples (80% of available data)
- **Test Data**: 88 samples (20% of available data)
- **Epochs**: 50 training epochs
- **Batch Size**: 32
- **Validation Split**: 10% of training data used for validation

### Training Progress
The model demonstrated excellent learning capability:
- Initial training loss: 2.96
- Final training loss: ~0.45 (after 50 epochs)
- Validation loss showed consistent improvement, reaching as low as 0.0028
- No signs of overfitting observed due to proper regularization

### Model Performance Visualization

#### 1. Training and Validation Loss Plot
![Model Loss Over Epochs](loss_plot.png)

The first plot illustrates the model's learning progression over 50 training epochs. The plot shows:
- **Blue line (Training Loss)**: Steady decrease from ~2.96 to ~0.45, indicating the model successfully learned from the training data
- **Orange line (Validation Loss)**: Fluctuating but generally decreasing trend, with final values around 0.05-0.08
- **Convergence**: Both curves show stable convergence without overfitting
- **Performance**: The gap between training and validation loss remains reasonable, indicating good generalization

#### 2. Actual vs Predicted Stock Prices
![Stock Price Prediction Results](prediction_plot.png)

The second plot demonstrates the model's predictive performance on the test dataset:
- **Blue line (Actual Prices)**: Real NIFTY 50 closing prices from the test period
- **Red dashed line (Predicted Prices)**: Model predictions for the same period
- **Accuracy**: The predicted values closely follow the actual price trends, capturing both upward and downward movements
- **Pattern Recognition**: The model successfully identifies key market patterns and price fluctuations
- **Time Period**: Predictions span the final 88 days of the dataset (test period)

## Technical Implementation

### Data Preprocessing
1. **Data Cleaning**: Removed null values and standardized column names
2. **Normalization**: Applied MinMaxScaler to scale all features between 0 and 1
3. **Sequence Creation**: Generated 60-day sequences for time series prediction
4. **Train-Test Split**: Time-based split to maintain temporal integrity

### Model Training
- Used TensorFlow/Keras framework for implementation
- Implemented early stopping through validation monitoring
- Applied proper regularization techniques to prevent overfitting
- Optimized hyperparameters through validation performance

## Results Summary

The MLP-based stock price prediction model successfully:

1. **Learned Complex Patterns**: Captured non-linear relationships in stock market data
2. **Achieved Good Accuracy**: Predicted closing prices with high correlation to actual values
3. **Generalized Well**: Maintained performance on unseen test data
4. **Handled Volatility**: Managed the inherent noise and volatility in financial markets
5. **Scalable Architecture**: Designed to accommodate additional features and longer sequences

The model demonstrates the effectiveness of artificial neural networks in financial time series prediction, providing a solid foundation for more advanced applications such as portfolio optimization, risk management, and automated trading strategies.

## Files Structure

- `StockPricePrediction.ipynb`: Main implementation notebook
- `NIFTY_50_Cleaned_Data.csv`: Preprocessed dataset
- `NIFTY_50_Merged_2023_to_2025.csv`: Combined raw datasets
- `NIFTY 50-22-07-2023-to-22-07-2024.csv`: Historical data 2023-2024
- `NIFTY 50-22-07-2024-to-22-07-2025.csv`: Historical data 2024-2025

## Requirements

- Python 3.x
- TensorFlow 2.x
- Keras
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

## Usage

Run the `StockPricePrediction.ipynb` notebook to reproduce the results. The notebook includes complete data preprocessing, model training, and visualization code.
